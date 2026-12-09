"""Personas that live in time: an invariant core, a Big Five profile that moves with age and with what happens,
and a timeline of events the persona remembers — always *as of* a date.

A persona is asked about a moment, never about "now": ``age``, ``stage``, ``big5``, ``recall`` and
``preferences`` all take ``as_of``, and nothing that begins at or after that moment is visible: a persona that
knows its own future breaks point-in-time consistency, as role-playing models often do (arXiv 2405.18027). The
core (id, birth date, a traits text) does not change; the profile and the memories do, which is the point (a
dossier is an invariant identity plus a dated timeline, arXiv 2611.25407; static profiles flatten people towards
their group's average, arXiv 2608.19621).

**Periodization.** ``stage`` names the period of life from a pluggable list of ``(from_age, name)``. The intended
scheme is B. N. Ryzhov's systemic periodization of development (2012). It is **not encoded yet**: its stage names
and boundaries are not written into this code, and none are guessed. Until then the default is
``GENERIC_STAGES``, a coarse textbook division; pass your own list to use another.

**Big Five over age.** ``big5(as_of)`` = the baseline + an age drift + the shifts of past events. The drift
approximates the *mean-level* trends of Roberts, Walton & Viechtbauer (2006, Psychological Bulletin 132(1)):
conscientiousness rises and neuroticism falls (emotional stability rises) with age, most between 20 and 40;
agreeableness rises in later adulthood; openness rises in youth and falls in old age. The meta-analysis splits
extraversion into social dominance (rising in young adulthood) and social vitality (falling in old age); they are
not combined here, so E has no drift. The curves are small, smooth logistic steps whose sizes are chosen, not
fitted: they describe how people move *on average*, not how one person will. Language-model personas tend to
reproduce that mean shift but not its spread across people (arXiv 2608.06485).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from ._text import similarity
from ._time import When, days_between, parse_time, years_between

FORMAT = "pygmalion.personas/0"  # Pygmalion's own file format (documented in the README), not a family contract
TRAITS = ("O", "C", "E", "A", "N")

# A coarse, generic division of the life course, the kind found in introductory textbooks. It is NOT Ryzhov's
# systemic periodization (2012), which is the intended scheme and is not encoded yet.
GENERIC_STAGES: tuple[tuple[float, str], ...] = (
    (0.0, "infancy"), (3.0, "early childhood"), (6.0, "middle childhood"), (12.0, "adolescence"),
    (18.0, "early adulthood"), (40.0, "middle adulthood"), (65.0, "late adulthood"))

# Mean-level age trends as logistic steps: (size on the 0–1 scale, centre age, width in years). Approximations of
# the directions and timing in Roberts, Walton & Viechtbauer (2006); the sizes are chosen to be small, not fitted.
AGE_TRENDS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "O": ((0.04, 18.0, 3.0), (-0.06, 70.0, 5.0)),  # up in youth, down in old age
    "C": ((0.10, 30.0, 5.0), (0.03, 55.0, 8.0)),  # up, most between 20 and 40
    "E": (),  # the source's two facets move differently; not combined here
    "A": ((0.06, 58.0, 6.0),),  # up in later adulthood
    "N": ((-0.10, 30.0, 5.0), (-0.02, 55.0, 8.0)),  # down (emotional stability up), most between 20 and 40
}

_PERSONA_KEYS = {"id", "born", "traits", "big5", "big5_age", "memory_half_life_days", "periodization", "events"}
_EVENT_KEYS = {"id", "kind", "text", "at", "start", "end", "salience", "valence", "big5", "half_life_days",
               "preferences"}


def age_trend(trait: str, age: float) -> float:
    """The mean-level drift of a trait at an age, relative to birth (see ``AGE_TRENDS``)."""
    return sum(size / (1.0 + math.exp(-(age - centre) / width)) for size, centre, width in AGE_TRENDS[trait])


@dataclass
class Event:
    """One thing that happened to the persona: at a moment (``at``) or over an interval (``start`` and an
    optional ``end``; without an end it is still going on).

    ``salience`` (0–1) is how much it matters to them; ``valence`` (−1…1) how it felt, which the reference
    simulator reads as a lean towards or away from what resembles it. ``big5`` shifts traits from the event on;
    with ``half_life_days`` the shift fades — from the moment for an event, from the end for an interval (while
    an interval lasts, its shift holds). ``preferences`` are statements made then, ``{"topic", "value"}``; a later
    statement on the same topic supersedes an earlier one."""

    id: str
    kind: str
    text: str
    at: str | None = None
    start: str | None = None
    end: str | None = None
    salience: float = 0.5
    valence: float = 0.0
    big5: dict[str, float] = field(default_factory=dict)
    half_life_days: float | None = None
    preferences: list[dict[str, Any]] = field(default_factory=list)
    begins: datetime = field(init=False, repr=False, compare=False)
    ends: datetime | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        label = f"event {self.id!r}"
        if not str(self.id).strip() or not str(self.text).strip():
            raise ValueError(f"{label}: an event needs an id and a text")
        if (self.at is None) == (self.start is None):
            raise ValueError(f"{label}: give either 'at', or 'start' with an optional 'end'")
        if self.end is not None and self.start is None:
            raise ValueError(f"{label}: 'end' belongs to an interval, which needs 'start'")
        self.begins = parse_time(self.at if self.at is not None else self.start)  # type: ignore[arg-type]
        self.ends = self.begins if self.at is not None else (parse_time(self.end) if self.end is not None else None)
        if self.ends is not None and self.ends < self.begins:
            raise ValueError(f"{label}: it ends before it starts")
        _within(self.salience, 0.0, 1.0, f"{label}: salience")
        _within(self.valence, -1.0, 1.0, f"{label}: valence")
        for trait, delta in self.big5.items():
            if trait not in TRAITS:
                raise ValueError(f"{label}: {trait!r} is not a Big Five trait ({', '.join(TRAITS)})")
            _within(delta, -1.0, 1.0, f"{label}: the shift of {trait}")
        if self.half_life_days is not None and not float(self.half_life_days) > 0:
            raise ValueError(f"{label}: half_life_days must be positive")
        for p in self.preferences:
            if not isinstance(p, dict) or not str(p.get("topic") or "").strip() or "value" not in p:
                raise ValueError(f"{label}: a preference is {{'topic': ..., 'value': ...}}, not {p!r}")

    @property
    def when(self) -> str:
        """When it began, as the biography wrote it."""
        return str(self.at if self.at is not None else self.start)

    def ended_before(self, moment: datetime) -> bool:
        return self.ends is not None and self.ends < moment

    def shift(self, trait: str, moment: datetime) -> float:
        """This event's shift of a trait as of ``moment``: nothing before the event, then full, then fading."""
        delta = float(self.big5.get(trait) or 0.0)
        if not delta or self.begins >= moment:
            return 0.0
        if self.half_life_days is None or not self.ended_before(moment):
            return delta
        return delta * 0.5 ** (days_between(self.ends, moment) / float(self.half_life_days))  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "kind": self.kind, "text": self.text}
        for key in ("at", "start", "end", "half_life_days"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        d["salience"] = self.salience
        if self.valence:
            d["valence"] = self.valence
        if self.big5:
            d["big5"] = dict(self.big5)
        if self.preferences:
            d["preferences"] = [dict(p) for p in self.preferences]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], default_id: str = "") -> "Event":
        unknown = set(data) - _EVENT_KEYS
        if unknown:
            raise ValueError(f"event {data.get('id') or default_id!r}: unknown field(s) {sorted(unknown)}")
        return cls(id=str(data.get("id") or default_id), kind=str(data.get("kind") or "event"),
                   text=str(data.get("text") or ""), at=data.get("at"), start=data.get("start"), end=data.get("end"),
                   salience=float(data.get("salience", 0.5)), valence=float(data.get("valence", 0.0)),
                   big5={str(k): float(v) for k, v in (data.get("big5") or {}).items()},
                   half_life_days=None if data.get("half_life_days") is None else float(data["half_life_days"]),
                   preferences=[dict(p) for p in data.get("preferences") or []])


@dataclass
class Persona:
    """A synthetic persona: the invariant core (``id``, ``born``, ``traits``), a Big Five ``baseline`` (O, C, E,
    A, N on 0–1) describing the persona at ``baseline_age`` before any event's shift, and a timeline of events.

    ``memory_half_life_days`` sets how fast recall fades with time (five years by default); ``periodization``
    is the list of ``(from_age, stage name)`` that ``stage`` reads."""

    id: str
    born: str
    traits: str = ""
    baseline: dict[str, float] = field(default_factory=lambda: {t: 0.5 for t in TRAITS})
    baseline_age: float = 30.0
    events: list[Event] = field(default_factory=list)
    periodization: tuple[tuple[float, str], ...] = GENERIC_STAGES
    memory_half_life_days: float = 1825.0
    birth: datetime = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not str(self.id).strip():
            raise ValueError("a persona needs an id")
        self.birth = parse_time(self.born)
        if set(self.baseline) != set(TRAITS):
            raise ValueError(f"persona {self.id!r}: big5 needs exactly {', '.join(TRAITS)}")
        for trait in TRAITS:
            _within(self.baseline[trait], 0.0, 1.0, f"persona {self.id!r}: big5 {trait}")
        if not float(self.memory_half_life_days) > 0:
            raise ValueError(f"persona {self.id!r}: memory_half_life_days must be positive")
        stages = sorted((float(a), str(n)) for a, n in self.periodization)
        if not stages or stages[0][0] > 0:
            raise ValueError(f"persona {self.id!r}: the periodization must start at age 0")
        self.periodization = tuple(stages)
        ids = [e.id for e in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError(f"persona {self.id!r}: event ids repeat")

    # -- as of a date -------------------------------------------------------------------------------------------
    def moment(self, as_of: When) -> datetime:
        """``as_of`` on the persona's timeline; a moment before birth is refused, not answered."""
        moment = parse_time(as_of)
        if moment < self.birth:
            raise ValueError(f"as of {as_of} persona {self.id!r} is not born yet")
        return moment

    def age(self, as_of: When) -> float:
        """Age in years, exact: whole on the birthday."""
        return years_between(self.birth, self.moment(as_of))

    def stage(self, as_of: When) -> str:
        """The period of life as of a date, from ``periodization`` (``GENERIC_STAGES`` unless given)."""
        age = self.age(as_of)
        return [name for start, name in self.periodization if age >= start][-1]

    def big5(self, as_of: When) -> dict[str, float]:
        """The Big Five as of a date: the baseline, moved along the mean age trends from ``baseline_age``, plus the
        shifts of the events before that date; each trait kept within [0, 1]."""
        moment = self.moment(as_of)
        age = years_between(self.birth, moment)
        out: dict[str, float] = {}
        for trait in TRAITS:
            value = self.baseline[trait] + age_trend(trait, age) - age_trend(trait, self.baseline_age)
            value += sum(e.shift(trait, moment) for e in self.events)
            out[trait] = round(min(1.0, max(0.0, value)), 4)
        return out

    def known(self, as_of: When) -> list[Event]:
        """The events that began strictly before ``as_of``, oldest first."""
        moment = self.moment(as_of)
        order = sorted(range(len(self.events)), key=lambda i: (self.events[i].begins, i))
        return [self.events[i] for i in order if self.events[i].begins < moment]

    def recall(self, as_of: When, query: str = "", k: int = 5) -> list[dict[str, Any]]:
        """At most ``k`` memories (bounded working memory), ranked by relevance to ``query`` × recency × salience.

        Only events that began before ``as_of`` are candidates. Relevance is lexical (1 for an empty query);
        recency halves every ``memory_half_life_days`` from the event — from its end for an interval that ended,
        and not at all for one still going on, whose end is then not revealed. The three are multiplied, so a
        memory that shares nothing with the query never comes back, however salient (Generative Agents,
        arXiv 2304.03442, adds them instead)."""
        if k < 0:
            raise ValueError("k must not be negative")
        moment = self.moment(as_of)
        found = []
        for e in self.known(moment):
            relevance = similarity(query, _memory_text(e)) if query.strip() else 1.0
            if relevance <= 0 or e.salience <= 0:
                continue
            ref = e.ends if e.ended_before(moment) else moment
            recency = 0.5 ** (days_between(ref, moment) / float(self.memory_half_life_days))  # type: ignore[arg-type]
            found.append({"event": e.id, "kind": e.kind, "text": e.text, "when": e.when,
                          "until": e.end if e.start is not None and e.ended_before(moment) else None,
                          "ongoing": e.start is not None and not e.ended_before(moment),
                          "relevance": round(relevance, 4), "recency": round(recency, 4), "salience": e.salience,
                          "valence": e.valence, "score": round(relevance * recency * e.salience, 6),
                          "_age": days_between(e.begins, moment)})
        found.sort(key=lambda m: (-m["score"], m["_age"], m["event"]))
        return [{k_: v for k_, v in m.items() if k_ != "_age"} for m in found[:k]]

    def preferences(self, as_of: When) -> dict[str, dict[str, Any]]:
        """The latest stated value per topic before ``as_of`` (topics compared case-insensitively): a later
        statement supersedes an earlier one. Each value says when it was stated and in which event."""
        out: dict[str, dict[str, Any]] = {}
        for e in self.known(as_of):
            for p in e.preferences:
                topic = " ".join(str(p["topic"]).lower().split())
                out[topic] = {"topic": str(p["topic"]).strip(), "value": p["value"], "since": e.when, "event": e.id}
        return out

    # -- the file format ----------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "born": self.born, "traits": self.traits,
                             "big5": {t: self.baseline[t] for t in TRAITS}, "big5_age": self.baseline_age,
                             "memory_half_life_days": self.memory_half_life_days}
        if self.periodization != GENERIC_STAGES:
            d["periodization"] = [[start, name] for start, name in self.periodization]
        d["events"] = [e.to_dict() for e in self.events]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Persona":
        unknown = set(data) - _PERSONA_KEYS
        if unknown:
            raise ValueError(f"persona {data.get('id')!r}: unknown field(s) {sorted(unknown)}")
        return cls(id=str(data.get("id") or ""), born=str(data.get("born") or ""), traits=str(data.get("traits") or ""),
                   baseline={str(k): float(v) for k, v in (data.get("big5") or {t: 0.5 for t in TRAITS}).items()},
                   baseline_age=float(data.get("big5_age", 30.0)),
                   events=[Event.from_dict(e, f"e{i}") for i, e in enumerate(data.get("events") or [], 1)],
                   periodization=tuple((float(a), str(n)) for a, n in data.get("periodization") or GENERIC_STAGES),
                   memory_half_life_days=float(data.get("memory_half_life_days", 1825.0)))


def load_personas(source: str | Path | Mapping[str, Any] | Iterable[Any]) -> dict[str, Persona]:
    """Personas by id, from a JSON file (a path), the file format as a dict (``{"format", "personas": [...]}``),
    a mapping of id → persona (a dict or a ``Persona``), or a list of them."""
    if isinstance(source, (str, Path)):
        return load_personas(json.loads(Path(source).read_text(encoding="utf-8")))
    if isinstance(source, Mapping) and "personas" in source:
        if source.get("format") not in (None, FORMAT):
            raise ValueError(f"unknown persona format {source.get('format')!r}; this version reads {FORMAT}")
        items: list[Any] = list(source["personas"])
    elif isinstance(source, Mapping):
        items = []
        for key, value in source.items():
            if isinstance(value, Mapping) and str(value.get("id") or key) != str(key):
                raise ValueError(f"persona under {key!r} says its id is {value.get('id')!r}")
            items.append(value if isinstance(value, Persona) else {**value, "id": str(key)})
    else:
        items = list(source)
    out: dict[str, Persona] = {}
    for item in items:
        persona = item if isinstance(item, Persona) else Persona.from_dict(item)
        if persona.id in out:
            raise ValueError(f"persona {persona.id!r} appears twice")
        out[persona.id] = persona
    return out


def save_personas(personas: Mapping[str, Persona] | Iterable[Persona], path: str | Path) -> None:
    """Write personas in Pygmalion's own format (``FORMAT``), readable by ``load_personas``."""
    items = list(personas.values()) if isinstance(personas, Mapping) else list(personas)
    data = {"format": FORMAT, "personas": [p.to_dict() for p in items]}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _memory_text(e: Event) -> str:
    """What a memory can be found by: its kind, its text and what was said in it."""
    said = " ".join(f"{p['topic']} {p['value']}" for p in e.preferences)
    return f"{e.kind} {e.text} {said}"


def _within(value: Any, low: float, high: float, label: str) -> None:
    try:
        ok = low <= float(value) <= high
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"{label} must be within [{low}, {high}], not {value!r}")
