"""Personas that live in time: an invariant core, how they look and sound (Human), what they remember about
themselves (Self), the people around them (Social) — always *as of* a date.

A persona is asked about a moment, never about "now": ``age``, ``epoch``, ``stage``, ``big5``, ``recall``,
``preferences``, ``human`` and ``circle`` all take ``as_of``, and nothing that begins at or after that moment is
visible: a persona that knows its own future breaks point-in-time consistency, as role-playing models often do
(arXiv 2405.18027). The core (id, name, birth date, a traits text) does not change; the profile, the look, the
memories and the circle do, which is the point (a dossier is an invariant identity plus a dated timeline,
arXiv 2611.25407; static profiles flatten people towards their group's average, arXiv 2608.19621).

**Records are kept in the third person.** An event, a layer of how the persona looks and a relation are written
as a biographer would write them ("moved the team to a weekly digest", "she moved the team…"), never "I moved…":
one record can then be told as "I" (speaking as the persona), as "she" (a summary) or as "you" (shown to the
person to check), and it says who knows it (``source``). The persona's own words are kept verbatim, in the first
person, in an event's ``quote``. A first-person word in a record's text is refused.

**Periodization.** ``epoch`` places the persona in B. N. Ryzhov's systemic periodization of development (2012):
four eras of two twelve-year epochs, each with its leading motivation (``stages.py`` has the source and what it
does not claim). Its starts are defaults that a persona can shift (``epochs``). ``stage`` names the period of
life: Ryzhov's epoch unless a persona gives its own ``periodization``. Memories carry the epoch they began in, so
the Self can be cut by epochs (``recall(..., epochs=...)``, ``Selfhood.by_epoch``).

**People and assistants.** ``kind`` is ``human`` (the default) or ``assistant``: an AI assistant kept as a persona
too, so that it has a Self, a look and voice, and a circle of its own, and can be personalized over time. An
assistant is not a person: it has no age-bound periodization (Ryzhov's epochs and the Big Five's age drift are a
person's; an assistant's own ``periodization``, if any, names its stages), it is never "built from a real person",
and it needs no consent. Its ``born`` is when it started.

**Scopes.** A relation can link to another persona in the same memory (``Relation.persona``): an assistant to its
users. What the persona shared with one of them must not reach another. ``view(scope)`` gives the persona with only
the events and relations of a scope: ``all``; ``self`` (nothing shared with a linked persona); ``with:<id>`` (what
was shared with that persona alone); ``self+<id>`` (both). An event that names two linked personas belongs to
neither ``with:`` scope, so a group conversation is never shown to one member as theirs alone.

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

import contextvars
import dataclasses
import json
import math
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ._text import features, first_person, overlap, stems
from ._time import When, days_between, parse_time, years_between
from .human import HUMAN_KINDS, Layer
from .social import Relation
from .stages import MOTIVATIONS, NUMBERS, RYZHOV_EPOCHS, describe, epoch_at, epoch_starts

FORMAT = "pygmalion.personas/1"  # Pygmalion's own file format (documented in the README), not a family contract
FORMAT_0 = "pygmalion.personas/0"  # read too: the first release's format, whose default stages were generic
TRAITS = ("O", "C", "E", "A", "N")
KINDS = ("human", "assistant")

# A coarse, generic division of the life course, the kind found in introductory textbooks: the default of the
# first release's file format, kept for its files and for anyone who passes it as ``periodization``.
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

_PERSONA_KEYS = {"id", "name", "kind", "born", "synthetic", "consent", "traits", "big5", "big5_age", "memory_half_life_days",
                 "periodization", "epochs", "human", "relations", "events"}
_EVENT_KEYS = {"id", "kind", "text", "at", "start", "end", "salience", "valence", "big5", "half_life_days",
               "preferences", "facts", "source", "quote", "motivations", "people", "interaction"}
_CONSENT_KEYS = ("by", "at", "scope")

Relevance = Callable[[str, "Event"], float]


def age_trend(trait: str, age: float) -> float:
    """The mean-level drift of a trait at an age, relative to birth (see ``AGE_TRENDS``)."""
    return sum(size / (1.0 + math.exp(-(age - centre) / width)) for size, centre, width in AGE_TRENDS[trait])


@dataclass
class Event:
    """One thing that happened to the persona: at a moment (``at``) or over an interval (``start`` and an
    optional ``end``; without an end it is still going on).

    ``text`` is the record, in the third person. ``salience`` (0–1) is how much it matters to them; ``valence``
    (−1…1) how it felt, which the reference simulator reads as a lean towards or away from what resembles it.
    ``big5`` shifts traits from the event on; with ``half_life_days`` the shift fades — from the moment for an
    event, from the end for an interval (while an interval lasts, its shift holds). ``preferences`` are statements
    made then, ``{"topic", "value"}``; a later statement on the same topic supersedes an earlier one. ``facts`` are
    how things stand from then on — where the person lives, their work, who they live with — also ``{"topic",
    "value"}``: a later fact on a topic replaces an earlier one, and a value of ``None`` says it no longer holds.

    ``source`` says who knows it: ``self`` (the person said so), a relation's id (someone close said so),
    ``record`` (a document), ``model`` (a model inferred it) — or any other short label. ``quote`` is the person's
    own words at the time, verbatim, first person allowed. ``motivations`` are the kinds of motivation it touches
    (``stages.MOTIVATIONS``). ``people`` are the relations who took part, by id: an interaction. ``interaction``
    is an id shared by the records of one interaction on both sides (the assistant's and its user's), so that
    both can be found, and forgotten, together."""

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
    facts: list[dict[str, Any]] = field(default_factory=list)
    source: str | None = None
    quote: str | None = None
    motivations: list[str] = field(default_factory=list)
    people: list[str] = field(default_factory=list)
    interaction: str | None = None
    _terms: frozenset[str] | None = field(default=None, init=False, repr=False, compare=False)
    _stems: dict[str, int] | None = field(default=None, init=False, repr=False, compare=False)
    begins: datetime = field(init=False, repr=False, compare=False)
    ends: datetime | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        label = f"event {self.id!r}"
        if not str(self.id).strip() or not str(self.text).strip():
            raise ValueError(f"{label}: an event needs an id and a text")
        said = [] if _STORED.get() else first_person(self.text)
        if said:
            raise ValueError(f"{label}: a record is kept in the third person, but its text says {said}; "
                             f"put the person's own words in 'quote'")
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
        for f in self.facts:
            if (not isinstance(f, dict) or set(f) != {"topic", "value"} or not str(f["topic"]).strip()
                    or (f["value"] is not None and not str(f["value"]).strip())):
                raise ValueError(f"{label}: a fact is {{'topic': ..., 'value': ...}} (None when it no longer holds), "
                                 f"not {f!r}")
        if len({" ".join(str(f["topic"]).lower().split()) for f in self.facts}) != len(self.facts):
            raise ValueError(f"{label}: a topic repeats among its facts")
        for m in self.motivations:
            if m not in MOTIVATIONS:
                raise ValueError(f"{label}: {m!r} is not a kind of motivation ({', '.join(MOTIVATIONS)})")
        if self.source is not None and not str(self.source).strip():
            raise ValueError(f"{label}: a source, when given, is a short label")
        if self.quote is not None and not str(self.quote).strip():
            raise ValueError(f"{label}: a quote, when given, has words")
        if len(set(self.people)) != len(self.people):
            raise ValueError(f"{label}: people repeat")
        if self.interaction is not None and not str(self.interaction).strip():
            raise ValueError(f"{label}: an interaction, when given, is its id")

    def terms(self) -> frozenset[str]:
        """The features a memory is found by (``memory_text`` cut by ``_text.features``), cut once."""
        if self._terms is None:
            self._terms = frozenset(features(memory_text(self)))
        return self._terms

    def counted(self) -> dict[str, int]:
        """The stems a memory is searched by (``memory_text`` cut by ``_text.stems``), each with how often it occurs:
        what ``Selfhood``'s BM25 counts. Cut once."""
        if self._stems is None:
            self._stems = dict(Counter(stems(memory_text(self))))
        return self._stems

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
        if self.facts:
            d["facts"] = [dict(f) for f in self.facts]
        for key in ("source", "quote"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        for key in ("motivations", "people"):
            if getattr(self, key):
                d[key] = list(getattr(self, key))
        if self.interaction is not None:
            d["interaction"] = self.interaction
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
                   preferences=[dict(p) for p in data.get("preferences") or []],
                   facts=[dict(f) for f in data.get("facts") or []],
                   source=None if data.get("source") is None else str(data["source"]),
                   quote=None if data.get("quote") is None else str(data["quote"]),
                   motivations=[str(m) for m in data.get("motivations") or []],
                   people=[str(p) for p in data.get("people") or []],
                   interaction=None if data.get("interaction") is None else str(data["interaction"]))


@dataclass
class Persona:
    """A persona: the invariant core (``id``, ``name``, ``born``, ``traits``), a Big Five ``baseline`` (O, C, E,
    A, N on 0–1) describing the persona at ``baseline_age`` before any event's shift, how it looks, sounds and
    carries itself (``human``), the people around it (``relations``), and a timeline of events.

    ``synthetic`` is true for a made-up persona. A persona built from a real person's records says so (false) and
    carries that person's ``consent``: ``{"by": an opaque id, "at": a date, "scope": what it covers}``.
    ``memory_half_life_days`` sets how fast recall fades with time (five years by default). ``epochs`` moves the
    starts of Ryzhov's epochs for this persona (``{"III": 27}``); ``periodization``, a list of ``(from_age, stage
    name)``, replaces the stage names ``stage`` gives."""

    id: str
    born: str
    name: str = ""
    kind: str = "human"
    synthetic: bool = True
    consent: dict[str, Any] | None = None
    traits: str = ""
    baseline: dict[str, float] = field(default_factory=lambda: {t: 0.5 for t in TRAITS})
    baseline_age: float = 30.0
    events: list[Event] = field(default_factory=list)
    human: list[Layer] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    epochs: dict[str, float] = field(default_factory=dict)
    periodization: tuple[tuple[float, str], ...] | None = None
    memory_half_life_days: float = 1825.0
    birth: datetime = field(init=False, repr=False, compare=False)
    starts: dict[str, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        label = f"persona {self.id!r}"
        if not str(self.id).strip():
            raise ValueError("a persona needs an id")
        self.birth = parse_time(self.born)
        if set(self.baseline) != set(TRAITS):
            raise ValueError(f"{label}: big5 needs exactly {', '.join(TRAITS)}")
        for trait in TRAITS:
            _within(self.baseline[trait], 0.0, 1.0, f"{label}: big5 {trait}")
        if not float(self.memory_half_life_days) > 0:
            raise ValueError(f"{label}: memory_half_life_days must be positive")
        if self.kind not in KINDS:
            raise ValueError(f"{label}: the kind is one of {', '.join(KINDS)}, not {self.kind!r}")
        if not isinstance(self.synthetic, bool):
            raise ValueError(f"{label}: synthetic is true or false, not {self.synthetic!r}")
        if self.kind == "assistant" and (not self.synthetic or self.consent is not None):
            raise ValueError(f"{label}: an assistant is not a person: it is not built from one and needs no consent")
        if self.kind == "assistant" and self.epochs:
            raise ValueError(f"{label}: Ryzhov's epochs are a person's; an assistant names its own periodization")
        if self.synthetic and self.consent is not None:
            raise ValueError(f"{label}: a synthetic persona needs no consent; a real person's says synthetic: false")
        if not self.synthetic:
            consent = self.consent if isinstance(self.consent, dict) else {}
            if any(not str(consent.get(k) or "").strip() for k in _CONSENT_KEYS):
                raise ValueError(f"{label}: built from a real person, it needs their consent: "
                                 f"{{'by': an opaque id, 'at': a date, 'scope': what it covers}}")
            parse_time(consent["at"])
        try:
            self.starts = epoch_starts(self.epochs)
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from None
        if self.periodization is not None:
            stages = sorted((float(a), str(n)) for a, n in self.periodization)
            if not stages or stages[0][0] > 0:
                raise ValueError(f"{label}: the periodization must start at age 0")
            if len({n for _, n in stages}) != len(stages):
                raise ValueError(f"{label}: the periodization's stage names repeat")
            self.periodization = tuple(stages)
        for kind, items in (("event", self.events), ("layer", self.human), ("relation", self.relations)):
            ids = [x.id for x in items]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{label}: {kind} ids repeat")
            for x in items:
                if x.begins is not None and x.begins < self.birth:
                    raise ValueError(f"{label}: {kind} {x.id!r} begins before the persona is born")
        linked = [r.persona for r in self.relations if r.persona is not None]
        if self.id in linked:
            raise ValueError(f"{label}: a relation links to the persona itself")
        if len(linked) != len(set(linked)):
            raise ValueError(f"{label}: two relations link to the same persona")
        known = {r.id for r in self.relations}
        for e in self.events:
            unknown = [p for p in e.people if p not in known]
            if unknown:
                raise ValueError(f"{label}: event {e.id!r} names people with no relation: {unknown}")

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

    @property
    def stages(self) -> tuple[tuple[float, str], ...]:
        """The stage names ``stage`` reads: the persona's own periodization, or Ryzhov's epochs at its starts (an
        assistant without a periodization is "in service" throughout)."""
        if self.periodization is not None:
            return self.periodization
        if self.kind == "assistant":
            return ((0.0, "in service"),)
        return tuple((self.starts[e.number], e.name) for e in RYZHOV_EPOCHS)

    def eras(self) -> list[tuple[str, str, float]]:
        """The largest periods of the life, the top of its pyramid of summaries: ``(key, name, from_age)``.
        Ryzhov's epochs for a person; for an assistant, the stages of its periodization, or none."""
        if self.kind == "human":
            return [(e.number, e.name, self.starts[e.number]) for e in RYZHOV_EPOCHS]
        return [(name, name, start) for start, name in self.periodization or ()]

    def stage(self, as_of: When) -> str:
        """The period of life as of a date: Ryzhov's epoch, unless the persona gives its own ``periodization``."""
        age = self.age(as_of)
        return [name for start, name in self.stages if age >= start][-1]

    def epoch(self, as_of: When) -> dict[str, Any] | None:
        """Ryzhov's epoch as of a date: its number, names, era, the era's phase, the leading motivation and what it
        is for, the crisis that closes it, the ages it spans for this persona and the years left in it. None for an
        assistant, which has no such epochs."""
        age = self.age(as_of)
        return describe(age, self.starts) if self.kind == "human" else None

    def epoch_of(self, event: Event) -> str | None:
        """The number of the epoch an event began in (None for an assistant)."""
        if self.kind != "human":
            return None
        return epoch_at(years_between(self.birth, event.begins), self.starts).number

    def epochs_of(self, event: Event, moment: datetime) -> list[str]:
        """The epochs an event spans as of ``moment``: from the one it began in to the one it ended in (or the
        current one, while it lasts). None for an assistant."""
        if self.kind != "human":
            return []
        last = event.ends if event.ended_before(moment) else moment
        first, final = self.epoch_of(event), epoch_at(years_between(self.birth, last), self.starts).number
        return list(NUMBERS[NUMBERS.index(first):NUMBERS.index(final) + 1])  # type: ignore[arg-type]

    def big5(self, as_of: When) -> dict[str, float]:
        """The Big Five as of a date: the baseline, moved along the mean age trends from ``baseline_age`` (a person's
        only), plus the shifts of the events before that date; each trait kept within [0, 1]."""
        moment = self.moment(as_of)
        age = years_between(self.birth, moment)
        out: dict[str, float] = {}
        moving = [e for e in self.events if e.big5]
        for trait in TRAITS:
            value = self.baseline[trait]
            if self.kind == "human":
                value += age_trend(trait, age) - age_trend(trait, self.baseline_age)
            value += sum(e.shift(trait, moment) for e in moving)
            out[trait] = round(min(1.0, max(0.0, value)), 4)
        return out

    def known(self, as_of: When) -> list[Event]:
        """The events that began strictly before ``as_of``, oldest first."""
        moment = self.moment(as_of)
        return sorted((e for e in self.events if e.begins < moment), key=_begins)  # stable: ties keep their order

    def recall(self, as_of: When, query: str = "", k: int = 5, *, epochs: Iterable[str] | None = None,
               motivation_boost: float = 0.0, relevance: Relevance | None = None) -> list[dict[str, Any]]:
        """At most ``k`` memories (bounded working memory), by relevance to ``query``, recency and salience.

        Only events that began before ``as_of`` are candidates; with ``epochs`` (``["II", "III"]``), only those
        that span one of them. Relevance is lexical (1 for an empty query) unless a ``relevance`` function is
        given (``Selfhood`` passes Neuronium's BM25, fused with an embedder's and a host's rankings); recency halves
        every ``memory_half_life_days`` from the event — from its end for an interval that ended, and not at all
        for one still going on, whose end is then not revealed. The memories are ranked by ``score``, the three
        multiplied, so a memory that shares nothing with the query never comes back, however salient (Generative
        Agents, arXiv 2304.03442, adds them instead).

        With no query (free recall) recency counts in full: what comes to mind unprompted is the recent and the
        salient. Asked something (cued recall), it counts half — ``score = relevance × salience × (½ + ½ ×
        recency)`` — so a question about something long ago finds it as readily as a weaker match from last week,
        and among memories that match alike the latest still comes first (where someone works now, not where they
        worked ten years ago). Recency counted in full let a newer, weaker match push the evidence a question asked
        for out of the top five; not at all, it put an old state above the present one (both measured:
        ``benchmarks/RESULTS.md``).

        ``motivation_boost`` multiplies by 1 + the boost the score of a memory that touches the leading motivation
        of the persona's epoch as of the date. It is a hypothesis — what a person attends to follows the motivation
        that leads in their epoch — not something the source measured; it is off (0) unless asked for."""
        if k < 0:
            raise ValueError("k must not be negative")
        if motivation_boost < 0:
            raise ValueError("motivation_boost must not be negative")
        moment = self.moment(as_of)
        wanted = set(epochs) if epochs is not None else None
        if wanted is not None and self.kind != "human":
            raise ValueError(f"persona {self.id!r} is an assistant: it has no Ryzhov epochs to narrow recall to")
        if wanted is not None and wanted - set(NUMBERS):
            raise ValueError(f"no epoch(s) {sorted(wanted - set(NUMBERS))}; the epochs are {', '.join(NUMBERS)}")
        leading = epoch_at(years_between(self.birth, moment), self.starts).motivation if self.kind == "human" else None
        asked = bool(query.strip())
        if relevance is None:
            cue = features(query)

            def relevance(_query: str, e: Event) -> float:
                return overlap(cue, e.terms())
        found = []
        for e in self.known(moment):
            if wanted is not None:
                spans = self.epochs_of(e, moment)
                if not wanted & set(spans):
                    continue
            rel = relevance(query, e) if asked else 1.0
            if rel <= 0 or e.salience <= 0:
                continue
            if wanted is None:
                spans = self.epochs_of(e, moment)
            ref = e.ends if e.ended_before(moment) else moment
            recency = 0.5 ** (days_between(ref, moment) / float(self.memory_half_life_days))  # type: ignore[arg-type]
            boost = 1.0 + motivation_boost if leading in e.motivations else 1.0
            found.append({"event": e.id, "kind": e.kind, "text": e.text, "when": e.when,
                          "until": e.end if e.start is not None and e.ended_before(moment) else None,
                          "ongoing": e.start is not None and not e.ended_before(moment),
                          "epoch": spans[0] if spans else None, "relevance": round(rel, 4), "recency": round(recency, 4),
                          "salience": e.salience, "valence": e.valence, "boost": round(boost, 4),
                          "score": round(rel * e.salience * boost * (_ASKED + (1 - _ASKED) * recency if asked
                                                                     else recency), 6),
                          "source": e.source, "quote": e.quote, "motivations": list(e.motivations),
                          "people": list(e.people), "_age": days_between(e.begins, moment)})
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

    def facts(self, as_of: When) -> dict[str, dict[str, Any]]:
        """How things stand before ``as_of``: the latest fact per topic (topics compared case-insensitively), each
        with when it was stated and in which event. A topic whose latest fact is ``None`` no longer holds and is
        left out."""
        out: dict[str, dict[str, Any]] = {}
        for e in self.known(as_of):
            for f in e.facts:
                topic = " ".join(str(f["topic"]).lower().split())
                out.pop(topic, None)  # a restatement moves the topic to when it was last stated
                if f["value"] is not None:
                    out[topic] = {"topic": str(f["topic"]).strip(), "value": f["value"], "since": e.when, "event": e.id}
        return out

    def look(self, as_of: When) -> dict[str, list[dict[str, Any]]]:
        """How the persona looks, sounds and carries itself as of a date: per kind (appearance, voice, style), the
        layers that have begun and not ended, oldest first. A layer's end is not revealed while it lasts."""
        moment = self.moment(as_of)
        out: dict[str, list[dict[str, Any]]] = {kind: [] for kind in HUMAN_KINDS}
        order = sorted(self.human, key=lambda x: (x.begins or self.birth, x.id))
        for layer in order:
            if layer.active(moment, self.birth):
                out[layer.kind].append(layer.view())
        return out

    def circle(self, as_of: When, *, include_ended: bool = False) -> list[dict[str, Any]]:
        """The people around the persona as of a date: the relations that have begun and not ended (with
        ``include_ended``, the ended ones too), each with its role and closeness as of the date, the changes before
        it, the linked persona if any, and the interactions before the date — how many, and the last. Closest
        first, then the most recently met. An ongoing relation's end is not revealed, nor any later change."""
        moment = self.moment(as_of)
        met: dict[str, list[Any]] = {}  # relation id -> [how many times, the last event]
        for e in self.known(moment):
            for rid in e.people:
                seen = met.setdefault(rid, [0, None])
                seen[0] += 1
                seen[1] = e
        out = []
        for r in self.relations:
            if not r.begun(moment, self.birth):
                continue
            ended = r.ended_before(moment)
            if ended and not include_ended:
                continue
            count, last = met.get(r.id, (0, None))
            out.append({"id": r.id, "role": r.role_at(moment), "text": r.text, "since": r.start or self.born,
                        "until": r.end if ended else None, "ongoing": not ended, "closeness": r.closeness_at(moment),
                        "persona": r.persona, "changes": r.changes_before(moment), "interactions": count,
                        "last": {"event": last.id, "when": last.when, "text": last.text} if last else None,
                        "_last": last.begins if last else None})
        out.sort(key=lambda c: (-c["closeness"], c["_last"] is None,
                                -(days_between(self.birth, c["_last"]) if c["_last"] else 0.0), c["id"]))
        return [{k: v for k, v in c.items() if k != "_last"} for c in out]

    # -- scopes -------------------------------------------------------------------------------------------------
    def linked(self) -> dict[str, str]:
        """The relations linked to another persona: relation id → that persona's id."""
        return {r.id: r.persona for r in self.relations if r.persona is not None}

    def shared_with(self, event: Event) -> set[str]:
        """The linked personas an event was shared with."""
        links = self.linked()
        return {links[p] for p in event.people if p in links}

    def view(self, scope: str = "all") -> "Persona":
        """The persona with only the events and relations of a scope (see the module's docstring): ``all``,
        ``self``, ``with:<persona id>`` or ``self+<persona id>``. Relations to people who are not linked personas
        stay in every scope."""
        if scope == "all":
            return self
        links = self.linked()

        def shared(e: Event) -> set[str]:
            return {links[p] for p in e.people if p in links} if e.people else set()
        if scope == "self":
            keep, other = (lambda e: not shared(e)), None
        elif scope.startswith(("with:", "self+")):
            other = scope.split(":", 1)[1] if scope.startswith("with:") else scope[len("self+"):]
            if other not in links.values():
                raise ValueError(f"persona {self.id!r}: no relation links to persona {other!r}")
            if scope.startswith("with:"):
                keep = (lambda e: shared(e) == {other})
            else:
                keep = (lambda e: shared(e) <= {other})
        else:
            raise ValueError(f"a scope is all, self, with:<persona id> or self+<persona id>, not {scope!r}")
        return dataclasses.replace(self, events=[e for e in self.events if keep(e)],
                                   relations=[r for r in self.relations if r.persona is None or r.persona == other])

    def group_of(self, event: Event) -> str:
        """Who an event was shared with, as one text: the linked personas' ids, sorted and comma-joined; empty for
        the persona's own. The ``group`` of its passage (``neurograd.retrieval/1``) and of its row in a ``Store``."""
        return ",".join(sorted(self.shared_with(event)))

    @staticmethod
    def groups(scope: str) -> list[str] | None:
        """The groups (``group_of``) a scope keeps — ``None`` for ``all``, which keeps every one. ``with:<id>``
        keeps only what was shared with that persona alone, never a group conversation."""
        if scope == "all":
            return None
        if scope == "self":
            return [""]
        if scope.startswith("with:"):
            return [scope[len("with:"):]]
        if scope.startswith("self+"):
            return ["", scope[len("self+"):]]
        raise ValueError(f"a scope is all, self, with:<persona id> or self+<persona id>, not {scope!r}")

    def scope_key(self, scope: str) -> str:
        """The scope as stored summaries are keyed: ``all`` when the scope leaves nothing out (``self`` with no linked
        persona, ``self+<id>`` when that is the only one)."""
        links = set(self.linked().values())
        if scope == "self" and not links:
            return "all"
        if scope.startswith("self+") and links <= {scope[len("self+"):]}:
            return "all"
        return scope

    # -- the file format ----------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id}
        if self.name:
            d["name"] = self.name
        if self.kind != "human":
            d["kind"] = self.kind
        d["born"] = self.born
        if not self.synthetic:
            d["synthetic"] = False
            d["consent"] = dict(self.consent or {})
        d.update({"traits": self.traits, "big5": {t: self.baseline[t] for t in TRAITS}, "big5_age": self.baseline_age,
                  "memory_half_life_days": self.memory_half_life_days})
        if self.epochs:
            d["epochs"] = dict(self.epochs)
        if self.periodization is not None:
            d["periodization"] = [[start, name] for start, name in self.periodization]
        if self.human:
            d["human"] = [x.to_dict() for x in self.human]
        if self.relations:
            d["relations"] = [r.to_dict() for r in self.relations]
        d["events"] = [e.to_dict() for e in self.events]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, format: str = FORMAT) -> "Persona":
        """A persona from its dict. In the first release's format (``FORMAT_0``) a persona without a
        periodization had the generic stages, and keeps them."""
        unknown = set(data) - _PERSONA_KEYS
        if unknown:
            raise ValueError(f"persona {data.get('id')!r}: unknown field(s) {sorted(unknown)}")
        periodization = data.get("periodization")
        if periodization is None and format == FORMAT_0:
            periodization = GENERIC_STAGES
        return cls(id=str(data.get("id") or ""), born=str(data.get("born") or ""), name=str(data.get("name") or ""),
                   kind=str(data.get("kind") or "human"), synthetic=data.get("synthetic", True),
                   consent=dict(data["consent"]) if isinstance(data.get("consent"), Mapping) else data.get("consent"),
                   traits=str(data.get("traits") or ""),
                   baseline={str(k): float(v) for k, v in (data.get("big5") or {t: 0.5 for t in TRAITS}).items()},
                   baseline_age=float(data.get("big5_age", 30.0)),
                   events=[e if isinstance(e, Event) else Event.from_dict(e, f"e{i}")
                           for i, e in enumerate(data.get("events") or [], 1)],
                   human=[Layer.from_dict(x, f"h{i}") for i, x in enumerate(data.get("human") or [], 1)],
                   relations=[Relation.from_dict(r) for r in data.get("relations") or []],
                   epochs={str(k): float(v) for k, v in (data.get("epochs") or {}).items()},
                   periodization=None if periodization is None else tuple((float(a), str(n)) for a, n in periodization),
                   memory_half_life_days=float(data.get("memory_half_life_days", 1825.0)))


def load_personas(source: str | Path | Mapping[str, Any] | Iterable[Any]) -> dict[str, Persona]:
    """Personas by id, from a JSON file (a path), the file format as a dict (``{"format", "personas": [...]}``),
    a mapping of id → persona (a dict or a ``Persona``), or a list of them. Files in the current format and in the
    first release's are read."""
    if isinstance(source, (str, Path)):
        return load_personas(json.loads(Path(source).read_text(encoding="utf-8")))
    fmt = FORMAT
    if isinstance(source, Mapping) and "personas" in source:
        fmt = source.get("format") or FORMAT
        if fmt not in (FORMAT, FORMAT_0):
            raise ValueError(f"unknown persona format {fmt!r}; this version reads {FORMAT} and {FORMAT_0}")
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
        persona = item if isinstance(item, Persona) else Persona.from_dict(item, format=fmt)
        if persona.id in out:
            raise ValueError(f"persona {persona.id!r} appears twice")
        out[persona.id] = persona
    return out


def save_personas(personas: Mapping[str, Persona] | Iterable[Persona], path: str | Path) -> None:
    """Write personas in Pygmalion's own format (``FORMAT``), readable by ``load_personas``."""
    items = list(personas.values()) if isinstance(personas, Mapping) else list(personas)
    data = {"format": FORMAT, "personas": [p.to_dict() for p in items]}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


_STORED: contextvars.ContextVar[bool] = contextvars.ContextVar("pygmalion_stored", default=False)


@contextmanager
def stored_records() -> Any:
    """Records read back from a store that checked them when they were written (``Store``): their wording is not
    checked for the first person again, which is most of what reading them costs. Every other check still runs."""
    token = _STORED.set(True)
    try:
        yield
    finally:
        _STORED.reset(token)


_ASKED = 0.5  # the part of a memory's weight that recency does not touch when a question is asked


def _begins(e: Event) -> datetime:
    return e.begins


def memory_text(e: Event) -> str:
    """What a memory can be found by: its kind, its text, the person's words and what was said in it."""
    said = " ".join([*(f"{p['topic']} {p['value']}" for p in e.preferences),
                     *(f"{f['topic']} {f['value']}" for f in e.facts if f["value"] is not None)])
    return " ".join(x for x in (e.kind, e.text, e.quote or "", said) if x)


def _within(value: Any, low: float, high: float, label: str) -> None:
    try:
        ok = low <= float(value) <= high
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"{label} must be within [{low}, {high}], not {value!r}")
