"""Summaries of a persona's periods: written once a period closes, and written again when it is reflected on.

**Consolidation.** Once a period of the pyramid (``periods``) has closed, its records can be summarized: a day by
its events, a week, a month, a year and an era by theirs and by the summaries of their parts. A consolidation is
written *as of the period's end*: it sees nothing later. That is the slow, generalizing memory beside the fast,
record-by-record one (complementary learning systems: McClelland, McNaughton & O'Reilly, 1995, Psychological Review
102:419–457), written when the period ends, as sleep consolidates the day (Diekelmann & Born, 2010, Nature Reviews
Neuroscience 11:114–126).

**Reflection.** The view of the past changes: people reread their past through who they are now (Ross, 1989,
Psychological Review 96:341–357), and a recalled memory can be rewritten (Nader, Schafe & LeDoux, 2000, Nature
406:722–726). A reflection is a new summary of a closed period — or of the whole life — written *as of a later
moment*, with what happened since in view. It does not replace the old one: every summary keeps the moment it was
written (``written``), as a bitemporal record keeps both when a fact held and when it was recorded (Snodgrass &
Ahn, 1985). As of any date, the latest summary written by then is the one in force, so the persona as of 2016 sees
its 2015 as it saw it then, and the persona as of 2030 sees it as it does then.

**What a summary keeps.** The peak and the end of a period, not its average: that is what people keep of an
episode (Fredrickson & Kahneman, 1993, JPSP 65:45–55). The records that matter most (``HIGHLIGHT`` salience and
up) are its ``highlights``: the persona-time prompt shows them as they are under whatever summary covers them, so a
wedding is never compressed away. Every summary lists the records it ``covers``, so a summary can be traced to
them, and goes when one of them is forgotten.

**Who writes it.** A ``Summarizer``. ``Extractive``, the reference, is offline and deterministic: it names the
peak, the most intense moment and the end in the records' own words. ``ModelSummarizer`` asks a language model
through a function the host passes (``complete(prompt) -> text``): Pygmalion makes no model call of its own, and
assembling a persona-time prompt never writes a summary with a model — only ``consolidate`` and ``reflect`` do, when
asked. A summary in the first person is refused, whoever wrote it.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterable, Mapping, Protocol

from ._text import clip, first_person, similarity
from ._time import parse_time, stamp
from .periods import LEVELS, Period, chain, children

HIGHLIGHT = 0.8  # salience from which a record is never compressed away
LIMIT = 24  # records given to a summarizer at most: the peaks and the end first
_LEVELS = LEVELS + ("life",)
_SUMMARY_KEYS = {"persona", "scope", "level", "label", "name", "start", "end", "written", "text", "by", "reflection",
                 "covers", "highlights"}


@dataclass
class Summary:
    """A summary of one period of one persona, in one scope, written as of ``written`` (never before the period
    ends). ``reflection`` is true for a summary written later than the period's end, looking back."""

    persona: str
    scope: str
    level: str
    label: str
    start: str
    end: str
    written: str
    text: str
    by: str = "extractive"
    reflection: bool = False
    covers: list[str] = field(default_factory=list)
    highlights: list[str] = field(default_factory=list)
    name: str = ""
    begins: datetime = field(init=False, repr=False, compare=False)
    ends: datetime = field(init=False, repr=False, compare=False)
    at: datetime = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        label = f"summary of {self.persona!r} {self.level} {self.label!r}"
        if self.level not in _LEVELS:
            raise ValueError(f"{label}: the level is one of {', '.join(_LEVELS)}")
        if not str(self.text).strip():
            raise ValueError(f"{label}: a summary has words")
        said = first_person(self.text)
        if said:
            raise ValueError(f"{label}: a summary is written in the third person, but it says {said}")
        self.begins, self.ends, self.at = parse_time(self.start), parse_time(self.end), parse_time(self.written)
        if not self.begins < self.ends:
            raise ValueError(f"{label}: it ends before it starts")
        if self.at < self.ends:
            raise ValueError(f"{label}: written at {self.written}, before the period ended")
        if len(set(self.covers)) != len(self.covers) or not set(self.highlights) <= set(self.covers):
            raise ValueError(f"{label}: covers repeat, or a highlight is not among them")

    @property
    def key(self) -> str:
        """The period's key (``Period.key``): the same for every version of this summary."""
        return f"{self.level}:{self.start}/{self.end}"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"persona": self.persona, "scope": self.scope, "level": self.level, "label": self.label}
        if self.name:
            d["name"] = self.name
        d.update({"start": self.start, "end": self.end, "written": self.written, "reflection": self.reflection,
                  "by": self.by, "text": self.text, "covers": list(self.covers), "highlights": list(self.highlights)})
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Summary":
        unknown = set(data) - _SUMMARY_KEYS
        if unknown:
            raise ValueError(f"summary: unknown field(s) {sorted(unknown)}")
        return cls(persona=str(data.get("persona") or ""), scope=str(data.get("scope") or "all"),
                   level=str(data.get("level") or ""), label=str(data.get("label") or ""),
                   name=str(data.get("name") or ""), start=str(data.get("start") or ""), end=str(data.get("end") or ""),
                   written=str(data.get("written") or ""), text=str(data.get("text") or ""),
                   by=str(data.get("by") or "extractive"), reflection=bool(data.get("reflection", False)),
                   covers=[str(x) for x in data.get("covers") or []],
                   highlights=[str(x) for x in data.get("highlights") or []])


class Summaries:
    """The summaries written so far, every version kept. ``latest`` gives the one in force as of a moment."""

    def __init__(self, items: Iterable[Summary] = ()) -> None:
        self._items: dict[tuple[str, str, str], list[Summary]] = {}
        self._life: dict[tuple[str, str], list[Summary]] = {}  # the reflections on the whole life, by when written
        for s in items:
            self.add(s)

    def add(self, summary: Summary) -> Summary:
        versions = self._items.setdefault((summary.persona, summary.scope, summary.key), [])
        if any(v.at == summary.at for v in versions):
            raise ValueError(f"a summary of {summary.persona!r} {summary.level} {summary.label!r} in scope "
                             f"{summary.scope!r} was already written at {summary.written}")
        versions.append(summary)
        versions.sort(key=lambda v: v.at)
        if summary.level == "life":
            lives = self._life.setdefault((summary.persona, summary.scope), [])
            lives.append(summary)
            lives.sort(key=lambda v: v.at)
        return summary

    def latest(self, persona: str, scope: str, key: str, as_of: datetime) -> Summary | None:
        """The version in force as of ``as_of``: the latest written at or before it."""
        found = [v for v in self._items.get((persona, scope, key), []) if v.at <= as_of]
        return found[-1] if found else None

    def latest_life(self, persona: str, scope: str, as_of: datetime) -> Summary | None:
        """The latest reflection on the whole life written at or before ``as_of``."""
        found = [v for v in self._life.get((persona, scope), ()) if v.at <= as_of]
        return found[-1] if found else None

    def versions(self, persona: str, scope: str, key: str) -> list[Summary]:
        return list(self._items.get((persona, scope, key), []))

    def __iter__(self):  # type: ignore[no-untyped-def]
        for versions in self._items.values():
            yield from versions

    def __len__(self) -> int:
        return sum(len(v) for v in self._items.values())

    def remove(self, drop: Callable[[Summary], bool]) -> int:
        """Remove the summaries ``drop`` is true for; how many went."""
        gone = 0
        for key in list(self._items):
            kept = [v for v in self._items[key] if not drop(v)]
            gone += len(self._items[key]) - len(kept)
            if kept:
                self._items[key] = kept
            else:
                del self._items[key]
        for key in list(self._life):
            kept = [v for v in self._life[key] if not drop(v)]
            if kept:
                self._life[key] = kept
            else:
                del self._life[key]
        return gone


# == the request and who answers it =====================================================================================

@dataclass(frozen=True)
class SummaryRequest:
    """What a summarizer is given: the period, the moment it writes as of (``written``; nothing at or after it is
    here), the period's most significant records and its last (``events``, oldest first; ``total`` is how many it
    holds), the summaries of its parts as of ``written``, and for a reflection what happened since that bears on it
    (``hindsight``)."""

    persona: str
    kind: str
    who: str
    scope: str
    period: dict[str, Any]
    written: str
    reflection: bool
    events: tuple[dict[str, Any], ...]
    total: int
    parts: tuple[dict[str, Any], ...] = ()
    hindsight: tuple[dict[str, Any], ...] = ()
    lang: str = "en"
    max_chars: int = 400


class Summarizer(Protocol):
    name: str

    def summarize(self, request: SummaryRequest) -> str: ...


_EX = {
    "en": {"n": "{n} record(s)", "peak": "peak: {r}", "low": "hardest: {r}", "high": "brightest: {r}",
           "end": "ended with: {r}", "hind": "in hindsight, {r}", "led": "it led on to: {r}", "none": "Nothing recorded.",
           "so_far": "{n} record(s) so far", "latest": "latest: {r}"},
    "ru": {"n": "Записей: {n}", "peak": "главное: {r}", "low": "тяжелее всего: {r}", "high": "ярче всего: {r}",
           "end": "в конце: {r}", "hind": "задним числом главное: {r}", "led": "к чему это привело: {r}",
           "none": "Ничего не записано.", "so_far": "Записей на сейчас: {n}", "latest": "последнее: {r}"},
}


class Extractive:
    """The reference summarizer: offline, deterministic, in the records' own words. It names the peak (the most
    salient record), the most intense one if it is another, and the last; looking back, it weighs each record by
    how much of what came later bears on it, and names what it led to."""

    name = "extractive"

    def summarize(self, request: SummaryRequest) -> str:
        t = _EX["ru" if request.lang == "ru" else "en"]
        events = list(request.events)
        if not events:
            return t["none"]
        weight = {e["id"]: float(e["salience"]) for e in events}
        if request.reflection and request.hindsight:
            for e in events:
                weight[e["id"]] *= 1.0 + sum(1 for h in request.hindsight if _bears(h, e))
        peak = max(events, key=lambda e: (weight[e["id"]], e["when"]))
        intense = max(events, key=lambda e: (abs(float(e["valence"])), e["when"]))
        last = events[-1]
        so_far = request.period.get("level") == "life" and not request.reflection
        bits = [t["so_far" if so_far else "n"].format(n=request.total),
                t["hind" if request.reflection else "peak"].format(r=_brief(peak))]
        named = [peak]
        if intense is not peak and abs(float(intense["valence"])) >= 0.3:
            bits.append(t["low" if float(intense["valence"]) < 0 else "high"].format(r=_brief(intense)))
            named.append(intense)
        if all(last is not e for e in named):
            bits.append(t["latest" if so_far else "end"].format(r=_brief(last)))
        if request.reflection and request.hindsight:
            led = max(request.hindsight, key=lambda h: (float(h["salience"]), h["when"]))
            bits.append(t["led"].format(r=_brief(led)))
        rest = "; ".join(bits[1:])
        return clip(f"{bits[0]}. {rest[:1].upper()}{rest[1:]}.", request.max_chars)


_MODEL = {
    "en": {
        "intro": "Write one entry of a third-person biography of {who} ({kind}): the {level} {label}, from {start} to "
                 "{end}.",
        "asof": "Write as of {written}: nothing that happened at or after it is known.",
        "rules": "Rules: the third person only (the name, \"she\", \"he\", \"they\" or \"it\"; never \"I\" or \"we\"); "
                 "only what the records below say; keep the peak moments and how the period ended rather than an "
                 "average; at most {max_chars} characters; plain text, no lists.",
        "reflect": "This is a reflection: look back at the period from {written} and say what it came to mean in the "
                   "light of what happened since (listed under \"Since then\"). Do not change what happened.",
        "records": "Records ({total} in all; the most significant and the last are below, oldest first):",
        "parts": "Summaries of its parts, as written by then:", "since": "Since then:",
        "kinds": {"human": "a person", "assistant": "an AI assistant"},
        "levels": {"life": "whole life", "era": "era", "year": "year", "month": "month", "week": "week", "day": "day"},
    },
    "ru": {
        "intro": "Напишите одну запись биографии {who} ({kind}) в третьем лице: {level} {label}, с {start} по {end}.",
        "asof": "Пишите как на {written}: ничего, что случилось в этот момент или позже, не известно.",
        "rules": "Правила: только третье лицо (имя, «она», «он», «они»; никогда «я» или «мы»); только то, что сказано в "
                 "записях ниже; сохраняйте пики и то, чем период кончился, а не среднее; не больше {max_chars} "
                 "знаков; простой текст, без списков.",
        "reflect": "Это рефлексия: посмотрите на период из {written} и скажите, что он стал значить в свете того, что "
                   "случилось потом (в разделе «С тех пор»). Не меняйте того, что было.",
        "records": "Записи (всего {total}; ниже самые значимые и последняя, от старых к новым):",
        "parts": "Сводки его частей, как они были написаны к тому времени:", "since": "С тех пор:",
        "kinds": {"human": "человек", "assistant": "ИИ-ассистент"},
        "levels": {"life": "вся жизнь", "era": "эпоха", "year": "год", "month": "месяц", "week": "неделя",
                   "day": "день"},
    },
}


class ModelSummarizer:
    """A summarizer that asks a language model, through ``complete(prompt) -> text`` given by the host. The prompt
    (``prompt``) holds only what the request does: nothing after ``written``. The answer is clipped to the
    request's length and refused if it is empty or in the first person."""

    def __init__(self, complete: Callable[[str], str], *, name: str = "model") -> None:
        self.complete = complete
        self.name = name

    def prompt(self, request: SummaryRequest) -> str:
        t = _MODEL["ru" if request.lang == "ru" else "en"]
        p = request.period
        level = t["levels"].get(p.get("level"), p.get("level"))
        lines = [t["intro"].format(who=request.who, kind=t["kinds"].get(request.kind, request.kind), level=level,
                                   label=p.get("label"), start=p.get("start"), end=p.get("end")),
                 t["asof"].format(written=request.written), t["rules"].format(max_chars=request.max_chars)]
        if request.reflection:
            lines.append(t["reflect"].format(written=request.written))
        lines += ["", t["records"].format(total=request.total)] + [f"- {_line(e)}" for e in request.events]
        if request.parts:
            lines += ["", t["parts"]] + [f"- {x['label']}: {x['text']}" for x in request.parts]
        if request.hindsight:
            lines += ["", t["since"]] + [f"- {_line(h)}" for h in request.hindsight]
        return "\n".join(lines)

    def summarize(self, request: SummaryRequest) -> str:
        text = " ".join(str(self.complete(self.prompt(request)) or "").split())
        if not text:
            raise ValueError(f"{self.name} returned an empty summary")
        said = first_person(text)
        if said:
            raise ValueError(f"{self.name} wrote the summary in the first person ({said}); it was not kept")
        return clip(text, request.max_chars)


def _brief(e: Mapping[str, Any]) -> str:
    return f"{clip(e['text'], 90)} ({e['when']})"


def _line(e: Mapping[str, Any]) -> str:
    line = f"{e['when']} · {e['kind']}: {e['text']} [salience {float(e['salience']):.2f}, valence {float(e['valence']):+.2f}]"
    if e.get("quote"):
        line += f" “{e['quote']}”"
    if e.get("people"):
        line += f" (with {', '.join(e['people'])})"
    return line


def _bears(later: Mapping[str, Any], e: Mapping[str, Any]) -> bool:
    """Whether a later record bears on an earlier one: the same people, or enough of the same words."""
    return bool(set(later.get("people") or ()) & set(e.get("people") or ())) or similarity(later["text"], e["text"]) >= 0.3


# == writing summaries ==================================================================================================

def _record(e: Any, moment: datetime) -> dict[str, Any]:
    return {"id": e.id, "when": e.when, "until": e.end if e.start is not None and e.ended_before(moment) else None,
            "kind": e.kind, "text": e.text, "quote": e.quote, "salience": e.salience, "valence": e.valence,
            "people": list(e.people), "source": e.source}


def _select(events: list[Any], limit: int) -> list[Any]:
    """The peaks and the end of a period, at most ``limit`` records, oldest first."""
    if len(events) <= limit:
        return events
    chosen = {id(events[-1]): events[-1]}
    for e in sorted(events, key=lambda e: (-e.salience, -abs(e.valence), e.begins)):
        if len(chosen) >= limit:
            break
        chosen.setdefault(id(e), e)
    return sorted(chosen.values(), key=lambda e: (e.begins, e.id))


class Timeline:
    """The records of one scope of a persona, sorted once by when they began, to be cut by period. Summarizing many
    periods (``consolidate``, a pyramid) through one timeline views and sorts the persona once, not per period."""

    def __init__(self, persona: Any, scope: str = "all") -> None:
        self.persona = persona.view(scope) if scope != "all" else persona
        self.scope = scope
        self.events = sorted(self.persona.events, key=lambda e: e.begins)  # stable: ties keep the persona's order
        self.begins = [e.begins for e in self.events]

    def between(self, start: datetime, end: datetime) -> list[Any]:
        """The records that began from ``start`` up to, not including, ``end``, oldest first."""
        return self.events[bisect_left(self.begins, start):bisect_left(self.begins, end)]


def request_for(persona: Any, scope: str, period: Period, written: datetime, *, store: Summaries | None = None,
                reflection: bool = False, lang: str = "en", max_chars: int = 400, limit: int = LIMIT,
                timeline: Timeline | None = None) -> tuple[SummaryRequest, list[str], list[str]]:
    """The request to summarize ``period`` of ``persona`` as of ``written``, in ``scope`` (as ``Persona.scope_key``
    gives it), with the ids of the records it covers and of its highlights. ``timeline``, if given, must be of
    this persona in this scope."""
    if timeline is None:
        timeline = Timeline(persona, scope)
    elif timeline.persona.id != persona.id or timeline.scope != scope:
        raise ValueError("the timeline given belongs to another persona or scope")
    persona = timeline.persona
    inside = timeline.between(period.start, min(period.end, written))
    hindsight: list[Any] = []
    if reflection and period.level != "life":
        later = timeline.between(period.end, written)
        records = [_record(e, written) for e in inside]
        hindsight = [e for e in later if any(_bears(_record(e, written), r) for r in records)]
        hindsight = sorted(sorted(hindsight, key=lambda e: (-e.salience, e.begins))[:8], key=lambda e: (e.begins, e.id))
    parts: list[dict[str, Any]] = []
    if store is not None:
        for child in children(persona, period):
            found = store.latest(persona.id, scope, child.key, written)
            if found is not None:
                parts.append({"label": child.label, "level": child.level, "text": found.text})
    request = SummaryRequest(
        persona=persona.id, kind=persona.kind, who=persona.name or persona.id, scope=scope, period=period.to_dict(),
        written=stamp(written), reflection=reflection,
        events=tuple(_record(e, written) for e in _select(inside, limit)), total=len(inside), parts=tuple(parts),
        hindsight=tuple(_record(e, written) for e in hindsight), lang=lang, max_chars=max_chars)
    covers = [e.id for e in inside] + [e.id for e in hindsight if e.id not in {x.id for x in inside}]
    return request, covers, [e.id for e in inside if e.salience >= HIGHLIGHT]


def _write(persona: Any, scope: str, period: Period, written: datetime, summarizer: Summarizer,
           store: Summaries, *, reflection: bool, lang: str, max_chars: int,
           timeline: Timeline | None = None) -> Summary:
    scope = persona.scope_key(scope)
    request, covers, highlights = request_for(persona, scope, period, written, store=store, reflection=reflection,
                                              lang=lang, max_chars=max_chars, timeline=timeline)
    text = summarizer.summarize(request)
    return store.add(Summary(persona=persona.id, scope=scope, level=period.level,
                             label=period.label, name=period.name, start=stamp(period.start), end=stamp(period.end),
                             written=stamp(written), text=text, by=summarizer.name, reflection=reflection,
                             covers=covers, highlights=highlights))


def consolidate(persona: Any, store: Summaries, until: Any, *, summarizer: Summarizer | None = None,
                scope: str = "all", lang: str = "en", max_chars: int = 400) -> list[Summary]:
    """Write the summary of every period of ``persona`` that has closed by ``until`` and holds a record in the scope,
    as of the period's end, days first and eras last (so each sees its parts); a period with a summary already is
    left as it is. Returns the summaries written."""
    moment = persona.moment(until)
    summarizer = summarizer or Extractive()
    scope_key = persona.scope_key(scope)
    timeline = Timeline(persona, scope_key)
    view = timeline.persona
    due: dict[str, Period] = {}
    periods: list[Period] = []
    for e in timeline.between(persona.birth, moment):
        if periods and periods[-1].holds(e.begins):
            continue  # the same day as the record before: the same periods
        periods = chain(view, e.begins)
        for period in periods:
            if period.end <= moment:
                due.setdefault(period.key, period)
    order = sorted(due.values(), key=lambda p: (-LEVELS.index(p.level), p.start))
    written = []
    for period in order:
        if store.versions(persona.id, scope_key, period.key):
            continue
        written.append(_write(persona, scope, period, period.end, summarizer, store, reflection=False,
                              lang=lang, max_chars=max_chars, timeline=timeline))
    return written


def reflect(persona: Any, store: Summaries, at: Any, *, period: Period | None = None,
            summarizer: Summarizer | None = None, scope: str = "all", lang: str = "en",
            max_chars: int = 400) -> Summary:
    """Look back from ``at`` and write a new summary of a closed ``period`` (the whole life when none is given),
    with what happened since in view. The earlier summaries stay: as of any date, the latest one written by then is
    in force."""
    moment = persona.moment(at)
    persona.view(scope)  # an unknown scope is refused before anything is written
    if period is None:
        period = Period("life", persona.birth, moment, "life")
    elif period.end > moment:
        raise ValueError(f"the {period.level} {period.label} has not closed by {at}: there is nothing to look back on")
    return _write(persona, scope, period, moment, summarizer or Extractive(), store, reflection=True,
                  lang=lang, max_chars=max_chars)


def in_force(persona: Any, store: Summaries | None, period: Period, as_of: datetime, *, scope: str = "all",
             lang: str = "en", max_chars: int = 400, timeline: Timeline | None = None) -> Summary | None:
    """The summary of ``period`` in force as of ``as_of``: the latest one written by then, or — for a period with
    records and none written — the reference summary as of its end, made on the spot and not kept. For the life,
    the latest reflection on it, or the reference summary of the life so far. None for a period with nothing in it."""
    scope_key = persona.scope_key(scope)
    if store is not None:
        found = (store.latest_life(persona.id, scope_key, as_of) if period.level == "life"
                 else store.latest(persona.id, scope_key, period.key, as_of))
        if found is not None:
            return found
    written = as_of if period.level == "life" else period.end
    request, covers, highlights = request_for(persona, scope_key, period, written, store=store, lang=lang,
                                              max_chars=max_chars, timeline=timeline)
    if not request.total:
        return None
    return Summary(persona=persona.id, scope=scope_key, level=period.level, label=period.label, name=period.name,
                   start=stamp(period.start), end=stamp(period.end), written=stamp(written),
                   text=Extractive().summarize(request), covers=covers, highlights=highlights)


__all__ = ["HIGHLIGHT", "Summary", "Summaries", "SummaryRequest", "Summarizer", "Extractive", "ModelSummarizer",
           "consolidate", "reflect", "in_force", "request_for"]
