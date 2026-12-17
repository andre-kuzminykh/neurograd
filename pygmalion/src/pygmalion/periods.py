"""The pyramid of a life: the past as of a moment, cut into periods whose resolution falls with distance.

As of a moment *t*, the time from birth to *t* is cut, without gaps or overlaps, into

* the **eras** already completed (Ryzhov's epochs for a person; an assistant's own stages, if it names any);
* the **years** of the current era before the current year;
* the **months** of the current year before the current month;
* the **weeks** of the current month before the current week (Monday to Sunday);
* the **days** of the current week before today;
* **today** so far, which is not summarized: its records are kept as they are.

Each unit is cut at the edges of the larger ones (a week at the first of a month, a year where an epoch begins), so
the periods nest: every day lies in one week, every week in one month, and so on up to the era. The life as a whole
sits on top. So yesterday is a day, last week is a week, last month a month, and further back the resolution keeps
falling: before 85, with the default epochs, a person's past costs at most thirty-nine summaries (after 85 the last
epoch, which has no end, adds about one a year), which is how autobiographical memory is organised too — lifetime
periods, general events, specific episodes (Conway & Pleydell-Pearce, 2000, Psychological Review 107:261–288) — and
how the brain integrates over nested time windows (Hasson, Chen & Honey, 2015, Trends in Cognitive Sciences
19:304–313).

Every period but today is **closed** by *t*: everything in it has happened, so its summary can be written once
and kept. Only the reflection of a later moment rewrites it (``summaries``). Periods are calendar units, not
sliding windows ("the last seven days"), so that the same summary serves every later moment.

An event belongs to the period it began in. Moments are naive UTC, like the rest of Pygmalion: the day, the week
and the month are UTC's.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from ._time import When, at_age, stamp

LEVELS = ("era", "year", "month", "week", "day")
_END = datetime.max


@dataclass(frozen=True)
class Period:
    """A stretch of a persona's life: ``level`` (life, era, year, month, week, day, today), from ``start`` to
    ``end`` (exclusive), with a ``label`` ("2026-11", "2026-W49", "III") and, for an era, its ``name``."""

    level: str
    start: datetime
    end: datetime
    label: str
    name: str = ""

    @property
    def key(self) -> str:
        """The period's stable id: the same period has the same key in the pyramid of every later moment."""
        return f"{self.level}:{stamp(self.start)}/{stamp(self.end)}"

    def holds(self, moment: datetime) -> bool:
        return self.start <= moment < self.end

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"level": self.level, "label": self.label, "start": stamp(self.start),
                             "end": stamp(self.end)}
        if self.name:
            d["name"] = self.name
        return d


@dataclass(frozen=True)
class Pyramid:
    """The past of a persona as of ``moment``: the whole ``life``, the closed ``parts`` oldest first, and ``today``
    (from the start of the day, or of the life, to the moment)."""

    persona: str
    moment: datetime
    life: Period
    parts: tuple[Period, ...]
    today: Period

    def to_dict(self) -> dict[str, Any]:
        return {"persona": self.persona, "as_of": stamp(self.moment), "life": self.life.to_dict(),
                "parts": [p.to_dict() for p in self.parts], "today": self.today.to_dict()}


def pyramid(persona: Any, as_of: When) -> Pyramid:
    """The pyramid of ``persona`` as of ``as_of`` (see the module's docstring)."""
    moment = persona.moment(as_of)
    eras = _eras(persona)
    parts: list[Period] = []
    low, high = persona.birth, _END
    if eras:
        current = max(i for i, era in enumerate(eras) if era.start <= moment)
        parts.extend(eras[:current])
        low, high = eras[current].start, eras[current].end
    for level in LEVELS[1:]:
        start = max(_unit_start(level, moment), low)
        end = min(_unit_next(level, moment), high)
        x = low
        while x < start:
            stop = min(_unit_next(level, x), start)
            parts.append(Period(level, x, stop, _label(level, x)))
            x = stop
        low, high = start, end
    return Pyramid(persona=persona.id, moment=moment, life=Period("life", persona.birth, moment, "life"),
                   parts=tuple(parts), today=Period("today", low, moment, _label("day", low)))


def chain(persona: Any, moment: datetime) -> list[Period]:
    """The periods that contain ``moment``, from the era down to the day, each cut at the edges of the larger ones:
    the periods an event that began at ``moment`` is summarized in, once they close."""
    eras = _eras(persona)
    out: list[Period] = []
    low, high = persona.birth, _END
    if eras:
        era = next(e for e in reversed(eras) if e.start <= moment)
        out.append(era)
        low, high = era.start, era.end
    for level in LEVELS[1:]:
        low, high = max(_unit_start(level, moment), low), min(_unit_next(level, moment), high)
        out.append(Period(level, low, high, _label(level, low)))
    return out


def _eras(persona: Any) -> list[Period]:
    starts = [(key, name, at_age(persona.birth, age)) for key, name, age in persona.eras()]
    return [Period("era", start, starts[i + 1][2] if i + 1 < len(starts) else _END, key, name)
            for i, (key, name, start) in enumerate(starts)]


def _unit_start(level: str, x: datetime) -> datetime:
    day = x.replace(hour=0, minute=0, second=0, microsecond=0)
    if level == "day":
        return day
    if level == "week":
        return day - timedelta(days=day.weekday())
    if level == "month":
        return day.replace(day=1)
    return day.replace(month=1, day=1)


def _unit_next(level: str, x: datetime) -> datetime:
    start = _unit_start(level, x)
    if level == "day":
        return start + timedelta(days=1)
    if level == "week":
        return start + timedelta(days=7)
    if level == "month":
        return start.replace(year=start.year + start.month // 12, month=start.month % 12 + 1)
    return start.replace(year=start.year + 1)


def _label(level: str, x: datetime) -> str:
    if level == "day":
        return x.date().isoformat()
    if level == "week":
        year, week, _ = x.isocalendar()
        return f"{year}-W{week:02d}"
    if level == "month":
        return f"{x.year}-{x.month:02d}"
    return str(x.year)


def children(persona: Any, period: Period) -> list[Period]:
    """The periods one level down that make up ``period`` (the eras of a life, or its years when the persona has no
    eras; the years of an era; the months of a year; the weeks of a month; the days of a week), each cut at the
    period's edges. A day has none."""
    if period.level == "day" or period.level == "today":
        return []
    if period.level == "life":
        eras = [e for e in _eras(persona) if e.start < period.end]
        if eras:
            return [Period("era", e.start, min(e.end, period.end), e.label, e.name) for e in eras]
        level = "year"
    else:
        level = LEVELS[LEVELS.index(period.level) + 1]
    out, x = [], period.start
    while x < period.end:
        stop = min(_unit_next(level, x), period.end)
        out.append(Period(level, x, stop, _label(level, x)))
        x = stop
    return out
