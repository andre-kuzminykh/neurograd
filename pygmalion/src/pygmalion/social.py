"""Social: the people around a persona — as of a date.

A relation is an interval, like an event: someone with a role in the persona's life (a colleague, a sister, a
neighbour), from ``start`` (birth when not given) to ``end`` (still so when not given), with a closeness on 0–1 and
a short text in the third person. The other person is named by an opaque ``id``: another persona's id, or a local
one; never a real name.

What they did together are the persona's events that name them in ``people``. So the circle as of a date is the
relations that have begun and not ended, each with the interactions before that date: how many, and the last one.
Asked about another date, the circle is assembled again; it is never stored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from ._text import first_person
from ._time import parse_time

_RELATION_KEYS = {"id", "role", "text", "start", "end", "closeness"}


@dataclass
class Relation:
    """Someone in the persona's life, with a role, over an interval."""

    id: str
    role: str
    text: str = ""
    start: str | None = None
    end: str | None = None
    closeness: float = 0.5
    begins: datetime | None = field(init=False, repr=False, compare=False)
    ends: datetime | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        label = f"relation {self.id!r}"
        if not str(self.id).strip() or not str(self.role).strip():
            raise ValueError(f"{label}: a relation needs an id and a role")
        said = first_person(f"{self.role} {self.text}")
        if said:
            raise ValueError(f"{label}: a relation is written in the third person, but it says {said}")
        try:
            ok = 0.0 <= float(self.closeness) <= 1.0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"{label}: closeness must be within [0, 1], not {self.closeness!r}")
        self.closeness = float(self.closeness)
        self.begins = parse_time(self.start) if self.start is not None else None
        self.ends = parse_time(self.end) if self.end is not None else None
        if self.begins is not None and self.ends is not None and self.ends < self.begins:
            raise ValueError(f"{label}: it ends before it starts")

    def begun(self, moment: datetime, birth: datetime) -> bool:
        return (self.begins if self.begins is not None else birth) < moment

    def ended_before(self, moment: datetime) -> bool:
        return self.ends is not None and self.ends < moment

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "role": self.role}
        if self.text:
            d["text"] = self.text
        for key in ("start", "end"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        d["closeness"] = self.closeness
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Relation":
        unknown = set(data) - _RELATION_KEYS
        if unknown:
            raise ValueError(f"relation {data.get('id')!r}: unknown field(s) {sorted(unknown)}")
        return cls(id=str(data.get("id") or ""), role=str(data.get("role") or ""), text=str(data.get("text") or ""),
                   start=data.get("start"), end=data.get("end"), closeness=data.get("closeness", 0.5))
