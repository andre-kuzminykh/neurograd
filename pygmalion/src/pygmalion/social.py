"""Social: the people around a persona — as of a date.

A relation is an interval, like an event: someone with a role in the persona's life (a colleague, a sister, a
neighbour), from ``start`` (birth when not given) to ``end`` (still so when not given), with a closeness on 0–1 and
a short text in the third person. The other person is named by an opaque ``id``, never a real name.

**A link to another persona.** When the other person is a persona in the same memory too (an assistant and its
user, two users who know each other), ``persona`` holds that persona's id. Then, as of any date, both sides can be
looked up: how this persona saw the relation, and that persona's own persona-time prompt as of the same date. One
relation per linked persona.

**A relation changes.** ``closeness`` (0–1, as on the Inclusion of Other in the Self scale, Aron, Aron & Smollan,
1992, JPSP 63:596–612, rescaled) and ``role`` are where it starts; ``history`` holds the dated changes:
``[{"at": "2025-03-01", "closeness": 0.7, "role": "regular user", "note": "…"}]``. As of a date, the latest change
before it holds, and nothing later is revealed.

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

_RELATION_KEYS = {"id", "role", "text", "start", "end", "closeness", "persona", "history"}
_CHANGE_KEYS = {"at", "closeness", "role", "note"}


@dataclass
class Relation:
    """Someone in the persona's life, with a role, over an interval."""

    id: str
    role: str
    text: str = ""
    start: str | None = None
    end: str | None = None
    closeness: float = 0.5
    persona: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    begins: datetime | None = field(init=False, repr=False, compare=False)
    ends: datetime | None = field(init=False, repr=False, compare=False)
    changes: list[tuple[datetime, dict[str, Any]]] = field(init=False, repr=False, compare=False)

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
        if self.persona is not None and not str(self.persona).strip():
            raise ValueError(f"{label}: a linked persona, when given, is its id")
        self.begins = parse_time(self.start) if self.start is not None else None
        self.ends = parse_time(self.end) if self.end is not None else None
        if self.begins is not None and self.ends is not None and self.ends < self.begins:
            raise ValueError(f"{label}: it ends before it starts")
        self.changes = []
        for change in self.history:
            if not isinstance(change, Mapping) or "at" not in change:
                raise ValueError(f"{label}: a change is {{'at': ..., 'closeness'?: ..., 'role'?: ..., 'note'?: ...}}")
            unknown = set(change) - _CHANGE_KEYS
            if unknown:
                raise ValueError(f"{label}: unknown field(s) of a change {sorted(unknown)}")
            if "closeness" not in change and "role" not in change:
                raise ValueError(f"{label}: a change at {change['at']} changes neither closeness nor role")
            at = parse_time(change["at"])
            if self.changes and at <= self.changes[-1][0]:
                raise ValueError(f"{label}: the changes are listed oldest first, one per moment")
            if (self.begins is not None and at < self.begins) or (self.ends is not None and at > self.ends):
                raise ValueError(f"{label}: a change at {change['at']} falls outside the relation")
            if "closeness" in change:
                try:
                    ok = 0.0 <= float(change["closeness"]) <= 1.0
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    raise ValueError(f"{label}: closeness must be within [0, 1], not {change['closeness']!r}")
            if "role" in change and not str(change["role"]).strip():
                raise ValueError(f"{label}: a role, when changed, has words")
            said = first_person(f"{change.get('role', '')} {change.get('note', '')}")
            if said:
                raise ValueError(f"{label}: a change is written in the third person, but it says {said}")
            self.changes.append((at, dict(change)))

    def begun(self, moment: datetime, birth: datetime) -> bool:
        return (self.begins if self.begins is not None else birth) < moment

    def ended_before(self, moment: datetime) -> bool:
        return self.ends is not None and self.ends < moment

    def changes_before(self, moment: datetime) -> list[dict[str, Any]]:
        """The dated changes before ``moment``, oldest first."""
        return [dict(c) for at, c in self.changes if at < moment]

    def closeness_at(self, moment: datetime) -> float:
        """How close as of ``moment``: the latest change before it, or where the relation started."""
        value = self.closeness
        for at, change in self.changes:
            if at < moment and "closeness" in change:
                value = float(change["closeness"])
        return value

    def role_at(self, moment: datetime) -> str:
        """The role as of ``moment``: the latest change before it, or the first role."""
        value = self.role
        for at, change in self.changes:
            if at < moment and "role" in change:
                value = str(change["role"])
        return value

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "role": self.role}
        if self.text:
            d["text"] = self.text
        for key in ("start", "end"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        d["closeness"] = self.closeness
        if self.persona is not None:
            d["persona"] = self.persona
        if self.history:
            d["history"] = [dict(c) for c in self.history]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Relation":
        unknown = set(data) - _RELATION_KEYS
        if unknown:
            raise ValueError(f"relation {data.get('id')!r}: unknown field(s) {sorted(unknown)}")
        return cls(id=str(data.get("id") or ""), role=str(data.get("role") or ""), text=str(data.get("text") or ""),
                   start=data.get("start"), end=data.get("end"), closeness=data.get("closeness", 0.5),
                   persona=None if data.get("persona") is None else str(data["persona"]),
                   history=[dict(c) if isinstance(c, Mapping) else c for c in data.get("history") or []])
