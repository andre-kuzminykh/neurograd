"""Human: how a persona looks, sounds and carries itself — as of a date.

A persona's human side is a set of dated layers, each of one kind:

* ``appearance`` — what one sees: build, face, hair, clothes; its pictures are its assets;
* ``voice`` — how it sounds: pitch, pace, accent; its recordings are its assets;
* ``style`` — its manner: how it speaks and writes, how it dresses; its samples are its assets.

A layer is an interval, like an event: from ``start`` (birth when not given) to ``end`` (still so when not
given). As of a date, every layer that has begun and not ended describes the persona, so a face can gain glasses in
2015 and lose a beard in 2020. The text of a layer is written in the third person, as every record about a persona
is; it is what goes into the persona-time prompt.

**Assets are references, never content.** A layer names its files by ``uri`` with an optional SHA-256 and media
type; Pygmalion does not open, send or generate them. Pictures and voices are made by a plug-in a host chooses,
outside this package, which stays offline and on the standard library. A real person's face and voice are
biometric data: they never belong in a repository, and a persona built from a real person needs its consent
(``Persona.consent``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from ._text import first_person
from ._time import parse_time

HUMAN_KINDS = ("appearance", "voice", "style")
_LAYER_KEYS = {"id", "kind", "text", "start", "end", "assets"}
_ASSET_KEYS = {"uri", "sha256", "media"}
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass
class Layer:
    """One layer of how a persona looks, sounds or carries itself, over an interval."""

    id: str
    kind: str
    text: str
    start: str | None = None
    end: str | None = None
    assets: list[dict[str, Any]] = field(default_factory=list)
    begins: datetime | None = field(init=False, repr=False, compare=False)
    ends: datetime | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        label = f"layer {self.id!r}"
        if not str(self.id).strip() or not str(self.text).strip():
            raise ValueError(f"{label}: a layer needs an id and a text")
        if self.kind not in HUMAN_KINDS:
            raise ValueError(f"{label}: the kind is one of {', '.join(HUMAN_KINDS)}, not {self.kind!r}")
        said = first_person(self.text)
        if said:
            raise ValueError(f"{label}: a layer is written in the third person, but its text says {said}")
        self.begins = parse_time(self.start) if self.start is not None else None
        self.ends = parse_time(self.end) if self.end is not None else None
        if self.begins is not None and self.ends is not None and self.ends < self.begins:
            raise ValueError(f"{label}: it ends before it starts")
        for asset in self.assets:
            if not isinstance(asset, dict) or not str(asset.get("uri") or "").strip():
                raise ValueError(f"{label}: an asset is {{'uri': ..., 'sha256'?: ..., 'media'?: ...}}, not {asset!r}")
            unknown = set(asset) - _ASSET_KEYS
            if unknown:
                raise ValueError(f"{label}: unknown asset field(s) {sorted(unknown)}")
            if asset.get("sha256") is not None and not _SHA256.fullmatch(str(asset["sha256"])):
                raise ValueError(f"{label}: sha256 is 64 lower-case hex digits, not {asset['sha256']!r}")

    def active(self, moment: datetime, birth: datetime) -> bool:
        """Begun before ``moment`` (from birth when it has no start) and not ended before it."""
        begins = self.begins if self.begins is not None else birth
        return begins < moment and not (self.ends is not None and self.ends < moment)

    def view(self) -> dict[str, Any]:
        """The layer as seen while it lasts: its end is not revealed."""
        return {"layer": self.id, "kind": self.kind, "text": self.text, "since": self.start,
                "assets": [dict(a) for a in self.assets]}

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "kind": self.kind, "text": self.text}
        for key in ("start", "end"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        if self.assets:
            d["assets"] = [dict(a) for a in self.assets]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], default_id: str = "") -> "Layer":
        unknown = set(data) - _LAYER_KEYS
        if unknown:
            raise ValueError(f"layer {data.get('id') or default_id!r}: unknown field(s) {sorted(unknown)}")
        return cls(id=str(data.get("id") or default_id), kind=str(data.get("kind") or ""),
                   text=str(data.get("text") or ""), start=data.get("start"), end=data.get("end"),
                   assets=[dict(a) if isinstance(a, Mapping) else a for a in data.get("assets") or []])
