"""What the tool loop is told about where it works before its first call: the project's instructions and the
environment.

The project's instructions (NG-407) are the files ``harness.instructions`` names (``AGENTS.md`` and
``NEURONIUM.md`` by default) in each folder from the repository's root (the nearest folder at or above the project
with a ``.git``; the project's own folder when there is none) down to the project's folder, the general first. They
go into the loop's system message once per run: they are the same for every task of a project, so a provider's
prompt cache keeps serving them. ``harness.instructions_chars`` bounds them (32,000 characters): the files nearest the
project are kept whole first, and one that does not fit keeps its head and says so. The paths shown are relative to
the repository's root, so no folder above it reaches the model.

The environment (NG-408) is today's date with the day of the week and the time zone, the working folder, the
system and the permission mode, as the first lines of the first user message, not of the system message, so the
system message does not change from one day to the next. ``harness.environment`` false leaves them out (a benchmark
whose policy names a date of its own).
"""
from __future__ import annotations

import datetime as _dt
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

INSTRUCTIONS = ("AGENTS.md", "NEURONIUM.md")
INSTRUCTIONS_CHARS = 32_000
SYSTEMS = {"Darwin": "macOS"}


@dataclass
class Instructions:
    """The project's instruction files as the model reads them: (shown path, text) pairs, the general first; the
    files cut to fit and those left out for want of room."""

    files: list[tuple[str, str]]
    cut: list[str]
    left_out: list[str]

    def names(self) -> list[str]:
        return [shown for shown, _ in self.files]


def repository_root(start: Path) -> Path | None:
    """The nearest folder at or above ``start`` that holds a ``.git`` (a folder, or a file in a worktree)."""
    for folder in [start, *start.parents]:
        if (folder / ".git").exists():
            return folder
    return None


def instruction_files(project: Path, names: Iterable[str] = INSTRUCTIONS) -> list[tuple[Path, str]]:
    """The instruction files from the repository's root down to ``project``, the general first, each with the
    path shown to the model (relative to the root). A file reached twice (a link) counts once."""
    start = Path(project).resolve()
    top = repository_root(start) or start
    chain = [start, *start.parents]
    seen: set[Path] = set()
    out: list[tuple[Path, str]] = []
    for folder in reversed(chain[: chain.index(top) + 1]):
        for name in names:
            path = folder / str(name)
            if not path.is_file():
                continue
            real = path.resolve()
            if real in seen:
                continue
            seen.add(real)
            out.append((path, path.relative_to(top).as_posix()))
    return out


def read_instructions(project: Path, names: Iterable[str] = INSTRUCTIONS,
                      limit: int = INSTRUCTIONS_CHARS) -> Instructions:
    """The instruction files' texts within ``limit`` characters in all. The files nearest the project are kept
    whole first, since they say the most about the work at hand; a file that does not fit whole keeps its head, cut
    at a line, and one with no room left is named but not read. A file that cannot be read is left out."""
    found = instruction_files(project, names)
    kept: dict[str, str] = {}
    cut: list[str] = []
    left_out: list[str] = []
    room = max(0, int(limit))
    for path, shown in reversed(found):  # the nearest first
        try:
            with path.open(encoding="utf-8", errors="replace") as fh:
                text = fh.read(room + 1).strip()
        except OSError:
            continue
        if not text:
            continue
        if room <= 0:
            left_out.append(shown)
            continue
        if len(text) > room:
            head = text[:room]
            text = head[: head.rfind("\n")] if "\n" in head else head
            cut.append(shown)
        kept[shown] = text
        room -= len(text)
    files = [(shown, kept[shown]) for _, shown in found if shown in kept]
    return Instructions(files, [c for _, c in found if c in cut], [s for _, s in found if s in left_out])


def environment(folder: Path, mode: str, now: _dt.datetime | None = None) -> dict[str, str]:
    """The facts of the environment the first user message states: the date, the day of the week and the time zone
    of this computer's clock, the working folder, the system and the permission mode."""
    moment = now or _dt.datetime.now()
    if moment.tzinfo is None:  # this computer's own zone; a moment given with a zone keeps it
        moment = moment.astimezone()
    offset = moment.strftime("%z") or "+0000"
    zone = f"UTC{offset[:3]}:{offset[3:]}"
    name = moment.tzname() or ""
    if name.isalpha() and name.upper() not in ("UTC", "GMT"):
        zone += f" ({name})"
    system = SYSTEMS.get(platform.system(), platform.system() or "unknown")
    machine = platform.machine()
    return {"date": moment.strftime("%Y-%m-%d"), "time": moment.strftime("%H:%M"), "weekday": moment.strftime("%A"),
            "zone": zone,
            "folder": str(Path(folder).resolve()), "system": f"{system} ({machine})" if machine else system,
            "mode": mode}
