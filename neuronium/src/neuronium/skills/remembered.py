"""What a process remembers from one run to the next (NG-1703).

Its rows: ``rows.new`` lets through the ones that no earlier run of the process had, so that one that is run every hour
answers each letter once. Its notes: what a program writes down for its next run (``$getWorkflowStaticData()``), such as
the number it had come to.

A row counts as had from the moment it was let through: when the run fails after that, whoever goes on with the run goes on
with these rows, and the next run does not take them again, for nobody knows what was done with them. A step that is run
once more after a stop gets the rows it had got. Of a value only its hash is kept. A run in shadow and an evaluation read
all this as the run beside them found it, and write nothing. A run that is of no process remembers nothing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable

from ..store import Store, loads
from ..util import now, short_hash
from .expr import StepError

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

TABLES = """
CREATE TABLE IF NOT EXISTS process_seen (
    id INTEGER PRIMARY KEY AUTOINCREMENT, process TEXT, name TEXT, value TEXT, size REAL, root TEXT, call TEXT, ts TEXT);
CREATE INDEX IF NOT EXISTS process_seen_value ON process_seen(process, name, value);
CREATE TABLE IF NOT EXISTS process_notes (
    process TEXT, name TEXT, value TEXT, ts TEXT, PRIMARY KEY (process, name));
"""
MOST = 10_000  # values a step remembers, unless it says otherwise
NOTES_MOST = 1_000_000  # characters of what a program writes down
SIZES = 50  # how many of the largest values are kept: a run in shadow asks what the largest was before the one beside it


@dataclass(frozen=True)
class Who:
    """Whose memory it is, and which call of which run asks: ``step`` is where the step stands in the process (the groups
    around it, then its id); ``call`` this very call, which may be made again after a stop; ``beside`` the run that a run
    in shadow is run beside; ``keeps``: whether what it learns is written down."""

    process: str
    step: str
    root: str
    call: str
    beside: str = ""
    keeps: bool = True


def who(ctx: "Ctx | None") -> Who | None:
    """The process a step belongs to; None: it is of none, and nothing is remembered."""
    process = str(ctx.harness.get("_process") or "").rpartition("@")[0] if ctx is not None else ""
    if ctx is None or not process:
        return None
    run = ctx.engine.runs.get(ctx.run_id) or {}
    return Who(process, f"{ctx.harness.get('_inside') or ''}{ctx.node or ''}", str(run.get("root_id") or ctx.run_id),
               f"{ctx.run_id}/{ctx.node}/{ctx.item}", str(ctx.harness.get("_beside") or ""),
               bool(ctx.record and not ctx.harness.get("_shadow")))


class Remembered:
    """The memory of all processes, in the workspace's file."""

    def __init__(self, store: Store) -> None:
        self.store = store
        store.db.executescript(TABLES)

    # -- rows -------------------------------------------------------------------------------------------------------
    def new(self, of: Who, name: str, values: list[str], *, most: int = MOST) -> list[int]:
        """Which of the values no earlier call had under ``name``; they count as had from now on. The latest ``most`` are
        remembered."""
        marks = [short_hash(v, 32) for v in values]
        with self.store.transaction(durable=of.keeps):
            had: set[str] = set()
            for some in _parts(sorted(set(marks))):
                had |= {r["value"] for r in self.store.query(
                    f"SELECT DISTINCT value FROM process_seen WHERE process=? AND name=? AND call<>? AND root<>? AND value IN "
                    f"({','.join('?' * len(some))})", [of.process, name, of.call, of.beside, *some])}
            fresh = [i for i, m in enumerate(marks) if m not in had]
            if of.keeps:
                self._write(of, name, [(m, None) for m in dict.fromkeys(marks[i] for i in fresh)])
                self.store.execute(
                    "DELETE FROM process_seen WHERE process=? AND name=? AND id NOT IN (SELECT id FROM process_seen WHERE "
                    "process=? AND name=? ORDER BY id DESC LIMIT ?)", [of.process, name, of.process, name, max(1, most)])
        return fresh

    def past(self, of: Who, name: str, sizes: list[float]) -> list[int]:
        """Which of the values are larger than every one an earlier call had under ``name``."""
        with self.store.transaction(durable=of.keeps):
            row = self.store.one("SELECT MAX(size) AS most FROM process_seen WHERE process=? AND name=? AND call<>? AND root<>?",
                                 [of.process, name, of.call, of.beside])
            most = row["most"] if row else None
            fresh = [i for i, s in enumerate(sizes) if most is None or s > most]
            if of.keeps:
                self._write(of, name, [("", max(sizes[i] for i in fresh))] if fresh else [])
                self.store.execute(
                    "DELETE FROM process_seen WHERE process=? AND name=? AND id NOT IN (SELECT id FROM process_seen WHERE "
                    "process=? AND name=? ORDER BY size DESC LIMIT ?)", [of.process, name, of.process, name, SIZES])
        return fresh

    def _write(self, of: Who, name: str, values: Iterable[tuple[str, float | None]]) -> None:
        self.store.execute("DELETE FROM process_seen WHERE process=? AND name=? AND call=?", [of.process, name, of.call])
        ts = now()
        for value, size in values:
            self.store.execute("INSERT INTO process_seen (process, name, value, size, root, call, ts) VALUES (?,?,?,?,?,?,?)",
                               [of.process, name, value, size, of.root, of.call, ts])

    def forget(self, process: str, name: str | None = None) -> None:
        """All rows are new again: for one name, or for all of a process."""
        self.store.execute("DELETE FROM process_seen WHERE process=?" + ("" if name is None else " AND name=?"),
                           [process, *([] if name is None else [name])])

    # -- notes ------------------------------------------------------------------------------------------------------
    def notes(self, of: Who, name: str) -> dict[str, Any]:
        """What the programs of a process wrote down under a name."""
        row = self.store.one("SELECT value FROM process_notes WHERE process=? AND name=?", [of.process, name])
        value = loads(row["value"]) if row else None
        return value if isinstance(value, dict) else {}

    def note(self, of: Who, name: str, value: dict[str, Any]) -> None:
        text = json.dumps(value, ensure_ascii=False, default=str)
        if len(text) > NOTES_MOST:
            raise StepError(f"what the program writes down for its next run is too long: {len(text):,} characters, and "
                            f"{NOTES_MOST:,} are kept")
        if of.keeps:
            self.store.execute("INSERT OR REPLACE INTO process_notes (process, name, value, ts) VALUES (?,?,?,?)",
                               [of.process, name, text, now()])


def _parts(values: list[str], size: int = 500) -> Iterable[list[str]]:
    return (values[i:i + size] for i in range(0, len(values), size))
