"""What a run changed in the working folder (NG-306): a snapshot of the folder when the run starts, one when it
ends, and the exact lines the file tools changed.

The snapshot keeps each file's path, modification time and size, so it sees what ``shell``, ``python`` or a coding
agent changed as well as what ``fs_write`` and ``fs_edit`` did; those two also say how many lines they added and
removed. Folders that hold no work of the project (``.git``, ``.neuronium``, ``node_modules``, virtual environments,
caches, build output) are not walked, and the walk stops at ``MAX_FILES`` files: past that, a file added or deleted
beyond the first ``MAX_FILES`` is not seen, and the summary says it is partial."""
from __future__ import annotations

import difflib
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# folders that hold no work of the project: version control, Neuronium's own, dependencies, environments, caches and
# build output (the coding-agent tools list their changes with the same walk)
SKIP_DIRS = frozenset({".git", ".hg", ".svn", ".neuronium", ".neurograd", "node_modules", "__pycache__", ".venv",
                       "venv", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".cache", ".idea",
                       ".gradle", ".terraform", ".next", "dist", "build", "target"})
MAX_FILES = 20_000
MAX_DIFF_LINES = 20_000  # past this many lines on a side, a file's lines are counted by length, not compared
SHOWN = 200  # the files a summary lists; the counts cover them all


@dataclass
class Snapshot:
    files: dict[str, tuple[int, int]]  # path relative to the root, with "/" → (modification time in ns, size)
    complete: bool = True


def snapshot(root: Path, limit: int = MAX_FILES) -> Snapshot:
    """The files under ``root`` in name order, at most ``limit``, skipping ``SKIP_DIRS`` and links to folders."""
    files: dict[str, tuple[int, int]] = {}
    stack = [Path(root)]
    while stack:
        folder = stack.pop()
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name)
        except OSError:
            continue
        folders = []
        for entry in entries:  # a folder's files in name order, then its folders, the first named first
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in SKIP_DIRS:
                        folders.append(Path(entry.path))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if len(files) >= limit:
                return Snapshot(files, complete=False)
            files[Path(entry.path).relative_to(root).as_posix()] = (st.st_mtime_ns, st.st_size)
        stack.extend(reversed(folders))
    return Snapshot(files)


def line_delta(before: str | None, after: str | None) -> tuple[int, int]:
    """Lines added and removed from ``before`` to ``after`` (a line changed counts as one of each, as git counts)."""
    a = (before or "").splitlines()
    b = (after or "").splitlines()
    if len(a) > MAX_DIFF_LINES or len(b) > MAX_DIFF_LINES:
        return max(0, len(b) - len(a)), max(0, len(a) - len(b))
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            removed += i2 - i1
            added += j2 - j1
    return added, removed


@dataclass
class Changes:
    """What a run tree changes under ``root``. The folder is walked just before the tree's first call of a tool
    that may change it (``prepare``: any risk but ``read`` and ``internal``), so a run that only reads never walks
    it, and once more at the end (``summary``)."""
    root: Path
    edits: dict[str, dict[str, int]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    limit: int = MAX_FILES
    before: Snapshot | None = None
    # whose run it is, in an AI employee's folder: what is under ``people/`` for somebody else is not in the summary
    # (NG-1307; another person's run may change it at the same time)
    person: str = ""

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    def prepare(self) -> None:
        with self.lock:
            if self.before is None:
                self.before = snapshot(self.root, self.limit)

    @property
    def acted(self) -> bool:
        """True once a call that may change the folder was made."""
        return self.before is not None

    def edited(self, path: Path, before: str | None, after: str | None) -> None:
        """A file tool changed ``path`` from the text ``before`` (None: it did not exist) to ``after``."""
        try:
            rel = Path(path).resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return
        added, removed = line_delta(before, after)
        with self.lock:
            seen = self.edits.setdefault(rel, {"added": 0, "removed": 0})
            seen["added"] += added
            seen["removed"] += removed

    def summary(self) -> dict[str, Any]:
        """``{files: [{path, change, size_before, size_after, added?, removed?}], added, modified, deleted, lines:
        {added, removed}, complete}``: ``change`` is ``added``, ``modified`` or ``deleted``; the line counts are the
        file tools' own, for the files they changed."""
        start = self.before or snapshot(self.root, self.limit)
        after = snapshot(self.root, self.limit)
        complete = start.complete and after.complete
        rows: list[dict[str, Any]] = []
        for path in sorted(set(start.files) | set(after.files)):
            old, new = start.files.get(path), after.files.get(path)
            if old == new or (self.person and path.startswith("people/")
                              and not path.startswith(f"people/{self.person}/")):
                continue
            if old is None or new is None:
                if not complete:  # past the walk's end on one side: not a change it can tell
                    continue
                change = "added" if old is None else "deleted"
            else:
                change = "modified"
            row: dict[str, Any] = {"path": path, "change": change, "size_before": old[1] if old else None,
                                   "size_after": new[1] if new else None}
            with self.lock:
                lines = self.edits.get(path)
            if lines:
                row.update(lines)
            rows.append(row)
        with self.lock:
            added = sum(e["added"] for e in self.edits.values())
            removed = sum(e["removed"] for e in self.edits.values())
        count = {kind: sum(r["change"] == kind for r in rows) for kind in ("added", "modified", "deleted")}
        return {"files": rows[:SHOWN], **count, "lines": {"added": added, "removed": removed},
                "complete": complete, **({"more": len(rows) - SHOWN} if len(rows) > SHOWN else {})}


def changes_of(ctx: Any) -> Changes | None:
    """The run tree's record of changes a tool reports to, if the run keeps one."""
    return getattr(ctx, "changes", None) if ctx is not None else None
