"""The project's files as values of a process: a step takes them into its rows, and another puts one back (NG-1703).

What is between them is a card (``attached``): the bytes of a file never stand in what a run keeps. Both keep to the folder
that the other file tools keep to (``builtin.reach``).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from ..attached import is_card, keep, open_card
from ..changes import changes_of
from ..util import as_text
from .base import Tool, ToolCtx, ToolError, schema
from .builtin import SKIP_DIRS, out_of_reach, reach

MOST_FILES = 1000  # taken by one step
_WILD = frozenset("*?[")


def fs_open(a: dict[str, Any], t: ToolCtx) -> list[dict[str, Any]]:
    """A row for each file that ``path`` names: one, or as many as fit a pattern ("reports/*.csv")."""
    asked, into = str(a.get("path") or "").strip(), str(a.get("into") or "file")
    root, skip, out = t.root.resolve(), out_of_reach(t), []
    if not _WILD & set(asked):
        found = [reach(t, asked)]
        if not found[0].is_file():
            raise ToolError(f"no such file: {asked}")
    else:
        parts = Path(asked).parts
        fixed = next(i for i, p in enumerate(parts) if _WILD & set(p))
        base = reach(t, str(Path(*parts[:fixed])) if fixed else ".")
        found = sorted(p for p in base.glob(str(Path(*parts[fixed:]))) if p.is_file() and not skip(p) and not any(
            part in SKIP_DIRS for part in p.relative_to(base).parts)) if base.is_dir() else []
        if len(found) > MOST_FILES:
            raise ToolError(f"{asked} names {len(found)} files, and a step takes {MOST_FILES} at most")
    for path in found:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ToolError(f"{path.name} could not be read: {exc.strerror or exc}") from exc
        t.found.append(path.resolve().relative_to(root))
        out.append({"path": path.resolve().relative_to(root).as_posix(), into: keep(t, data, path.name)})
    return out


def fs_save(a: dict[str, Any], t: ToolCtx) -> dict[str, Any]:
    """Puts a file that a row carries (or a text) into the project's folder under ``path``; a folder's name with "/" at the
    end keeps the file's own."""
    asked, given, append = str(a.get("path") or "").strip(), a.get("file"), str(a.get("append") or "").lower() in ("true", "yes", "1")
    if is_card(given):
        data = open_card(t, given)
        asked = f"{asked}{given.get('name') or 'file'}" if asked.endswith("/") else asked
    elif given not in (None, ""):
        raise ToolError("\"file\" is to be a file that the row carries: {{= $binary.invoice }}")
    else:
        data = as_text(a.get("text")).encode("utf-8")
    path = reach(t, asked)
    if path.is_dir() or not asked or asked.endswith("/"):
        raise ToolError(f"say what the file is to be called, and not only its folder: {asked or '(nothing)'}")
    changes = changes_of(t.ctx)
    if changes is not None:
        changes.prepare()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if append:
            with path.open("ab") as fh:
                fh.write(data)
        else:
            _whole(path, data)
    except OSError as exc:
        raise ToolError(f"{asked} could not be written: {exc.strerror or exc}") from exc
    return {"path": path.relative_to(t.root.resolve()).as_posix(), "size": path.stat().st_size}


def _whole(path: Path, data: bytes) -> None:
    """The file is there whole or as it was, whatever stops the writing."""
    made, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name[:40]}.", suffix=".new")
    try:
        with os.fdopen(made, "wb") as fh:
            fh.write(data)
        os.chmod(name, path.stat().st_mode & 0o777 if path.exists() else 0o666 & ~_umask())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def file_tools() -> list[Tool]:
    return [
        Tool("fs_open", "Take files of the project into the rows of a process, one row for each.",
             schema({"path": {"type": "string", "description": "a file, or a pattern: reports/*.csv"},
                     "into": {"type": "string", "description": "the field that is to carry the file (file)"}}, ["path"]),
             fs_open, "read", meta={"by_hand": True}),
        Tool("fs_save", "Put a file that a row carries, or a text, into the project's folder.",
             schema({"path": {"type": "string", "description": "where to: a file, or a folder with / at the end"},
                     "file": {"description": "the file that the row carries"}, "text": {"type": "string"},
                     "append": {"type": "boolean", "description": "add to the end of the file that is there"}}, ["path"]),
             fs_save, "write", meta={"by_hand": True}),
    ]
