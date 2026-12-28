"""Files that pass between the steps of a process (NG-1703).

A row carries a file as a field: a card that names it, never the bytes, so that what is kept of a run, shown on the page
or read by a formula stays small::

    {"client": "Ann", "invoice": {"$file": ".neuronium/files/r-12/0003-9f31c2ab7d04-invoice.pdf",
                                  "name": "invoice.pdf", "type": "application/pdf", "size": 48213}}

The bytes lie in a folder of the run (of the one at the root of its tree) until the run is forgotten or ``KEEP_DAYS`` are
over: a run goes on after a stop, and a person opens what it made. A card opens a file of these folders and no other, and
a part of its name cannot be guessed: a text from outside (a page, an answer of a service, a model) that looks like a card
does not reach the project's files or another run's.
"""
from __future__ import annotations

import itertools
import mimetypes
import secrets
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .script.world import CARD, is_card
from .tools.base import FILES_DIR, ToolError, _safe, root_run

if TYPE_CHECKING:  # pragma: no cover
    from .tools.base import ToolCtx

__all__ = ["CARD", "MOST", "cards", "forget_files", "is_card", "keep", "kind_of_name", "open_card", "path_of_card", "sweep_files"]
MOST = 100_000_000  # bytes of one file
KEEP_DAYS = 30.0
_number = itertools.count(1)
_swept: dict[str, float] = {}  # a project's folder → when its old files were last looked for
# what the system's table of types lacks on some computers, or names in a way that few services know
_TYPES = {".md": "text/markdown", ".csv": "text/csv", ".json": "application/json", ".xml": "application/xml",
          ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
          ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
          ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
          ".ods": "application/vnd.oasis.opendocument.spreadsheet", ".webp": "image/webp", ".ics": "text/calendar",
          ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".jpg": "image/jpeg",
          ".zip": "application/zip", ".gz": "application/gzip", ".yaml": "application/yaml", ".yml": "application/yaml"}
_ENDINGS = {**{t: e for e, t in reversed(_TYPES.items())}, "text/plain": ".txt", "text/html": ".html", "image/png": ".png",
            "application/pdf": ".pdf", "image/gif": ".gif", "video/mp4": ".mp4", "audio/mp3": ".mp3", "text/xml": ".xml"}


def kind_of_name(name: str) -> str:
    """The type of a file by its name; "" when the name does not say."""
    ending = Path(name).suffix.lower()
    return _TYPES.get(ending) or mimetypes.guess_type(f"x{ending}")[0] or ""


def ending_of(kind: str) -> str:
    """How the name of a file of this type ends (".pdf"); "" when nothing says."""
    kind = kind.partition(";")[0].strip().lower()
    return _ENDINGS.get(kind) or mimetypes.guess_extension(kind) or ""


def keep(t: "ToolCtx", data: bytes, name: str = "", kind: str = "") -> dict[str, Any]:
    """The card of a file that a step of the run made or was sent."""
    if len(data) > MOST:
        raise ToolError(f"{name or 'the file'} has {len(data):,} bytes, and a step takes {MOST:,} at most")
    kind = kind.partition(";")[0].strip().lower()
    name = Path(str(name or "").replace("\\", "/")).name.strip() or f"file{ending_of(kind)}"
    folder = _folder(t.root, root_run(t.ctx))
    stem, ending = Path(name).stem, Path(name).suffix
    path = folder / f"{next(_number):04d}-{secrets.token_hex(6)}-{_safe(stem)}{f'.{_safe(ending[1:])}' if ending[1:] else ''}"
    _sweep_now(t)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError as exc:
        raise ToolError(f"{name} could not be kept: {exc.strerror or exc}") from exc
    return {CARD: path.relative_to(t.root).as_posix(), "name": name,
            "type": kind or kind_of_name(name) or "application/octet-stream", "size": len(data)}


def path_of_card(root: Path, card: Any) -> Path:
    """Where the file of a card lies; ``ToolError`` when it is no card of a kept file, or the file is gone."""
    if not is_card(card):
        raise ToolError(f"this is no file: {str(card)[:80]!r}")
    kept, path = (root / FILES_DIR).resolve(), (root / str(card[CARD])).resolve()
    if len(path.relative_to(kept).parts) != 2 if kept in path.parents else True:
        raise ToolError(f"{card.get('name') or 'the file'} is not a file that a step of a process gave")
    if not path.is_file():
        raise ToolError(f"the file {card.get('name') or path.name} is no longer kept")
    return path


def open_card(t: "ToolCtx", card: Any) -> bytes:
    """What is in the file of a card. A run an AI employee does for a person opens no other run's (NG-1307)."""
    from .tools.builtin import theirs

    path = path_of_card(t.root, card)
    if theirs(t)(path):
        raise ToolError(f"the file {card.get('name') or path.name} is no longer kept")  # not even that it is there
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ToolError(f"{card.get('name') or path.name} could not be read: {exc.strerror or exc}") from exc


def cards(row: Any) -> dict[str, dict[str, Any]]:
    """The files a row carries, by the names of their fields."""
    return {k: v for k, v in row.items() if is_card(v)} if isinstance(row, dict) else {}


def _folder(root: Path, run_id: str) -> Path:
    return root / FILES_DIR / _safe(run_id or "0")


def forget_files(root: Path, run_id: str) -> None:
    """Removes the files of a run that is forgotten."""
    shutil.rmtree(_folder(root, run_id), ignore_errors=True)


def sweep_files(root: Path, days: float = KEEP_DAYS, live: tuple[str, ...] = ()) -> int:
    """Removes the files of runs into whose folder nothing came for ``days`` (0: none are removed), but those of the runs
    in ``live``; how many folders went."""
    kept, gone = root / FILES_DIR, 0
    if days <= 0 or not kept.is_dir():
        return 0
    names = {_safe(r) for r in live}
    for folder in kept.iterdir():
        try:
            if folder.is_dir() and folder.name not in names and time.time() - folder.stat().st_mtime > days * 86400:
                shutil.rmtree(folder, ignore_errors=True)
                gone += 1
        except OSError:  # it went meanwhile
            continue
    return gone


def _sweep_now(t: "ToolCtx") -> None:
    """Old files are looked for once an hour, when a new one is kept."""
    at = str(t.root)
    if time.time() - _swept.get(at, 0.0) < 3600:
        return
    _swept[at] = time.time()
    engine = getattr(t.ctx, "engine", None)
    days = engine.workspace.get("files.keep_days", KEEP_DAYS) if engine is not None else KEEP_DAYS
    sweep_files(t.root, float(days if days is not None else KEEP_DAYS), tuple(engine.live) if engine is not None else ())
