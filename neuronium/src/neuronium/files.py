"""The files and pages a task goes through, and the project's folder as a graph (NG-1404).

A step reads a file, writes one, opens a page of the web, finds ten of them with one search. ``about`` says which file or
page a call is about, before it is made, and ``places`` which ones a search came to: the events of a call carry them, the
graph of operations keeps them at the step (``opgraph``), and the graph of files shows where the work has been.

``Folder`` is the project's folder for whoever looks at it: its files, the ones that name each other (a link in a
document, a file's name in a text, an import), and one of them to read. It shows what ``ls`` would: nothing whose name
begins with a dot, no dependencies and no build output, and a link that leads outside is not followed.
"""
from __future__ import annotations

import os
import posixpath
import re
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urldefrag, urlsplit, urlunsplit

from .changes import SKIP_DIRS, snapshot

if TYPE_CHECKING:  # pragma: no cover
    from .tools.base import Tool

PATHS = ("path", "file_path", "filepath", "file", "filename")  # the arguments that name a file, in any tool
PAGES = ("url", "uri")
FOUND = 20  # the files and pages of one search that are told
ADDRESS = 500  # characters of an address that is kept
LISTED = 2000  # files a listing has: the ones changed last
LINKS = 6000
READ_FOR_LINKS = 200_000  # bytes: a longer text is not read for the names in it
LINKS_BUDGET = 12_000_000  # bytes read for them at a time; what is left is read by the next listing
TEXT_LIMIT = 400_000  # characters of a file that are given to read
PICTURE_LIMIT = 10_000_000  # bytes
NAMED = re.compile(r"[\w./\\-]*\w\.[A-Za-z][A-Za-z0-9]{0,7}\b")  # a name with its ending: "prices.csv", "docs/a.md"
LINKED = re.compile(r"\]\(\s*<?([^)>\n]{1,300}?)>?\s*(?:\"[^\"\n]*\")?\)|\[\[([^\]|#\n]{1,200})")  # [a](b.md), [[b]]
IMPORTED = re.compile(r"""(?:\bfrom|\bimport|\brequire\()\s*['"]([^'"\n]{1,200})['"]""")  # "./store", without its ending
PY_IMPORT = re.compile(r"^[ \t]*(?:from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]+\(?([\w ,\t]*)|import[ \t]+([\w.]+))", re.M)


# == what a call is about =======================================================================================
def place(root: Path, source: Any) -> dict[str, str] | None:
    """A page of the web as ``{"url"}``, or a file of the project that exists as ``{"path"}`` (from the project's folder,
    with "/"); None for anything else, such as a note's label or a file outside."""
    text = str(source or "").strip()
    if text.startswith(("http://", "https://")):
        parts = urlsplit(urldefrag(text)[0])
        if not parts.hostname:
            return None
        host = parts.hostname + (f":{parts.port}" if _port(parts) else "")  # (never the name and password in it)
        return {"url": urlunsplit((parts.scheme, host, parts.path or "/", parts.query, ""))[:ADDRESS]}
    path = _inside(root, text)
    return {"path": path} if path and (Path(root) / path).is_file() else None


def _port(parts: Any) -> int | None:
    try:
        return parts.port
    except ValueError:
        return None


def _inside(root: Path, path: str) -> str:
    """A path of the project as it is shown; "" for one that is outside, or that is not shown at all."""
    if not path or len(path) > 1000 or "\n" in path or "\0" in path:
        return ""
    base = Path(root).resolve()
    try:
        rel = (base / path).resolve().relative_to(base)
    except (ValueError, OSError, RuntimeError):
        return ""
    return rel.as_posix() if rel.parts and shown(rel.parts) else ""


def shown(parts: Iterable[str]) -> bool:
    """Whether a path is one the folder shows."""
    return not any(p.startswith(".") or p in SKIP_DIRS for p in parts)


def about(tool: "Tool", args: dict[str, Any], root: Path) -> list[dict[str, str]]:
    """The file or the page a call is about, and what it does with it (``how``: read, wrote or sent); none for a tool
    whose output is not to be kept."""
    if tool.meta.get("sensitive"):
        return []
    how = str(tool.meta.get("how") or ("wrote" if tool.risk == "write" else "read"))
    for key in (*PATHS, *PAGES):
        value = args.get(key)
        if not isinstance(value, str) or not value:
            continue
        found = place(root, value) if key in PAGES or how != "wrote" else None
        if found is None and how == "wrote" and key in PATHS:  # it is there once the call is made
            path = _inside(root, value)
            found = {"path": path} if path and not (Path(root) / path).is_dir() else None
        if found:
            return [{**found, "how": how}]
    return []


def places(root: Path, sources: Iterable[Any], how: str = "found") -> list[dict[str, str]]:
    """The files and pages a search came to, each once, the first ``FOUND`` of them."""
    out: list[dict[str, str]] = []
    for source in dict.fromkeys(str(s) for s in sources if s):
        found = place(root, source)
        if found and {**found, "how": how} not in out:
            out.append({**found, "how": how})
        if len(out) >= FOUND:
            break
    return out


# == the project's folder =======================================================================================
class Folder:
    """The project's folder as whoever looks at it sees it: ``listing`` and ``read``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._names: dict[str, tuple[tuple[int, int], frozenset[str]]] = {}  # a file → what it names, as it was read
        self._lock = threading.Lock()

    def listing(self, limit: int = LISTED) -> dict[str, Any]:
        """``{files: [{path, size, modified}], links: [[path, path]], total, complete}``: the ``limit`` files changed
        last, by name; ``links`` join two of them when one names the other."""
        seen = snapshot(self.root)
        every = {p: s for p, s in seen.files.items() if shown(p.split("/"))}
        last = sorted(every, key=lambda p: -every[p][0])[:max(0, limit)]
        files = {p: every[p] for p in sorted(last)}
        return {"files": [{"path": p, "size": size, "modified": round(at / 1e9, 3)} for p, (at, size) in files.items()],
                "links": [list(pair) for pair in self._links(files)], "total": len(every), "complete": seen.complete}

    def _links(self, files: dict[str, tuple[int, int]]) -> list[tuple[str, str]]:
        with self._lock:
            self._names = {p: known for p, known in self._names.items() if p in files}
            left = LINKS_BUDGET
            for p in sorted(files, key=lambda p: -files[p][0]):
                at, size = files[p]
                if self._names.get(p, (None,))[0] == (at, size) or size > READ_FOR_LINKS or size > left:
                    continue
                left -= size
                self._names[p] = ((at, size), _names_in(self.root / p))
            names = {p: known[1] for p, known in self._names.items()}
        by_name: dict[str, list[str]] = {}
        for p in files:
            by_name.setdefault(posixpath.basename(p).lower(), []).append(p)
        pairs: set[tuple[str, str]] = set()
        for p, said in names.items():
            for name in said:
                other = _named(name, p, files, by_name)
                if other and other != p:
                    pairs.add((min(p, other), max(p, other)))
        return sorted(pairs)[:LINKS]

    def read(self, path: str) -> dict[str, Any]:
        """One file to look at: ``{path, size, modified, kind}`` and, for a ``text``, its ``text`` (a workbook, a
        document, slides and a PDF as text too; ``cut``: only its beginning), for a ``picture`` its ``type`` and ``data``
        in base64, for any ``other`` what it is (``what``). ``FileNotFoundError`` for one the folder does not show."""
        from .models.base import image_of
        from .tools.base import ToolError
        from .tools.builtin import hide_secrets
        from .tools.documents import decode_text, is_binary, kind_of, read_document

        rel = _inside(self.root, str(path or ""))
        file = self.root / rel
        if not rel or not file.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        stat = file.stat()
        out: dict[str, Any] = {"path": rel, "size": stat.st_size, "modified": round(stat.st_mtime, 3), "kind": "text"}
        try:
            text = read_document(file)
        except ToolError as exc:
            return {**out, "kind": "other", "what": str(exc)}
        if text is None:
            with file.open("rb") as fh:
                data = fh.read(PICTURE_LIMIT + 1)
            image = image_of(data, rel) if len(data) <= PICTURE_LIMIT else None
            if image is not None:
                return {**out, "kind": "picture", "type": image.media_type, "data": image.data,
                        "width": image.width, "height": image.height}
            if is_binary(data[:8192]):
                return {**out, "kind": "other", "what": kind_of(data[:8])}
            text = decode_text(data)
        whole = hide_secrets(text, os.environ)
        return {**out, "text": whole[:TEXT_LIMIT], "cut": len(whole) > TEXT_LIMIT}


def _names_in(path: Path) -> frozenset[str]:
    """The names of files a text has in it, as they are written there."""
    from .tools.documents import decode_text, is_binary

    try:
        data = path.read_bytes()
    except OSError:
        return frozenset()
    if is_binary(data[:8192]):
        return frozenset()
    text = decode_text(data)
    names = {m.replace("\\", "/") for m in NAMED.findall(text)}
    names |= {a or b for a, b in LINKED.findall(text) if "://" not in a}
    names |= set(IMPORTED.findall(text))
    if path.suffix == ".py":
        for dots, module, what, whole in PY_IMPORT.findall(text):
            up = "./" if len(dots) == 1 else "../" * (len(dots) - 1)
            name = up + (module or whole).replace(".", "/")
            names |= {name} if module or whole else {up + w.split()[0] for w in what.split(",") if w.strip()}
    return frozenset(names)


def _named(name: str, by: str, files: dict[str, Any], by_name: dict[str, list[str]]) -> str:
    """The file of the project that ``name``, written in the file ``by``, means: beside it, from the project's folder, or
    the only one of that name; "" for none, and for a name that several files have."""
    name = name.split("#")[0].split("?")[0].strip()
    if not name or name.endswith("/"):
        return ""
    folder, ending = posixpath.dirname(by), posixpath.splitext(by)[1]
    for at in (posixpath.normpath(posixpath.join(folder, name)), posixpath.normpath(name)):
        for whole in (at, at + ending, f"{at}/index{ending}", f"{at}/__init__.py"):
            if whole in files:
                return whole
    base = posixpath.basename(name).lower()
    same = by_name.get(base) or by_name.get(base + ".md") or []
    return same[0] if len(same) == 1 else ""
