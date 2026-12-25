"""Putting knowledge into the data graph: files and texts become documents, chunks and entities.

Entities come from a model when one is configured (names, types, relations) and from a stated heuristic
otherwise (capitalised phrases and acronyms, linked by co-occurrence) — the graph is useful offline and
richer online. Re-ingesting a changed file replaces its chunks; an unchanged one is skipped by hash.
"""
from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

from .. import prompts
from ..util import _STOP, clip, short_hash
from .graph import DataGraph, norm

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".toml",
            ".ini", ".cfg", ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".c", ".h", ".cpp",
            ".hpp", ".cs", ".rb", ".php", ".sh", ".sql", ".tex", ".log", ".org", ".adoc", ".xml", ".kt",
            ".swift", ".scala", ".r", ".m", ".lua", ".pl", ".ps1", ".bat", ".env.example"}
HTML_EXT = {".html", ".htm", ".xhtml"}
SKIP_DIRS = {".git", ".neuronium", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache",
             "dist", "build", ".idea", ".vscode", ".tox", "target"}
ENTITY_TYPES = {"person", "organization", "place", "product", "concept", "event", "other"}

_START_WORDS = {
    "the", "this", "that", "these", "those", "it", "in", "on", "at", "for", "a", "an", "we", "you", "he", "she",
    "they", "if", "when", "what", "how", "why", "our", "your", "its", "as", "but", "and", "or", "so", "then",
    "there", "here", "after", "before", "each", "all", "some", "many", "most", "no", "not", "with", "by", "from",
    "to", "of", "is", "are", "was", "be", "do", "use", "see", "note", "also", "however", "since", "while",
    "это", "как", "что", "для", "при", "если", "когда", "но", "и", "в", "на", "по", "мы", "вы", "он", "она",
    "они", "все", "так", "там", "тут", "после", "перед", "каждый", "также", "однако", "поэтому", "здесь",
    "из", "от", "до", "за", "с", "у", "о", "об", "к", "не", "его", "ее", "их", "этот", "эта", "эти",
}
_GENERIC = {"компания", "фирма", "корпорация", "организация", "company", "firm", "corporation", "organization"}
_CAP = r"[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9&'’\-]*"
_PHRASE = re.compile(rf"(?<![\w\-])({_CAP}(?:\s+(?:of|de|la|и|for)?\s*{_CAP}){{0,3}})")
_ACRONYM = re.compile(r"(?<![\w\-])([A-ZА-ЯЁ]{2,}[0-9]*)(?![\w\-])")
_SENT_END = re.compile(r"[.!?…:;]\s*$|^\s*$|\n\s*$")


# --- reading -----------------------------------------------------------------------------------------------

def read_file(path: Path, max_bytes: int = 5_000_000) -> tuple[str | None, str]:
    """``(text, note)``: the file's text, or ``None`` and why it was skipped."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        return None, f"cannot read: {exc}"
    if size > max_bytes:
        return None, f"too large ({size} bytes > {max_bytes})"
    ext = path.suffix.lower()
    try:
        if ext == ".docx":
            return _docx_text(path), "docx"
        if ext == ".pdf":
            return _pdf_text(path)
        raw = path.read_bytes()
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        return None, f"cannot read: {exc}"
    if ext in HTML_EXT:
        return html_to_text(raw.decode("utf-8", errors="replace")), "html"
    if ext in TEXT_EXT or (b"\x00" not in raw[:4096]):
        return raw.decode("utf-8", errors="replace"), "text"
    return None, "binary"


def html_to_text(markup: str) -> str:
    markup = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", markup)
    markup = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>", "\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", " ", markup))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def _docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    paras = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        runs = re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, re.S)
        if runs:
            paras.append(html.unescape("".join(runs)))
    return "\n\n".join(paras)


def _pdf_text(path: Path) -> tuple[str | None, str]:
    try:
        import pypdf  # type: ignore  # optional
    except ImportError:
        return None, "pdf needs the optional 'pypdf' package (pip install pypdf)"
    try:
        reader = pypdf.PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages), "pdf"
    except Exception as exc:  # broken PDFs are common
        return None, f"cannot parse pdf: {exc}"


def walk(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS or (part.startswith(".") and part not in (".", "..")) for part in
               path.relative_to(root).parts[:-1]):
            continue
        if path.is_file() and not path.name.startswith("."):
            yield path


# --- chunking -------------------------------------------------------------------------------------------------

def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunks of about ``size`` characters; each starts with the previous one's tail."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    pieces: list[str] = []
    for p in paras:
        if len(p) <= size:
            pieces.append(p)
            continue
        sentences = re.split(r"(?<=[.!?…])\s+", p)
        buf = ""
        for s in sentences:
            while len(s) > size:
                pieces.append(s[:size])
                s = s[size:]
            if len(buf) + len(s) + 1 > size and buf:
                pieces.append(buf)
                buf = ""
            buf = f"{buf} {s}".strip()
        if buf:
            pieces.append(buf)
    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        if len(buf) + len(piece) + 2 > size and buf:
            chunks.append(buf)
            buf = ""
        buf = f"{buf}\n\n{piece}".strip()
    if buf:
        chunks.append(buf)
    if overlap <= 0 or len(chunks) < 2:
        return chunks
    out = [chunks[0]]
    for prev, cur in zip(chunks, chunks[1:]):
        tail = prev[-overlap:]
        cut = tail.find(" ")
        tail = tail[cut + 1:] if 0 <= cut < len(tail) - 1 else tail
        out.append(f"…{tail}\n{cur}" if tail else cur)
    return out


# --- entities ---------------------------------------------------------------------------------------------------

def heuristic_entities(text: str, limit: int = 24) -> list[tuple[str, str]]:
    """Capitalised phrases and acronyms as ``(name, type)``; sentence-initial common words are dropped."""
    found: dict[str, tuple[str, int]] = {}
    lower_words = set(re.findall(r"(?<![A-Za-zА-Яа-яЁё])[a-zа-яё][a-zа-яё\-]+", text))
    # capitalised words that are not first in their sentence: a capital there means a name
    mid_caps = {norm(m.group(0)) for m in re.finditer(_CAP, text)
                if m.start() and not _SENT_END.search(text[max(0, m.start() - 3):m.start()])
                and text[m.start() - 1] in " \t(\"«“'"}
    for m in _PHRASE.finditer(text):
        phrase = m.group(1).strip(" -'’")
        words = phrase.split()
        at_start = bool(_SENT_END.search(text[:m.start()]))
        first = len(words)
        while words and (words[0].lower() in _START_WORDS | _STOP or
                         (at_start and len(words) > 1 and words[0].lower() in _GENERIC)):
            words = words[1:]
        at_start = at_start and len(words) == first  # what follows a dropped word is not sentence-initial
        while words and words[-1].lower() in ("of", "de", "la", "и", "for"):
            words = words[:-1]
        if not words:
            continue
        phrase = " ".join(words)
        if len(words) == 1:
            w = words[0]
            if len(w) < 3 and not w.isupper():
                continue
            if at_start and (w.lower() in lower_words or w.lower() in _STOP or
                             (not w.isupper() and norm(w) not in mid_caps)):
                continue  # "Later, …", "Overall …": a sentence-initial word is a name only if it recurs as one
        key = norm(phrase)
        if key and key not in found:
            found[key] = (phrase, m.start())
        elif key and len(phrase) < len(found[key][0]):  # keep the shortest (base) form, first position
            found[key] = (phrase, found[key][1])
    for m in _ACRONYM.finditer(text):
        key = norm(m.group(1))
        if key and key not in found and m.group(1).lower() not in _STOP:
            found[key] = (m.group(1), m.start())
    ordered = sorted(found.values(), key=lambda x: x[1])
    return [(name, "concept") for name, _ in ordered[:limit]]


def llm_entities(text: str, ctx: "Ctx") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = ctx.ask_json("extract", *prompts.extract(clip(text, 6000)))
    ents = [e for e in (data.get("entities") or []) if isinstance(e, dict) and str(e.get("name", "")).strip()]
    rels = [r for r in (data.get("relations") or []) if isinstance(r, dict)]
    return ents[:20], rels[:30]


# --- the ingestor -------------------------------------------------------------------------------------------------


def relation_name(text: Any) -> str:
    """A relation as snake_case words, every word kept: ``founded by`` and ``founded`` are different (inverse)
    relations, so stop words must not be dropped the way a slug drops them."""
    words = re.findall(r"[0-9a-zа-яё]+", str(text or "").lower())
    return "_".join(words)[:40].strip("_") or "related"

class Ingestor:
    def __init__(self, graph: DataGraph, config: dict[str, Any] | None = None) -> None:
        self.graph = graph
        cfg = config or {}
        self.size = int(cfg.get("chunk_chars", 1200))
        self.overlap = int(cfg.get("overlap", 150))
        self.mode = str(cfg.get("extract", "auto"))
        self.max_llm_chunks = int(cfg.get("max_llm_chunks", 200))
        self.max_bytes = int(cfg.get("max_file_bytes", 5_000_000))
        self._llm_used = 0

    def _use_llm(self, ctx: "Ctx | None") -> bool:
        if ctx is None or self.mode == "heuristic":
            return False
        if self.mode == "auto" and ctx.offline("extract"):
            return False
        return self._llm_used < self.max_llm_chunks

    def ingest_path(self, path: str | Path, ctx: "Ctx | None" = None, *, base: Path | None = None,
                    leave_out: Callable[[Path], bool] | None = None) -> dict[str, Any]:
        """A file, or every file of a folder; ``leave_out``: which of the files found are passed over."""
        root = Path(path)
        report: dict[str, Any] = {"files": 0, "skipped": [], "unchanged": 0, "chunks": 0, "entities": 0}
        if not root.exists():
            raise FileNotFoundError(f"no such file or folder: {path}")
        for file in walk(root):
            if leave_out is not None and leave_out(file):
                continue
            text, note = read_file(file, self.max_bytes)
            rel = str(file.relative_to(base)) if base and base in file.resolve().parents else str(file)
            if text is None:
                report["skipped"].append(f"{rel}: {note}")
                continue
            if not text.strip():
                report["skipped"].append(f"{rel}: empty")
                continue
            # embedded once, below: a pass per file looks for missing vectors across the whole graph each time,
            # which made ingesting a folder quadratic in its size
            res = self.ingest_text(text, source=rel, title=file.name, ctx=ctx, embed=False)
            if res["unchanged"]:
                report["unchanged"] += 1
            else:
                report["files"] += 1
                report["chunks"] += res["chunks"]
                report["entities"] += res["entities"]
            if ctx is not None:
                ctx.emit("ingest.file", source=rel, chunks=res["chunks"], unchanged=res["unchanged"])
        report["embedded"] = self.graph.embed_missing()
        self.graph.flush()
        return report

    def ingest_text(self, text: str, *, source: str, title: str | None = None, ctx: "Ctx | None" = None,
                    embed: bool = True) -> dict[str, Any]:
        """One text as a document, its chunks and the entities they mention. ``embed=False`` leaves the new nodes
        without vectors, for a caller that ingests many texts and embeds once at the end (``ingest_path``)."""
        digest = short_hash(text, 24)
        doc_key = f"doc:{source}"
        old = self.graph.by_key(doc_key)
        if old and (old.get("attrs") or {}).get("hash") == digest:
            return {"doc": old["id"], "chunks": 0, "entities": 0, "unchanged": True}
        if old:
            self.graph.delete_source(source)
        title = title or clip(text.strip().splitlines()[0] if text.strip() else source, 80)
        chunks = chunk_text(text, self.size, self.overlap)
        doc = self.graph.upsert("document", title, key=doc_key, text=clip(text.strip(), 600), source=source,
                                attrs={"hash": digest, "chars": len(text), "chunks": len(chunks)})
        entity_ids: set[str] = set()
        prev = None
        for i, chunk in enumerate(chunks):
            cid = self.graph.upsert("chunk", f"{title} #{i + 1}", key=f"chunk:{source}#{i}", text=chunk,
                                    source=source, attrs={"i": i})
            self.graph.link(doc, cid, "contains")
            if prev:
                self.graph.link(prev, cid, "next")
            prev = cid
            entity_ids |= self.link_entities(cid, chunk, ctx)
        if embed:
            self.graph.embed_missing()
        self.graph.flush()
        return {"doc": doc, "chunks": len(chunks), "entities": len(entity_ids), "unchanged": False}

    def add_note(self, text: str, *, source: str = "agent", ctx: "Ctx | None" = None, type: str = "note",
                 title: str | None = None, attrs: dict[str, Any] | None = None, person: str = "") -> str:
        """A fact or an episode an agent wants to remember, linked to the entities it mentions. ``person``: it is
        that person's alone (NG-1307): it says so (``attrs.person``), it is theirs whoever else wrote the same words,
        and the names in it are not put into the graph everybody's questions walk."""
        nid = self.graph.upsert(type, title or clip(text, 60), text=text, source=source,
                                key=f"{type}:{short_hash(person + chr(0) + text if person else text, 20)}",
                                attrs={**(attrs or {}), "person": person} if person else attrs)
        if not person:
            self.link_entities(nid, text, ctx)
        self.graph.embed_missing()
        self.graph.flush()
        return nid

    def link_entities(self, node_id: str, text: str, ctx: "Ctx | None") -> set[str]:
        ids: dict[str, str] = {}
        if self._use_llm(ctx):
            try:
                self._llm_used += 1
                ents, rels = llm_entities(text, ctx)  # type: ignore[arg-type]
            except Exception as exc:  # a bad extraction falls back to the heuristic
                if ctx is not None:
                    ctx.emit("ingest.extract_failed", error=clip(str(exc), 200))
                ents, rels = [{"name": n, "type": t} for n, t in heuristic_entities(text)], []
            for e in ents:
                etype = str(e.get("type") or "concept").lower()
                etype = etype if etype in ENTITY_TYPES else "other"
                name = str(e["name"]).strip()
                eid = self.graph.upsert(etype, name, text=str(e.get("description") or ""), merge_text="keep_longer")
                ids[norm(name)] = eid
            for r in rels:
                ends = [str(r.get("source", "")).strip(), str(r.get("target", "")).strip()]
                s, t = norm(ends[0]), norm(ends[1])
                if not s or not t:
                    continue
                for key, name in zip((s, t), ends):
                    if key not in ids:  # an endpoint the extractor did not list: named as written, not as its key
                        ids[key] = self.graph.upsert("other", name)
                rel = relation_name(r.get("relation"))
                self.graph.link(ids[s], ids[t], rel, accumulate=True)
        else:
            for name, etype in heuristic_entities(text):
                ids[norm(name)] = self.graph.upsert(etype, name, merge_text="keep_longer")
        unique = list(dict.fromkeys(ids.values()))
        for eid in unique:
            self.graph.link(node_id, eid, "mentions", accumulate=True)
        top = unique[:12]
        for i, a in enumerate(top):
            for b in top[i + 1:]:
                self.graph.link(a, b, "co_occurs", accumulate=True)
        return set(unique)
