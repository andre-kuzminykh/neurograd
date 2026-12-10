"""Links by name: the documents a text names by their title — the step from a passage to the evidence it points at.

A film's page names its director, a runbook names the service it restarts, a contract names the supplier; the
document about that director, service or supplier is the next hop, and it is titled by the name the first one
uses. This module finds those names without a model: every document title (its base, without a trailing
"(film)" or "(2024)") is looked up among the word n-grams of a text, longest match first.

Two uses in retrieval (``GraphRAG.retrieve``):

* the documents the *question* names (case-insensitive, at a capitalised word) — the first hop, by name;
* bridges: from those and the best passages so far, the documents they name — only when the question names
  one (a question that names nothing gives the passages' names no anchor). A name in a sentence that shares words
  with the question counts more (the sentence "directed by X" for a question about a director), the idea of
  SAG2's term activation (arXiv 2610.22588) without its decision model.

The index is rebuilt lazily when the graph's version moves, like the search index.
"""
from __future__ import annotations

import re
import threading
from typing import TYPE_CHECKING, Any

from ..util import stems, tokenize

if TYPE_CHECKING:  # pragma: no cover
    from .graph import DataGraph

MAX_WORDS = 8  # the longest title, in words, a text is searched for
_TAIL = re.compile(r"\s*\([^)]*\)\s*$")  # "Hanover (film)" is named as "Hanover"
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_EDGE = ".,;:!?\"'()[]{}’“”«»"


def base_title(title: str) -> str:
    return _TAIL.sub("", " ".join((title or "").split())).strip()


class TitleIndex:
    """Document titles → document ids, and each document's chunks, for the graph as it is now."""

    def __init__(self, graph: "DataGraph") -> None:
        self.graph = graph
        self._lock = threading.Lock()
        self._index: dict[str, Any] | None = None

    def _get(self) -> dict[str, Any]:
        version = self.graph.version()
        with self._lock:
            if self._index and self._index["version"] == version:
                return self._index
            exact: dict[str, list[str]] = {}
            lower: dict[str, list[str]] = {}
            source: dict[str, str] = {}
            words = 1
            for r in self.graph.store.query("SELECT id, name, source FROM kg_nodes WHERE type='document' "
                                            "ORDER BY rowid"):
                title = base_title(r["name"] or "")
                if r["source"]:
                    source[r["source"]] = r["id"]
                if len(title) < 3 or not tokenize(title):  # "It", "The": names nothing
                    continue
                exact.setdefault(title, []).append(r["id"])
                lower.setdefault(title.lower(), []).append(r["id"])
                words = max(words, min(MAX_WORDS, len(title.split())))
            self._index = {"version": version, "exact": exact, "lower": lower, "source": source, "words": words}
            return self._index

    def named(self, text: str, *, exact: bool = True) -> dict[str, int]:
        """The titles ``text`` names, each with the position of its first mention; overlapping mentions keep the
        longest. ``exact=False`` ignores case (a question typed as "Lothair Ii") but still wants the mention to
        start with a capital letter or a digit, so an ordinary word is not a title."""
        idx = self._get()
        table = idx["exact"] if exact else idx["lower"]
        if not table:
            return {}
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text or "")]
        found: list[tuple[int, int, str]] = []
        for i in range(len(spans)):
            for n in range(1, idx["words"] + 1):
                if i + n > len(spans):
                    break
                s, e = spans[i][0], spans[i + n - 1][1]
                key = text[s:e].strip(_EDGE)
                if key.endswith(("'s", "’s")):
                    key = key[:-2]
                if not key or not (key[0].isupper() or key[0].isdigit()):
                    continue
                if (key if exact else key.lower()) in table:
                    found.append((s, e, key))
        taken: list[tuple[int, int]] = []
        out: dict[str, int] = {}
        for s, e, key in sorted(found, key=lambda f: (f[0] - f[1], f[0])):  # longest first
            if any(s < b and e > a for a, b in taken):
                continue
            taken.append((s, e))
            out.setdefault(key, s)
        return dict(sorted(out.items(), key=lambda kv: kv[1]))

    def documents(self, title: str, *, exact: bool = True) -> list[str]:
        idx = self._get()
        return list((idx["exact"] if exact else idx["lower"]).get(title if exact else title.lower(), []))

    def document_of(self, chunk: dict[str, Any]) -> str | None:
        return self._get()["source"].get(chunk.get("source") or "")

    def chunks(self, doc_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        """A document's chunks in order."""
        doc = self.graph.node(doc_id)
        if not doc or not doc.get("source"):
            return []
        out = []
        for i in range(limit):
            node = self.graph.by_key(f"chunk:{doc['source']}#{i}")
            if not node:
                break
            out.append(node)
        return out


def sentence_at(text: str, pos: int) -> str:
    """The sentence of ``text`` that holds position ``pos``."""
    start = 0
    for part in _SENT.split(text):
        if not part:
            continue
        at = text.find(part, start)
        if at <= pos < at + len(part):
            return part
        start = at + len(part)
    return text


def bridges(question: str, seeds: list[tuple[dict[str, Any], float]], index: TitleIndex, *,
            skip: set[str], idf: dict[str, float]) -> dict[str, float]:
    """Documents the seed passages name, scored: the seed's weight times (1 + 2·g), where g is the share of the
    question's weight (idf) that the naming sentence carries, the name's own words left out. ``skip`` holds
    the documents that are seeds already (a passage never bridges to itself or to them)."""
    q = set(stems(question))
    total = sum(idf.get(s, 1.0) for s in q) or 1.0
    out: dict[str, float] = {}
    for chunk, weight in seeds:
        text = chunk.get("text") or ""
        own = index.document_of(chunk)
        for title, pos in index.named(text).items():
            near = set(stems(sentence_at(text, pos))) - set(stems(title))
            g = sum(idf.get(s, 1.0) for s in q & near) / total
            for doc in index.documents(title):
                if doc == own or doc in skip:
                    continue
                score = weight * (1.0 + 2.0 * g)
                if score > out.get(doc, 0.0):
                    out[doc] = score
    return out
