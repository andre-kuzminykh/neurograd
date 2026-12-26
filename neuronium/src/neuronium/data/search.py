"""Hybrid search over the data graph: BM25 for exact words, vectors for meaning, fused by reciprocal rank.

Neither signal alone is enough: BM25 misses paraphrases, vectors miss rare names and numbers. Reciprocal
rank fusion needs no score calibration between them. Indexes are rebuilt lazily when the graph version moves.
The offline hashing embedder knows words, not meanings, so it does not vote as an equal: its hits follow BM25's,
adding only what BM25 missed.

BM25 scores each node type against its own statistics: its count, its words' rarity and its average length.
One set for every type let thousands of short entity names shrink the length a passage is measured against and
dilute a word's rarity; searching passages then scored 2 to 5 points of recall@5 below plain BM25 on the
HippoRAG 2 question sets (``benchmarks/retrieval.py``).

A vector hit counts only above a similarity floor (``embeddings.min_similarity``; 0.2 for the offline hashing
embedder, measured: unrelated short texts stay below it 99.9% of the time at 1024 dimensions, while anything
sharing a word is found by BM25 anyway). Without a floor the vector channel returns its top k for ANY query,
and a search for a word no document contains would still list "results". For a real embedding model the floor
is 0 unless configured: unrelated cosines differ too much between models for one default.
"""
from __future__ import annotations

import math
import threading
from collections import Counter, defaultdict
from typing import Any, Iterable

from ..store import loads
from ..util import _stem, tokenize
from .graph import DataGraph

_sumprod = getattr(math, "sumprod", None)  # Python 3.12+: a dot product in C


def stems(text: str) -> list[str]:
    return [_stem(w) for w in tokenize(text)]


class Search:
    k1 = 1.4
    b = 0.75

    def __init__(self, graph: DataGraph, embedder: Any = None, *, min_similarity: float | None = None) -> None:
        self.graph = graph
        self.embedder = embedder
        floor = min_similarity if min_similarity is not None else getattr(embedder, "min_similarity", 0.0)
        self.min_similarity = max(0.0, float(floor or 0.0))
        self._lock = threading.Lock()
        self._index: dict[str, Any] | None = None

    # -- BM25 -------------------------------------------------------------------------------------------
    def _bm25_index(self) -> dict[str, Any]:
        version = self.graph.version()
        with self._lock:
            if self._index and self._index["version"] == version:
                return self._index
            rows = self.graph.store.query("SELECT id, type, name, text, attrs FROM kg_nodes")
            parts: dict[str, dict[str, Any]] = {}  # per node type: its postings, its count, its total length
            lengths: list[int] = []
            ids: list[str] = []
            types: dict[str, str] = {}
            people: dict[str, str] = {}  # the notes and episodes that are one person's alone → whose
            for i, r in enumerate(rows):
                name = r["name"] or ""
                text = r["text"] or ""
                terms = stems(f"{name} {name} {text}" if r["type"] not in ("chunk", "note", "episode") else
                              f"{name} {text}")
                part = parts.setdefault(r["type"], {"postings": defaultdict(list), "n": 0, "total": 0})
                for term, n in Counter(terms).items():
                    part["postings"][term].append((i, n))
                part["n"] += 1
                part["total"] += len(terms)
                lengths.append(len(terms))
                ids.append(r["id"])
                types[r["id"]] = r["type"]
                if r["type"] in ("note", "episode") and '"person"' in (r["attrs"] or ""):
                    whose = str((loads(r["attrs"], {}) or {}).get("person") or "")
                    if whose:
                        people[r["id"]] = whose
            for part in parts.values():
                part["postings"] = dict(part["postings"])
                part["avgdl"] = (part["total"] / part["n"]) or 1.0
            self._index = {"version": version, "parts": parts, "lengths": lengths, "ids": ids, "types": types,
                           "people": people, "n": len(ids)}
            return self._index

    def bm25(self, query: str, k: int = 20, types: Iterable[str] | None = None, *, person: str = ""
             ) -> list[tuple[str, float]]:
        """``person``: whose question it is. What is one person's alone is found for them only; asked by nobody in
        particular, it is not found at all (NG-1307)."""
        idx = self._bm25_index()
        people, node_ids = idx["people"], idx["ids"]
        parts = idx["parts"]
        wanted = [t for t in dict.fromkeys(types or parts) if t in parts]
        terms = set(stems(query))
        lengths = idx["lengths"]
        scores: dict[int, float] = defaultdict(float)
        for t in wanted:
            part = parts[t]
            n, avgdl, postings = part["n"], part["avgdl"], part["postings"]
            for term in terms:
                plist = postings.get(term)
                if not plist:
                    continue
                idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
                for doc, tf in plist:
                    norm = 1 - self.b + self.b * lengths[doc] / avgdl
                    scores[doc] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(((node_ids[doc], s) for doc, s in scores.items()
                         if people.get(node_ids[doc], person) == person), key=lambda x: (-x[1], x[0]))
        return ranked[:k]

    def idf(self, terms: Iterable[str], type: str = "chunk") -> dict[str, float]:
        """BM25's inverse document frequency of stemmed terms among the nodes of one type."""
        part = self._bm25_index()["parts"].get(type)
        if not part:
            return {}
        n, postings = part["n"], part["postings"]
        return {t: math.log(1 + (n - len(postings.get(t, ())) + 0.5) / (len(postings.get(t, ())) + 0.5))
                for t in set(terms)}

    # -- vectors -----------------------------------------------------------------------------------------
    def vector(self, query: str, k: int = 20, types: Iterable[str] | None = None, *, person: str = ""
               ) -> list[tuple[str, float]]:
        if self.embedder is None:
            return []
        self.graph.embed_missing()
        ids, vecs, norms = self.graph.vector_index()
        if not ids:
            return []
        q = self.embedder.embed([query])[0]
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        nonzero = [(i, x) for i, x in enumerate(q) if x]  # a hashed query is sparse: only its dims matter
        # a model's query is dense: every dimension counts, and a dot product in C is 3.6 times faster than this loop
        # on 384 of them (0.3 s against 1.1 s a query over 80,000 vectors)
        dense = _sumprod is not None and 4 * len(nonzero) > len(q)
        wanted = set(types or [])
        idx = self._bm25_index()
        node_types, people = idx["types"], idx["people"]
        scored = []
        for nid, v, vn in zip(ids, vecs, norms):
            if wanted and node_types.get(nid) not in wanted:
                continue
            if people.get(nid, person) != person:
                continue
            if len(v) != len(q):
                continue
            dot = _sumprod(q, v) if dense else sum(x * v[i] for i, x in nonzero)
            scored.append((nid, dot / (qn * vn)))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [s for s in scored[:k] if s[1] > 0 and s[1] >= self.min_similarity]

    # -- fusion ------------------------------------------------------------------------------------------
    def hybrid(self, query: str, k: int = 10, types: Iterable[str] | None = None, *, rrf_k: int = 60,
               within: str | None = None, person: str = "") -> list[dict[str, Any]]:
        """The ``k`` best nodes; with ``within`` (a folder of the project), the documents and passages of files
        in that folder only (see :func:`in_scope`): each signal looks deeper, so the scope still fills ``k``.
        ``person``: whose question it is (``bm25``)."""
        types = list(types or [])
        deep = k * (12 if within else 3)
        lexical, vector = self.bm25(query, deep, types, person=person), self.vector(query, deep, types, person=person)
        if within:
            lexical, vector = ([(nid, s) for nid, s in ranking if in_scope(self.graph.node(nid), within)]
                               for ranking in (lexical, vector))
        fused: dict[str, float] = defaultdict(float)
        via: dict[str, set[str]] = defaultdict(set)
        for nid, _ in vector:
            via[nid].add("vector")
        if getattr(self.embedder, "offline", False):
            # the offline embedder knows words, not meanings: a second, weaker BM25. Fused as an equal, it cost 4 to 9
            # points of recall@5 against BM25 alone on the HippoRAG 2 question sets; it only adds what BM25 missed (a
            # run-together or misspelt word), after BM25's hits
            found = {nid for nid, _ in lexical}
            order = [nid for nid, _ in lexical] + [nid for nid, _ in vector if nid not in found]
            for rank, nid in enumerate(order):
                fused[nid] = 1.0 / (rrf_k + rank + 1)
        else:
            for ranking in (lexical, vector):
                for rank, (nid, _) in enumerate(ranking):
                    fused[nid] += 1.0 / (rrf_k + rank + 1)
        for nid, _ in lexical:
            via[nid].add("bm25")
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        hits = []
        for nid, score in top:
            node = self.graph.node(nid)
            if node:
                hits.append(hit(node, score, "+".join(sorted(via[nid]))))
        return hits


def in_scope(node: dict[str, Any] | None, within: str | None) -> bool:
    """Whether a node is in a folder's scope: a document or passage when its file is in the folder (or below it);
    every other node (notes, episodes, entities) belongs to no folder, and is always in it."""
    if node is None:
        return False
    if not within or node.get("type") not in ("chunk", "document"):
        return True
    folder = within.strip("/")
    source = str(node.get("source") or "").replace("\\", "/")
    return not folder or source == folder or source.startswith(folder + "/")


def hidden(node: dict[str, Any] | None, person: str = "") -> bool:
    """Whether a node is another person's alone (a note or an episode of a run an AI employee did for them)."""
    whose = str(((node or {}).get("attrs") or {}).get("person") or "")
    return bool(whose) and whose != person


def hit(node: dict[str, Any], score: float, via: str) -> dict[str, Any]:
    return {"id": node["id"], "type": node["type"], "name": node["name"], "text": node.get("text") or "",
            "source": node.get("source"), "score": round(float(score), 6), "via": via}


def rrf(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[str]:
    fused: dict[str, float] = defaultdict(float)
    for n, ranking in enumerate(rankings):
        w = weights[n] if weights else 1.0
        for rank, item in enumerate(ranking):
            fused[item] += w / (k + rank + 1)
    return [i for i, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))]
