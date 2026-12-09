"""Hybrid search over the data graph: BM25 for exact words, vectors for meaning, fused by reciprocal rank.

Neither signal alone is enough: BM25 misses paraphrases, vectors miss rare names and numbers. Reciprocal
rank fusion needs no score calibration between them. Indexes are rebuilt lazily when the graph version moves.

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

from ..util import _stem, tokenize
from .graph import DataGraph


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
            rows = self.graph.store.query("SELECT id, type, name, text FROM kg_nodes")
            postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
            lengths: list[int] = []
            ids: list[str] = []
            types: dict[str, str] = {}
            for i, r in enumerate(rows):
                name = r["name"] or ""
                text = r["text"] or ""
                terms = stems(f"{name} {name} {text}" if r["type"] not in ("chunk", "note", "episode") else
                              f"{name} {text}")
                tf = Counter(terms)
                for term, n in tf.items():
                    postings[term].append((i, n))
                lengths.append(len(terms))
                ids.append(r["id"])
                types[r["id"]] = r["type"]
            avgdl = (sum(lengths) / len(lengths)) if lengths else 1.0
            self._index = {"version": version, "postings": dict(postings), "lengths": lengths, "ids": ids,
                           "types": types, "avgdl": avgdl or 1.0, "n": len(ids)}
            return self._index

    def bm25(self, query: str, k: int = 20, types: Iterable[str] | None = None) -> list[tuple[str, float]]:
        idx = self._bm25_index()
        wanted = set(types or [])
        scores: dict[int, float] = defaultdict(float)
        n = idx["n"]
        for term in set(stems(query)):
            plist = idx["postings"].get(term)
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for doc, tf in plist:
                dl = idx["lengths"][doc]
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / idx["avgdl"]))
        ranked = []
        for doc, s in scores.items():
            nid = idx["ids"][doc]
            if not wanted or idx["types"].get(nid) in wanted:
                ranked.append((nid, s))
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked[:k]

    # -- vectors -----------------------------------------------------------------------------------------
    def vector(self, query: str, k: int = 20, types: Iterable[str] | None = None) -> list[tuple[str, float]]:
        if self.embedder is None:
            return []
        self.graph.embed_missing()
        ids, vecs = self.graph.vectors()
        if not ids:
            return []
        q = self.embedder.embed([query])[0]
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        nonzero = [(i, x) for i, x in enumerate(q) if x]  # a hashed query is sparse: only its dims matter
        wanted = set(types or [])
        node_types = self._bm25_index()["types"] if wanted else {}
        scored = []
        for nid, v in zip(ids, vecs):
            if wanted and node_types.get(nid) not in wanted:
                continue
            if len(v) != len(q):
                continue
            dot = sum(x * v[i] for i, x in nonzero)
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            scored.append((nid, dot / (qn * vn)))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [s for s in scored[:k] if s[1] > 0 and s[1] >= self.min_similarity]

    # -- fusion ------------------------------------------------------------------------------------------
    def hybrid(self, query: str, k: int = 10, types: Iterable[str] | None = None, *, rrf_k: int = 60
               ) -> list[dict[str, Any]]:
        types = list(types or [])
        lists = [self.bm25(query, k * 3, types), self.vector(query, k * 3, types)]
        fused: dict[str, float] = defaultdict(float)
        via: dict[str, set[str]] = defaultdict(set)
        for name, ranking in zip(("bm25", "vector"), lists):
            for rank, (nid, _) in enumerate(ranking):
                fused[nid] += 1.0 / (rrf_k + rank + 1)
                via[nid].add(name)
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        hits = []
        for nid, score in top:
            node = self.graph.node(nid)
            if node:
                hits.append(hit(node, score, "+".join(sorted(via[nid]))))
        return hits


def hit(node: dict[str, Any], score: float, via: str) -> dict[str, Any]:
    return {"id": node["id"], "type": node["type"], "name": node["name"], "text": node.get("text") or "",
            "source": node.get("source"), "score": round(float(score), 6), "via": via}


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            fused[item] += 1.0 / (k + rank + 1)
    return [i for i, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))]
