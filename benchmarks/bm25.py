"""The baseline every retrieval number here is compared with: Okapi BM25 over an inverted index.

It uses Neuronium's own tokenizer and stemmer, so a difference from Neuronium's retrieval comes from what
Neuronium adds (the entity graph, the walk, fusion), not from how words are split.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from typing import Sequence

from neuronium.util import stems


class BM25:
    def __init__(self, docs: Sequence[str], *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for i, doc in enumerate(docs):
            terms = stems(doc)
            self.lengths.append(len(terms))
            for term, n in Counter(terms).items():
                self.postings[term].append((i, n))
        self.n = len(self.lengths)
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 1.0

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for term in set(stems(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = math.log(1 + (self.n - len(plist) + 0.5) / (len(plist) + 0.5))
            for doc, tf in plist:
                dl = self.lengths[doc]
                out[doc] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return out

    def top(self, query: str, k: int = 10) -> list[int]:
        """Indexes of the ``k`` best documents, best first (ties broken by index, so the order is stable)."""
        scores = self.scores(query)
        return [doc for _, doc in heapq.nsmallest(k, ((-s, d) for d, s in scores.items()))]
