"""Self: what a persona knows about itself — its records, searched as of a date and cut by Ryzhov's epochs.

The store is the persona's own timeline (``Persona.events``): every record in the third person, with when it
began, the epoch it began in, the kinds of motivation it touches, who knows it (``source``) and the person's own
words (``quote``). ``Selfhood`` searches it two ways:

* ``search(as_of, query)`` — the memories that bear on a question, as working memory: relevance × salience, with
  recency counting half (``Persona.recall``), at most ``k``, only what began before the date; ``epochs`` narrows it
  to epochs of life. ``relevance(as_of, query)`` gives the relevance alone.
* ``by_epoch(as_of)`` — the life so far, epoch by epoch: for each epoch the persona has lived through, its most
  salient memories. This is the biography the persona-time prompt carries; it does not fade with recency, because
  a life's turning points are remembered for life.

**Relevance** is Neuronium's search, ported. Words: Okapi BM25 over the memories known as of the date (nothing from
after it counts), with Neuronium's tokenizer and stemmer (``_text.stems``, a copy the family's integration tests keep
equal to the original) and constants: a rare word tells more than one every memory carries, a word said twice is
more evidence but not twice as much, and a long memory that mentions everything does not beat a short one about the
question. Meaning: with an embedder — any object with ``embed(texts) -> list[vector]`` — the cosines from
``min_similarity`` up (the embedder's own when it has one, else 0) rank the memories too. The rankings are fused by
reciprocal rank (RRF, k = 60), as Neuronium fuses its own; an embedder marked ``offline`` (one that knows words, not
meanings, like Neuronium's hashing embedder) only adds, after BM25's matches, what they missed. Vectors are computed
once per text.

A memory's relevance is then a number in (0, 1] for ``Persona.recall`` to weigh with salience and recency: the
*r*-th memory of the fused order gets the *r*-th BM25 score divided by the best (with words alone, its own score
over the best), and past BM25's matches the last of them falls as 1/*r*. So the scale is the same with or without
vectors and a host, and does not depend on how many memories are asked for.

**Through the host.** With a ``retriever`` (``retrieval.Index``: the host's search, Neuronium's or another, bound to
a namespace) the host searches the persona's passages — only its own, in the scope's ``groups``, begun before the
date, max(4k, 20) of them. Its ranking is the host's own fusion of words and vectors, so it is taken whole, and
Pygmalion's BM25 only adds, after it, what the host did not return: fused with it as an equal, the words counted
twice and pushed down what the host found by meaning (``benchmarks/RESULTS.md``). Only records of this Self as of the
date can come back: a hit that is not one of them is dropped and counted in ``foreign``.

Pygmalion imports no other framework: the host's search reaches it only through the family's Retriever protocol.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Protocol

from ._text import BM25, stems
from ._time import When, years_between
from .persona import Event, Persona, memory_text
from .stages import NUMBERS, RYZHOV_EPOCHS, epoch_at


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Selfhood:
    """A persona's Self: its memories, searched as of a date, cut by epochs. ``embedder`` is optional."""

    def __init__(self, persona: Persona, embedder: Embedder | None = None, *,
                 min_similarity: float | None = None, retriever: Any = None,
                 groups: list[str] | None = None) -> None:
        self.persona = persona
        self.embedder = embedder
        self.retriever = retriever  # a retrieval.Index, or None
        self.groups = None if groups is None else list(groups)
        self.foreign: list[str] = []  # the host's hits in the last search that were not this Self's to show
        floor = min_similarity if min_similarity is not None else getattr(embedder, "min_similarity", 0.0)
        if not 0.0 <= float(floor or 0.0) <= 1.0:
            raise ValueError("min_similarity must be within [0, 1]")
        self.min_similarity = float(floor or 0.0)
        self._vectors: dict[str, list[float]] = {}
        self._indexes: dict[tuple[str, ...], BM25] = {}

    # -- relevance ----------------------------------------------------------------------------------------------
    def _vector(self, text: str) -> list[float]:
        if text not in self._vectors:
            [vec] = self.embedder.embed([text])  # type: ignore[union-attr]
            self._vectors[text] = [float(x) for x in vec]
        return self._vectors[text]

    def _warm(self, texts: Iterable[str]) -> None:
        missing = [t for t in dict.fromkeys(texts) if t not in self._vectors]
        if missing and self.embedder is not None:
            vectors = self.embedder.embed(missing)
            if len(vectors) != len(missing):
                raise ValueError(f"the embedder returned {len(vectors)} vectors for {len(missing)} texts")
            self._vectors.update({t: [float(x) for x in v] for t, v in zip(missing, vectors)})

    def index(self, as_of: When | None = None) -> BM25:
        """BM25 over the memories known as of a date (all of them with no date), in the order ``Persona.known`` gives.
        Kept while the same memories are known."""
        return self._index(self.persona.known(as_of) if as_of is not None else self.persona.events)

    def _index(self, events: list[Event]) -> BM25:
        key = tuple(e.id for e in events)
        if key not in self._indexes:
            if len(self._indexes) > 8:
                self._indexes.clear()
            self._indexes[key] = BM25(e.counted() for e in events)
        return self._indexes[key]

    def relevance(self, as_of: When, query: str, *, k: int = 5) -> dict[str, float]:
        """How much each memory known as of a date bears on ``query``, in (0, 1]; a memory that does not bear on it is
        not listed. BM25's ranking (after the host's, when there is a host) and an embedder's are fused by reciprocal
        rank, and the *r*-th memory of the fused order is given the *r*-th BM25 score over the best (past BM25's
        matches, the last of them falling as 1/*r*). ``k`` is how many memories the search is for: the host is asked for
        max(4k, 20). Sets ``foreign``."""
        self.foreign = []
        moment = self.persona.moment(as_of)
        events = self.persona.known(moment)
        raw = self._index(events).scores(stems(query))
        order = sorted(raw, key=lambda i: (-raw[i], events[i].id))
        best = raw[order[0]] if order else 1.0
        curve = [raw[i] / best for i in order]
        lexical = [events[i].id for i in order]
        rankings = [lexical]
        if self.embedder is not None and query.strip():
            self._warm([query] + [memory_text(e) for e in events])
            q = self._vector(query)
            scored = [(c, e.id) for e in events if (c := _cosine(q, self._vector(memory_text(e)))) > 0
                      and c >= self.min_similarity]
            vector = [eid for _, eid in sorted(scored, key=lambda x: (-x[0], x[1]))]
            if getattr(self.embedder, "offline", False):  # it knows words, not meanings: it only adds what BM25 missed
                found = set(lexical)
                rankings[0] = lexical + [eid for eid in vector if eid not in found]
            else:
                rankings.append(vector)
        if self.retriever is not None and query.strip() and k:
            hits = self.retriever.search(query, owner=self.persona.id, k=max(4 * k, 20), groups=self.groups,
                                         before=moment)
            known = {e.id for e in events}
            self.foreign = [h["id"] for h in hits if h["id"] not in known]
            host = list(dict.fromkeys(h["id"] for h in hits if h["id"] in known))
            # the host's ranking is its own fusion of words and vectors: taken whole, BM25 only adds what it missed
            # (fused with it, the words counted twice: 0.640 of LoCoMo's evidence at 10 against 0.646 for the host)
            taken = set(host)
            rankings[0] = host + [eid for eid in rankings[0] if eid not in taken]
        return {eid: _matched(curve, r) for r, eid in enumerate(_fused(rankings))}

    # -- search -------------------------------------------------------------------------------------------------
    def search(self, as_of: When, query: str = "", k: int = 5, *, epochs: Iterable[str] | None = None,
               motivation_boost: float = 0.0) -> list[dict[str, Any]]:
        """The memories that bear on ``query`` as of a date (``Persona.recall`` with this Self's ``relevance``)."""
        if not query.strip():
            self.foreign = []
            return self.persona.recall(as_of, query, k, epochs=epochs, motivation_boost=motivation_boost)
        found = self.relevance(as_of, query, k=k)
        return self.persona.recall(as_of, query, k, epochs=epochs, motivation_boost=motivation_boost,
                                   relevance=lambda _query, e: found.get(e.id, 0.0))

    def by_epoch(self, as_of: When, k: int = 2) -> list[dict[str, Any]]:
        """The life so far, epoch by epoch: every epoch from I to the current one, with the ages it spans for this
        persona and at most ``k`` of the memories that began in it, the most salient first (then the earlier).
        An epoch with nothing remembered is listed with no memories: an empty stretch is part of the picture.
        Empty for an assistant."""
        if k < 0:
            raise ValueError("k must not be negative")
        p = self.persona
        moment = p.moment(as_of)
        if p.kind != "human":
            return []  # an assistant has no Ryzhov epochs; its life is read by the pyramid
        current = epoch_at(years_between(p.birth, moment), p.starts).number
        lived = RYZHOV_EPOCHS[:NUMBERS.index(current) + 1]
        memories: dict[str, list[Event]] = {e.number: [] for e in lived}
        for ev in p.known(moment):
            memories[p.epoch_of(ev)].append(ev)
        out = []
        for i, ep in enumerate(lived):
            nxt = p.starts[NUMBERS[i + 1]] if i + 1 < len(NUMBERS) else None
            ranked = sorted(memories[ep.number], key=lambda ev: (-ev.salience, ev.begins, ev.id))[:k]
            out.append({**ep.to_dict(), "from_age": p.starts[ep.number], "until_age": nxt,
                        "current": ep.number == current, "remembered": len(memories[ep.number]),
                        "memories": [_brief(ev, moment) for ev in ranked]})
        return out


def _brief(e: Event, moment: Any) -> dict[str, Any]:
    return {"event": e.id, "kind": e.kind, "text": e.text, "when": e.when,
            "until": e.end if e.start is not None and e.ended_before(moment) else None,
            "ongoing": e.start is not None and not e.ended_before(moment), "salience": e.salience,
            "valence": e.valence, "source": e.source, "quote": e.quote, "people": list(e.people)}


RRF_K = 60  # reciprocal rank fusion's constant, as Neuronium fuses its rankings (Cormack et al. 2009)


def _fused(rankings: list[list[str]]) -> list[str]:
    """One order of several rankings by reciprocal rank (each item scores the sum of 1 / (60 + its rank)); one
    ranking is its own order."""
    if len(rankings) == 1:
        return rankings[0]
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            fused[item] = fused.get(item, 0.0) + 1.0 / (RRF_K + rank + 1)
    return [i for i, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))]


def _matched(curve: list[float], rank: int) -> float:
    """The relevance of the memory at ``rank`` of the fused order: BM25's score at that rank over the best, and past
    BM25's matches the last of them falling as 1/rank (1/(rank + 1) when no word matched)."""
    if rank < len(curve):
        return curve[rank]
    return curve[-1] * len(curve) / (rank + 1) if curve else 1.0 / (rank + 1)


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vectors of different lengths ({len(a)} and {len(b)})")
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return 0.0 if not na or not nb else sum(x * y for x, y in zip(a, b)) / (na * nb)
