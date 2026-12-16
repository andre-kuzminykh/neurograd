"""Self: what a persona knows about itself — its records, searched as of a date and cut by Ryzhov's epochs.

The store is the persona's own timeline (``Persona.events``): every record in the third person, with when it
began, the epoch it began in, the kinds of motivation it touches, who knows it (``source``) and the person's own
words (``quote``). ``Selfhood`` searches it two ways:

* ``search(as_of, query)`` — the memories that bear on a question, as working memory: relevance × salience, with
  recency counting half (``Persona.recall``), at most ``k``, only what began before the date; ``epochs`` narrows it
  to epochs of life.
* ``by_epoch(as_of)`` — the life so far, epoch by epoch: for each epoch the persona has lived through, its most
  salient memories. This is the biography the persona-time prompt carries; it does not fade with recency, because
  a life's turning points are remembered for life.

**Relevance.** Without an embedder it is lexical: the stems a query shares with a memory, each weighted by how
rare it is among the persona's memories known as of the date (BM25's inverse document frequency; nothing from after
the date counts), so "the" or a name every record carries tells little and a rare word much. It is the same in every
language and deterministic. With an embedder — any object with ``embed(texts) -> list[vector]`` — it is the larger
of the lexical score and the cosine of the two vectors, a cosine counting only from ``min_similarity`` up (the
embedder's own ``min_similarity`` when it has one, else 0). Unrelated cosines differ between models, so no single
floor fits all; with a floor of 0 any memory may come back, bounded by ``k``. Vectors are computed once per text.

**Through the host.** With a ``retriever`` (``retrieval.Index``: the host's search, Neuronium's or another, bound to
a namespace) the host searches the persona's passages — only its own, in the scope's ``groups``, begun before the
date — and its hits count too. A host's scores order one search and mean nothing beyond it, so a hit's relevance
follows its rank: 1 for the first of *n* hits, falling by 1/*n* a place; the larger of that and the lexical score
is kept, and salience and recency (counting half) weigh it as any other. Only records of this Self as of the date
can come back: a hit that is not one of them is dropped and counted in ``foreign``.

Pygmalion imports no other framework: the host's search reaches it only through the family's Retriever protocol.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Protocol

from ._text import Lexicon, features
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
        self._lexicons: dict[tuple[str, ...], Lexicon] = {}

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

    def lexicon(self, as_of: When | None = None) -> Lexicon:
        """How rare each word is among the memories known as of a date (all of them with no date). Kept while the
        same memories are known."""
        events = self.persona.known(as_of) if as_of is not None else self.persona.events
        key = tuple(e.id for e in events)
        if key not in self._lexicons:
            if len(self._lexicons) > 8:
                self._lexicons.clear()
            self._lexicons[key] = Lexicon(e.terms() for e in events)
        return self._lexicons[key]

    def relevance(self, query: str, event: Event, *, lexicon: Lexicon | None = None) -> float:
        """How much a memory bears on ``query``, in [0, 1]: lexical, its words weighted by ``lexicon`` (by default
        how rare they are among all this Self's memories), or the larger of that and the cosine."""
        lexicon = lexicon if lexicon is not None else self.lexicon()
        lexical = lexicon.similarity(features(query), event.terms())
        if self.embedder is None:
            return lexical
        cos = _cosine(self._vector(query), self._vector(memory_text(event)))
        return max(lexical, cos if cos >= self.min_similarity else 0.0)

    # -- search -------------------------------------------------------------------------------------------------
    def search(self, as_of: When, query: str = "", k: int = 5, *, epochs: Iterable[str] | None = None,
               motivation_boost: float = 0.0) -> list[dict[str, Any]]:
        """The memories that bear on ``query`` as of a date (``Persona.recall`` with this Self's relevance)."""
        if self.embedder is not None and query.strip():
            self._warm([query] + [memory_text(e) for e in self.persona.known(as_of)])
        lexicon = self.lexicon(self.persona.moment(as_of)) if query.strip() else None
        cue = features(query)

        def relevance(q: str, e: Event) -> float:
            if self.embedder is not None:
                return self.relevance(q, e, lexicon=lexicon)
            return lexicon.similarity(cue, e.terms())  # type: ignore[union-attr]
        self.foreign = []
        if self.retriever is not None and query.strip() and k:
            moment = self.persona.moment(as_of)
            found = self.retriever.search(query, owner=self.persona.id, k=max(4 * k, 20), groups=self.groups,
                                          before=moment)
            known = {e.id for e in self.persona.known(moment)}
            self.foreign = [h["id"] for h in found if h["id"] not in known]
            mine = [h["id"] for h in found if h["id"] in known]
            hits = {eid: 1.0 - i / len(mine) for i, eid in reversed(list(enumerate(mine)))}  # a repeat keeps its best

            own = relevance

            def relevance(q: str, e: Event) -> float:
                return max(own(q, e), hits.get(e.id, 0.0))
        return self.persona.recall(as_of, query, k, epochs=epochs, motivation_boost=motivation_boost,
                                   relevance=relevance)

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


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vectors of different lengths ({len(a)} and {len(b)})")
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return 0.0 if not na or not nb else sum(x * y for x, y in zip(a, b)) / (na * nb)
