"""Search through the host: a persona's records as passages in a Retriever (``neurograd.retrieval/1``).

Pygmalion's own search is lexical (``Selfhood``), or lexical and an embedder's cosine computed on the spot. At
scale the host searches instead: Neuronium (or any object with the family's Retriever methods — ``index``,
``search``, ``forget``, see the repository's ``contracts/README.md``) keeps the records as passages under a
namespace of Pygmalion's, apart from its own data, with their vectors computed once. Pygmalion never imports it:
the host hands a retriever over, and ``Index`` binds it to one namespace.

**One passage per record.** Its ``owner`` is the persona, its ``id`` the record's id, its ``group`` who the
record was shared with (``Persona.group_of``: the linked personas, sorted and comma-joined; empty for the
persona's own), its ``at`` when the record began, its ``text`` what the record is found by (``memory_text``).

**The host filters, Pygmalion checks.** A search names the persona, the groups its scope keeps
(``Persona.groups``) and the moment (only records that began before it); the host applies these filters before
it ranks, so the top hits are the scope's own. Pygmalion still takes from the answer only the records of the
scope as of the date, and counts what it had to drop (``Selfhood.foreign``): what one user shared never reaches
another, even through a host that ignores a filter.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

from ._time import When, parse_time
from .persona import Event, Persona, memory_text

RETRIEVAL_FORMAT = "neurograd.retrieval/1"
NAMESPACE = "pygmalion"


def passage_time(moment: When) -> str:
    """A moment as a passage's ``at``: naive UTC with microseconds, so that text order is time order."""
    return parse_time(moment).isoformat(timespec="microseconds")


def passage(persona: Persona, event: Event, group: str | None = None) -> dict[str, Any]:
    """The passage (``neurograd.retrieval/1``) of one of a persona's records; ``group``, when the caller knows it
    already, saves reading it from the persona's relations (``Persona.group_of``)."""
    return {"format": RETRIEVAL_FORMAT, "id": event.id, "owner": persona.id,
            "group": persona.group_of(event) if group is None else group, "at": passage_time(event.begins),
            "text": memory_text(event), "kind": event.kind}


def passages(persona: Persona, events: Iterable[Event] | None = None, *, group: str | None = None
             ) -> list[dict[str, Any]]:
    """The passages of a persona's records (all of them, or the ``events`` given)."""
    return [passage(persona, e, group) for e in (persona.events if events is None else events)]


class Index:
    """A host's Retriever bound to one namespace: what ``Store`` writes to and ``Selfhood`` searches."""

    def __init__(self, retriever: Any, namespace: str = NAMESPACE) -> None:
        missing = [m for m in ("index", "search", "forget") if not callable(getattr(retriever, m, None))]
        if missing:
            raise TypeError(f"a retriever has index, search and forget; this one lacks {', '.join(missing)}")
        if not str(namespace).strip():
            raise ValueError("a namespace has a name")
        self.retriever = retriever
        self.namespace = str(namespace)

    def add(self, persona: Persona, events: Iterable[Event], *, group: str | None = None) -> int:
        items = passages(persona, events, group=group)
        return int(self.retriever.index(self.namespace, items) or 0) if items else 0

    def search(self, query: str, *, owner: str, k: int, groups: list[str] | None = None,
               before: datetime | None = None) -> list[dict[str, Any]]:
        """The host's hits, best first: ``[{"id", "score"}]``."""
        hits = self.retriever.search(self.namespace, query, owner=owner, k=int(k), groups=groups,
                                     before=passage_time(before) if before is not None else None)
        out = []
        for h in hits or []:
            if not isinstance(h, dict) or "id" not in h:
                raise ValueError(f"a retriever's hit is {{'id', 'score'}}, not {h!r}")
            out.append({"id": str(h["id"]), "score": float(h.get("score") or 0.0)})
        return out

    def forget(self, owner: str, ids: Iterable[str] | None = None) -> int:
        chosen = None if ids is None else sorted(set(ids))
        if chosen == []:
            return 0
        return int(self.retriever.forget(self.namespace, owner=owner, ids=chosen) or 0)


__all__ = ["RETRIEVAL_FORMAT", "NAMESPACE", "Index", "passage", "passages", "passage_time"]
