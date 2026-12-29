"""Brings a workflow of n8n over: its file in, the steps of a process here out, with an honest word on each node (NG-1703).

``bring(data)`` reads what n8n exports (a file, a piece copied from its board, a template), puts what goes round into groups,
and lays every node out as steps that work as it did there. What it gives is the plan of a graph, like one that a person
writes (docs/BY-HAND.md), and a report: which nodes work as they are, which need a service to be connected, which are left
to be finished by hand and why. Nothing is left out in silence, and nothing of the file is run.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from . import minds, nodes, request  # noqa: F401  (they say what each kind of node becomes)
from .canvas import Canvas, NotThis, is_workflow, read
from .lay import CONNECT, FINISH, LEFT_OUT, READY, Book, Needed, Told, beginnings, lay, only

__all__ = ["CONNECT", "FINISH", "LEFT_OUT", "READY", "Brought", "NotThis", "bring", "is_workflow"]


@dataclass
class Brought:
    """A workflow that was brought over."""

    name: str
    plan: dict[str, Any]
    nodes: list[Told] = field(default_factory=list)
    needs: list[Needed] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # of the workflow as a whole

    def count(self) -> dict[str, int]:
        found = Counter(t.state for t in self.nodes)
        return {s: found[s] for s in (READY, CONNECT, FINISH, LEFT_OUT) if found[s]}

    @property
    def done(self) -> bool:
        """Whether nothing is left to be finished by hand."""
        return not any(t.state == FINISH for t in self.nodes)

    def line(self) -> str:
        """What became of its nodes, in one line."""
        n, words = self.count(), {READY: "ready", CONNECT: "to connect", FINISH: "to finish by hand", LEFT_OUT: "left out"}
        return f"{len(self.nodes)} node{'' if len(self.nodes) == 1 else 's'}: " + ", ".join(f"{n[s]} {words[s]}" for s in n)

    def report(self, connected: Iterable[str] = ()) -> str:
        """What is to be known of it, what is left to do first. ``connected``: the names that are in the settings already."""
        def of(state: str) -> list[Told]:
            return [t for t in self.nodes if t.state == state]
        there, out = set(connected), [f"brought over from n8n: {self.line()}"]
        for title, said in (
                ("to finish by hand", [f"{t.node} ({t.type}): {'; '.join(t.why)}" for t in of(FINISH)]),
                ("to connect", [n.line() + (" (it is in your settings)" if n.name in there else "") for n in self.needs]),
                ("works, but not quite as there", [f"{t.node}: {'; '.join(t.why)}" for t in [*of(READY), *of(CONNECT)] if t.why]),
                ("left out", [f"{t.node}: {'; '.join(t.why)}" for t in of(LEFT_OUT)]),
                ("of the whole", self.notes)):
            out += [f"  {title}:", *(f"    {line}" for line in said)] if said else []
        return "\n".join(out)

    def to_dict(self, *, plan: bool = True) -> dict[str, Any]:
        return {"name": self.name, **({"plan": self.plan} if plan else {}), "count": self.count(),
                "nodes": [t.to_dict() for t in self.nodes], "needs": [n.to_dict() for n in self.needs], "notes": self.notes}


def bring(data: Any) -> Brought:
    """The process that a workflow is here. Raises ``NotThis`` when the file holds none."""
    board = read(data)
    book = Book(board)
    if _is_bare(board):
        book.notes.append("the file holds none of the settings of its nodes: a template that is sold is shown like this")
    first, own = beginnings(board)
    if not first:  # nothing says what begins it: it is begun by hand, where nothing leads to
        first = [n for n in board.nodes if not board.into(n) and n not in _plugged(board)]
    plan = lay(only(board, board.reach(first)), book, one_end=False)
    if board.notes:
        plan["notes"] = board.notes
    if said := minds.models(board):
        book.notes.append(said)
    for n in board.nodes.values():
        if n.name not in book.told and n.name not in _plugged(board):
            book.tell(n, *((FINISH, "it was not laid out: what calls it could not be") if n.name in own else
                           (LEFT_OUT, "nothing leads to it, so it is never run there either")))
    for name in _plugged(board):
        _tell_part(name, board, book, set())
    return Brought(board.name, plan, [book.told[n] for n in board.nodes if n in book.told], list(book.needs.values()), book.notes)


def _tell_part(name: str, board: Canvas, book: Book, seen: set[str]) -> str:
    """What became of a node that is a part of others (a model, a memory, a tool), unless its maker said it: it is what they
    are, when they made something of it. The models are those of the settings, so nothing is to be made of one."""
    if name in book.told or name in seen or name not in board.nodes:
        return book.told[name].state if name in book.told else READY
    seen.add(name)
    of = [(root, kind) for root, kinds in board.parts.items() for kind, names in kinds.items() if name in names]
    states = {root: _tell_part(root, board, book, seen) for root, _ in of}
    took = [root for root, kind in of if name in book.used or kind == "languageModel"]
    if any(states[r] in (READY, CONNECT) for r in took):
        book.tell(board.nodes[name])
    elif all(s == LEFT_OUT for s in states.values()):
        book.tell(board.nodes[name], LEFT_OUT, "nothing leads to what it is a part of")
    else:
        root = next(r for r in states if states[r] != LEFT_OUT)
        book.tell(board.nodes[name], FINISH, f"it is a part of {root!r}, which " + (
            "is to be finished" if states[root] == FINISH else "makes no use of it here yet"))
    return book.told[name].state


def _is_bare(board: Canvas) -> bool:
    """Whether a file has the nodes of a workflow without what they do."""
    told = [n for n in board.nodes.values() if n.type not in ("noOp", "manualTrigger", "start")]
    return len(told) > 2 and not any(n.has for n in told)


def _plugged(board: Canvas) -> set[str]:
    """The nodes that are a part of another one."""
    return {m for kinds in board.parts.values() for names in kinds.values() for m in names}
