"""What a run's graph has come to, written as it goes, so that the run can go on after its process died (NG-1501).

A plan, a skill, a process and a flow file are graphs of operations (``skills/runtime.py``). The tool loop keeps the
conversation its model has (``transcript``); a graph keeps this:

**Its shape** (``graphs.graph``), when it starts and each time it is rebuilt, with what the runtime counts
(``graphs.going``): the parts planned, the repairs left, the edits made, and what runs (``about``: a plan, a skill at a
version, a given graph, and its inputs).

**The state of every operation** (``op_states``), when it changes, in one transaction with the shape it belongs to. What
an operation made is written whole by the thread it ran in, the moment it ends: a step after it reads what it would have
read. An operation that goes over a list has a row for each item that ended (``item``); one that is repeated until it
is right, how many times it was and what the last time made (``iter``).

**A call that acts** is written before it is made (``acting``, on the disk before the tool runs). One that is found so was
made and never answered: nothing says whether it was done, so it is not made again before a person says what of it
(``Agent.unfinished``). A call that only reads is made again.

What a sensitive tool returned (what a screen shows) is kept as every other record of a run keeps it, its status line
only (``util.kept``): a screen is read again.

The rows stay after the run ended: its graph can be read (``states_of``) and, one day, gone back over. ``Engine.forget``
deletes them with the run.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Mapping

from .store import Store, loads
from .util import as_text, clip, kept, now

ITSELF = -1  # the row of an operation itself; from 0 on, the items of the list it goes over
# what a row says that the runtime does not: a call that acts was made and has not returned; the operation ended with an
# error, and what follows from it was not decided yet
ACTING, ERROR = "acting", "error"
REPEATED = ("read", "network", "internal")  # the risks of a call that is simply made again: it changes nothing outside
_Told = tuple[str, str, str, int]  # what a row says of an operation: its status, its error, the note, the attempts


@dataclass
class Had:
    """What a graph had come to when its run stopped: its shape as data, each operation's row, the rows of the items,
    and what the runtime counted. ``afresh``: a person goes on with a run that failed or was cancelled, so what failed
    is tried again; one whose process died goes on as it would have."""

    graph: dict[str, Any]
    rows: dict[str, dict[str, Any]]
    items: dict[str, dict[int, dict[str, Any]]]
    count: dict[str, Any] = field(default_factory=dict)
    edits: list[dict[str, Any]] = field(default_factory=list)
    afresh: bool = False


class Progress:
    """The record one run's graph keeps of itself. With no store it keeps nothing: a run that leaves no records."""

    def __init__(self, store: Store | None = None, run_id: str = "", *,
                 hide: Callable[[str | None], bool] | None = None, about: Mapping[str, Any] | None = None) -> None:
        self.store = store
        self.run_id = run_id
        self.hide = hide  # a sensitive tool's name: its output is kept as its status line
        self.about = dict(about or {})
        self.had: Had | None = None  # what the run had come to, when it goes on (``load``)
        self._what = _json(self.about)
        self._lock = threading.Lock()
        self._begun = False  # the graph was written once: what an earlier graph of the run left is gone
        self._shape = ""  # the shape and the counts as they were written last
        self._rows: dict[str, _Told] = {}  # an operation's state as it was written last
        self._acting: set[tuple[str, int]] = set()  # the calls that act, made and not returned
        self._settled = True  # a continued run has ended an operation since (``Engine.recover``)

    # -- as the graph runs ----------------------------------------------------------------------------------------
    def save(self, graph: Any, states: Mapping[str, Any], count: Mapping[str, Any], edits: list[Any], *,
             anew: Collection[str] = (), leave: Collection[str] = ()) -> None:
        """What changed since it was written last, in one transaction: the shape and the counts, and the operations'
        states (what they made is written as they end, ``ended``). The first time, what an earlier graph of the same run
        came to goes (a skill that failed, before the plan). ``anew``: the operations that begin now from their start;
        ``leave``: the ones a stop cut short, which stay as they were written: under way."""
        if self.store is None:
            return
        shape = _json({"graph": graph.to_dict(), "states": {}, "edits": edits, "status": "running", "error": "",
                       "output": ""})
        going = f'{{"about": {self._what}, "count": {_json(dict(count))}}}'
        hidden = self._hidden(graph)
        rows = {i: (s.status, _text(kept(s.error) if i in hidden else s.error), s.note, s.attempts)
                for i, s in states.items() if i not in leave}
        with self._lock:
            changed = {i: r for i, r in rows.items() if self._rows.get(i) != r}
            gone = [i for i in self._rows if i not in states]
            if shape + going == self._shape and not changed and not gone:
                return
            with self.store.transaction():
                if not self._begun:
                    self.store.execute("DELETE FROM op_states WHERE run_id=?", [self.run_id])
                if shape + going != self._shape:
                    self.store.execute("INSERT INTO graphs (run_id, graph, going) VALUES (?,?,?) ON CONFLICT(run_id) DO "
                                       "UPDATE SET graph=excluded.graph, going=excluded.going",
                                       [self.run_id, shape, going])
                for i, (status, error, note, attempts) in changed.items():
                    more: dict[str, Any] = {"started": now()} if status == "running" else {}
                    if status == "running" and i in anew and attempts:  # it ran before: what that came to goes
                        self.store.execute("DELETE FROM op_states WHERE run_id=? AND op=? AND item<>?",
                                           [self.run_id, i, ITSELF])
                        more.update(output=None, about=None, iter=0)
                    if status == "done" and self._rows.get(i, ("",))[0] != "done":  # another did it in its place
                        more.update(output=_json(kept(as_text(states[i].output)) if i in hidden else states[i].output))
                    self._write(i, ITSELF, status=status, error=error, note=note, attempts=attempts,
                                seconds=round(states[i].seconds, 3), **more)
                for i in gone:
                    self.store.execute("DELETE FROM op_states WHERE run_id=? AND op=?", [self.run_id, i])
            self._begun, self._shape = True, shape + going
            self._rows = {**{i: r for i, r in self._rows.items() if i not in gone}, **rows}

    def acting(self, op: Any, item: int, tool: str = "") -> None:
        """A call that acts is about to be made: written on the disk before it is."""
        if self.store is None:
            return
        with self._lock:
            self._acting.add((op.id, item))
            with self.store.transaction(durable=True):
                self._write(op.id, item, status=ACTING, started=now())

    def returned(self, op: Any, item: int) -> None:
        """The call that acted came back with an error, and the operation is tried again: its outcome is known."""
        if self.store is None or (op.id, item) not in self._acting:
            return
        with self._lock:
            self._acting.discard((op.id, item))
            self._write(op.id, item, status="running")

    def ended(self, op: Any, item: int = ITSELF, *, output: Any = None, error: str | None = None, attempts: int = 0,
              seconds: float = 0.0, about: Mapping[str, Any] | None = None) -> None:
        """An operation, or an item of its list, ended: what it made, whole, or its error (what it had made before stays:
        the last time of one that is repeated). Said by the thread it ran in, before anything goes on from it, and on the
        disk when it cost something: a call that acts, a model's work. ``about``: what is known of its rows beside them
        (``flow.Rows``)."""
        if self.store is None:
            return
        if self._hides(op):
            output, error = kept(as_text(output)), kept(error) if error is not None else None
        status = "done" if error is None else ERROR if item == ITSELF else "failed"
        made = {"output": _json(output), "about": _json(dict(about)) if about else None} if error is None else {}
        with self._lock:
            acted = (op.id, item) in self._acting
            self._acting.discard((op.id, item))
            with self.store.transaction(durable=acted or op.kind not in ("tool", "code")):
                self._write(op.id, item, status=status, error=_text(error or ""), attempts=attempts,
                            seconds=round(seconds, 3), ended=now(), **made)
                if not self._settled:
                    self._settled = True
                    self.store.execute("UPDATE runs SET settled=1 WHERE id=(SELECT root_id FROM runs WHERE id=?)",
                                       [self.run_id])
            if item == ITSELF:
                self._rows[op.id] = (status, _text(error or ""), "", attempts)

    def again(self, op: Any, item: int, times: int, output: Any, about: Mapping[str, Any] | None = None) -> None:
        """An operation that is repeated until it is right was done once more, and is not right yet."""
        if self.store is None:
            return
        with self._lock:
            acted = (op.id, item) in self._acting
            self._acting.discard((op.id, item))
            with self.store.transaction(durable=acted or op.kind not in ("tool", "code")):
                self._write(op.id, item, status="running", iter=times, about=_json(dict(about)) if about else None,
                            output=_json(kept(as_text(output)) if self._hides(op) else output))

    def _hides(self, op: Any) -> bool:
        return self.hide is not None and op.kind == "tool" and bool(self.hide(op.tool))

    def _hidden(self, graph: Any) -> set[str]:
        """The operations whose output is not kept: a sensitive tool's, and one that such a tool stood in for."""
        hidden = {op.id for op in graph.ops if self._hides(op)}
        return hidden | {e.src for e in graph.edges if e.kind == "fallback" and e.dst in hidden}

    def _write(self, op: str, item: int, **values: Any) -> None:
        names = list(values)
        self.store.execute(  # type: ignore[union-attr]
            f"INSERT INTO op_states (run_id, op, item, {', '.join(names)}) VALUES (?,?,?{',?' * len(names)}) "
            f"ON CONFLICT(run_id, op, item) DO UPDATE SET {', '.join(f'{n}=excluded.{n}' for n in names)}",
            [self.run_id, op, item, *values.values()])

    # -- going on ---------------------------------------------------------------------------------------------------
    @classmethod
    def load(cls, store: Store, run_id: str, *, hide: Callable[[str | None], bool] | None = None,
             repeats: Callable[[str], bool] | None = None, afresh: bool = False) -> "Progress | None":
        """What the graph of a run had come to; None when it kept none (it stopped before its graph began, or kept no
        records). ``repeats``: whether a tool's call may simply be made again. A sensitive tool's call that may, and
        whose result a step ahead still needs, counts as not made."""
        row = store.one("SELECT graph, going FROM graphs WHERE run_id=?", [run_id])
        going, realized = loads((row or {}).get("going")), loads((row or {}).get("graph"))
        found = store.query("SELECT * FROM op_states WHERE run_id=?", [run_id])
        if not isinstance(going, dict) or not isinstance(realized, dict) or not found:
            return None
        rows: dict[str, dict[str, Any]] = {}
        items: dict[str, dict[int, dict[str, Any]]] = {}
        for r in found:
            r["output"], r["about"] = loads(r["output"]), loads(r["about"]) or {}
            if int(r["item"]) == ITSELF:
                rows[r["op"]] = r
            else:
                items.setdefault(r["op"], {})[int(r["item"])] = r
        graph = realized.get("graph") if isinstance(realized.get("graph"), dict) else {}
        for op in graph.get("ops") or [] if hide is not None and repeats is not None else []:
            mine = rows.get(str(op.get("id"))) or {}
            read = {str(e.get("dst")) for e in graph.get("edges") or [] if e.get("src") == op.get("id")}
            if op.get("kind") == "tool" and mine.get("status") == "done" and hide(op.get("tool")) \
                    and repeats(str(op.get("tool"))) and any((rows.get(i) or {}).get("status") != "done" for i in read):
                mine.update(status="running", output=None)
                items.pop(str(op.get("id")), None)
        p = cls(store, run_id, hide=hide, about=going.get("about"))
        edits = realized.get("edits")
        p.had = Had(graph, rows, items, dict(going.get("count") or {}), list(edits) if isinstance(edits, list) else [],
                    afresh)
        p._rows = {i: (str(r["status"]), r["error"] or "", r["note"] or "", int(r["attempts"] or 0))
                   for i, r in rows.items()}
        p._begun, p._settled = True, False
        return p


def made_of(store: Store, run_id: str, text: str | None) -> Any:
    """What a run that had ended made, as whoever asked for it would have read it: ``text``, which its row keeps, or the
    value of the operation that this is the text of (a table, a record with its fields)."""
    for r in store.query("SELECT output FROM op_states WHERE run_id=? AND item=? AND status='done' ORDER BY rowid DESC",
                         [run_id, ITSELF]):
        value = loads(r["output"])
        if value is not None and not isinstance(value, str) and as_text(value) == text:
            return value
    return text


def kept_of(store: Store, run_id: str) -> bool:
    """Whether a run's graph can go on: what it had come to is there."""
    return store.one("SELECT 1 AS x FROM graphs g JOIN op_states o ON o.run_id=g.run_id WHERE g.run_id=? AND g.going IS "
                     "NOT NULL LIMIT 1", [run_id]) is not None


def states_of(store: Store, run_id: str, *, live: bool = True) -> dict[str, dict[str, Any]]:
    """The states of a graph that has not ended, as a realized graph has them (``Outcome.realized``). ``live`` False: its
    run stopped, and what was under way did not end."""
    out = {}
    for r in store.query("SELECT * FROM op_states WHERE run_id=? AND item=? ORDER BY rowid", [run_id, ITSELF]):
        status, error = str(r["status"]), r["error"] or ""
        if status in (ACTING, "running"):
            status, error = ("running", error) if live else ("failed", error or "the run stopped while it was under way")
        elif status == ERROR:
            status = "failed"
        out[str(r["op"])] = {"status": status, "output": clip(as_text(loads(r["output"])), 4000), "error": error,
                             "attempts": int(r["attempts"] or 0), "seconds": round(float(r["seconds"] or 0), 3),
                             "note": r["note"] or ""}
    return out


def _json(value: Any) -> str:
    """A value as it is written: a set is a list, what JSON does not know is its text (a whole value, where its keys are
    no names), and a character no file can hold (half of a pair, from a tool that read bytes) is its escape."""
    def plain(v: Any) -> Any:
        return list(v) if isinstance(v, (set, frozenset)) else str(v)
    try:
        text = json.dumps(value, ensure_ascii=False, default=plain)
        return text if _text(text) == text else json.dumps(value, default=plain)
    except (TypeError, ValueError, RecursionError):  # what a step made is never why it fails
        return json.dumps(as_text(value))


def _text(text: str) -> str:
    """A text as a file can hold it."""
    return text.encode("utf-8", "replace").decode("utf-8")
