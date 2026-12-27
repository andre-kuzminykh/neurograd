"""What the steps of a plan or a skill have come to, kept as they go, so that a run can go on after its process died
(NG-1501). What ``transcript.py`` is to the tool loop, this is to the runtime (``skills/runtime.py``).

**The plan** (``plans``): a row per run: what the run was asked to do (``how``), what it does now (``at``: a skill, a
plan, the tool loop), the graph as it stands, and the runtime's own counts (``local``). It is written when the run
starts, when the graph starts and each time the graph is built anew.

**The states** (``op_states``): a row per step, and one per item of a step that goes over a list (``item``; -1 is the
step itself): its state, its whole result, its error, its attempts and times. A result is written in the thread that
made it, the moment it is made, not when the steps beside it end. What a sensitive tool returned (what a screen shows)
is kept as every other record of a run keeps it, its status line only (``util.kept``): a continued run reads the
screen again. A step on its way also says which sub-run it started (``child``) and how many of its rounds are over
(``rounds``).

**A step that acts** has a person's leave first, then the record that it starts (``acts``, on the disk before the tool
runs), then the act, then the record of its result. One found started and not finished may have been done or not: a
person is asked (``Agent.unsure``), and nothing is repeated by itself. A step that only reads is made again.

**Going on** (``load``): the runtime starts from the graph and the states read back. A run that ended well keeps none
of this (``clear``): its realized graph is in ``graphs``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from .skills.ir import Op, SkillGraph
from .skills.runtime import OpState
from .store import Store, loads
from .transcript import carry
from .util import as_text, canonical_json, kept, now

if TYPE_CHECKING:  # pragma: no cover
    from .events import Budget
    from .runctx import Ctx

ACTS = ("write", "exec")  # the risks of a tool whose call may change something: never repeated unasked
TABLES = ("plans", "op_states")


@dataclass
class Saved:
    """A graph and what its steps had come to when its run stopped."""

    graph: SkillGraph
    states: dict[str, OpState]
    local: dict[str, Any]
    unsure: list[dict[str, Any]] = field(default_factory=list)  # the rows of what acted and never said how it ended
    hidden: set[str] = field(default_factory=set)  # the steps done whose result was not kept (a sensitive tool's)


class OpLog:
    """The record of one run's steps (see the module's notes)."""

    def __init__(self, store: Store, run_id: str, hide: "Callable[[str | None], bool] | None" = None,
                 budget: "Budget | None" = None, how: dict[str, Any] | None = None,
                 at: dict[str, Any] | None = None) -> None:
        self.store = store
        self.run_id = run_id
        self.hide = hide
        self.budget = budget
        self.how = dict(how or {})
        self.at = dict(at or {})  # what the run does now: {"mode": "skill" | "plan" | "loop" | "graph", …}
        self.saved: Saved | None = None  # what ``load`` read, for the runtime that goes on with it (once)
        self._graph = self._local = ""  # what was written last
        self._rows: dict[str, tuple[Any, ...]] = {}
        self._left: dict[tuple[str, int], dict[str, Any]] = {}  # the rows of the steps on their way, read back

    # -- a run's record ------------------------------------------------------------------------------------------
    @classmethod
    def of(cls, ctx: "Ctx", how: dict[str, Any]) -> "OpLog | None":
        """A new record for this run: kept for a run that records (not an evaluation's, not a shadow run's) while
        ``harness.transcript`` is on, as the tool loop's transcript is."""
        if not ctx.record or ctx.harness.get("_shadow") or not ctx.h("transcript", True):
            return None
        log = cls(ctx.engine.store, ctx.run_id, ctx.tools.sensitive, ctx.budget, how)
        with log.store.transaction():
            for table in TABLES:
                log.store.execute(f"DELETE FROM {table} WHERE run_id=?", [log.run_id])
            log.store.insert("plans", {"run_id": log.run_id, "how": log.how, "at": log.at})
            carry(log.store, log.run_id, ctx.harness)
        return log

    @classmethod
    def load(cls, store: Store, run_id: str, hide: "Callable[[str | None], bool] | None" = None,
             budget: "Budget | None" = None) -> "OpLog | None":
        """The record of a run that stopped; None for one that kept none."""
        row = store.one("SELECT * FROM plans WHERE run_id=?", [run_id])
        if row is None:
            return None
        log = cls(store, run_id, hide, budget, loads(row["how"], {}), loads(row["at"], {}))
        plan = loads(row["graph"])
        if not isinstance(plan, dict):
            return log
        graph = SkillGraph.from_dict(plan)
        graph.more, graph.remaining = bool(plan.get("more")), str(plan.get("remaining") or "")
        saved = Saved(graph, {}, loads(row["local"], {}))
        for r in store.query("SELECT * FROM op_states WHERE run_id=? ORDER BY op, item", [run_id]):
            op, item = str(r["op"]), int(r["item"])
            r["output"] = loads(r["output"])
            log._left[op, item] = r
            if item < 0:
                saved.states[op] = OpState(r["status"], r["output"], r["error"] or "", int(r["attempts"] or 0),
                                           float(r["seconds"] or 0), r["note"] or "")
                if r["hidden"] and r["status"] == "done":
                    saved.hidden.add(op)
            if r["acts"] and r["status"] == "running":
                saved.unsure.append(r)
        log.saved = saved
        return log

    @staticmethod
    def kept(store: Store, run_id: str, *, begun: bool = False) -> bool:
        """Whether a run kept what it needs to go on: what it was asked, or the graph it was given. ``begun``: only one
        whose graph had begun."""
        row = store.one("SELECT how, graph FROM plans WHERE run_id=?", [run_id])
        return row is not None and (bool(row["graph"]) or (
            not begun and "call" in (loads(row["how"], {}) or {})))

    @staticmethod
    def clear(store: Store, root: str) -> None:
        """A run tree ended well: nothing of it goes on from here."""
        with store.transaction():
            for table in TABLES:
                store.execute(f"DELETE FROM {table} WHERE run_id IN (SELECT id FROM runs WHERE root_id=? OR id=?)",
                              [root, root])

    def go(self, mode: str, **at: Any) -> None:
        """What the run does from here (a skill, a plan, the tool loop): the steps of what it did before are not
        its steps any more."""
        self.at = {"mode": mode, **at}
        self._graph = self._local = ""
        self._rows, self._left, self.saved = {}, {}, None
        with self.store.transaction():
            self.store.execute("DELETE FROM op_states WHERE run_id=?", [self.run_id])
            self.store.update("plans", {"run_id": self.run_id}, {"at": self.at, "graph": None, "local": None})

    # -- the graph and its steps ---------------------------------------------------------------------------------
    def save(self, g: SkillGraph, states: dict[str, OpState], local: dict[str, Any]) -> None:
        """Makes the record the graph, the states and the counts given, in one transaction; what did not change is
        not written. A step on its way is written by its own thread (``Step``)."""
        graph, counts = canonical_json(g.to_dict()), json.dumps(local, ensure_ascii=False, default=str)
        rows: dict[str, tuple[Any, ...]] = {}
        for op in g.ops:
            st = states[op.id]
            if st.status != "running":
                rows[op.id] = (st.status, st.error, st.attempts, round(st.seconds, 3), st.note, self._cell(op, st.output))
        changed = {i: r for i, r in rows.items() if self._rows.get(i) != r}
        dropped = [i for i in self._rows if i not in states]
        if graph == self._graph and counts == self._local and not changed and not dropped:
            return
        with self.store.transaction():
            if graph != self._graph or counts != self._local:
                self.store.update("plans", {"run_id": self.run_id}, {"graph": graph, "local": counts})
            for i in dropped:
                self.store.execute("DELETE FROM op_states WHERE run_id=? AND op=?", [self.run_id, i])
            for i, (status, error, attempts, seconds, note, (output, hidden)) in changed.items():
                if status == "pending" and (i, -1) in self._left:
                    continue  # it goes on from what is written of it (its sub-run, its items) once it starts
                if status == "pending":  # it is to be done anew
                    self.store.execute("DELETE FROM op_states WHERE run_id=? AND op=?", [self.run_id, i])
                    self._left = {k: v for k, v in self._left.items() if k[0] != i}
                elif status == "done":
                    self.store.execute("DELETE FROM op_states WHERE run_id=? AND op=? AND item>=0", [self.run_id, i])
                self.store.execute(
                    "INSERT INTO op_states (run_id, op, item, status, output, error, attempts, seconds, note, hidden, acts, "
                    "ended) VALUES (?,?,-1,?,?,?,?,?,?,?,0,?) ON CONFLICT(run_id, op, item) DO UPDATE SET "
                    "status=excluded.status, output=excluded.output, error=excluded.error, attempts=excluded.attempts, "
                    "seconds=excluded.seconds, note=excluded.note, hidden=excluded.hidden, acts=0, ended=excluded.ended",
                    [self.run_id, i, status, output, error, attempts, seconds, note, int(hidden),
                     None if status in ("pending", "dormant") else now()])
        self._graph, self._local = graph, counts
        self._rows = {**{i: r for i, r in self._rows.items() if i in states}, **rows}

    def _cell(self, op: Op, output: Any) -> tuple[str | None, bool]:
        """A result as it is kept, and whether it is only its status line."""
        if output is None:
            return None, False
        if op.kind == "tool" and self.hide is not None and self.hide(op.tool):
            return json.dumps(kept(as_text(output)), ensure_ascii=False), True
        return json.dumps(output, ensure_ascii=False, default=str), False

    def step(self, op: Op, item: int = -1, key: str = "") -> "Step":
        """The record of a step that begins now (or of one item of it), with what a run that stopped left of it."""
        left = self._left.pop((op.id, item), None)
        if left is not None and item >= 0 and left["note"] != key:  # another item stands there now
            left = None
        return Step(self, op, item, key, left)

    def items(self, op: Op, keys: list[str]) -> dict[int, Any]:
        """What the items of a step that were over before its run stopped came to, by their places."""
        done = {}
        for i, key in enumerate(keys):
            left = self._left.get((op.id, i))
            if left is not None and left["status"] == "done" and left["note"] == key and not left["hidden"]:
                done[i] = left["output"]
        return done

    def settled(self, row: dict[str, Any], op: Op, output: Any) -> None:
        """What a person said of a step nobody saw the end of: it was done (``output``), or, with None, it was not."""
        values = {"acts": 0, "status": "running"} if output is None else \
            {"acts": 0, "status": "done", "output": json.dumps(output, ensure_ascii=False), "ended": now()}
        self.store.update("op_states", {k: row[k] for k in ("run_id", "op", "item")}, values)
        row.update(values, **({} if output is None else {"output": output}))

    def moved(self) -> None:
        """A step ended: the continuation a run may be in got somewhere (NG-504)."""
        if self.budget is not None and self.budget.settles:
            root, self.budget.settles = self.budget.settles, ""
            self.store.update("runs", {"id": root}, {"settled": 1})
        if self.budget is not None:
            self.budget.keep(self.store)


class Step:
    """One step on its way, or one item of it."""

    def __init__(self, log: OpLog, op: Op, item: int, key: str, left: dict[str, Any] | None) -> None:
        self.log, self.op, self.item = log, op, item
        left = left or {}
        self.key = {"run_id": log.run_id, "op": op.id, "item": item}
        # (a screen's round was not kept whole: such a step begins from its first)
        self.rounds = 0 if left.get("hidden") else int(left.get("rounds") or 0)
        self.prev = left.get("output") if self.rounds else None
        self._child = str(left.get("child") or "")
        log.store.insert("op_states", {
            **self.key, "status": "running", "note": key, "child": self._child or None, "rounds": self.rounds,
            "output": None if self.prev is None else json.dumps(self.prev, ensure_ascii=False, default=str),
            "started": left.get("started") or now()}, replace=True)

    def _set(self, *, durable: bool = False, **values: Any) -> None:
        with self.log.store.transaction(durable=durable):
            self.log.store.update("op_states", self.key, values)

    def acting(self, tool: Any, args: dict[str, Any]) -> None:
        """It has every leave it needs and is about to run ``tool``: on the disk first, when that may change something."""
        if tool.risk in ACTS or tool.meta.get("how") == "sent":
            self._set(durable=True, acts=1, args=json.dumps(args, ensure_ascii=False, default=str))

    def refused(self) -> None:
        """The tool said it did not work: nothing is unknown of it."""
        self._set(acts=0)

    def round(self, n: int, output: Any) -> None:
        """Round ``n`` of a step that is made several times is over."""
        cell, hidden = self.log._cell(self.op, output)
        self._set(acts=0, rounds=n, output=cell, hidden=int(hidden), child=None)

    def child(self, run_id: str) -> None:
        """The sub-run that does it."""
        self._set(child=run_id)

    def take_child(self) -> str:
        """The sub-run that was doing it when the run stopped, once: another attempt starts another."""
        rid, self._child = self._child, ""
        return rid

    def done(self, output: Any, attempts: int = 1, seconds: float = 0.0) -> None:
        cell, hidden = self.log._cell(self.op, output)
        self._set(status="done", acts=0, output=cell, hidden=int(hidden), attempts=attempts, seconds=round(seconds, 3),
                  ended=now())
        self.log.moved()
