"""Runs, their raw event traces and the budget a recursion tree shares.

Every run (an agent solving a task, a skill execution, a question to the data graph, a reasoning
call) is a row in ``runs``; everything that happens inside it is an append-only event. Raw traces,
not summaries, are what the learner reads later — summaries swallow the details a diagnosis needs.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .progress import states_of
from .store import Store, loads
from .util import as_text, clip, new_id, now, now_ms

Listener = Callable[[dict[str, Any]], None]


class Events:
    """Append-only event log plus live listeners (the CLI printer, the HTTP stream)."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.listeners: list[Listener] = []
        self._lock = threading.Lock()

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        with self._lock:
            self.listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self.listeners:
                    self.listeners.remove(listener)
        return unsubscribe

    def emit(self, run_id: str | None, type: str, node: str | None = None, **data: Any) -> dict[str, Any]:
        event = {"run_id": run_id, "ts": now_ms(), "type": type, "node": node, "data": data}
        event["id"] = self.store.insert("events", {"run_id": run_id, "ts": event["ts"], "type": type, "node": node,
                                                   "data": data})
        with self._lock:
            listeners = list(self.listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:  # a broken listener never breaks a run
                pass
        return event

    def of_tree(self, root_id: str, *, after: int = 0, limit: int = 5000) -> list[dict[str, Any]]:
        """Events of a run and every run under it, in order, after event id ``after``."""
        rows = self.store.query("SELECT e.* FROM events e JOIN runs r ON r.id = e.run_id WHERE r.root_id=? AND e.id>? "
                                "ORDER BY e.id LIMIT ?", [root_id, int(after), int(limit)])
        for r in rows:
            r["data"] = loads(r["data"], {})
        return rows

    def of_run(self, run_id: str, types: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        rows = self.store.query("SELECT * FROM events WHERE run_id=? ORDER BY id", [run_id])
        out = []
        for r in rows:
            if types and r["type"] not in types:
                continue
            r["data"] = loads(r["data"], {})
            out.append(r)
        return out


class Runs:
    """Run records: one per agent / skill / ask / think execution, linked into a tree."""

    def __init__(self, store: Store, events: Events) -> None:
        self.store = store
        self.events = events

    def start(self, task: str, *, kind: str, parent_id: str | None = None, depth: int = 0,
              task_type: str = "general", skill: str | None = None, harness: dict | None = None,
              arm: str | None = None, run_id: str | None = None, owner: str | None = None,
              lease_until: str | None = None) -> str:
        run_id = run_id or new_id("run")
        root_id = run_id
        if parent_id:
            parent = self.get(parent_id)
            root_id = (parent or {}).get("root_id") or parent_id
        self.store.insert("runs", {
            "id": run_id, "parent_id": parent_id, "root_id": root_id, "kind": kind, "task": task,
            "task_type": task_type, "skill": skill, "status": "running", "harness": harness or {},
            "arm": arm, "depth": depth, "started": now(), "tokens": 0, "calls": 0, "owner": owner,
            "lease_until": lease_until})
        self.events.emit(run_id, "run.start", kind=kind, task=clip(task, 400), depth=depth,
                         parent=parent_id, skill=skill)
        return run_id

    def end(self, run_id: str, status: str, *, output: Any = None, error: str | None = None,
            score: float | None = None) -> None:
        self.store.update("runs", {"id": run_id}, {
            "status": status, "output": as_text(output), "error": error, "score": score, "ended": now()})
        run = self.get(run_id) or {}
        self.events.emit(run_id, "run.end", status=status, error=error, score=score,
                         output=clip(as_text(output), 600), depth=run.get("depth", 0))

    def add_usage(self, run_id: str, tokens: int, calls: int = 1) -> None:
        self.store.execute("UPDATE runs SET tokens=tokens+?, calls=calls+? WHERE id=?",
                           [int(tokens), int(calls), run_id])

    def set(self, run_id: str, **values: Any) -> None:
        self.store.update("runs", {"id": run_id}, values)

    def get(self, run_id: str) -> dict[str, Any] | None:
        row = self.store.one("SELECT * FROM runs WHERE id=?", [run_id])
        if row:
            row["harness"] = loads(row.get("harness"), {})
        return row

    def resolve(self, ref: str) -> dict[str, Any] | None:
        """A run by id, unique id prefix, or ``last`` (the latest task run; learning and asking are not tasks)."""
        if ref in ("last", "latest", "-"):
            return (self.store.one("SELECT * FROM runs WHERE parent_id IS NULL AND kind='agent' "
                                   "ORDER BY started DESC, rowid DESC LIMIT 1")
                    or self.store.one("SELECT * FROM runs WHERE parent_id IS NULL ORDER BY started DESC, rowid DESC "
                                      "LIMIT 1"))
        run = self.get(ref)
        if run:
            return run
        rows = self.store.query("SELECT * FROM runs WHERE id LIKE ? LIMIT 2", [ref + "%"])
        return rows[0] if len(rows) == 1 else None

    def children(self, run_id: str) -> list[dict[str, Any]]:
        return self.store.query("SELECT * FROM runs WHERE parent_id=? ORDER BY started, rowid", [run_id])

    def list(self, limit: int = 20, *, roots_only: bool = True, kind: str | None = None) -> list[dict[str, Any]]:
        where, params = [], []
        if roots_only:
            where.append("parent_id IS NULL")
        if kind:
            where.append("kind=?")
            params.append(kind)
        sql = "SELECT * FROM runs" + (" WHERE " + " AND ".join(where) if where else "")
        return self.store.query(sql + " ORDER BY started DESC, rowid DESC LIMIT ?", params + [limit])

    def sub(self, run_id: str, node: str | None, item: int = -1) -> dict[str, Any] | None:
        """The sub-run an operation of a run (or an item of the list it goes over) works in: the last one opened since
        the operation began, or was begun once more (``until``); None when it opened none."""
        for ev in self.store.query("SELECT type, data FROM events WHERE run_id=? AND node=? AND type IN ('op.start', "
                                   "'op.iterate', 'child.start') ORDER BY id DESC", [run_id, node]):
            data = loads(ev["data"], {})
            if ev["type"] == "op.start":
                if data.get("resumed"):  # it began before the run stopped
                    continue
                return None
            if int(data.get("item", -1)) == item:
                return self.get(str(data.get("child"))) if ev["type"] == "child.start" else None
        return None

    def last_turn(self, run_id: str) -> tuple[list[dict[str, Any]], set[str], list[dict[str, Any]]]:
        """The last turn of a run's tool loop by its trace: its calls, as the steps of the graph they are (``Op.brief``),
        the ids of those that were answered, and the sub-runs it opened, in order."""
        called, subs = set(), []
        for ev in self.store.query("SELECT type, node, data FROM events WHERE run_id=? AND type IN ('loop.turn', "
                                   "'loop.called', 'child.start') ORDER BY id DESC", [run_id]):
            data = loads(ev["data"], {})
            if ev["type"] == "loop.turn":
                return [o for o in data.get("ops") or [] if isinstance(o, dict)], called, subs
            if ev["type"] == "loop.called":
                called.add(str(ev["node"]))
            elif (found := self.get(str(data.get("child")))) is not None:
                subs.insert(0, found)
        return [], called, subs

    def save_graph(self, run_id: str, graph: dict[str, Any]) -> None:
        self.store.execute("INSERT INTO graphs (run_id, graph) VALUES (?,?) ON CONFLICT(run_id) DO UPDATE SET "
                           "graph=excluded.graph", [run_id, json.dumps(graph, ensure_ascii=False, default=str)])

    def graph(self, run_id: str) -> dict[str, Any] | None:
        """The graph of a run as it ran, with every operation's state; while it runs, as it now is (NG-1501)."""
        row = self.store.one("SELECT g.graph, r.status FROM graphs g LEFT JOIN runs r ON r.id=g.run_id WHERE g.run_id=?",
                             [run_id])
        graph = loads(row["graph"]) if row else None
        if isinstance(graph, dict) and graph.get("status") == "running":  # written as it goes: it has not ended
            live = row["status"] == "running"
            graph["states"] = states_of(self.store, run_id, live=live)
            graph["status"] = "running" if live else "failed"
        return graph

    def save_thoughts(self, run_id: str, node: str | None, graph: dict[str, Any]) -> str:
        tid = new_id("thg")
        self.store.insert("thoughts", {"id": tid, "run_id": run_id, "node": node, "graph": graph})
        return tid

    def thoughts(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.store.query("SELECT * FROM thoughts WHERE run_id=? ORDER BY rowid", [run_id])
        for r in rows:
            r["graph"] = loads(r["graph"], {})
        return rows


class BudgetExceeded(RuntimeError):
    """A run tree used up what it was allowed: the run stops in words, never silently."""


class Unsettled(BudgetExceeded):
    """A call that acts was made, the run stopped before it answered, and nobody said whether it was done: it is not made
    again, and nothing of the graph goes on from it (NG-1501)."""


@dataclass
class Budget:
    """What a whole recursion tree may spend. Sub-agents draw from their root's budget."""

    max_llm_calls: int = 80
    max_ops: int = 60
    max_seconds: float = 900.0
    max_tokens: int = 0  # tokens the tree may use (``harness.max_total_tokens``: a day's limit, NG-1311); 0: no limit
    llm_calls: int = 0
    ops: int = 0
    tokens: int = 0
    started: float = field(default_factory=time.monotonic)
    cancelled: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # set by ``cancel``: what a wait inside a model call (before a retry) wakes on
    stopped: threading.Event = field(default_factory=threading.Event, repr=False)
    # what the person said while the tree ran (``Engine.steer``), in order: {"text"} an addition, {"text", "takes"}
    # the taking back of one the tree had read already. Each tool loop of the tree and its top plan read it at their
    # next boundary, each from where it last read; ``heard`` is what some part read, ``withdrawn`` what was taken
    # back before anything read it (no part ever sees it)
    said: list[dict[str, Any]] = field(default_factory=list)
    heard: set[int] = field(default_factory=set)
    withdrawn: set[int] = field(default_factory=set)
    planned: int = 0  # what was said before the top plan was made: the task it was made for has it
    # the calls a person did not allow anywhere in the tree, in words: the check is told, and nothing is sent back to
    # work over them (a person's no is final, NG-1209)
    refused: list[str] = field(default_factory=list)

    def cancel(self, reason: str = "cancelled by a person") -> None:
        """Stop the whole tree at its next model call or operation, and end a wait before a retry at once."""
        self.cancelled = reason or "cancelled"
        self.stopped.set()

    def say(self, text: str, takes: int | None = None) -> int:
        """Adds what the person said (``takes``: the number of an addition they take back); returns its number."""
        with self._lock:
            self.said.append({"text": text} if takes is None else {"text": text, "takes": takes})
            return len(self.said) - 1

    def news(self, since: int) -> tuple[list[tuple[int, dict[str, Any]]], int]:
        """What was said from number ``since`` on, less what was withdrawn: (number, entry) pairs, and where the
        next reading starts."""
        with self._lock:
            return ([(n, dict(e)) for n, e in enumerate(self.said[since:], since) if n not in self.withdrawn],
                    len(self.said))

    def hear(self, numbers: Any) -> None:
        with self._lock:
            self.heard.update(numbers)

    def withdraw(self, n: int) -> bool:
        """Takes back addition ``n`` before anything read it: True; False when some part of the tree read it
        already (the caller then says it is taken back, ``say(..., takes=n)``) or there is no such addition."""
        with self._lock:
            if n < 0 or n >= len(self.said) or n in self.heard or "takes" in self.said[n]:
                return False
            self.withdrawn.add(n)
            return True

    def additions(self, since: int = 0, *, heard: bool = False) -> list[str]:
        """The additions that stand, from number ``since`` on: neither withdrawn nor taken back; ``heard``: only
        those some part of the tree read."""
        with self._lock:
            taken = {e["takes"] for e in self.said if "takes" in e}
            return [e["text"] for n, e in enumerate(self.said) if n >= since and "takes" not in e
                    and n not in self.withdrawn and n not in taken and (not heard or n in self.heard)]

    def charge_llm(self, tokens: int = 0) -> None:
        with self._lock:
            self.llm_calls += 1
            self.tokens += int(tokens)
            if self.llm_calls > self.max_llm_calls:
                raise BudgetExceeded(f"model-call budget of {self.max_llm_calls} calls used up (max_llm_calls)")
            if self.max_tokens and self.tokens >= self.max_tokens:
                raise BudgetExceeded(f"token budget of {self.max_tokens} tokens used up")
        self.check()

    def add_tokens(self, tokens: int) -> None:
        with self._lock:
            self.tokens += int(tokens)

    def charge_op(self) -> None:
        with self._lock:
            self.ops += 1
            if self.ops > self.max_ops:
                raise BudgetExceeded(f"operation budget of {self.max_ops} operations used up (max_total_ops)")
        self.check()

    def try_op(self) -> bool:
        """Charge one operation if there is room for it; False, charging nothing, when there is none. A caller
        that can still answer without the operation (the tool loop) stops in words instead of failing the run.
        Time and cancellation raise as for any operation."""
        self.check()
        with self._lock:
            if self.ops >= self.max_ops:
                return False
            self.ops += 1
            return True

    def give_back(self, seconds: float) -> None:
        """Time that was not the run's: its caller waited for a person before it could answer a call (NG-1202). The
        time budget goes on from there; calls that waited side by side never give back more than has passed."""
        if seconds > 0:
            with self._lock:
                self.started = min(time.monotonic(), self.started + float(seconds))

    def pause(self, seconds: float) -> None:
        """A wait that is no work of the run's: a step says so, or a service asks for it. A person's stop ends it, and the
        run with it, at once."""
        began = time.monotonic()
        self.stopped.wait(max(0.0, float(seconds)))
        self.give_back(time.monotonic() - began)
        self.check()

    def left(self) -> dict[str, float]:
        """What the tree may still spend: model calls, operations, seconds and tokens."""
        return {"llm_calls": self.max_llm_calls - self.llm_calls, "ops": self.max_ops - self.ops,
                "seconds": self.max_seconds - (time.monotonic() - self.started),
                "tokens": self.max_tokens - self.tokens if self.max_tokens else float("inf")}

    def check(self) -> None:
        """Raises when a person stopped the tree, or its time is used up."""
        if self.cancelled:
            raise BudgetExceeded(self.cancelled)
        if time.monotonic() - self.started > self.max_seconds:
            raise BudgetExceeded(f"time budget of {self.max_seconds:.0f}s used up (max_seconds)")

    def snapshot(self) -> dict[str, Any]:
        return {"llm_calls": self.llm_calls, "ops": self.ops, "tokens": self.tokens,
                "seconds": round(time.monotonic() - self.started, 2)}
