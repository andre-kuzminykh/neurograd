"""Runs, their raw event traces and the budget a recursion tree shares.

Every run (an agent solving a task, a skill execution, a question to the data graph, a reasoning
call) is a row in ``runs``; everything that happens inside it is an append-only event. Raw traces,
not summaries, are what the learner reads later — summaries swallow the details a diagnosis needs.
"""
from __future__ import annotations

import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .store import Store, loads
from .util import as_text, clip, new_id, now

Listener = Callable[[dict[str, Any]], None]

INTERRUPTED = "interrupted"
RESTART = "the process executing it stopped (a restart or a crash) before it ended"

_IDENTITY: dict[str, Any] = {}
_EXECUTING: set[str] = set()  # root runs this process executes, across every engine in it
_EXECUTING_LOCK = threading.Lock()


def owner() -> str:
    """Who executes the runs this process starts: ``host:pid:token``. The token is new in every process, because a
    process id alone repeats (a server in a container is often process 1 after every restart)."""
    pid = os.getpid()
    if _IDENTITY.get("pid") != pid:  # the first call, or a forked child
        _IDENTITY.update(pid=pid, value=f"{socket.gethostname()}:{pid}:{uuid.uuid4().hex[:12]}")
    return _IDENTITY["value"]


def _pid_alive(pid: int) -> bool:
    """Whether a process with this id exists on this machine; True when it cannot be told."""
    if pid <= 0:
        return False
    if os.name == "nt":  # os.kill would terminate the process on Windows
        try:
            import ctypes

            kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            code = ctypes.c_ulong()
            kernel.GetExitCodeProcess(handle, ctypes.byref(code))
            kernel.CloseHandle(handle)
            return code.value == 259  # STILL_ACTIVE
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # it exists and belongs to someone else
        return True
    return True


def executor_gone(root_id: str, recorded: str | None) -> str | None:
    """Why nothing executes a ``running`` run tree any more, or None when something may still be executing it.

    A run records its executor (``owner()``) when it starts. Gone means: no executor was recorded (a row from
    before this was kept); this process executes no such tree; the recorded process has ended; or it ran on
    another host. One workspace database is served from one machine, so a run from another host is a run that
    machine left behind (a container replaced by a new one)."""
    with _EXECUTING_LOCK:
        if root_id in _EXECUTING:
            return None
    if not recorded:
        return "no executor was recorded for it"
    me = owner()
    if recorded == me:
        return "this process no longer executes it"
    host, _, rest = recorded.partition(":")
    pid_text, _, token = rest.partition(":")
    if host != me.split(":", 1)[0]:
        return f"it was executed on host {host}"
    try:
        pid = int(pid_text)
    except ValueError:
        return "its executor record is unreadable"
    if pid == os.getpid():
        return "its process id now belongs to this process, which started later"
    return None if _pid_alive(pid) else f"process {pid} has ended"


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
        event = {"run_id": run_id, "ts": now(), "type": type, "node": node, "data": data}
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
              arm: str | None = None, run_id: str | None = None) -> str:
        run_id = run_id or new_id("run")
        root_id = run_id
        if parent_id:
            parent = self.get(parent_id)
            root_id = (parent or {}).get("root_id") or parent_id
        else:
            with _EXECUTING_LOCK:
                _EXECUTING.add(run_id)
        self.store.insert("runs", {
            "id": run_id, "parent_id": parent_id, "root_id": root_id, "kind": kind, "task": task,
            "task_type": task_type, "skill": skill, "status": "running", "harness": harness or {},
            "arm": arm, "depth": depth, "started": now(), "tokens": 0, "calls": 0, "owner": owner()})
        self.events.emit(run_id, "run.start", kind=kind, task=clip(task, 400), depth=depth,
                         parent=parent_id, skill=skill)
        return run_id

    def end(self, run_id: str, status: str, *, output: Any = None, error: str | None = None,
            score: float | None = None) -> None:
        self.store.update("runs", {"id": run_id}, {
            "status": status, "output": as_text(output), "error": error, "score": score, "ended": now()})
        with _EXECUTING_LOCK:
            _EXECUTING.discard(run_id)
        run = self.get(run_id) or {}
        self.events.emit(run_id, "run.end", status=status, error=error, score=score,
                         output=clip(as_text(output), 600), depth=run.get("depth", 0))

    def interrupt_orphans(self, root_id: str | None = None) -> list[str]:
        """End every ``running`` tree that nothing executes any more as ``interrupted``; returns their root ids.

        Each run of such a tree gets a ``run.interrupted`` event (why, the executor it had, its last event before
        the stop) and then its ``run.end``, deepest first, so the root's ``run.end`` is the tree's last event. Its
        pending approvals expire: whoever waited for the answer is gone. With ``root_id``, only that tree is looked
        at. The status moves only from ``running``, so two processes starting at once interrupt a run once."""
        sql = "SELECT * FROM runs WHERE status='running'" + (" AND root_id=?" if root_id else "")
        rows = self.store.query(sql, [root_id] if root_id else [])
        trees: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            trees.setdefault(r.get("root_id") or r["id"], []).append(r)
        done = []
        for root, runs in trees.items():
            head = self.store.one("SELECT status, owner FROM runs WHERE id=?", [root]) or {}
            if head.get("status") == "running":
                why = executor_gone(root, head.get("owner"))
                if why is None:
                    continue
            else:  # the root has ended, so nothing executes the steps it left open
                why = f"its root run ended {head.get('status') or 'without a record'}"
            last = self.store.one("SELECT MAX(e.ts) AS ts FROM events e JOIN runs r ON r.id = e.run_id "
                                  "WHERE r.root_id=?", [root]) or {}
            ended = False
            for run in sorted(runs, key=lambda r: (-(r.get("depth") or 0), r["id"] == root)):
                ended = self._interrupt(run, why, last.get("ts")) or ended
            if ended:
                done.append(root)
        return done

    def _interrupt(self, run: dict[str, Any], why: str, last_event: str | None) -> bool:
        stamp = now()
        cur = self.store.execute("UPDATE runs SET status=?, error=?, ended=? WHERE id=? AND status='running'",
                                 [INTERRUPTED, f"interrupted: {RESTART}", stamp, run["id"]])
        if not cur.rowcount:
            return False  # another process got there first
        self.events.emit(run["id"], "run.interrupted", reason=RESTART, detail=why, executor=run.get("owner"),
                         last_event=last_event, detected=stamp)
        for a in self.store.query("SELECT id, node FROM approvals WHERE run_id=? AND status='pending'", [run["id"]]):
            self.store.update("approvals", {"id": a["id"]}, {"status": "expired"})
            self.events.emit(run["id"], "approval.expired", a.get("node"), id=a["id"], reason=RESTART)
        self.events.emit(run["id"], "run.end", status=INTERRUPTED, error=f"interrupted: {RESTART}", score=None,
                         output="", depth=run.get("depth", 0))
        return True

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

    def save_graph(self, run_id: str, graph: dict[str, Any]) -> None:
        self.store.insert("graphs", {"run_id": run_id, "graph": graph}, replace=True)

    def graph(self, run_id: str) -> dict[str, Any] | None:
        row = self.store.one("SELECT graph FROM graphs WHERE run_id=?", [run_id])
        return loads(row["graph"]) if row else None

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


@dataclass
class Budget:
    """What a whole recursion tree may spend. Sub-agents draw from their root's budget."""

    max_llm_calls: int = 80
    max_ops: int = 60
    max_seconds: float = 900.0
    llm_calls: int = 0
    ops: int = 0
    tokens: int = 0
    started: float = field(default_factory=time.monotonic)
    cancelled: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def cancel(self, reason: str = "cancelled by a person") -> None:
        """Stop the whole tree at its next model call or operation."""
        self.cancelled = reason or "cancelled"

    def charge_llm(self, tokens: int = 0) -> None:
        with self._lock:
            self.llm_calls += 1
            self.tokens += int(tokens)
            if self.llm_calls > self.max_llm_calls:
                raise BudgetExceeded(f"model-call budget of {self.max_llm_calls} calls used up")
        self._check_time()

    def add_tokens(self, tokens: int) -> None:
        with self._lock:
            self.tokens += int(tokens)

    def charge_op(self) -> None:
        with self._lock:
            self.ops += 1
            if self.ops > self.max_ops:
                raise BudgetExceeded(f"operation budget of {self.max_ops} operations used up")
        self._check_time()

    def try_op(self) -> bool:
        """Charge one operation if there is room for it; False, charging nothing, when there is none. A caller
        that can still answer without the operation (the tool loop) stops in words instead of failing the run.
        Time and cancellation raise as for any operation."""
        self._check_time()
        with self._lock:
            if self.ops >= self.max_ops:
                return False
            self.ops += 1
            return True

    def left(self) -> dict[str, float]:
        """What the tree may still spend: model calls, operations and seconds."""
        return {"llm_calls": self.max_llm_calls - self.llm_calls, "ops": self.max_ops - self.ops,
                "seconds": self.max_seconds - (time.monotonic() - self.started)}

    def _check_time(self) -> None:
        if self.cancelled:
            raise BudgetExceeded(self.cancelled)
        if time.monotonic() - self.started > self.max_seconds:
            raise BudgetExceeded(f"time budget of {self.max_seconds:.0f}s used up")

    def snapshot(self) -> dict[str, Any]:
        return {"llm_calls": self.llm_calls, "ops": self.ops, "tokens": self.tokens,
                "seconds": round(time.monotonic() - self.started, 2)}
