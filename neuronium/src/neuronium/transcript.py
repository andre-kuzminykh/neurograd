"""What a tool loop's model saw and what its calls did, kept so that a run can go on after its process died
(NG-501…504). What a graph has come to (a plan, a skill, a process) is kept by ``progress`` (NG-1501).

**The transcript** (``transcript``): the loop's conversation, one row per message, with nothing cut. The loop writes
it before every request to its model, in one transaction that is on the disk before the request leaves (a
barrier, NG-502): the rows are the messages that request sends. What the model saw is what is written. A
message the loop later shortens (an old tool output elided, the middle summarized) is rewritten, so the rows stay
the conversation the next request sends. What a sensitive tool returned (what a screen shows) is kept as every
other record of a run keeps it, its status line only (``util.kept``): a continued run reads the screen again.
Three things go with a request and are not part of the conversation:
a subscription's reminder for that one request (its text is in the ``hook.reminded`` event), the request that
continues an answer cut off at the output limit, and the request that writes a compaction's summary.

**The calls that act** (``tool_calls``): before a call whose risk is not ``read`` runs, the loop writes that it
started (a barrier), and when it returns, what it returned. A tool that changes something is written as started once it
is allowed and about to be made: while a person thinks over their yes, nothing was done. A call that only reads is not
written: after a crash it is made again.

**Going on after a crash** (``load`` and ``close_tail``): the conversation is read back, and every call of the
model's last turn that has no result gets one, so each ``tool_call`` has its answer (NG-503): the result written
when it finished; what its sub-agent or skill made, whose own run goes on when it had not ended (NG-1501); the call made
again when it only reads; ``TOOL_OUTCOME_UNKNOWN`` when it started and did not finish (it may have changed something);
``TOOL_NOT_STARTED`` when the run stopped before it.

**Who runs it** (``runs.owner``, ``runs.lease_until``): the root run of a tree names its process (``host:pid``)
and the time by which its budget ends. A run still ``running`` whose process on this machine is gone, or, on another
machine, whose lease has passed, is ``interrupted`` (``sweep``); a person, or ``resume.auto`` once, continues it
(``Engine.resume``).
"""
from __future__ import annotations

import json
import os
import socket
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Callable, Iterable

from .models.base import Image, Message, ToolCall
from .store import Store, loads
from .util import canonical_json, kept, now, short_hash

if TYPE_CHECKING:  # pragma: no cover
    from .events import Events

# the private settings of a run that its continuation needs: what "done" means, what a caller granted, the context
# and records given with the task, the permission mode a chat chose, the person's own words; written when it starts
CARRIED = ("_checklist", "_check", "_tools", "_tools_off", "_skills_off", "_sites", "_within", "_model", "_role",
           "_permission_mode", "_records", "_context", "_context_title", "_instructions", "_caller", "_person",
           "_preferences", "_learns", "_request", "_earlier", "_skill_version", "_process", "_bandit")
ASKED = "_asked"  # beside them: what the run was asked for (inputs, a skill, a graph, a mode), to begin it again with
LEASE_MARGIN = 120.0  # seconds past a run's time budget before its lease ends
OUTCOME_UNKNOWN = "TOOL_OUTCOME_UNKNOWN"
NOT_STARTED = "TOOL_NOT_STARTED"


class ResumeRefused(ValueError):
    """The run cannot be continued: it is running, finished, a sub-run, or kept nothing to go on from."""


def owner() -> str:
    """This process, as a run's owner: ``host:pid``."""
    return f"{socket.gethostname()}:{os.getpid()}"


def lease_until(seconds: float) -> str:
    """The time by which a run with a time budget of ``seconds`` has ended, whatever happened to it."""
    end = datetime.now(timezone.utc) + timedelta(seconds=float(seconds) + LEASE_MARGIN)
    return end.replace(microsecond=0).isoformat()


def pid_alive(pid: int) -> bool:
    """Whether a process with this id runs on this machine. Where that cannot be asked safely (Windows: signal 0 would
    end the process), True: the run's lease decides."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # it runs, as another user
        return True
    except OSError:
        return True
    return True


def owner_alive(run: dict[str, Any], *, at: str | None = None) -> bool | None:
    """Whether the process that runs ``run`` may still be running it; None for a run that names no owner (one from
    before version 2). On this machine its process decides: gone, the run is not running; alive, it may be, even
    past its lease (a long call can outlast the budget), until a day past it, when that process id is another
    program's. On another machine, or where a process cannot be asked (Windows), its lease decides."""
    return _verdict(run, at)[0]


def _verdict(run: dict[str, Any], at: str | None = None) -> tuple[bool | None, str]:
    who, lease = str(run.get("owner") or ""), str(run.get("lease_until") or "")
    if not who and not lease:
        return None, ""
    stamp = at or now()
    host, _, pid = who.rpartition(":")
    if host == socket.gethostname() and sys.platform != "win32":
        try:
            alive = pid_alive(int(pid))
        except ValueError:
            alive = True
        if not alive:
            return False, "its process ended while it ran"
        if lease and lease < _days_before(stamp, 1):
            return False, "its lease ended a day ago and its process id is another program's"
        return True, ""
    if lease and lease < stamp:
        return False, "its lease ended while it ran"
    return True, ""


def _days_before(stamp: str, days: int) -> str:
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return stamp
    return (moment - timedelta(days=days)).replace(microsecond=0).isoformat()


def _row(m: Message, hide: "Callable[[str | None], bool] | None" = None
         ) -> tuple[str, str, str | None, str | None, str | None, str | None]:
    calls = json.dumps([{"id": c.id, "name": c.name, "arguments": c.arguments} for c in m.tool_calls],
                       ensure_ascii=False, default=str) if m.tool_calls else None
    content = m.content or ""
    if hide is not None and m.role == "tool" and hide(m.name):
        content = kept(content)
    # NG-905: the pictures as the model saw them, so a continued run shows them again
    images = json.dumps([{"media_type": i.media_type, "data": i.data, "name": i.name, "width": i.width,
                          "height": i.height} for i in m.images]) if m.images else None
    return m.role, content, calls, m.tool_call_id, m.name, images


def message_of(row: dict[str, Any]) -> Message:
    calls = [ToolCall(str(c.get("id") or ""), str(c.get("name") or ""),
                      c.get("arguments") if isinstance(c.get("arguments"), dict) else {})
             for c in loads(row.get("tool_calls"), []) or [] if isinstance(c, dict)]
    images = [Image(str(i.get("media_type") or ""), str(i.get("data") or ""), str(i.get("name") or ""),
                    int(i.get("width") or 0), int(i.get("height") or 0))
              for i in loads(row.get("images"), []) or [] if isinstance(i, dict)]
    return Message(str(row["role"]), row.get("content") or "", tool_calls=calls,
                   tool_call_id=row.get("tool_call_id"), name=row.get("name"), images=images)


def as_dicts(messages: Iterable[Message]) -> list[dict[str, Any]]:
    """Messages as plain data, for comparing what was sent with what was written."""
    return [{"role": r, "content": c, "tool_calls": loads(t, None), "tool_call_id": i, "name": n,
             **({"images": loads(p, None)} if p else {})}
            for r, c, t, i, n, p in (_row(m) for m in messages)]


def unanswered(messages: list[Message]) -> list[str]:
    """The ids of the calls in ``messages`` that have no tool message answering them ([] for a sound conversation:
    the check a provider makes of the pairs of ``tool_call`` and ``tool``)."""
    open_: list[str] = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            if open_:
                return open_
            open_ = [c.id for c in m.tool_calls]
        elif m.role == "tool" and m.tool_call_id in open_:
            open_.remove(m.tool_call_id)
        elif open_:
            return open_
    return open_


@dataclass
class Transcript:
    """The transcript of one run's tool loop, and its calls that act (see the module's notes)."""

    store: Store
    run_id: str
    hide: "Callable[[str | None], bool] | None" = None  # a sensitive tool's name: its output is kept as its status
    rows: list[str] = field(default_factory=list)  # the hash of each row written, by its place
    resumed: bool = False  # the loop goes on from rows read back (``load``)
    settled: bool = False  # a continued run has done one whole turn since (``settle``)
    turn: tuple[int, dict[int, int]] = (-1, {})  # the place of the message whose calls run now, and each call's index

    def sync(self, messages: list[Message]) -> int:
        """Makes the rows the conversation ``messages`` is, in one durable transaction: writes the rows that changed
        or are new, removes those past its end. Returns how many rows it wrote or removed."""
        rows = [_row(m, self.hide) for m in messages]
        hashes = [short_hash(canonical_json(r), 24) for r in rows]
        changed = [i for i, h in enumerate(hashes) if i >= len(self.rows) or self.rows[i] != h]
        extra = len(self.rows) - len(rows)
        if not changed and extra <= 0:
            return 0
        with self.store.transaction(durable=True):
            for i in changed:
                self.store.execute("INSERT OR REPLACE INTO transcript (run_id, seq, role, content, tool_calls, "
                                   "tool_call_id, name, images) VALUES (?,?,?,?,?,?,?,?)", [self.run_id, i, *rows[i]])
            if extra > 0:
                self.store.execute("DELETE FROM transcript WHERE run_id=? AND seq>=?", [self.run_id, len(rows)])
        self.rows = hashes
        return len(changed) + max(0, extra)

    def acting(self, seq: int, calls: list[ToolCall]) -> None:
        """The calls of the message at ``seq`` are about to run."""
        self.turn = (seq, {id(c): n for n, c in enumerate(calls)})

    def _key(self, call: ToolCall) -> tuple[int, int] | None:
        seq, index = self.turn
        n = index.get(id(call))
        return None if seq < 0 or n is None else (seq, n)

    def started(self, call: ToolCall, risk: str, args: dict[str, Any] | None = None) -> None:
        """Writes, on the disk before the call runs, that a call which acts is starting."""
        key = self._key(call)
        if key is None:
            return
        with self.store.transaction(durable=True):
            self.store.execute("INSERT OR REPLACE INTO tool_calls (run_id, seq, n, call_id, tool, risk, args, status, "
                               "started) VALUES (?,?,?,?,?,?,?,?,?)",
                               [self.run_id, *key, call.id, call.name, risk,
                                json.dumps(call.arguments if args is None else args, ensure_ascii=False, default=str),
                                "started", now()])

    def finished(self, call: ToolCall, text: str, ok: bool, risk: str = "", args: dict[str, Any] | None = None) -> None:
        """Writes what a call that acts returned (a sensitive tool's: its status line); one that was refused before it was
        made (a person's no) has no word that it started, and its answer is kept all the same."""
        key = self._key(call)
        if key is None:
            return
        if self.hide is not None and self.hide(call.name):
            text = kept(text)
        self.store.execute("INSERT INTO tool_calls (run_id, seq, n, call_id, tool, risk, args, status, result, ok, ended) "
                           "VALUES (?,?,?,?,?,?,?,'finished',?,?,?) ON CONFLICT(run_id, seq, n) DO UPDATE SET "
                           "status='finished', result=excluded.result, ok=excluded.ok, ended=excluded.ended",
                           [self.run_id, *key, call.id, call.name, risk,
                            json.dumps(call.arguments if args is None else args, ensure_ascii=False, default=str), text,
                            int(bool(ok)), now()])

    def calls_at(self, seq: int) -> dict[int, dict[str, Any]]:
        """The calls that act of the message at ``seq``, by their index in it."""
        rows = self.store.query("SELECT * FROM tool_calls WHERE run_id=? AND seq=?", [self.run_id, seq])
        return {int(r["n"]): r for r in rows}

    def settle(self, runs: Any) -> None:
        """A continued run did one whole turn: a crash after this one is not the continuation's own (NG-504)."""
        if self.resumed and not self.settled:
            self.settled = True
            runs.set(self.run_id, settled=1)

    def carry(self, harness: dict[str, Any]) -> None:
        """Keeps the private settings a continuation needs, with the run (``carry``)."""
        carry(self.store, self.run_id, harness)

    @classmethod
    def load(cls, store: Store, run_id: str, hide: "Callable[[str | None], bool] | None" = None
             ) -> tuple["Transcript", list[Message]]:
        """The transcript of a run, and its conversation as the loop goes on with it."""
        rows = store.query("SELECT * FROM transcript WHERE run_id=? ORDER BY seq", [run_id])
        messages = [message_of(r) for r in rows]
        t = cls(store, run_id, hide=hide, resumed=True)
        t.rows = [short_hash(canonical_json(_row(m, hide)), 24) for m in messages]
        return t, messages


def carry(store: Store, run_id: str, harness: dict[str, Any], asked: dict[str, Any] | None = None) -> None:
    """Keeps with a run the private settings a continuation needs (``CARRIED``) and what it was asked for (``ASKED``).
    An empty list is kept where it says something: no tool granted, no site allowed."""
    row = store.one("SELECT carried FROM runs WHERE id=?", [run_id]) or {}
    keep = {k: v for k, v in (loads(row.get("carried"), {}) or {}).items() if k == ASKED}
    keep.update({k: harness[k] for k in CARRIED if harness.get(k) not in (None, "", [], {})
                 or (k in ("_tools", "_sites") and harness.get(k) == [])})
    if asked is not None:
        keep[ASKED] = {k: v for k, v in asked.items() if v not in (None, "", {})}
    store.update("runs", {"id": run_id}, {"carried": keep})


def tail_calls(messages: list[Message]) -> tuple[int, list[tuple[int, ToolCall]]]:
    """The place of the last message whose calls have no answer, and those calls with their index in it ((-1, [])
    when every call has its answer)."""
    for seq in range(len(messages) - 1, -1, -1):
        m = messages[seq]
        if m.role == "assistant" and m.tool_calls:
            answered = {x.tool_call_id for x in messages[seq + 1:] if x.role == "tool"}
            missing = [(n, c) for n, c in enumerate(m.tool_calls) if c.id not in answered]
            return (seq, missing) if missing else (-1, [])
        if m.role != "tool":
            return -1, []
    return -1, []


def sweep(store: Store, events: "Events", live: Iterable[str] = ()) -> list[str]:
    """Marks ``interrupted`` every run tree still ``running`` whose owner is gone or whose lease has passed (a run of
    this process, in ``live``, is not touched); returns the root runs it marked. A run that names no owner (one
    from before version 2) is left as it is: nothing says whether it still runs."""
    live = set(live)
    marked = []
    stamp = now()
    for run in store.query("SELECT * FROM runs WHERE status='running' AND parent_id IS NULL"):
        alive, why = _verdict(run, stamp)
        if run["id"] in live or alive is not False:
            continue
        store.execute("UPDATE runs SET status='interrupted', error=?, ended=? WHERE root_id=? AND status='running'",
                      [f"interrupted: {why}", stamp, run["id"]])
        store.execute("UPDATE approvals SET status='withdrawn' WHERE status='pending' AND run_id IN "
                      "(SELECT id FROM runs WHERE root_id=?)", [run["id"]])
        events.emit(run["id"], "run.interrupted", owner=run.get("owner"), reason=why,
                    resumes=int(run.get("resumes") or 0), settled=bool(run.get("settled")))
        marked.append(run["id"])
    return marked
