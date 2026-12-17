"""The local desktop runtime: the part that runs on the person's computer, beside the windows it may touch.

It owns the session, the kill switch and the only path to the desktop's backend. Whatever sends it a command
(Neuronium's adapter in the same process, or a paired one later), it checks every command again on its own:

* the session: it exists, belongs to this tenant, device and work item, has not expired, is not stopped;
* the grant: the session's policy (its ceiling narrowed by the request and the person's yes) allows this operation
  in this application on this element, with these arguments;
* the state: the command names the latest observation of its window, that observation is fresh, the window has
  not changed since (a fresh read of it is compared), the person has not used the computer since, and no earlier
  action's effect is still unknown;
* the person: an action the policy marks asks their yes here, bound to that exact action, and a stop here ends the
  session whatever the other side says.

Then it acts once, observes again and checks the expected effect. An action whose effect is unknown is never
repeated before a fresh observation; nothing promises exactly-once on a screen. Observations live in memory only,
the latest one per window: nothing here writes frames, text or keystrokes to disk.
"""
from __future__ import annotations

import hashlib
import itertools
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from ..util import canonical_json, new_id
from .contract import ACTS, DONE, OPERATIONS, VERSION, Operation, failure, operation
from .policy import DesktopPolicy

STATES = ("DISCONNECTED", "PAIRED", "IDLE", "OBSERVING", "RUNNING", "WAITING_APPROVAL", "PAUSED", "STOPPED", "ERROR")
KEEP_DONE = 256  # the outcomes kept by idempotency key: a command delivered twice is answered, not done twice
Approver = Callable[[dict[str, Any]], Any]
Indicator = Callable[[str, dict[str, Any]], None]


class BackendError(RuntimeError):
    """The desktop did not do what was asked. ``sent``: the input may have reached the system before it failed."""

    def __init__(self, code: str, message: str, *, sent: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.sent = sent


class Backend(Protocol):
    """What a desktop gives the runtime: a fixture desktop, macOS accessibility, Windows UI Automation."""

    name: str

    def windows(self) -> list[dict[str, Any]]: ...  # {id, app, app_name, title, bounds, focused, scale}

    def tree(self, window: str) -> list[dict[str, Any]]: ...  # {ref, role, label, value, bounds, enabled, focused}

    def act(self, op: str, window: str, ref: str | None, args: dict[str, Any]) -> dict[str, Any]: ...

    def human_input_since(self, t: float) -> bool: ...


@dataclass
class Observation:
    id: str
    window: dict[str, Any]
    elements: list[dict[str, Any]]  # each with its observation-local id (e1, e2, …) and the backend's ref
    revision: str
    taken: float

    def get(self, target: Any) -> list[dict[str, Any]]:
        """The elements a target names: an id (``e4``), or ``role:label`` / a label, matched exactly (case folded):
        the deterministic binding of an operation to one element, no model involved."""
        text = str(target or "").strip()
        if not text:
            return []
        by_id = [e for e in self.elements if e["id"] == text]
        if by_id:
            return by_id
        role, _, label = text.partition(":") if ":" in text else ("", "", text)
        label = label.strip().lower()
        return [e for e in self.elements if str(e.get("label") or "").strip().lower() == label
                and (not role or str(e.get("role") or "").lower() == role.strip().lower())]

    def by_ref(self, ref: str | None) -> dict[str, Any] | None:
        return next((e for e in self.elements if e.get("ref") == ref), None)

    def view(self, policy: DesktopPolicy | None = None, query: str = "", limit: int = 150) -> dict[str, Any]:
        """What the other side sees: the elements (refs stay here), each with what the policy says of acting on
        it, the interactive and focused ones first when there are more than ``limit``."""
        words = [w for w in query.lower().split() if w]
        rows = []
        for e in self.elements:
            if words and not any(w in f"{e.get('label') or ''} {e.get('value') or ''}".lower() for w in words):
                continue
            row = {k: e[k] for k in ("id", "role", "label", "value", "bounds", "enabled", "focused") if k in e}
            if policy is not None and policy.actions:
                verdict = policy.decide("desktop.click" if e.get("role") != "textfield" else "desktop.type_text",
                                        app=self.window.get("app"), element=e, args={})
                if verdict.verdict == "deny" and verdict.rule in ("deny.roles", "deny.labels", "element"):
                    row["protected"] = verdict.reason
                elif verdict.verdict == "approve":
                    row["needs_yes"] = verdict.reason
            rows.append(row)
        rows.sort(key=lambda r: (not r.get("focused"), r.get("role") in ("text", "group", "image")))
        shown = rows[:limit]
        order = {e["id"]: i for i, e in enumerate(self.elements)}
        shown.sort(key=lambda r: order[r["id"]])
        return {"id": self.id, "window": self.window.get("id"), "app": self.window.get("app"),
                "app_name": self.window.get("app_name"), "title": self.window.get("title"),
                "bounds": self.window.get("bounds"), "scale": self.window.get("scale", 1.0),
                "revision": self.revision, "elements": shown, "more": len(rows) - len(shown)}


def revision_of(window: dict[str, Any], tree: list[dict[str, Any]]) -> str:
    """A fingerprint of what a window shows: its title, focus and every element's role, label, value, state and
    place. Two reads with the same fingerprint show the same thing."""
    parts = [window.get("title"), window.get("focused"), window.get("modal"),
             [(e.get("ref"), e.get("role"), e.get("label"), e.get("value"), e.get("enabled", True), e.get("focused"),
               e.get("bounds")) for e in tree]]
    return hashlib.sha256(canonical_json(parts).encode("utf-8")).hexdigest()[:16]


@dataclass
class Session:
    id: str
    tenant: str
    device: str
    actor: str
    work: str  # the work item (Neuronium's root run) the session serves: commands of other work are refused
    policy: DesktopPolicy
    opened: float
    expires: float
    state: str = "IDLE"
    acted: int = 0
    recent: list[float] = field(default_factory=list)
    ended: str = ""

    def foreign(self, cmd: dict[str, Any]) -> dict[str, str] | None:
        """Why a command is not this session's to give: another workspace, device or task. Checked first, and
        such a command learns nothing of the session."""
        if str(cmd.get("tenant") or "") != self.tenant or str(cmd.get("device") or "") != self.device:
            return failure("PERMISSION_DENIED", "the command is for another workspace or device")
        if str(cmd.get("work") or "") != self.work:
            return failure("PERMISSION_DENIED", "the session serves another task")
        return None

    def problem(self, now: float, cmd: dict[str, Any], stopped: bool) -> dict[str, str] | None:
        foreign = self.foreign(cmd)
        if foreign:
            return foreign
        if stopped or self.state == "STOPPED":
            return failure("STOPPED", self.ended or "the desktop session was stopped")
        if self.state in ("DISCONNECTED", "ERROR"):
            return failure("DISCONNECTED", self.ended or "the desktop is not reachable")
        if now >= self.expires:
            return failure("PERMISSION_DENIED", "the desktop session has expired: a new one needs the person's yes")
        expires = cmd.get("expires")
        if expires is not None and now > float(expires):
            return failure("PERMISSION_DENIED", "the command expired before it arrived")
        return None

    def room(self, now: float) -> dict[str, str] | None:
        limits = self.policy.limits
        if self.acted >= limits["actions"]:
            return failure("PERMISSION_DENIED", f"the session's {int(limits['actions'])} actions are used up")
        self.recent = [t for t in self.recent if now - t < 60]
        if len(self.recent) >= limits["per_minute"]:
            return failure("PERMISSION_DENIED", f"more than {int(limits['per_minute'])} actions a minute")
        return None

    def to(self, state: str) -> None:
        """Move to ``state``, unless the session ended: a stop is final, whatever a command still running does."""
        if self.state not in ("STOPPED", "DISCONNECTED"):
            self.state = state

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "tenant": self.tenant, "device": self.device, "actor": self.actor, "work": self.work,
                "state": self.state, "opened": self.opened, "expires": self.expires, "acted": self.acted,
                "policy": self.policy.describe(), "ended": self.ended}


class DesktopRuntime:
    def __init__(self, backend: Any, policy: DesktopPolicy, *, device: str = "local", approver: Approver | None = None,
                 indicator: Indicator | None = None, clock: Callable[[], float] = time.time,
                 action_timeout: float = 15.0, stop_file: str | Path | None = None) -> None:
        self.backend = backend
        self.ceiling = policy  # what this computer allows at most, whatever a request says
        self.device = device
        self.approver = approver  # the person's yes or no, asked on this computer; none: every yes is a no
        self.indicator = indicator or (lambda state, info: None)
        self.clock = clock
        self.action_timeout = action_timeout
        self.sessions: dict[str, Session] = {}
        self.latest: dict[str, Observation] = {}  # window id → its latest observation, in memory only
        self.unsettled: dict[str, str] = {}  # window id → why its last action's effect is unknown
        self.stopped = threading.Event()  # the person's stop on this computer: no command runs until reset() here
        # the same stop from any terminal of this computer: the file exists (``neuronium desktop stop``)
        self.stop_file = Path(stop_file) if stop_file else None
        self.done: dict[str, dict[str, Any]] = {}  # idempotency key → the outcome of a command that reached the desktop
        self.lock = threading.Lock()  # one command at a time: never two writers in one window
        self._seq = itertools.count(1)

    # -- the person's controls, on this computer ------------------------------------------------------------------
    def stop(self, reason: str = "stopped by the person on this computer") -> None:
        """The kill switch: every session ends now and nothing more runs; only ``reset`` here lifts it, never a
        command from the other side. A command already acting finishes its one input; nothing follows it."""
        self.stopped.set()
        for s in self.sessions.values():
            if s.state != "STOPPED":
                s.state, s.ended = "STOPPED", reason
        self.indicator("STOPPED", {"reason": reason})

    def reset(self) -> None:
        """Lift a stop (the person's choice here): new sessions may be opened again, each with a new yes. Sessions a
        stop ended stay ended. While the stop file exists, the stop holds."""
        self.stopped.clear()

    def halted(self) -> bool:
        """Whether the person stopped the desktop here: ``stop()``, or the stop file, read before every command."""
        if not self.stopped.is_set() and self.stop_file is not None and self.stop_file.exists():
            self.stop(f"stopped with the stop file {self.stop_file.name} on this computer")
        return self.stopped.is_set()

    def revoke(self, session_id: str, reason: str = "access revoked on this computer") -> None:
        s = self.sessions.get(session_id)
        if s is not None:
            s.state, s.ended = "STOPPED", reason
            self.indicator("STOPPED", {"session": s.id, "reason": reason})

    def disconnected(self, reason: str = "the desktop is not reachable") -> None:
        for s in self.sessions.values():
            if s.state not in ("STOPPED",):
                s.state, s.ended = "DISCONNECTED", reason
        self.latest.clear()
        self.indicator("DISCONNECTED", {"reason": reason})

    # -- sessions -------------------------------------------------------------------------------------------------
    def open(self, request: dict[str, Any]) -> dict[str, Any]:
        """A session for one work item, narrowed to this computer's ceiling and allowed by the person here."""
        if request.get("v") != VERSION:
            return {"ok": False, "error": failure("INVALID_REQUEST", "not a neuronium.desktop/1 request")}
        if self.halted():
            return {"ok": False, "error": failure("STOPPED", "the desktop was stopped on this computer")}
        if str(request.get("device") or "") != self.device:
            return {"ok": False, "error": failure("PERMISSION_DENIED", "the request is for another device")}
        policy = self.ceiling.narrowed(request)
        if not policy.apps:
            return {"ok": False, "error": failure("PERMISSION_DENIED", "no application both sides allow")}
        minutes = policy.limits["session_minutes"]
        ask = {"kind": "desktop", "what": "session", "work": request.get("work"), "task": request.get("task"),
               "apps": policy.describe()["apps"], "actions": sorted(policy.actions), "mode": policy.mode,
               "minutes": minutes,
               "text": f"Let the agent use {', '.join(policy.apps)} on this computer ({policy.mode}; "
                       f"{', '.join(o.split('.')[1] for o in sorted(policy.actions)) or 'looking only'}) for "
                       f"{minutes:g} minutes, for the task: {str(request.get('task') or '')[:200]}"}
        answer = self._ask(ask)
        if answer is not True:
            return {"ok": False, "error": failure("PERMISSION_DENIED", "the person did not allow a desktop session"),
                    "decided": {"by": "person", "device": self.device, "answer": "no", "ts": self.clock()}}
        now = self.clock()
        s = Session(new_id("ds"), str(request.get("tenant") or ""), self.device, str(request.get("actor") or ""),
                    str(request.get("work") or ""), policy, now, now + minutes * 60)
        self.sessions[s.id] = s
        self.indicator("IDLE", {"session": s.id, "apps": list(policy.apps), "expires": s.expires})
        return {"ok": True, "session": s.to_dict(),
                "decided": {"by": "person", "device": self.device, "answer": "yes", "ts": now}}

    def heartbeat(self, session_id: str) -> dict[str, Any]:
        s = self.sessions.get(session_id)
        if s is None:
            return {"ok": False, "error": failure("PERMISSION_DENIED", "no such session")}
        if self.halted() and s.state != "STOPPED":
            s.state, s.ended = "STOPPED", "stopped by the person on this computer"
        return {"ok": True, "session": s.to_dict(), "left": max(0.0, s.expires - self.clock())}

    # -- commands -------------------------------------------------------------------------------------------------
    def handle(self, command: dict[str, Any]) -> dict[str, Any]:
        """One command, checked here again, done at most once, observed after and verified: its outcome."""
        started = self.clock()
        with self.lock:
            out = self._handle(command, started)
        out.setdefault("latency_ms", {})["total"] = round((self.clock() - started) * 1000, 1)
        return out

    def _handle(self, cmd: dict[str, Any], started: float) -> dict[str, Any]:
        op = operation(str(cmd.get("op") or ""))
        if cmd.get("v") != VERSION or op is None:
            return self._end(cmd, "failed", failure("INVALID_REQUEST", f"unknown operation {cmd.get('op')!r}"))
        s = self.sessions.get(str(cmd.get("session") or ""))
        if s is None:
            return self._end(cmd, "failed", failure("PERMISSION_DENIED", "no such desktop session: open one first"))
        foreign = s.foreign(cmd)
        if foreign:  # another workspace, device or task: refused, and told nothing of the session
            return self._end(cmd, "cancelled", foreign)
        if op.name == "desktop.stop":  # always allowed to the session's own side: it can only end things
            reason = str((cmd.get("args") or {}).get("reason") or "stopped by the agent")
            s.state, s.ended = "STOPPED", reason
            self.indicator("STOPPED", {"session": s.id, "reason": reason})
            return self._end(cmd, "executed", None, session=s)
        problem = s.problem(self.clock(), cmd, self.halted())
        if problem:
            return self._end(cmd, "cancelled", problem, session=s)
        args = cmd.get("args") if isinstance(cmd.get("args"), dict) else {}
        missing = [k for k in op.required if args.get(k) in (None, "")]
        if missing:
            return self._end(cmd, "failed", failure("INVALID_REQUEST", f"missing {', '.join(missing)}"), session=s)
        key = str(cmd.get("idempotency") or "")
        if op.kind == "act" and key in self.done:  # delivered twice: answered with what the first one did
            return {**self.done[key], "replayed": True}
        try:
            if op.kind == "read":
                return self._read(op, cmd, args, s)
            out = self._act(op, cmd, args, s, started)
        except BackendError as exc:
            if exc.code == "DISCONNECTED":
                self.disconnected(str(exc))
            return self._end(cmd, "failed", failure(exc.code, str(exc)), session=s)
        if key and _reached(out):
            self.done[key] = out
            while len(self.done) > KEEP_DONE:
                self.done.pop(next(iter(self.done)))
        return out

    def _read(self, op: Operation, cmd: dict[str, Any], args: dict[str, Any], s: Session) -> dict[str, Any]:
        pol = s.policy
        if op.name == "desktop.list_windows":
            windows = [w for w in self.backend.windows() if pol.app_ops(w.get("app"))]
            return self._end(cmd, "executed", None, session=s, windows=[
                {k: w.get(k) for k in ("id", "app", "app_name", "title", "focused")} for w in windows])
        if op.name == "desktop.observe":
            window = self._window(args.get("window"), pol)
            if window is None:
                return self._end(cmd, "failed", failure("TARGET_NOT_FOUND", "no such allowed window (list them "
                                                                           "with desktop_list_windows)"), session=s)
            decision = pol.decide(op.name, app=window.get("app"))
            if not decision.allowed:
                return self._end(cmd, "cancelled", failure(decision.code, decision.reason), session=s)
            s.to("OBSERVING")
            obs = self._observe(window)
            s.to("IDLE")
            view = obs.view(pol, str(args.get("query") or ""), int(pol.limits["elements"]))
            return self._end(cmd, "executed", None, session=s, observation=view)
        obs, found = self._target(args, cmd)
        if found is None:
            return self._end(cmd, "failed", obs, session=s)  # obs holds the failure here
        decision = pol.decide(op.name, app=obs.window.get("app"), element=found, args=args)
        if not decision.allowed:
            return self._end(cmd, "cancelled", failure(decision.code, decision.reason), session=s)
        if op.name == "desktop.show_hint":
            hint = getattr(self.backend, "hint", None)
            if hint is None:
                return self._end(cmd, "failed", failure("INVALID_REQUEST", "this desktop cannot show hints"), session=s)
            hint(obs.window["id"], found.get("ref"), str(args.get("text") or "")[:300])
            return self._end(cmd, "executed", None, session=s)
        element = {k: found.get(k) for k in ("id", "role", "label", "value", "bounds", "enabled", "focused")}
        verdict = pol.decide("desktop.click" if found.get("role") != "textfield" else "desktop.type_text",
                             app=obs.window.get("app"), element=found, args={})
        element["policy"] = verdict.to_dict()
        return self._end(cmd, "executed", None, session=s, element=element)

    def _act(self, op: Operation, cmd: dict[str, Any], args: dict[str, Any], s: Session, started: float
             ) -> dict[str, Any]:
        pol = s.policy
        if op.name in ("desktop.open_app", "desktop.focus_window"):
            return self._app_level(op, cmd, args, s)
        obs = self._observation(str(args.get("observation") or ""))
        if obs is None:
            return self._end(cmd, "cancelled", failure("STALE_OBSERVATION", "that is not the latest observation of "
                                                                           "its window: observe it again"), session=s)
        window_id = obs.window["id"]
        if window_id in self.unsettled:
            return self._end(cmd, "cancelled", failure("STALE_OBSERVATION", f"{self.unsettled[window_id]}: observe "
                                                                           "the window before acting again"),
                             session=s)
        if self.clock() - obs.taken > pol.limits["observation_seconds"]:
            self.latest.pop(window_id, None)
            return self._end(cmd, "cancelled", failure("STALE_OBSERVATION", "the observation is too old: observe "
                                                                           "again"), session=s)
        found: dict[str, Any] | None = None
        if op.target or args.get("target"):
            res, found = self._target(args, cmd)
            if found is None:
                return self._end(cmd, "failed", res, session=s)
        elif op.name == "desktop.press_key":
            found = next((e for e in obs.elements if e.get("focused")), None)
        if op.name == "desktop.click" and (args.get("x") is not None or args.get("y") is not None):
            if not _inside(args, found or {}):
                return self._end(cmd, "failed", failure("TARGET_NOT_FOUND", "the point is outside the target"),
                                 session=s)
        decision = pol.decide(op.name, app=obs.window.get("app"), element=found, args=args)
        if decision.verdict == "deny":
            return self._end(cmd, "cancelled", failure(decision.code, decision.reason), session=s,
                             decision=decision.to_dict())
        expect = _expectation(op.name, args, found)
        if isinstance(expect, dict) and expect.get("_bad"):
            return self._end(cmd, "failed", failure("INVALID_REQUEST", expect["_bad"]), session=s)
        if decision.verdict == "plan":
            return self._end(cmd, "planned", None, session=s, decision=decision.to_dict())
        room = s.room(self.clock())
        if room:
            return self._end(cmd, "cancelled", room, session=s)
        fresh = self._fresh(obs)
        if fresh:
            return self._end(cmd, "cancelled", fresh, session=s)
        approval = None
        if decision.verdict == "approve":
            approval = self._approve(op, cmd, args, obs, found, decision.reason, s)
            if approval.get("answer") != "yes":
                return self._end(cmd, "cancelled", failure("APPROVAL_REQUIRED", approval.get("why") or
                                                           "the person did not say yes"), session=s,
                                 approval=approval, decision=decision.to_dict())
            fresh = self._fresh(obs)  # the screen may have changed while the person decided
            problem = s.problem(self.clock(), cmd, self.halted())
            if problem or fresh:
                return self._end(cmd, "cancelled", problem or fresh, session=s, approval=approval)
        s.to("RUNNING")
        self.indicator("RUNNING", {"session": s.id, "op": op.name, "window": obs.window.get("title"),
                                   "target": (found or {}).get("label")})
        acted_at = self.clock()
        try:
            result = self._bounded(op.name, window_id, (found or {}).get("ref"), args, cmd)
        except BackendError as exc:
            s.to("IDLE")
            s.acted += 1 if exc.sent else 0
            if exc.code == "DISCONNECTED":
                self.disconnected(str(exc))
            if exc.sent or exc.code == "TIMEOUT":
                self.unsettled[window_id] = f"the effect of {op.name} is unknown ({exc})"
                self.latest.pop(window_id, None)
                return self._end(cmd, "unknown", failure("UNKNOWN_EFFECT" if exc.code != "TIMEOUT" else "TIMEOUT",
                                                         f"{exc}; it may have acted: observe before anything else"),
                                 session=s, approval=approval, before=obs.revision)
            return self._end(cmd, "failed", failure(exc.code, str(exc)), session=s, approval=approval,
                             before=obs.revision)
        s.acted += 1
        s.recent.append(acted_at)
        s.to("IDLE")
        self.indicator("IDLE", {"session": s.id})
        action_ms = round((self.clock() - acted_at) * 1000, 1)
        try:
            window = self._window(window_id, pol) or obs.window
            after = self._observe(window)
        except BackendError as exc:
            self.unsettled[window_id] = f"{op.name} ran but its window could not be read again ({exc})"
            return self._end(cmd, "unknown", failure("UNKNOWN_EFFECT", "it ran, and the window could not be read "
                                                                       "again to check it"), session=s,
                             approval=approval, before=obs.revision)
        status, problem = "executed", None
        if expect:
            ok, why = _check(expect, obs, after)
            status, problem = ("verified", None) if ok else ("failed", failure("VERIFICATION_FAILED", why))
        verify_ms = round((self.clock() - acted_at) * 1000 - action_ms, 1)
        return self._end(cmd, status, problem, session=s, approval=approval, before=obs.revision,
                         after=after.revision, changed=after.revision != obs.revision, expect=expect,
                         observation=after.view(pol, "", int(pol.limits["elements"])),
                         artifact=(result or {}).get("artifact"),
                         latency_ms={"action": action_ms, "verify": verify_ms})

    def _app_level(self, op: Operation, cmd: dict[str, Any], args: dict[str, Any], s: Session) -> dict[str, Any]:
        pol = s.policy
        if op.name == "desktop.open_app":
            app, window_id = str(args.get("app") or ""), None
        else:
            window = self._window(str(args.get("window") or ""), pol)
            if window is None:
                return self._end(cmd, "failed", failure("TARGET_NOT_FOUND", "no such allowed window"), session=s)
            app, window_id = str(window.get("app") or ""), window["id"]
        decision = pol.decide(op.name, app=app, args=args)
        if decision.verdict == "deny":
            return self._end(cmd, "cancelled", failure(decision.code, decision.reason), session=s)
        if decision.verdict == "plan":
            return self._end(cmd, "planned", None, session=s, decision=decision.to_dict())
        room = s.room(self.clock())
        if room:
            return self._end(cmd, "cancelled", room, session=s)
        if decision.verdict == "approve":
            approval = self._approve(op, cmd, args, None, None, decision.reason, s)
            if approval.get("answer") != "yes":
                return self._end(cmd, "cancelled", failure("APPROVAL_REQUIRED", "the person did not say yes"),
                                 session=s, approval=approval)
        self._bounded(op.name, window_id or "", None, args, cmd)
        s.acted += 1
        s.recent.append(self.clock())
        windows = [w for w in self.backend.windows() if w.get("app") == app]
        focused = [w for w in windows if w.get("focused")]
        ok = bool(focused) if op.name == "desktop.open_app" else any(w["id"] == window_id for w in focused)
        return self._end(cmd, "verified" if ok else "failed",
                         None if ok else failure("VERIFICATION_FAILED", f"{app} is not in front"), session=s,
                         windows=[{k: w.get(k) for k in ("id", "app", "app_name", "title", "focused")}
                                  for w in windows])

    # -- helpers --------------------------------------------------------------------------------------------------
    def _ask(self, request: dict[str, Any]) -> Any:
        if self.approver is None:
            return False
        try:
            return self.approver(request)
        except Exception:  # an approval that cannot be asked is a no
            return False

    def _approve(self, op: Operation, cmd: dict[str, Any], args: dict[str, Any], obs: Observation | None,
                 found: dict[str, Any] | None, why: str, s: Session) -> dict[str, Any]:
        """The person's yes for exactly this action: operation, arguments, element, window state, session and work.
        Asked here, on this computer; a yes given too late is a no, and it is spent on this one command."""
        bound = {"op": op.name, "args": {k: v for k, v in args.items() if k != "expect"}, "session": s.id,
                 "work": s.work, "window": obs.window.get("id") if obs else None,
                 "revision": obs.revision if obs else None, "element": (found or {}).get("ref")}
        digest = hashlib.sha256(canonical_json(bound).encode("utf-8")).hexdigest()[:24]
        target = f" {found.get('role')} {found.get('label')!r}" if found else ""
        place = (f" in {obs.window.get('app_name') or obs.window.get('app')} — {obs.window.get('title')!r}"
                 if obs else "")
        detail = f" text {str(args.get('text'))[:200]!r}" if args.get("text") else (
            f" key {args.get('key')}" if args.get("key") else (f" {args.get('app')}" if args.get("app") else ""))
        text = f"{op.name.split('.')[1]}{target}{place}{detail} — {why}"
        s.to("WAITING_APPROVAL")
        self.indicator("WAITING_APPROVAL", {"session": s.id, "text": text})
        asked = self.clock()
        answer = self._ask({"kind": "desktop", "what": "action", "text": text, "op": op.name, "digest": digest,
                            "work": s.work, "command": cmd.get("id")})
        if s.state == "WAITING_APPROVAL":
            s.to("IDLE")
        late = self.clock() - asked > s.policy.limits["approval_seconds"]
        yes = answer is True and not late
        return {"by": "person", "device": self.device, "digest": digest, "text": text, "answer": "yes" if yes else "no",
                "why": "the yes came too late" if answer is True and late else "", "ts": self.clock()}

    def _bounded(self, op: str, window: str, ref: str | None, args: dict[str, Any], cmd: dict[str, Any]
                 ) -> dict[str, Any]:
        limit = float(cmd.get("timeout") or self.action_timeout)
        box: dict[str, Any] = {}

        def work() -> None:
            try:
                box["out"] = self.backend.act(op, window, ref, args)
            except BaseException as exc:  # re-raised below, in the runtime's thread
                box["exc"] = exc

        worker = threading.Thread(target=work, name=f"desktop-{op}", daemon=True)
        worker.start()
        worker.join(limit)
        if worker.is_alive():
            raise BackendError("TIMEOUT", f"no answer from the desktop within {limit:g}s", sent=True)
        if "exc" in box:
            raise box["exc"]
        return box.get("out") or {}

    def _window(self, window_id: Any, pol: DesktopPolicy) -> dict[str, Any] | None:
        windows = [w for w in self.backend.windows() if pol.app_ops(w.get("app"))]
        if window_id:
            return next((w for w in windows if w.get("id") == window_id), None)
        return next((w for w in windows if w.get("focused")), None)

    def _observe(self, window: dict[str, Any]) -> Observation:
        tree = self.backend.tree(window["id"])
        elements = [{**e, "id": f"e{i}"} for i, e in enumerate(tree, 1)]
        obs = Observation(f"obs_{next(self._seq)}", dict(window), elements, revision_of(window, tree), self.clock())
        self.latest[window["id"]] = obs
        self.unsettled.pop(window["id"], None)  # a fresh look settles what an unknown effect left open
        return obs

    def _observation(self, oid: str) -> Observation | None:
        return next((o for o in self.latest.values() if o.id == oid), None)

    def _target(self, args: dict[str, Any], cmd: dict[str, Any]) -> tuple[Any, dict[str, Any] | None]:
        obs = self._observation(str(args.get("observation") or ""))
        if obs is None:
            return failure("STALE_OBSERVATION", "that is not the latest observation of its window: observe it "
                                                "again"), None
        hits = obs.get(args.get("target"))
        if len(hits) != 1:
            what = "no element" if not hits else f"{len(hits)} elements"
            return failure("TARGET_NOT_FOUND", f"{what} answer(s) to {args.get('target')!r} in {obs.id}: name one "
                                               "by its id"), None
        return obs, hits[0]

    def _fresh(self, obs: Observation) -> dict[str, str] | None:
        """Why acting on ``obs`` now would act on something else: the person used the computer, or the window
        changed (a dialog, a reload, another value) since it was read. Either way it is read again first."""
        window_id = obs.window["id"]
        if self.backend.human_input_since(obs.taken):
            self.latest.pop(window_id, None)
            return failure("USER_INTERVENED", "the person used the computer since the observation: their input comes "
                                              "first; observe again")
        window = next((w for w in self.backend.windows() if w.get("id") == window_id), None)
        if window is None:
            self.latest.pop(window_id, None)
            return failure("STALE_OBSERVATION", "the window is gone")
        if revision_of(window, self.backend.tree(window_id)) != obs.revision:
            self.latest.pop(window_id, None)
            return failure("STALE_OBSERVATION", "the window changed since the observation: observe again")
        return None

    def _end(self, cmd: dict[str, Any], status: str, error: dict[str, str] | None, *, session: Session | None = None,
             **extra: Any) -> dict[str, Any]:
        out: dict[str, Any] = {"v": VERSION, "command": cmd.get("id"), "op": cmd.get("op"), "status": status,
                               "error": error}
        if session is not None:
            out["session"] = {"id": session.id, "state": session.state, "acted": session.acted,
                              "expires": session.expires}
        out.update({k: v for k, v in extra.items() if v is not None})
        return out


def _inside(args: dict[str, Any], element: dict[str, Any]) -> bool:
    try:
        x, y = float(args.get("x")), float(args.get("y"))  # type: ignore[arg-type]
        bx, by, bw, bh = (float(v) for v in element.get("bounds") or ())
    except (TypeError, ValueError):
        return False
    return bx <= x <= bx + bw and by <= y <= by + bh


EXPECT_KEYS = {"target", "value", "contains", "label", "text", "exists", "focused"}
PREDICATES = {"value", "contains", "label", "text", "focused"}


def _expectation(op: str, args: dict[str, Any], found: dict[str, Any] | None) -> dict[str, Any] | None:
    """What the action should show: the caller's ``expect``, else the operation's own (typed text is in the field;
    a checkbox changed). An expectation this code cannot check is refused before anything acts."""
    given = args.get("expect")
    if given:
        if not isinstance(given, dict) or not set(given) <= EXPECT_KEYS or not set(given) & PREDICATES or \
                (("value" in given or "contains" in given) and not given.get("target")):
            return {"_bad": f"expect takes {', '.join(sorted(EXPECT_KEYS))} (value and contains with a target); "
                            "this one cannot be checked"}
        return dict(given)
    if op == "desktop.type_text" and found is not None:
        text = str(args.get("text") or "")
        return {"target": found["id"], ("value" if args.get("replace") else "contains"): text}
    if op == "desktop.click" and found is not None and str(found.get("role")) in ("checkbox", "switch", "radio"):
        return {"target": found["id"], "changed": True}
    return None


def _reached(out: dict[str, Any]) -> bool:
    """Whether a command's input reached the desktop (its outcome is kept by idempotency key)."""
    status, code = out.get("status"), (out.get("error") or {}).get("code")
    return status in ("executed", "verified", "unknown") or (status == "failed" and code == "VERIFICATION_FAILED")


def _check(expect: dict[str, Any], before: Observation, after: Observation) -> tuple[bool, str]:
    def now(name: Any) -> dict[str, Any] | None:  # an element of ``before``, as ``after`` shows it (by its ref)
        hits = before.get(name)
        return after.by_ref(hits[0].get("ref")) if len(hits) == 1 else None

    target = expect.get("target")
    element = None
    if target:
        element = now(target)
        if element is None:
            return False, f"{target} is no longer there"
    if "focused" in expect and not (now(expect["focused"]) or {}).get("focused"):
        return False, f"{expect['focused']} is not focused"
    value = str((element or {}).get("value") or "")
    if "value" in expect and value != str(expect["value"]):
        return False, f"{target} shows {value[:80]!r}, not {str(expect['value'])[:80]!r}"
    if "contains" in expect and str(expect["contains"]) not in value:
        return False, f"{target} shows {value[:80]!r}, without {str(expect['contains'])[:80]!r}"
    if expect.get("changed") and element is not None and element.get("value") == before.get(target)[0].get("value"):
        return False, f"{target} did not change"
    wanted = expect.get("label") or expect.get("text")
    if wanted:
        needle = str(wanted).lower()
        there = any(needle in str(e.get("label") or "").lower() or
                    (expect.get("text") and needle in str(e.get("value") or "").lower()) for e in after.elements)
        if there != bool(expect.get("exists", True)):
            return False, f"{wanted!r} is {'not ' if not there else ''}shown"
    return True, ""


__all__ = ["Backend", "BackendError", "DesktopRuntime", "Observation", "Session", "STATES", "ACTS", "DONE",
           "OPERATIONS", "revision_of"]
