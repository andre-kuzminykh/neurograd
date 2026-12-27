"""Subscriptions to the agent's events (NG-101): code a workspace puts between the model and the tools.

A subscription is any object with some of these methods; each is optional:

* ``before_request(messages, tools, ctx) -> str | None``: a reminder sent after the transcript with this one request
  of the tool loop. It is not kept, and the transcript itself is not the subscription's to change (it gets a copy),
  so the prefix a provider caches stays the same (NG-401).
* ``before_tool(call, ctx) -> Verdict | str | None``: ``allow`` (or None), ``deny(reason)``, ``ask(reason)`` (a
  person's yes is asked for even where the permissions would allow the call), or ``rewrite(args)`` (the call goes
  ahead with these arguments; later subscriptions see them).
* ``after_tool(call, result, ctx) -> Result | str | None``: what the model reads of the result; a string replaces
  its text, None leaves it.
* ``on_stop(answer, ctx) -> str | None``: a message that sends the loop on for another turn instead of stopping,
  at most ``harness.hook_continues`` times a run (3).
* ``on_compact(messages, ctx)``: the transcript before the loop summarizes its middle.

Subscriptions run in the order they were added, the config's ``loop_hooks`` first: ``[{"name", "use":
"module:attr", "options", "required"}]``. The first ``deny`` wins. One that raises is recorded (``hook.error``) and
passed over, unless it is ``required``: then the safe answer holds (fail-closed): a call is refused, a result
withheld, the loop stops instead of going on, and a reminder or a look before compaction that failed stops the
run. ``before_tool`` and ``after_tool`` see every call of the tool loop (tools, skills, ``delegate``) and every
``tool`` step of a plan (``call.mode``: ``loop`` or ``plan``); the other three belong to the loop.
"""
from __future__ import annotations

import copy
import importlib
import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable

from ..util import clip

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

ACTIONS = ("allow", "deny", "ask", "rewrite")
POINTS = ("before_request", "before_tool", "after_tool", "on_stop", "on_compact")
HOOK_CONTINUES = 3  # times on_stop may send the loop on, per run, when harness.hook_continues is not set


class HookFailed(RuntimeError):
    """A required subscription failed where nothing safe can stand in for its answer: the run stops."""


@dataclass
class Call:
    """A call of a tool as a subscription sees it."""

    name: str
    args: dict[str, Any]
    mode: str = "loop"  # "loop" or "plan"
    id: str = ""


@dataclass
class Verdict:
    action: str = "allow"
    reason: str = ""
    args: dict[str, Any] | None = None
    by: str = ""  # the subscription that decided


@dataclass
class Result:
    """A tool's result as the model reads it: its text, and whether the call worked."""

    text: str
    ok: bool = True


def allow() -> Verdict:
    return Verdict("allow")


def deny(reason: str = "") -> Verdict:
    return Verdict("deny", reason)


def ask(reason: str = "") -> Verdict:
    return Verdict("ask", reason)


def rewrite(args: dict[str, Any], reason: str = "") -> Verdict:
    return Verdict("rewrite", reason, dict(args))


@dataclass
class Subscription:
    name: str
    hook: Any
    required: bool = False


@dataclass
class _Broken:
    """A required subscription that could not be loaded: every call is refused, since what it guards is not there."""

    why: str

    def before_tool(self, call: Call, ctx: Any) -> Verdict:
        return deny(f"it is required and could not be loaded ({self.why})")


def _takes(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _verdict(value: Any) -> Verdict:
    if value is None:
        return Verdict()
    if isinstance(value, Verdict):
        if value.action not in ACTIONS:
            raise ValueError(f"unknown action {value.action!r}; use one of {', '.join(ACTIONS)}")
        return value
    if isinstance(value, str) and value in ("allow", "deny", "ask"):
        return Verdict(value)
    raise TypeError(f"before_tool returned {type(value).__name__}; return allow(), deny(reason), ask(reason), "
                    "rewrite(args) or None")


class LoopHooks:
    """The engine's subscriptions, in order (``engine.loop_hooks``)."""

    def __init__(self) -> None:
        self.subs: list[Subscription] = []
        self.errors: dict[str, str] = {}  # subscriptions of the config that could not be loaded

    def __len__(self) -> int:
        return len(self.subs)

    def add(self, hook: Any, *, name: str | None = None, required: bool = False) -> Subscription:
        sub = Subscription(name or getattr(hook, "name", None) or type(hook).__name__, hook, bool(required))
        self.subs.append(sub)
        return sub

    def remove(self, name: str) -> None:
        self.subs = [s for s in self.subs if s.name != name]

    def load(self, specs: Iterable[Any], root: str = "") -> None:
        """The config's ``loop_hooks``: ``{"use": "module:attr", "options": {...}, "name", "required"}`` each, a
        class or factory called with the options (and ``root``, the project's folder, when it takes one) or a ready
        object. One that cannot be loaded is recorded in ``errors``; a required one then refuses every call."""
        for i, spec in enumerate(specs or []):
            spec = spec if isinstance(spec, dict) else {"use": str(spec)}
            name = str(spec.get("name") or spec.get("use") or f"hook{i + 1}")
            required = bool(spec.get("required"))
            try:
                module, _, attr = str(spec["use"]).partition(":")
                target = getattr(importlib.import_module(module), attr or "hook")
                options = dict(spec.get("options") or {})
                if isinstance(target, type) or (callable(target) and not any(hasattr(target, m) for m in POINTS)):
                    if root and "root" not in options and _takes(target, "root"):
                        options["root"] = root  # relative paths resolve in the project
                    target = target(**options)  # a class or a factory; anything else is the subscription itself
            except Exception as exc:  # a broken subscription is reported, never fatal to the engine
                self.errors[name] = f"{type(exc).__name__}: {exc}"
                if required:
                    self.add(_Broken(self.errors[name]), name=name, required=True)
                continue
            self.add(target, name=name, required=required)

    # -- the points ----------------------------------------------------------------------------------------------
    def _each(self, point: str) -> list[tuple[Subscription, Any]]:
        return [(s, getattr(s.hook, point)) for s in self.subs if callable(getattr(s.hook, point, None))]

    @staticmethod
    def _failed(sub: Subscription, point: str, exc: BaseException, ctx: "Ctx") -> None:
        ctx.emit("hook.error", hook=sub.name, point=point, required=sub.required,
                 error=clip(f"{type(exc).__name__}: {exc}", 300))

    def before_request(self, messages: list[Any], tools: list[Any] | None, ctx: "Ctx") -> str:
        """The reminders of this request, joined ("" when none)."""
        notes: list[str] = []
        for sub, fn in self._each("before_request"):
            try:
                note = fn(copy.deepcopy(messages), list(tools or []), ctx)
            except Exception as exc:
                self._failed(sub, "before_request", exc, ctx)
                if sub.required:
                    raise HookFailed(f"the required subscription {sub.name} failed before a request: {exc}") from exc
                continue
            if note and str(note).strip():
                notes.append(str(note).strip())
                ctx.emit("hook.reminded", hook=sub.name, chars=len(str(note)), note=str(note).strip())
        return "\n\n".join(notes)

    def before_tool(self, call: Call, ctx: "Ctx") -> Verdict:
        """The verdict on a call: the first ``deny`` wins; an ``ask`` asks the person, a ``rewrite`` changes the
        arguments the later subscriptions and the call see (``args`` is then set)."""
        asked: list[str] = []
        changed = False
        for sub, fn in self._each("before_tool"):
            try:
                verdict = _verdict(fn(Call(call.name, copy.deepcopy(call.args), call.mode, call.id), ctx))
            except Exception as exc:
                self._failed(sub, "before_tool", exc, ctx)
                if sub.required:
                    ctx.emit("hook.denied", hook=sub.name, tool=call.name, reason="it failed and it is required")
                    return Verdict("deny", f"it failed and it is required ({type(exc).__name__})", by=sub.name)
                continue
            if verdict.action == "deny":
                ctx.emit("hook.denied", hook=sub.name, tool=call.name, reason=clip(verdict.reason, 300))
                return Verdict("deny", verdict.reason, by=sub.name)
            if verdict.action == "ask":
                asked.append(sub.name)
                ctx.emit("hook.asked", hook=sub.name, tool=call.name, reason=clip(verdict.reason, 300))
            elif verdict.action == "rewrite" and isinstance(verdict.args, dict):
                call = Call(call.name, dict(verdict.args), call.mode, call.id)
                changed = True
                ctx.emit("hook.rewrote", hook=sub.name, tool=call.name,
                         args={k: clip(v, 160) if isinstance(v, str) else v for k, v in call.args.items()})
        return Verdict("ask" if asked else "allow", args=call.args if changed else None, by=", ".join(asked))

    def after_tool(self, call: Call, result: Result, ctx: "Ctx") -> Result:
        for sub, fn in self._each("after_tool"):
            try:
                out = fn(call, Result(result.text, result.ok), ctx)
            except Exception as exc:
                self._failed(sub, "after_tool", exc, ctx)
                if sub.required:
                    return Result(f"the result of {call.name} was withheld: the required subscription {sub.name} "
                                  "failed on it", False)
                continue
            if out is None:
                continue
            new = Result(out, result.ok) if isinstance(out, str) else out if isinstance(out, Result) else None
            if new is None:
                self._failed(sub, "after_tool", TypeError(f"returned {type(out).__name__}"), ctx)
                continue
            if (new.text, new.ok) != (result.text, result.ok):
                ctx.emit("hook.changed", hook=sub.name, tool=call.name, chars_before=len(result.text),
                         chars_after=len(new.text), ok=new.ok)
                result = new
        return result

    def on_stop(self, answer: str, ctx: "Ctx") -> tuple[str, str]:
        """(the message to go on with, the subscription that asked) or ("", "") to stop."""
        for sub, fn in self._each("on_stop"):
            try:
                more = fn(answer, ctx)
            except Exception as exc:
                self._failed(sub, "on_stop", exc, ctx)
                if sub.required:  # the safe answer is to stop, not to go on
                    return "", ""
                continue
            if more and str(more).strip():
                return str(more).strip(), sub.name
        return "", ""

    def on_compact(self, messages: list[Any], ctx: "Ctx") -> None:
        for sub, fn in self._each("on_compact"):
            try:
                fn(copy.deepcopy(messages), ctx)
            except Exception as exc:
                self._failed(sub, "on_compact", exc, ctx)
                if sub.required:
                    raise HookFailed(f"the required subscription {sub.name} failed before a compaction: {exc}"
                                     ) from exc

