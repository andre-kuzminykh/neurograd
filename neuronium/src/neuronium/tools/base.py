"""Tools: one interface for built-ins, MCP servers, HTTP APIs and the engine's own capabilities.

The registry is the only door: every call is checked by the policy, asked of a person when the policy
says so, traced, and turned into a :class:`ToolResult` — a failure is an answer in words, never a crash.
``select`` keeps the context small: models choose tools worse as the list grows past a dozen.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

from ..models.base import ToolSpec
from ..util import as_text, bm25, clip, stems
from .policy import Policy

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

Approver = Callable[[dict[str, Any]], Any]
READ_LIMIT = 200_000  # the longest result kept for the rules' tests (harness.guard_code)
READS_KEPT = 500  # results kept for them, the latest
TOOL_TIMEOUT = 300.0  # seconds a tool without a time limit of its own may take (harness.tool_timeouts)


class ToolError(RuntimeError):
    """A tool refused or failed; the message is shown to the model and the person."""


@dataclass
class ToolCtx:
    root: Path
    ctx: "Ctx | None" = None
    # set when the run stops waiting for the call (its time limit passed): a tool that works in steps may check it
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[[dict[str, Any], ToolCtx], Any]
    risk: str = "read"
    source: str = "builtin"
    meta: dict[str, Any] = field(default_factory=dict)

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)

    def line(self) -> str:
        props = (self.parameters or {}).get("properties") or {}
        req = set((self.parameters or {}).get("required") or [])
        params = ", ".join(f"{k}{'' if k in req else '?'}" for k in props)
        return f"- {self.name}({params}) [{self.risk}]: {clip(self.description, 160)}"


@dataclass
class ToolResult:
    ok: bool
    content: str = ""
    data: Any = None
    error: str | None = None

    def text(self) -> str:
        return self.content if self.ok else f"ERROR: {self.error}"


def schema(properties: dict[str, Any], required: Iterable[str] = ()) -> dict[str, Any]:
    """A JSON-schema object; ``properties`` values may be a type name or a full schema."""
    props = {k: ({"type": v} if isinstance(v, str) else v) for k, v in properties.items()}
    return {"type": "object", "properties": props, "required": list(required)}


class ToolRegistry:
    def __init__(self, policy: Policy | None = None, root: Path | None = None) -> None:
        self.policy = policy or Policy()
        self.root = Path(root or Path.cwd())
        self._tools: dict[str, Tool] = {}
        self._lock = threading.RLock()
        self._loaders: list[Callable[["ToolRegistry"], None]] = []

    # -- contents ---------------------------------------------------------------------------------
    def add(self, tool: Tool) -> Tool:
        with self._lock:
            self._tools[tool.name] = tool
        return tool

    def add_loader(self, loader: Callable[["ToolRegistry"], None]) -> None:
        """A deferred source of tools (MCP servers start on first use, not at import)."""
        self._loaders.append(loader)

    def _load(self) -> None:
        with self._lock:
            loaders, self._loaders = self._loaders, []
        for loader in loaders:
            loader(self)

    def get(self, name: str) -> Tool | None:
        self._load()
        return self._tools.get(name)

    def names(self) -> list[str]:
        self._load()
        return sorted(self._tools)

    def list(self, source: str | None = None) -> list[Tool]:
        self._load()
        return [t for n, t in sorted(self._tools.items()) if source is None or t.source == source]

    def select(self, query: str, k: int = 12, *, include: Iterable[str] = (), exclude: Iterable[str] = ()
               ) -> list[Tool]:
        """The ``k`` tools most relevant to ``query`` (always including ``include``): BM25 over each tool's name
        and description, ties by name.

        A tool left off this list cannot be planned. Plain word overlap, used before, divided by the square root
        of a description's length, so a long description naming the request's rare words lost to a short one
        sharing a common word; BM25 weighs a word by how few tools carry it. On TaskBench's three tool sets it
        put every tool a request needs into the twelve for more requests (``benchmarks/shortlist.py``)."""
        self._load()
        skip = set(exclude)
        forced = [self._tools[n] for n in include if n in self._tools and n not in skip]
        rest = [t for t in self._tools.values() if t.name not in skip and t not in forced]
        scores = bm25(stems(query), [stems(f"{t.name.replace('_', ' ')} {t.description}") for t in rest])
        ranked = sorted(zip(scores, rest), key=lambda st: (-st[0], st[1].name))
        return (forced + [t for _, t in ranked])[: max(k, len(forced))]

    # -- calling ------------------------------------------------------------------------------------
    def call(self, name: str, args: dict[str, Any] | None, *, ctx: "Ctx | None" = None,
             approver: Approver | None = None) -> ToolResult:
        args = dict(args or {})
        tool = self.get(name)
        emit = ctx.emit if ctx is not None else (lambda *a, **k: None)
        if tool is None:
            known = ", ".join(self.names()[:40])
            return ToolResult(False, error=f"unknown tool {name!r}; available: {known}")
        missing = [k for k in (tool.parameters or {}).get("required") or [] if k not in args]
        if missing:
            return ToolResult(False, error=f"{name}: missing argument(s) {', '.join(missing)}")
        if ctx is not None and ctx.harness.get("_shadow") and tool.risk != "read":
            # a shadow run (and an injection probe) never acts and never asks a person: it says what it would do
            emit("tool.dry_run", tool=tool.name, risk=tool.risk, args=_preview_args(args, 2000))
            return ToolResult(True, f"(shadow run: {tool.name} was not called; it would have been called with "
                                    f"{clip(str(_preview_args(args)), 300)})")
        decision = self.policy.check(tool.name, tool.risk, args)
        if decision == "ask":
            answer = approver({"kind": "tool", "tool": tool.name, "risk": tool.risk, "args": args,
                               "run_id": ctx.run_id if ctx else None, "node": ctx.node if ctx else None}) \
                if approver else False
            decision = "allow" if answer is True or (isinstance(answer, str) and answer.lower() in (
                "y", "yes", "allow", "approve", "always")) else "deny"
            if isinstance(answer, str) and answer.lower() == "always":
                self.policy.allow.append(tool.name)
        if decision == "deny":
            emit("tool.denied", tool=tool.name, risk=tool.risk, args=_preview_args(args))
            return ToolResult(False, error=f"{tool.name} was not allowed ({tool.risk}); "
                                           "change permissions or approve it")
        emit("tool.call", tool=tool.name, args=_preview_args(args))
        try:
            out = _bounded(tool, args, ToolCtx(self.root, ctx), _time_limit(tool, ctx), emit)
        except ToolError as exc:
            emit("tool.result", tool=tool.name, ok=False, error=str(exc))
            return ToolResult(False, error=str(exc))
        except Exception as exc:  # a tool bug is reported, not raised
            emit("tool.result", tool=tool.name, ok=False, error=f"{type(exc).__name__}: {exc}")
            return ToolResult(False, error=f"{tool.name} failed: {type(exc).__name__}: {exc}")
        text = as_text(out)
        emit("tool.result", tool=tool.name, ok=True, chars=len(text), preview=clip(text, 240))
        if ctx is not None and ctx.h("guard_code", False) and len(text) <= READ_LIMIT:
            ctx.reads.append({"tool": tool.name, "args": args, "result": out})  # what a rule's test may read
            del ctx.reads[:-READS_KEPT]
        from ..security import scan  # a tool's output is content: text in it that instructs the agent is flagged

        found = scan(text)
        if found:
            emit("integrity.suspect", source=f"tool:{tool.name}", findings=found[:3])
        return ToolResult(True, text, data=out)


def _time_limit(tool: Tool, ctx: "Ctx | None") -> float | None:
    """How long a call of ``tool`` may take, from ``harness.tool_timeouts``: the tool's own entry, else
    ``default`` (300 s), except for a tool that bounds its own time (``meta["timed"]``: ``shell``, ``python``,
    ``http_get``, web search, HTTP APIs, MCP servers, Claude Code and Codex), which only its own entry limits. 0 or
    none: no limit."""
    limits = (ctx.h("tool_timeouts", None) if ctx is not None else None) or {}
    if not isinstance(limits, dict):
        limits = {}
    if tool.name in limits:
        value = limits[tool.name]
    elif tool.meta.get("timed"):
        return None
    else:
        value = limits.get("default", TOOL_TIMEOUT)
    try:
        seconds = float(value or 0)
    except (TypeError, ValueError):
        seconds = TOOL_TIMEOUT
    return seconds if seconds > 0 else None


def _bounded(tool: Tool, args: dict[str, Any], tctx: ToolCtx, limit: float | None,
             emit: Callable[..., Any]) -> Any:
    """``tool.fn(args, tctx)``, waited for ``limit`` seconds at most. Python cannot stop a thread, so a call past
    its limit is left to finish on its own (its result is dropped, ``tctx.cancel`` is set) and the model reads that
    no answer came; for a tool that changes something, that the change may still happen, so it checks before
    calling again. Whatever the call raises is raised here, as if it had run in this thread."""
    if limit is None:
        return tool.fn(args, tctx)
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["out"] = tool.fn(args, tctx)
        except BaseException as exc:  # re-raised in the caller's thread, BudgetExceeded included
            box["exc"] = exc

    worker = threading.Thread(target=work, name=f"tool-{tool.name}", daemon=True)
    worker.start()
    worker.join(limit)
    if worker.is_alive():
        tctx.cancel.set()
        emit("tool.timeout", tool=tool.name, seconds=limit, risk=tool.risk)
        note = "" if tool.risk == "read" else (" It may still finish in the background: look at what it changes "
                                               "before calling it again.")
        raise ToolError(f"{tool.name} gave no answer within {limit:g}s; the run went on without it.{note}")
    if "exc" in box:
        raise box["exc"]
    return box.get("out")


def _preview_args(args: dict[str, Any], limit: int = 160) -> dict[str, Any]:
    return {k: (clip(v, limit) if isinstance(v, str) else v) for k, v in args.items()}
