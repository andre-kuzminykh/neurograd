"""Tools: one interface for built-ins, MCP servers, HTTP APIs and the engine's own capabilities.

The registry is the only door: every call is checked by the policy, asked of a person when the policy
says so, traced, and turned into a :class:`ToolResult` — a failure is an answer in words, never a crash.
``select`` keeps the context small: models choose tools worse as the list grows past a dozen.
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

from ..changes import changes_of
from ..files import about, places
from ..models.base import Image, ToolSpec
from ..progress import REPEATED
from ..util import as_text, bm25, clip, head_tail, kept, stems
from .policy import Policy

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

Approver = Callable[[dict[str, Any]], Any]
READ_LIMIT = 200_000  # the longest result kept for the rules' tests (harness.guard_code)
READS_KEPT = 500  # results kept for them, the latest
TOOL_TIMEOUT = 300.0  # seconds a tool without a time limit of its own may take (harness.tool_timeouts)
SPILL_AT = 50_000  # characters: a longer result of any tool goes to a file of the run, the model gets head and tail
SPILL_DIR = ".neuronium/spill"  # the parts of Neuronium's own folder that tools may read: what a run set aside…
FILES_DIR = ".neuronium/files"  # …and the files its steps pass on (``attached``)
LOOK = "look"  # ``_shadow`` of a try of another way (learn/ways.py): it reads, the network too, and never acts
LOOKS = ("read", "network")  # the risks of the tools such a run may call
_spilled = itertools.count(1)


class No(str):
    """An approver's no that says why, in words for the model: who did not allow the call, or that nobody answered. Any
    answer but a yes is a no; this one's words go on."""


class ToolError(RuntimeError):
    """A tool refused or failed; the message is shown to the model and the person."""


class Unsure(ToolError):
    """A call that changes something was made, and nothing says whether it was done: it is not made again by itself."""


class Done(ToolError):
    """A call that changes something was made and was done, and what it gave cannot be used: making it again would do it
    twice."""


@dataclass
class ToolCtx:
    root: Path
    ctx: "Ctx | None" = None
    # set when the run stops waiting for the call (its time limit passed): a tool that works in steps may check it
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    # the files and pages a search came to (paths, addresses), for whoever watches the work (NG-1404)
    found: list[Any] = field(default_factory=list, repr=False)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[[dict[str, Any], ToolCtx], Any]
    risk: str = "read"
    source: str = "builtin"
    meta: dict[str, Any] = field(default_factory=dict)
    # run before the permissions and a person are asked: a ``ToolError`` it raises refuses the call (a change of a
    # file the run has not read, NG-302), so nobody is asked to allow a call that cannot go ahead
    check: Callable[[dict[str, Any], ToolCtx], None] | None = None
    # the risk of one call, by its arguments, where that is less than what the tool may do (a request that only reads)
    risk_for: Callable[[dict[str, Any]], str] | None = None

    def risk_of(self, args: dict[str, Any] | None) -> str:
        """The risk of a call with these arguments."""
        return self.risk if self.risk_for is None else self.risk_for(args or {})

    @property
    def by_hand(self) -> bool:
        """Whether it stands only where a process is put together by hand, or where a step names it: no model is offered it
        by itself."""
        return bool(self.meta.get("by_hand"))

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)

    def line(self) -> str:
        props = (self.parameters or {}).get("properties") or {}
        req = set((self.parameters or {}).get("required") or [])
        params = ", ".join(f"{k}{'' if k in req else '?'}" for k in props)
        return f"- {self.name}({params}) [{self.risk}]: {clip(self.description, 160)}"


@dataclass
class Shown:
    """A tool's answer with pictures for a model that sees them (NG-905): ``text`` is what every reader gets (the
    run's records, a plan's step, a person); ``images`` reach the tool loop's model beside it."""

    text: str
    images: list[Image] = field(default_factory=list)


@dataclass
class ToolResult:
    ok: bool
    content: str = ""
    data: Any = None
    error: str | None = None
    images: list[Image] = field(default_factory=list)  # pictures a tool showed (``Shown``), for the loop's model
    # a call that failed and is not to be made again by itself: ``unsure`` (nothing says whether it was done), ``done``
    once: str = ""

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
        # who may cause this call (an AI employee's rights and its asker's, NG-1312), asked beside the policy: the
        # stricter of the two holds. ``(tool, args, ctx)`` → an object with ``verdict`` (allow, ask, deny), ``by``
        # (the ids of those who may say yes) and ``why`` (what the model reads of a refusal)
        self.gate: Callable[[Tool, dict[str, Any], "Ctx | None"], Any] | None = None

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

    def sensitive(self, name: str | None) -> bool:
        """Whether a tool's output is not to be kept: what a screen shows (``meta["sensitive"]``). The model reads
        it whole; the trace, the realized graph and the prompts kept with a run keep its first line only. Looked up
        without starting deferred tool sources."""
        tool = self._tools.get(str(name or ""))
        return bool(tool is not None and tool.meta.get("sensitive"))

    def list(self, source: str | None = None) -> list[Tool]:
        self._load()
        return [t for n, t in sorted(self._tools.items()) if source is None or t.source == source]

    def offered(self) -> list[Tool]:
        """The tools a model may be shown: all but those that stand only in processes put together by hand."""
        return [t for t in self.list() if not t.by_hand]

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
        rest = [t for t in self._tools.values() if t.name not in skip and t not in forced and not t.by_hand]
        scores = bm25(stems(query), [stems(f"{t.name.replace('_', ' ')} {t.description}") for t in rest])
        ranked = sorted(zip(scores, rest), key=lambda st: (-st[0], st[1].name))
        return (forced + [t for _, t in ranked])[: max(k, len(forced))]

    # -- calling ------------------------------------------------------------------------------------
    def precheck(self, tool: "Tool | str", args: dict[str, Any] | None, ctx: "Ctx | None" = None) -> str:
        """Why a call cannot go ahead, found before anyone is asked ("" when it can): the tool's own ``check``."""
        found = self.get(tool) if isinstance(tool, str) else tool
        if found is None or found.check is None:
            return ""
        try:
            found.check(dict(args or {}), ToolCtx(self.root, ctx))
        except ToolError as exc:
            return str(exc)
        return ""

    def call(self, name: str, args: dict[str, Any] | None, *, ctx: "Ctx | None" = None,
             approver: Approver | None = None, ask: bool = False) -> ToolResult:
        """``ask``: a person's yes is asked for even where the permissions allow the call (a subscription's
        ``ask``, NG-101); a call they deny stays denied."""
        args = dict(args or {})
        tool = self.get(name)
        emit = ctx.emit if ctx is not None else (lambda *a, **k: None)
        if tool is None:
            known = ", ".join(t.name for t in self.offered()[:40])
            return ToolResult(False, error=f"unknown tool {name!r}; available: {known}")
        sensitive = bool(tool.meta.get("sensitive"))  # what a screen shows: the records keep its status only
        missing = [k for k in (tool.parameters or {}).get("required") or [] if k not in args]
        if missing:
            return ToolResult(False, error=f"{name}: missing argument(s) {', '.join(missing)}")
        known, risk = declared(tool, args), tool.risk_of(args)  # what the rules are read against
        gated = self.gate(tool, known, ctx) if self.gate is not None else None
        if gated is not None and gated.verdict == "deny":
            emit("tool.denied", tool=tool.name, risk=risk, args=_preview_args(args), reason=gated.reason)
            if ctx is not None:
                ctx.budget.refused.append(f"{tool.name}: {gated.why}")
            return ToolResult(False, error=f"{tool.name} was not allowed: {gated.why}")
        shadow = ctx.harness.get("_shadow") if ctx is not None else None
        if shadow and risk != "read" and not (shadow == LOOK and risk == "network"):
            # a shadow run (and an injection probe) never acts and never asks a person: it says what it would do; a
            # try of another way (``LOOK``) reads the network too, as the permissions allow
            emit("tool.dry_run", tool=tool.name, risk=risk, args=_preview_args(args, 2000))
            return ToolResult(True, f"(shadow run: {tool.name} was not called; it would have been called with "
                                    f"{clip(str(_preview_args(args)), 300)})")
        refused = self.precheck(tool, args, ctx)
        if refused:
            emit("tool.refused", tool=tool.name, error=refused)
            return ToolResult(False, error=refused)
        decision = self.policy.check(tool.name, risk, known)
        if gated is not None and gated.verdict == "ask" and decision == "allow":
            decision = "ask"
        if decision == "ask" and tool.meta.get("caller"):
            decision = "allow"  # NG-1201: the run's caller makes this call and asks its own people
        if ask and decision == "allow":
            decision = "ask"
        asked = decision == "ask" and approver is not None
        if asked:  # whoever watches the run sees it wait for a person, and for how long
            emit("approval.asked", tool=tool.name, risk=risk)
        if decision == "ask":
            answer = approver({"kind": "tool", "tool": tool.name, "risk": risk, "args": args,
                               "run_id": ctx.run_id if ctx else None, "node": ctx.node if ctx else None,
                               **({"by": list(gated.by)} if gated is not None else {})}) \
                if approver else False
            decision = "allow" if answer is True or (isinstance(answer, str) and answer.lower() in (
                "y", "yes", "allow", "approve", "always")) else "deny"
            why = str(answer) if isinstance(answer, No) else "a person did not allow it"
            if isinstance(answer, str) and answer.lower() == "always" and gated is None:
                self.policy.allow.append(tool.name)  # (with a gate, one person's yes is no rule for the others)
        if asked:
            emit("approval.answered", tool=tool.name, allowed=decision == "allow")
        if decision == "deny":
            emit("tool.denied", tool=tool.name, risk=risk, args=_preview_args(args))
            if asked and ctx is not None:
                ctx.budget.refused.append(f"{tool.name}: {why}")
            return ToolResult(False, error=f"{tool.name} was not allowed ({risk})"
                                           + (f": {why}" if asked else "; change permissions or approve it"))
        touched, tctx = about(tool, known, self.root), ToolCtx(self.root, ctx)
        emit("tool.call", tool=tool.name, args=_preview_args(args), **({"files": touched} if touched else {}))
        changes = changes_of(ctx)
        if changes is not None and risk not in ("read", "internal"):
            changes.prepare()  # the folder as it was before the run's first call that may change it (NG-306)
        if risk not in REPEATED and getattr(ctx, "acting", None) is not None:
            ctx.acting(tool.name)  # allowed and about to be made: a run that stops now cannot say if it was (NG-1501)
        try:
            out = _bounded(tool, args, tctx, _time_limit(tool, ctx), emit)
        except ToolError as exc:
            emit("tool.result", tool=tool.name, ok=False, error=kept(str(exc)) if sensitive else str(exc),
                 **({"files": touched} if touched else {}))
            return ToolResult(False, error=str(exc),
                              once="unsure" if isinstance(exc, Unsure) else "done" if isinstance(exc, Done) else "")
        except Exception as exc:  # a tool bug is reported, not raised
            # a sensitive tool's own words may quote the screen or the text it typed: only the kind of fault is kept
            said = type(exc).__name__ if sensitive else f"{type(exc).__name__}: {exc}"
            emit("tool.result", tool=tool.name, ok=False, error=said, **({"files": touched} if touched else {}))
            return ToolResult(False, error=f"{tool.name} failed: {said}")
        images: list[Image] = []
        if isinstance(out, Shown):
            images, out = list(out.images), out.text
        text = as_text(out)
        if len(text) > SPILL_AT:  # a tool with no output limit of its own (an API, an MCP server, a skill)
            # what a screen shows is never written to a file: the model gets its head and tail
            text = head_tail(text, SPILL_AT // 2) if sensitive else spill(text, ToolCtx(self.root, ctx), tool.name,
                                                                          SPILL_AT // 2)
        touched = [*touched, *([] if sensitive else places(self.root, tctx.found))]
        emit("tool.result", tool=tool.name, ok=True, chars=len(text), preview=kept(text) if sensitive else clip(text, 240),
             **({"files": touched} if touched else {}))
        if ctx is not None and ctx.h("guard_code", False) and len(text) <= READ_LIMIT and not sensitive:
            ctx.reads.append({"tool": tool.name, "args": args, "result": out})  # what a rule's test may read
            del ctx.reads[:-READS_KEPT]
        from ..security import scan  # a tool's output is content: text in it that instructs the agent is flagged

        found = scan(text)
        if found:
            if sensitive:  # the finding's kind is kept, not the screen's words
                found = [{k: v for k, v in f.items() if k != "snippet"} for f in found]
            emit("integrity.suspect", source=f"tool:{tool.name}", findings=found[:3])
        return ToolResult(True, text, data=out, images=images)


def spill(text: str, t: ToolCtx, tool: str, limit: int) -> str:
    """A tool's output as the model reads it: whole when it fits ``limit`` characters; else its head and tail, and,
    in a run, the whole of it in a file of the run (``.neuronium/spill/<run>/<n>-<tool>.txt``) that the model reads
    with ``fs_read`` (``offset``) or searches with ``fs_grep``, so the middle is not lost (NG-405). The files go
    when the run ends (``remove_spill``)."""
    if len(text) <= limit:
        return text
    run_id = root_run(t.ctx)  # a sub-agent's spills belong to its whole tree: they go when the run at its root ends
    if not run_id:
        return head_tail(text, limit)
    folder = t.root / SPILL_DIR / _safe(run_id)
    path = folder / f"{next(_spilled):04d}-{_safe(tool)}.txt"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        return head_tail(text, limit)
    lines = text.count("\n") + 1
    note = (f"\n[the whole output, {len(text)} characters in {lines} lines, is in {path.relative_to(t.root)}: read "
            "a part of it with fs_read (offset, limit) or search it with fs_grep]")
    return head_tail(text, max(1000, limit - len(note))) + note


def remove_spill(root: Path, run_id: str) -> None:
    """Remove a finished run's spilled outputs."""
    import shutil

    shutil.rmtree(root / SPILL_DIR / _safe(run_id), ignore_errors=True)


def root_run(ctx: "Ctx | None") -> str:
    """The run at the root of the tree that ``ctx`` belongs to; "" where no run is."""
    run_id = getattr(ctx, "run_id", None) or ""
    try:
        return str((ctx.engine.runs.get(run_id) or {}).get("root_id") or run_id)  # type: ignore[union-attr]
    except Exception:  # pragma: no cover - a stand-in context with no run store
        return str(run_id)


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)[:80] or "_"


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
        risk = tool.risk_of(args)
        emit("tool.timeout", tool=tool.name, seconds=limit, risk=risk)
        note = "" if risk == "read" else (" It may still finish in the background: look at what it changes "
                                          "before calling it again.")
        raise (ToolError if risk in REPEATED else Unsure)(
            f"{tool.name} gave no answer within {limit:g}s; the run went on without it.{note}")
    if "exc" in box:
        raise box["exc"]
    return box.get("out")


def declared(tool: Tool, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments a tool has: what a rule about its subject (``http_get:https://prices.example/*``) is read
    against. Regression: an argument the tool does not know decided the rule: a call of ``http_get`` with an allowed
    address in ``path`` was let through whatever its ``url`` was."""
    props = (tool.parameters or {}).get("properties") or {}
    return {k: v for k, v in args.items() if k in props} if props else args


def _preview_args(args: dict[str, Any], limit: int = 160) -> dict[str, Any]:
    return {k: (clip(v, limit) if isinstance(v, str) else v) for k, v in args.items()}
