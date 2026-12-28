"""The tools and the model a run's caller brings (NG-1201…1206).

A product that embeds the engine has its own tools (its files, its records, the systems its customers connected, each
behind its own permissions and its own people's approvals) and its own models (its keys, its limits, its accounts). It
gives the engine their descriptions with one run, and the engine works with them as with its own; the calls themselves
are made by the caller, where its data, its keys and its rights are. The engine then holds none of the product's
secrets, needs no way out to the network, and one customer's run cannot see another's tools: they exist for that run
alone.

* From Python: ``engine.run(task, tools=[{...}], call=fn, model=my_model)`` with ``fn(name, arguments) -> text`` and
  a ``models.base.Model``.
* Over the API: ``POST /v1/runs`` with ``tools``, ``model: {"by": "caller"}`` and ``wait: false``. What the run needs
  comes on its stream as ``tool.request`` or ``model.request``; the caller reads the call whole with
  ``GET /v1/runs/{run}/calls/{id}`` and answers it with ``POST`` to the same address. No address of the caller's is
  needed: it holds the stream and posts back, through any proxy or container network.

A tool is ``{name, description, parameters, risk, timeout}``: ``parameters`` is a JSON schema of an object; ``risk`` is
``read``, ``write`` (the default), ``network`` or ``exec`` and decides what the engine does with it: calls that only
read run at the same time, one that acts is written down before it runs, and ``permissions.mode: read-only`` refuses
it. The engine does not ask a person about a caller's tool: its caller decides, and its refusal is an answer the model
reads. A ``deny`` rule of the workspace still holds.

A caller's model is ``{by: "caller", name, context_window, max_tokens, vision, timeout}``: every call of the run, in
every role, goes to it. What it is asked is never written in the trace as a second copy: the event names the call,
and the call itself is read once, by its address.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from .events import BudgetExceeded
from .models.base import CallCut, ContextOverflow, Model, ModelError, ModelRequest, ModelResponse, ToolCall, Usage
from .tools.base import Tool, ToolCtx, ToolError, ToolRegistry
from .tools.policy import RISKS
from .util import as_text, canonical_json, clip, new_id

NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
RESERVED = ("delegate", "ask_person")  # the loop's own calls; ``skill__…`` too
MAX_TOOLS = 128  # what the OpenAI API takes in one request
MAX_DESCRIPTION = 4000
MAX_SCHEMAS = 400_000  # characters of all the tools' descriptions and schemas together
MAX_INSTRUCTIONS = 60_000
WAIT = 900.0  # seconds a call waits for its caller's answer when it names no timeout
MAX_WAIT = 86_400.0
SOURCE = "caller"

Call = Callable[[str, dict[str, Any]], Any]
Emit = Callable[..., Any]


@dataclass
class OpenCall:
    """A call the caller has not answered yet: ``kind`` is ``tool`` or ``model``."""

    id: str
    kind: str
    request: dict[str, Any]
    run_id: str = ""
    asked: float = field(default_factory=time.monotonic)
    done: threading.Event = field(default_factory=threading.Event, repr=False)
    answer: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, whole: bool = False) -> dict[str, Any]:
        head = {"id": self.id, "kind": self.kind, "run_id": self.run_id,
                "seconds": round(time.monotonic() - self.asked, 1)}
        if whole or self.kind == "tool":
            return {**head, **self.request}
        return {**head, **{k: self.request[k] for k in ("purpose", "role") if k in self.request}}


class Exchange:
    """The calls of one run tree that wait for its caller. One lock decides each: answered, timed out or stopped."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.open: dict[str, OpenCall] = {}
        self.over: deque[str] = deque(maxlen=512)  # ids of calls that are done: a second answer is told so

    def ask(self, kind: str, request: dict[str, Any], *, run_id: str, emit: Emit, event: dict[str, Any], limit: float,
            stopped: threading.Event) -> dict[str, Any] | None:
        """Puts a call on the run's stream and waits: the caller's answer, or None when ``limit`` seconds passed.
        ``BudgetExceeded`` when the run was stopped meanwhile."""
        wait = OpenCall(new_id("call"), kind, request, run_id)
        with self.lock:
            self.open[wait.id] = wait
        try:
            emit(f"{kind}.request", id=wait.id, **event)
            end = time.monotonic() + limit
            while not wait.done.wait(min(0.25, max(0.01, end - time.monotonic()))):
                if stopped.is_set():
                    raise BudgetExceeded("the run was stopped while it waited for its caller")
                if time.monotonic() >= end:
                    break
        finally:
            with self.lock:  # an answer that came as the wait ended is taken
                self.open.pop(wait.id, None)
                self.over.append(wait.id)
        return {**wait.answer, "_id": wait.id} if wait.done.is_set() else None

    def get(self, call_id: str) -> OpenCall:
        with self.lock:
            wait = self.open.get(call_id)
            over = call_id in self.over
        if wait is not None:
            return wait
        if over:
            raise ValueError(f"call {call_id} is over: it was answered, or its wait ended")
        raise LookupError(f"no open call {call_id!r} in this run")

    def answer(self, call_id: str, answer: Mapping[str, Any]) -> OpenCall:
        """The caller's answer to a call. ``LookupError``: no such call in this run; ``ValueError``: it is over, or the
        answer is not one."""
        wait = self.get(call_id)
        answer = _tool_answer(answer) if wait.kind == "tool" else _model_answer(answer)
        with self.lock:
            if wait.id not in self.open or wait.done.is_set():
                raise ValueError(f"call {call_id} is over: it was answered, or its wait ended")
            wait.answer = answer
            wait.done.set()
        return wait

    def pending(self) -> list[dict[str, Any]]:
        with self.lock:
            return [w.to_dict() for w in sorted(self.open.values(), key=lambda w: w.asked) if not w.done.is_set()]


def _tool_answer(raw: Mapping[str, Any]) -> dict[str, Any]:
    if "content" not in raw and "error" not in raw:
        raise ValueError('an answer to a tool\'s call is {"content": …} or {"ok": false, "error": "…"}')
    ok = bool(raw.get("ok", "error" not in raw or raw.get("error") in (None, "")))
    return {"ok": ok, "content": raw.get("content"), "error": as_text(raw.get("error") or ""),
            "refused": not ok and raw.get("refused") is True, "waited": _number(raw, "waited")}


def _model_answer(raw: Mapping[str, Any]) -> dict[str, Any]:
    if raw.get("error"):
        status = raw.get("status")
        return {"error": as_text(raw["error"]), "transient": bool(raw.get("transient")),
                "overflow": bool(raw.get("overflow")), "cut": bool(raw.get("cut")),
                "status": int(status) if isinstance(status, int) else None}
    if "text" not in raw and "tool_calls" not in raw:
        raise ValueError('an answer to a model\'s call is {"text": "…", "tool_calls": […]} or {"error": "…"}')
    calls = []
    for i, c in enumerate(raw.get("tool_calls") or []):
        if not isinstance(c, Mapping) or not str(c.get("name") or ""):
            raise ValueError(f"tool_calls[{i}] must be {{id, name, arguments}}")
        args = c.get("arguments")
        if args is not None and not isinstance(args, Mapping):
            raise ValueError(f"tool_calls[{i}].arguments must be an object")
        calls.append({"id": str(c.get("id") or "") or new_id("tc"), "name": str(c["name"]), "arguments": dict(args or {})})
    usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else {}
    return {"text": as_text(raw.get("text") or ""), "tool_calls": calls, "finish": str(raw.get("finish") or ""),
            "model": str(raw.get("model") or ""), "waited": _number(raw, "waited"),
            "usage": {k: int(_number(usage, k)) for k in ("input", "output", "cached", "cache_write")}}


def _number(raw: Mapping[str, Any], key: str) -> float:
    value = raw.get(key)
    return max(0.0, float(value)) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


class CallerTools:
    """The caller's tools of one run tree: what the model is shown, and how each is called."""

    def __init__(self, tools: Iterable[Mapping[str, Any]], call: Call | None = None,
                 exchange: Exchange | None = None) -> None:
        self.call = call
        self.exchange = exchange or Exchange()
        self.tools = [self._tool(spec) for spec in check_tools(tools)]

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]

    def registry(self, base: ToolRegistry) -> "RunTools":
        return RunTools(base, self.tools)

    def _tool(self, spec: dict[str, Any]) -> Tool:
        name, risk, limit = spec["name"], spec["risk"], spec["timeout"]

        def run(args: dict[str, Any], t: ToolCtx) -> Any:
            return self.call(name, args) if self.call is not None else self._ask(name, risk, limit, args, t)
        # it bounds its own time (``timed``) and its caller asks its own people (``caller``)
        return Tool(name, spec["description"], spec["parameters"], run, risk, source=SOURCE,
                    meta={"timed": True, "caller": True})

    def _ask(self, name: str, risk: str, limit: float, args: dict[str, Any], t: ToolCtx) -> Any:
        ctx = t.ctx
        if ctx is None:
            raise ToolError(f"{name} belongs to the caller of a run and can only be called in one")
        if ctx.harness.get("_shadow"):
            raise ToolError(f"{name} is not called in a shadow run")
        call = {"tool": name, "args": args, "risk": risk, "timeout": limit}
        started = time.monotonic()
        try:
            answer = self.exchange.ask("tool", {**call, "node": ctx.node}, run_id=ctx.run_id, emit=ctx.emit, event=call,
                                       limit=limit, stopped=ctx.budget.stopped)
        except BudgetExceeded as exc:
            raise ToolError(f"{name} was not finished: {exc}") from exc
        if answer is None:
            ctx.emit("tool.timeout", tool=name, seconds=limit, risk=risk)
            raise ToolError(f"{name} gave no answer within {limit:g}s." + (
                "" if risk == "read" else " It may still have happened: look at what it changes before calling it "
                                          "again."))
        ctx.budget.give_back(min(answer["waited"], time.monotonic() - started))  # a person the caller waited for
        if answer["refused"]:  # a person said no: final for the whole run tree (NG-1209)
            ctx.emit("tool.denied", tool=name, reason=clip(answer["error"] or "a person did not allow it", 300))
            ctx.budget.refused.append(f"{name}: {clip(answer['error'] or 'a person did not allow it', 300)}")
        if not answer["ok"]:
            raise ToolError(clip(answer["error"] or f"{name} did not work, and its caller did not say why", 8000))
        return answer["content"]


class CallerModel(Model):
    """The model of a run whose caller answers its calls: every role of the run is served by it."""

    offline = False

    def __init__(self, spec: Mapping[str, Any], exchange: Exchange, *, run_id: str, emit: Emit, budget: Any) -> None:
        self.spec = check_model(spec)
        self.name = self.spec["name"]
        self.max_tokens = self.spec["max_tokens"]
        self.exchange, self.run_id, self.emit, self.budget = exchange, run_id, emit, budget

    def settings(self) -> dict[str, Any]:
        """What the router says of it: no parameter but its own limits (``temperature`` None: none is sent)."""
        return {"provider": SOURCE, "name": self.name, "context_window": self.spec["context_window"],
                "max_tokens": self.max_tokens, "vision": self.spec["vision"], "temperature": None}

    def complete(self, request: ModelRequest) -> ModelResponse:
        limit, started = self.spec["timeout"], time.monotonic()
        answer = self.exchange.ask(
            "model", request_dict(request), run_id=self.run_id, emit=self.emit, limit=limit,
            event={"purpose": request.purpose, "role": request.role, "messages": len(request.messages),
                   "tools": len(request.tools), "timeout": limit},
            stopped=request.cancel or threading.Event())
        if answer is None:
            raise ModelError(f"the caller's model gave no answer within {limit:g}s", transient=True)
        if answer.get("error"):
            text = clip(answer["error"], 2000)
            if answer["overflow"]:
                raise ContextOverflow(text, status=answer["status"])
            if answer["cut"]:
                raise CallCut(text, status=answer["status"])
            raise ModelError(text, status=answer["status"], transient=answer["transient"])
        self.budget.give_back(min(answer["waited"], time.monotonic() - started))
        u = answer["usage"]
        return ModelResponse(answer["text"], [ToolCall(c["id"], c["name"], c["arguments"]) for c in answer["tool_calls"]],
                             Usage(u["input"], u["output"], u["cached"], u["cache_write"]), answer["model"] or self.name,
                             answer["finish"])


def request_dict(r: ModelRequest) -> dict[str, Any]:
    """A model's request as its caller reads it."""
    messages = []
    for m in r.messages:
        d: dict[str, Any] = {"role": m.role, "content": m.content or ""}
        if m.tool_calls:
            d["tool_calls"] = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in m.tool_calls]
        if m.tool_call_id:
            d["tool_call_id"] = m.tool_call_id
        if m.name:
            d["name"] = m.name
        if m.images:
            d["images"] = [{"media_type": i.media_type, "data": i.data, "name": i.name} for i in m.images]
        messages.append(d)
    body: dict[str, Any] = {"purpose": r.purpose, "role": r.role, "messages": messages, "json": bool(r.json),
                            "tools": [{"name": t.name, "description": t.description, "parameters": t.parameters}
                                      for t in r.tools]}
    body.update({k: v for k in ("max_tokens", "temperature", "top_p", "seed", "stop", "reasoning_effort")
                 if (v := getattr(r, k)) is not None})
    return body


class RunTools(ToolRegistry):
    """The tools one run sees: its caller's over the workspace's (a caller's name wins). The policy, the folder and
    every rule of a call are the workspace's registry's."""

    def __init__(self, base: ToolRegistry, own: Iterable[Tool]) -> None:
        super().__init__(base.policy, base.root)
        self.gate = base.gate
        self.base = base
        self.own = {t.name: t for t in own}

    def _load(self) -> None:
        self.base._load()
        with self._lock:
            self._tools = {**self.base._tools, **self.own}

    def add(self, tool: Tool) -> Tool:
        """A tool the engine learns of while the run goes on is the workspace's, not this run's alone."""
        return self.base.add(tool)

    def get(self, name: str) -> Tool | None:
        return self.own.get(name) or self.base.get(name)

    def sensitive(self, name: str | None) -> bool:
        own = self.own.get(str(name or ""))
        return bool(own.meta.get("sensitive")) if own is not None else self.base.sensitive(name)


def check_tools(tools: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The caller's tools in the engine's form; ``ValueError`` names what is wrong with which."""
    if isinstance(tools, (str, bytes, Mapping)) or not isinstance(tools, Iterable):
        raise ValueError("tools must be a list of {name, description, parameters}")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, raw in enumerate(tools):
        where = f"tools[{i}]"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{where} must be an object {{name, description, parameters}}")
        name = str(raw.get("name") or "")
        if not NAME.fullmatch(name):
            raise ValueError(f"{where}.name must be 1 to 64 letters, digits, _ or -: {clip(name, 80)!r}")
        if name in RESERVED or name.startswith("skill__"):
            raise ValueError(f"{where}.name: {name!r} is the engine's own")
        if name in seen:
            raise ValueError(f"{where}.name: {name!r} is given twice")
        seen.add(name)
        params = raw.get("parameters", raw.get("input_schema"))
        if params is None:
            params = {"type": "object", "properties": {}}
        if not isinstance(params, Mapping) or params.get("type", "object") != "object":
            raise ValueError(f"{where}.parameters must be the JSON schema of an object")
        risk = str(raw.get("risk") or "write")
        if risk not in RISKS:
            raise ValueError(f"{where}.risk must be one of {', '.join(RISKS)}: {risk!r}")
        out.append({"name": name, "description": clip(str(raw.get("description") or name), MAX_DESCRIPTION),
                    "parameters": {"type": "object", "properties": {}, **dict(params)}, "risk": risk,
                    "timeout": _timeout(raw, where)})
    if len(out) > MAX_TOOLS:
        raise ValueError(f"{len(out)} tools; at most {MAX_TOOLS} in one run")
    size = len(canonical_json([[t["name"], t["description"], t["parameters"]] for t in out]))
    if size > MAX_SCHEMAS:
        raise ValueError(f"the tools' descriptions and schemas are {size} characters; at most {MAX_SCHEMAS}")
    return out


def check_model(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The caller's description of its model, with what it left out."""
    if not isinstance(spec, Mapping):
        raise ValueError('model must be {"by": "caller", "name": …} or the name of one in the config\'s "models"')
    out = {"name": clip(str(spec.get("name") or "caller"), 200), "vision": bool(spec.get("vision")),
           "timeout": _timeout(spec, "model")}
    for key, default in (("context_window", 0), ("max_tokens", 4096)):
        value = spec.get(key) or default
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"model.{key} must be a whole number of tokens")
        out[key] = value
    return out


def _timeout(raw: Mapping[str, Any], where: str) -> float:
    try:
        limit = float(raw.get("timeout") or WAIT)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}.timeout must be a number of seconds") from exc
    if not 0 < limit <= MAX_WAIT:
        raise ValueError(f"{where}.timeout must be between 0 and {MAX_WAIT:.0f} seconds")
    return limit
