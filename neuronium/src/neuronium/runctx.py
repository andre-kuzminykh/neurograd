"""The context every component works in: which run, how deep in the recursion, what budget remains.

``Ctx.call`` is the ONE way the engine reaches a model: it charges the shared budget, traces the call
with its purpose, and adds the tokens to the run. Components ask ``ctx.offline(purpose)`` to decide
between a model and their stated heuristic.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .events import Budget
from .models.base import Message, ModelRequest, ModelResponse, ToolSpec
from .models.router import role_of
from .util import clip, extract_json

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine


@dataclass
class Ctx:
    engine: "Engine"
    run_id: str
    depth: int = 0
    budget: Budget = field(default_factory=Budget)
    harness: dict[str, Any] = field(default_factory=dict)
    node: str | None = None
    skills: tuple[str, ...] = ()  # the skills being executed above this point (stops a skill calling itself)
    record: bool = True  # False for evaluation runs: no cases, stats, rewards or new skills from them

    # -- tracing ---------------------------------------------------------------------------------
    def emit(self, type: str, **data: Any) -> dict[str, Any]:
        data.setdefault("depth", self.depth)
        return self.engine.events.emit(self.run_id, type, self.node, **data)

    def with_node(self, node: str | None) -> "Ctx":
        return dataclasses.replace(self, node=node)

    def child(self, run_id: str, depth: int | None = None, harness: dict[str, Any] | None = None) -> "Ctx":
        return dataclasses.replace(self, run_id=run_id, depth=self.depth if depth is None else depth,
                                   node=None, harness=harness if harness is not None else self.harness)

    def h(self, key: str, default: Any = None) -> Any:
        """A harness setting for this run (the run's arm over the workspace defaults)."""
        if key in self.harness:
            return self.harness[key]
        return self.engine.workspace.config["harness"].get(key, default)

    # -- models ------------------------------------------------------------------------------------
    def offline(self, purpose: str = "answer") -> bool:
        return self.engine.router.for_purpose(purpose).offline

    def call(self, purpose: str, *, system: str | None = None, user: str | None = None,
             messages: list[Message] | None = None, tools: list[ToolSpec] | None = None, json: bool = False,
             role: str | None = None, temperature: float | None = None, max_tokens: int | None = None
             ) -> ModelResponse:
        router = self.engine.router
        if not role:
            # a sub-agent routed to another model keeps it for its worker calls
            role = str(self.harness["_role"]) if self.harness.get("_role") and role_of(purpose) == "worker" \
                else role_of(purpose)
        model = router.for_role(role)
        params = router.params(role)  # the role's own parameters; what the code passes wins
        msgs = list(messages or [])
        if system is not None:
            msgs.insert(0, Message("system", system))
        if user is not None:
            msgs.append(Message("user", user))
        self.budget.charge_llm(0)
        request = ModelRequest(messages=msgs, tools=list(tools or []), json=json,
                               temperature=temperature if temperature is not None else params.get("temperature"),
                               max_tokens=max_tokens or params.get("max_tokens"), purpose=purpose, role=role,
                               top_p=params.get("top_p"), seed=params.get("seed"), stop=params.get("stop"),
                               reasoning_effort=params.get("reasoning_effort"), extra=dict(params.get("extra") or {}))
        plugins = getattr(self.engine, "plugins", None)
        if plugins is not None and (plugins.loaded or self.harness.get("_artifacts")):
            request = plugins.adapt(request, self)  # an admitted Adapter's artifact (few-shot, prompt pack)
            msgs = request.messages
        full = self.engine.workspace.config.get("trace", {}).get("full", True)
        limit = int(self.engine.workspace.config.get("trace", {}).get("max_chars", 20000))
        call_data: dict[str, Any] = {"purpose": purpose, "role": role, "model": model.name,
                                     "tools": [t.name for t in tools or []],
                                     "prompt": clip(msgs[-1].content if msgs else "", 300)}
        sent = {k: getattr(request, k) for k in ("temperature", "max_tokens", "top_p", "seed", "stop", "reasoning_effort")
                if getattr(request, k) is not None}
        if sent:  # the parameters this call carries (the role's, or what the code gave): none means the provider's
            call_data["params"] = sent
        if full:
            call_data["messages"] = [_message_dict(m, limit) for m in msgs]
        self.emit("llm.call", **call_data)
        response = model.complete(request)
        tokens = response.usage.total
        self.budget.add_tokens(tokens)
        self.engine.runs.add_usage(self.run_id, tokens)
        result_data: dict[str, Any] = {"purpose": purpose, "role": role, "model": response.model or model.name,
                                       "tokens": tokens, "input": response.usage.input_tokens,
                                       "output": response.usage.output_tokens,
                                       "tool_calls": [{"name": c.name, "arguments": c.arguments}
                                                      for c in response.tool_calls]}
        if response.usage.cached_tokens or response.usage.cache_write_tokens:  # what the prompt cache saved
            result_data["cached"] = response.usage.cached_tokens
            result_data["cache_write"] = response.usage.cache_write_tokens
        result_data["text"] = clip(response.text, limit if full else 300)
        self.emit("llm.result", **result_data)
        return response

    def text(self, purpose: str, system: str | None, user: str, **kw: Any) -> str:
        return self.call(purpose, system=system, user=user, **kw).text

    def ask_json(self, purpose: str, system: str | None, user: str, **kw: Any) -> Any:
        """A model's JSON answer; one corrective retry, then ``ValueError``."""
        text = self.call(purpose, system=system, user=user, json=True, **kw).text
        try:
            return extract_json(text)
        except ValueError:
            fix = (user + "\n\nYour previous answer was not valid JSON:\n" + clip(text, 800)
                   + "\n\nReturn ONLY the JSON.")
            return extract_json(self.call(purpose, system=system, user=fix, json=True, **kw).text)


def _message_dict(m: Message, limit: int) -> dict[str, Any]:
    d: dict[str, Any] = {"role": m.role, "content": clip(m.content, limit)}
    if m.tool_calls:
        d["tool_calls"] = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in m.tool_calls]
    if m.tool_call_id:
        d["tool_call_id"] = m.tool_call_id
    if m.name:
        d["name"] = m.name
    return d
