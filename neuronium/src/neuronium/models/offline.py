"""Offline models: the deterministic default and a scripted model for tests and demos.

With the offline model the engine still runs end to end — planning, graphs, memory, learning — and every
component that needs judgement falls back to a stated heuristic. Nothing pretends a model answered.
"""
from __future__ import annotations

import json
import threading
from typing import Any, Callable, Union

from ..util import clip
from .base import Message, Model, ModelRequest, ModelResponse, ToolCall, Usage

Handler = Union[str, dict, ModelResponse, Callable[[ModelRequest], Any], list]


class EchoModel(Model):
    """The offline default: answers deterministically and says it is offline."""

    name = "offline"
    offline = True

    def complete(self, request: ModelRequest) -> ModelResponse:
        if request.json:
            return ModelResponse(text="{}", model=self.name, finish="stop")
        last = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        text = f"[offline model] {clip(' '.join(last.split()), 400)}"
        return ModelResponse(text=text, model=self.name, finish="stop",
                             usage=Usage(len(last) // 4, len(text) // 4))


class ScriptedModel(Model):
    """Answers by purpose: ``ScriptedModel({"plan": [...], "verify": {...}, "*": "fallback"})``.

    A handler may be a string, a dict (sent as JSON text, or as tool calls when it has ``tool_calls``),
    a :class:`ModelResponse`, a callable of the request, or a list of these consumed in order. A purpose
    ``thought.score`` falls back to a ``thought`` handler, then to ``*``.
    """

    offline = False

    def __init__(self, handlers: dict[str, Handler] | None = None, name: str = "scripted") -> None:
        self.handlers = dict(handlers or {})
        self.name = name
        self.calls: list[ModelRequest] = []
        self._lock = threading.Lock()

    def complete(self, request: ModelRequest) -> ModelResponse:
        with self._lock:
            self.calls.append(request)
            handler = self._pick(request.purpose)
        value = handler(request) if callable(handler) else handler
        return _to_response(value, self.name)

    def _pick(self, purpose: str) -> Any:
        keys = [purpose]
        parts = purpose.split(".")
        while len(parts) > 1:
            parts = parts[:-1]
            keys.append(".".join(parts))
        keys.append("*")
        for key in keys:
            if key not in self.handlers:
                continue
            handler = self.handlers[key]
            if isinstance(handler, list):
                if not handler:
                    continue
                return handler.pop(0) if len(handler) > 1 else handler[0]
            return handler
        return lambda req: f"[scripted:{purpose}] " + clip(_last_user(req), 200)

    def purposes(self) -> list[str]:
        return [c.purpose for c in self.calls]


def _last_user(request: ModelRequest) -> str:
    return next((m.content for m in reversed(request.messages) if m.role == "user"), "")


def _to_response(value: Any, name: str) -> ModelResponse:
    if isinstance(value, ModelResponse):
        if not value.model:
            value.model = name
        return value
    if isinstance(value, dict) and "tool_calls" in value:
        calls = [ToolCall(id=c.get("id") or f"call_{i}", name=c["name"], arguments=c.get("arguments", {}))
                 for i, c in enumerate(value["tool_calls"])]
        return ModelResponse(text=value.get("text", ""), tool_calls=calls, model=name, finish="tool_calls",
                             usage=Usage(10, 10))
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = "" if value is None else str(value)
    return ModelResponse(text=text, model=name, finish="stop", usage=Usage(10, max(1, len(text) // 4)))


def user(text: str) -> Message:
    return Message(role="user", content=text)
