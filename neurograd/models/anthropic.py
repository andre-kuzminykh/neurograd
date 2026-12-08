"""The Anthropic Messages API (or any endpoint compatible with it)."""
from __future__ import annotations

from typing import Any

from .base import Message, Model, ModelRequest, ModelResponse, ToolCall, Transport, Usage, post_json

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"


class AnthropicModel(Model):
    def __init__(self, name: str, api_key: str, base_url: str = DEFAULT_BASE_URL, *, timeout: float = 120.0,
                 max_tokens: int = 2048, transport: Transport | None = None, retries: int = 3) -> None:
        if not name:
            raise ValueError("an Anthropic model needs a model name (model.name or NEUROGRAD_MODEL)")
        self.name = name
        self.api_key = api_key
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.transport = transport
        self.retries = retries

    def payload(self, request: ModelRequest) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        body: dict[str, Any] = {
            "model": self.name,
            "max_tokens": request.max_tokens or self.max_tokens,
            "temperature": request.temperature,
            "messages": to_messages([m for m in request.messages if m.role != "system"]),
        }
        if system:
            body["system"] = system
        if request.tools:
            body["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                             for t in request.tools]
        return body

    def complete(self, request: ModelRequest) -> ModelResponse:
        headers = {"x-api-key": self.api_key, "anthropic-version": API_VERSION}
        data = post_json(f"{self.base_url}/messages", headers, self.payload(request), timeout=self.timeout,
                         retries=self.retries, transport=self.transport)
        return parse_response(data, self.name)


def to_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Map neutral messages onto alternating user/assistant turns with content blocks."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            role, blocks = "user", [{"type": "tool_result", "tool_use_id": m.tool_call_id or "",
                                     "content": m.content}]
        elif m.role == "assistant":
            role = "assistant"
            blocks = [{"type": "text", "text": m.content}] if m.content else []
            blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                       for c in m.tool_calls]
            if not blocks:
                blocks = [{"type": "text", "text": "(no content)"}]
        else:
            role, blocks = "user", [{"type": "text", "text": m.content or "(empty)"}]
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(start)"}]})
    return out


def parse_response(data: dict[str, Any], model: str) -> ModelResponse:
    texts, calls = [], []
    for block in data.get("content") or []:
        if block.get("type") == "text":
            texts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            calls.append(ToolCall(id=block.get("id", ""), name=block.get("name", ""),
                                  arguments=dict(block.get("input") or {})))
    usage = data.get("usage") or {}
    return ModelResponse(text="".join(texts).strip(), tool_calls=calls, model=data.get("model") or model,
                         finish=data.get("stop_reason") or "",
                         usage=Usage(int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)))
