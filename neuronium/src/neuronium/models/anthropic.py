"""The Anthropic Messages API (or any endpoint compatible with it).

Prompt caching is on by default: the request marks the end of its system prompt (tools render before it, so
both are cached together) and, in a conversation that goes on (the tool loop), the end of the latest turn.
A prefix shorter than the model's minimum is simply not cached; a cache read costs a fraction of the input
price, a write a premium over it (see docs/ARCHITECTURE.md, "What a task costs"). Sampling parameters are sent
only when the model's config sets a temperature: current Claude models reject ``temperature`` and ``top_p``.
"""
from __future__ import annotations

from typing import Any

from .base import (Declined, Image, Message, Model, ModelRequest, ModelResponse, ToolCall, Transport, Usage, merge_extra,
                   post_json)

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"


class AnthropicModel(Model):
    def __init__(self, name: str, api_key: str, base_url: str = DEFAULT_BASE_URL, *, timeout: float = 120.0,
                 max_tokens: int = 2048, transport: Transport | None = None, retries: int = 3,
                 temperature: float | None = None, cache: Any = True) -> None:
        if not name:
            raise ValueError("an Anthropic model needs a model name (model.name or NEURONIUM_MODEL)")
        self.name = name
        self.api_key = api_key
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.transport = transport
        self.retries = retries
        self.temperature = temperature  # None: no sampling parameters at all (what current models require)
        self.cache = cache  # True (five minutes), {"ttl": "1h"}, or False

    def marker(self) -> dict[str, Any] | None:
        """The ``cache_control`` a breakpoint carries, or None with caching off."""
        if self.cache is False or self.cache is None:
            return None
        mark: dict[str, Any] = {"type": "ephemeral"}
        if isinstance(self.cache, dict) and self.cache.get("ttl"):
            mark["ttl"] = str(self.cache["ttl"])
        return mark

    def payload(self, request: ModelRequest) -> dict[str, Any]:
        system = [m.content for m in request.messages if m.role == "system" and m.content]
        body: dict[str, Any] = {
            "model": self.name,
            "max_tokens": request.max_tokens or self.max_tokens,
            "messages": to_messages([m for m in request.messages if m.role != "system"]),
        }
        mark = self.marker()
        if system:
            body["system"] = [{"type": "text", "text": text} for text in system]
            if mark:  # the stable part: tools and system together
                body["system"][-1]["cache_control"] = dict(mark)
        if self.temperature is not None:
            body["temperature"] = self.temperature if request.temperature is None else request.temperature
            if request.top_p is not None:
                body["top_p"] = request.top_p
        if request.stop:
            body["stop_sequences"] = list(request.stop)
        if request.reasoning_effort:
            body["output_config"] = {"effort": request.reasoning_effort}
        if request.tools:
            body["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                             for t in request.tools]
            if mark and not system:
                body["tools"][-1]["cache_control"] = dict(mark)
        if mark and any(m.role in ("assistant", "tool") for m in request.messages):
            # a conversation that goes on: the next turn reads everything up to here from the cache. A one-off
            # request is left unmarked, since writing its unique tail would only cost the write premium
            body["messages"][-1]["content"][-1]["cache_control"] = dict(mark)
        return merge_extra(body, request.extra)

    def complete(self, request: ModelRequest) -> ModelResponse:
        headers = {"x-api-key": self.api_key, "anthropic-version": API_VERSION}
        data = post_json(f"{self.base_url}/messages", headers, self.payload(request), timeout=self.timeout,
                         retries=self.retries, transport=self.transport, cancel=request.cancel)
        return parse_response(data, self.name)


def to_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Map neutral messages onto alternating user/assistant turns with content blocks. Pictures are ``image``
    blocks with their bytes in base64, after a user's text or inside a tool's result (NG-905)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            result: Any = m.content
            if m.images:
                result = ([{"type": "text", "text": m.content}] if m.content else []) + _images(m.images)
            role, blocks = "user", [{"type": "tool_result", "tool_use_id": m.tool_call_id or "",
                                     "content": result}]
        elif m.role == "assistant":
            role = "assistant"
            blocks = [{"type": "text", "text": m.content}] if m.content else []
            blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                       for c in m.tool_calls]
            if not blocks:
                blocks = [{"type": "text", "text": "(no content)"}]
        elif m.images:
            role, blocks = "user", ([{"type": "text", "text": m.content}] if m.content else []) + _images(m.images)
        else:
            role, blocks = "user", [{"type": "text", "text": m.content or "(empty)"}]
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(start)"}]})
    return out


def _images(images: list[Image]) -> list[dict[str, Any]]:
    return [{"type": "image", "source": {"type": "base64", "media_type": i.media_type, "data": i.data}}
            for i in images]


def _refusal(details: Any) -> str:
    said = details if isinstance(details, dict) else {}
    kind, why = str(said.get("category") or ""), " ".join(str(said.get("explanation") or "").split())
    return "the provider's safeguard declined this request" + (f" ({kind})" if kind else "") + (f": {why[:400]}" if why
                                                                                               else "")


def parse_response(data: dict[str, Any], model: str) -> ModelResponse:
    if data.get("stop_reason") == "refusal":  # a 200 all the same; what was written before it is not an answer
        raise Declined(_refusal(data.get("stop_details")))
    texts, calls = [], []
    for block in data.get("content") or []:
        if block.get("type") == "text":
            texts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            calls.append(ToolCall(id=block.get("id", ""), name=block.get("name", ""),
                                  arguments=dict(block.get("input") or {})))
    usage = data.get("usage") or {}
    # input_tokens is only the part read neither from nor into the cache: the prompt is the sum of the three
    read = int(usage.get("cache_read_input_tokens") or 0)
    write = int(usage.get("cache_creation_input_tokens") or 0)
    return ModelResponse(text="".join(texts).strip(), tool_calls=calls, model=data.get("model") or model,
                         finish=data.get("stop_reason") or "",
                         usage=Usage(int(usage.get("input_tokens") or 0) + read + write,
                                     int(usage.get("output_tokens") or 0), cached_tokens=read,
                                     cache_write_tokens=write))
