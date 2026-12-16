"""Any OpenAI-compatible chat endpoint: OpenAI, vLLM, Ollama, LM Studio, llama.cpp server, gateways.

For closed perimeters point ``base_url`` at the local server; no key is needed when it asks for none.
"""
from __future__ import annotations

import json
from typing import Any

from .base import (Message, Model, ModelRequest, ModelResponse, ToolCall, Transport, Usage, merge_extra, post_json,
                   strip_think)

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
    "lmstudio": "http://localhost:1234/v1",
}


class OpenAICompatModel(Model):
    def __init__(self, name: str, base_url: str, api_key: str = "", *, timeout: float = 120.0,
                 json_mode: bool = True, max_tokens: int = 2048, transport: Transport | None = None,
                 retries: int = 3, temperature: float | None = 0.0, token_param: str = "max_tokens") -> None:
        if not name:
            raise ValueError("an OpenAI-compatible model needs a model name (model.name or NEURONIUM_MODEL)")
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.json_mode = json_mode
        self.max_tokens = max_tokens
        self.transport = transport
        self.retries = retries
        # the default temperature; None: the model takes no sampling parameters (OpenAI's reasoning models)
        self.temperature = temperature
        self.token_param = token_param or "max_tokens"  # reasoning models want "max_completion_tokens"

    def payload(self, request: ModelRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.name,
            "messages": [_message(m) for m in request.messages],
            self.token_param: request.max_tokens or self.max_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature if request.temperature is None else request.temperature
            if request.top_p is not None:
                body["top_p"] = request.top_p
        if request.seed is not None:
            body["seed"] = request.seed
        if request.stop:
            body["stop"] = list(request.stop)
        if request.reasoning_effort:
            body["reasoning_effort"] = request.reasoning_effort
        if request.tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}} for t in request.tools]
        elif request.json and self.json_mode:
            body["response_format"] = {"type": "json_object"}
        return merge_extra(body, request.extra)

    def complete(self, request: ModelRequest) -> ModelResponse:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = post_json(f"{self.base_url}/chat/completions", headers, self.payload(request),
                         timeout=self.timeout, retries=self.retries, transport=self.transport,
                         cancel=request.cancel)
        return parse_response(data, self.name)


def _message(m: Message) -> dict[str, Any]:
    if m.role == "tool":
        return {"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content}
    if m.role == "assistant" and m.tool_calls:
        return {"role": "assistant", "content": m.content or None, "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
            for c in m.tool_calls]}
    return {"role": m.role, "content": m.content}


def parse_response(data: dict[str, Any], model: str) -> ModelResponse:
    choices = data.get("choices") or []
    if not choices:
        return ModelResponse(text="", model=model, finish="empty")
    choice = choices[0]
    msg = choice.get("message") or {}
    calls = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            args = {"_raw": raw}
        calls.append(ToolCall(id=tc.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args))
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}  # OpenAI and vLLM report the prompt-cache hits here
    cached = details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0  # DeepSeek: at the top
    return ModelResponse(
        text=strip_think(msg.get("content") or ""), tool_calls=calls, model=data.get("model") or model,
        finish=choice.get("finish_reason") or "",
        usage=Usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0),
                    cached_tokens=int(cached)))
