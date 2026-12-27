"""Any OpenAI-compatible chat endpoint: OpenAI, vLLM, SGLang, Ollama, LM Studio, llama.cpp server, gateways.

For closed perimeters point ``base_url`` at the local server; no key is needed when it asks for none. A model of
your own served without the server's tool-call parser (vLLM without ``--enable-auto-tool-choice``, llama.cpp
without ``--jinja``) writes its tool calls into the text; they are read from there (:func:`text_tool_calls`).
"""
from __future__ import annotations

import json
import re
from typing import Any

from .base import (Declined, Image, Message, Model, ModelRequest, ModelResponse, ToolCall, Transport, Usage, merge_extra,
                   post_json, strip_think)

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
    "lmstudio": "http://localhost:1234/v1",
    "llamacpp": "http://localhost:8080/v1",
    "sglang": "http://localhost:30000/v1",
}


class OpenAICompatModel(Model):
    def __init__(self, name: str, base_url: str, api_key: str = "", *, timeout: float = 120.0,
                 json_mode: bool = True, max_tokens: int = 2048, transport: Transport | None = None,
                 retries: int = 3, temperature: float | None = 0.0, token_param: str = "max_tokens",
                 own: bool = False) -> None:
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
        self.own = own  # on a server of the person's: slow, and never asked the same twice (``post_json``)
        # the default temperature; None: the model takes no sampling parameters (OpenAI's reasoning models)
        self.temperature = temperature
        self.token_param = token_param or "max_tokens"  # reasoning models want "max_completion_tokens"

    def payload(self, request: ModelRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.name,
            "messages": to_messages(request.messages),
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
                         cancel=request.cancel, own=self.own)
        response = parse_response(data, self.name)
        if request.tools and not response.tool_calls:
            response = text_tool_calls(response, request.tools)
        return response


def to_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Neutral messages as the chat API's. A message with pictures has a list of content parts, its text first and
    each picture an ``image_url`` with a ``data:`` URL (NG-905). The API takes a tool's answer as text only, so the
    pictures of the tool messages that answer one turn follow them in one user message, each named after its call."""
    out: list[dict[str, Any]] = []
    shown: list[tuple[Message, Image]] = []
    for m in messages:
        if shown and m.role != "tool":
            out.append(_shown(shown))
            shown = []
        out.append(_message(m))
        if m.role == "tool":
            shown += [(m, image) for image in m.images]
    if shown:
        out.append(_shown(shown))
    return out


def _parts(text: str, images: list[Image]) -> list[dict[str, Any]]:
    return ([{"type": "text", "text": text}] if text else []) + [
        {"type": "image_url", "image_url": {"url": image.url()}} for image in images]


def _shown(shown: list[tuple[Message, Image]]) -> dict[str, Any]:
    from .. import prompts

    parts: list[dict[str, Any]] = []
    for m, image in shown:
        parts += _parts(prompts.picture_of_call(m.name or "", m.tool_call_id or "", image.name), [image])
    return {"role": "user", "content": parts}


def _message(m: Message) -> dict[str, Any]:
    if m.role == "tool":
        return {"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content}
    if m.role == "assistant" and m.tool_calls:
        # "" rather than null: llama.cpp's servers refuse a null content, and Qwen's chat template fails on one
        return {"role": "assistant", "content": m.content or "", "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
            for c in m.tool_calls]}
    if m.images and m.role == "user":
        return {"role": "user", "content": _parts(m.content, m.images)}
    return {"role": m.role, "content": m.content}


def parse_response(data: dict[str, Any], model: str) -> ModelResponse:
    choices = data.get("choices") or []
    if not choices:
        return ModelResponse(text="", model=model, finish="empty")
    choice = choices[0]
    msg = choice.get("message") or {}
    if choice.get("finish_reason") == "content_filter" and not msg.get("content") and not msg.get("tool_calls"):
        raise Declined("the provider's safeguard declined this request (content_filter)")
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


_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def text_tool_calls(response: ModelResponse, tools: list[Any]) -> ModelResponse:
    """Tool calls a model wrote as text, when the server did not parse them: ``<tool_call>{"name": …,
    "arguments": …}</tool_call>`` (Qwen, Hermes and many open models), ``<tool_call><function=name><parameter=x>
    …</parameter></function></tool_call>`` (Qwen3-Coder), or an answer that is nothing but such a JSON object.
    Only the tools of the request are taken; the calls are taken out of the text. Nothing found: the response as
    it is."""
    known = {t.name: t for t in tools}
    text = response.text or ""
    calls: list[ToolCall] = []

    def take(name: Any, args: Any) -> bool:
        if isinstance(name, str) and name in known and isinstance(args, dict):
            calls.append(ToolCall(id=f"call_{len(calls)}", name=name, arguments=args))
            return True
        return False

    def json_call(raw: str) -> bool:
        try:
            data = json.loads(raw)
        except ValueError:
            return False
        if not isinstance(data, dict):
            return False
        args = data.get("arguments", data.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return False
        return take(data.get("name"), args)

    def xml_call(raw: str) -> bool:
        found = _FUNCTION.search(raw)
        if not found or found.group(1) not in known:
            return False
        props = ((known[found.group(1)].parameters or {}).get("properties") or {})
        args: dict[str, Any] = {}
        for key, value in _PARAMETER.findall(found.group(2)):
            kind = (props.get(key) or {}).get("type") if isinstance(props.get(key), dict) else None
            if kind != "string":
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            args[key] = value
        return take(found.group(1), args)

    if "<tool_call>" in text:
        for block in _CALL.findall(text):
            json_call(block) or xml_call(block)
        if calls:
            text = _CALL.sub("", text).strip()
    elif text.strip().startswith("{") and json_call(text.strip()):
        text = ""
    if not calls:
        return response
    response.tool_calls = calls
    response.text = text
    if response.finish in ("", "stop"):
        response.finish = "tool_calls"
    return response
