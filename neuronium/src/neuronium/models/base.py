"""Provider-neutral model types and the one HTTP helper every live adapter uses."""
from __future__ import annotations

import json
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = ["ToolCall", "Message", "ToolSpec", "ModelRequest", "Usage", "ModelResponse", "Model",
           "ModelError", "post_json", "strip_think", "merge_extra", "REQUEST_PARAMS"]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ModelRequest:
    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    json: bool = False
    temperature: float | None = None  # None: the role's setting, else the provider adapter's default
    max_tokens: int | None = None
    purpose: str = "answer"  # labels the call; never sent to a provider
    role: str = "worker"
    top_p: float | None = None
    seed: int | None = None
    stop: list[str] | None = None
    reasoning_effort: str | None = None  # OpenAI ``reasoning_effort``; Anthropic ``output_config.effort``
    extra: dict[str, Any] = field(default_factory=dict)  # provider-specific body fields, sent as given
    # set when the run making the call is cancelled: a wait before a retry ends on it. Never sent to a provider
    cancel: threading.Event | None = field(default=None, repr=False, compare=False)


# what a role's config may set for each request it makes (``roles.critic.temperature`` …); the code's own value,
# where it gives one (a reasoning strategy samples at 0.7), wins over the role's
REQUEST_PARAMS = ("temperature", "max_tokens", "top_p", "seed", "stop", "reasoning_effort", "extra")


@dataclass
class Usage:
    input_tokens: int = 0  # every prompt token, read from a prompt cache or not
    output_tokens: int = 0
    cached_tokens: int = 0  # prompt tokens the provider read from its prompt cache (billed at a fraction)
    cache_write_tokens: int = 0  # prompt tokens written to it (Anthropic bills the write at a premium)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


def merge_extra(body: dict[str, Any], extra: dict[str, Any] | None) -> dict[str, Any]:
    """Add a role's provider-specific fields to a request body; a dict value merges one level deep."""
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(body.get(key), dict):
            body[key] = {**body[key], **value}
        else:
            body[key] = value
    return body


@dataclass
class ModelResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    finish: str = ""

    @property
    def cut_off(self) -> bool:
        """The answer stopped at the output limit, not where the model meant to stop (OpenAI-compatible APIs say
        ``length``, Anthropic says ``max_tokens``)."""
        return self.finish in ("length", "max_tokens")


class ModelError(RuntimeError):
    """A provider call failed in a way retries could not fix. ``status``: the provider's HTTP status, when it
    answered; ``transient``: a later attempt may work (the network, a rate limit, a server's error, an answer that
    was not JSON), which the tool loop's step retry reads (NG-505); a key, a request or a model the provider refuses
    is not."""

    def __init__(self, message: str = "", *, status: int | None = None, transient: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.transient = transient


class ContextOverflow(ModelError):
    """The provider refused the request as longer than the model's context window (an HTTP 400, 413 or 422 whose
    text says so). The tool loop compacts its transcript hard once and asks again; a second one stops the run with
    ``context_overflow``."""


# what OpenAI, vLLM, SGLang, llama.cpp's server, LM Studio, Anthropic and DeepSeek answer to a prompt over the window
_OVERFLOW = re.compile(r"context[_ ]length|maximum context|context window|context size|too many tokens|"
                       r"prompt is too long|input is too long|exceeds? the (?:available )?context", re.I)


class Truncated(ValueError):
    """A JSON answer was cut off at the output limit, even after one retry with a larger one.

    A ``ValueError``, so a caller that handles an unparseable answer handles this one too; the planner catches it
    by name and asks for a shorter plan that it continues later."""


class Model:
    """A chat model. ``offline`` models are deterministic stand-ins: components use heuristics instead."""

    name = "model"
    offline = False

    def complete(self, request: ModelRequest) -> ModelResponse:  # pragma: no cover - interface
        raise NotImplementedError


Transport = Callable[[str, dict, bytes, float], tuple[int, bytes, dict]]

_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def _urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes, dict]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers or {})


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], *, timeout: float = 120.0,
              retries: int = 3, transport: Transport | None = None, sleep: Callable[[float], None] = time.sleep,
              cancel: threading.Event | None = None) -> dict[str, Any]:
    """POST JSON and decode the JSON answer; retry rate limits and server errors with backoff.

    With ``cancel`` (the calling run's, ``ModelRequest.cancel``), the wait before a retry, up to a minute on a
    provider's ``Retry-After``, ends as soon as the run is cancelled, with ``ModelError("cancelled")``, and no
    request is sent after that. A request already on the wire runs to its answer or its ``timeout``."""
    send = transport or _urllib_transport
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Accept": "application/json", **headers}
    host = urllib.parse.urlsplit(url).netloc or url
    last = ""
    for attempt in range(retries + 1):
        try:
            status, raw, resp_headers = send(url, hdrs, body, timeout)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = f"cannot reach {host}: {exc}"
            if attempt < retries:
                _pause(_backoff(attempt, None), sleep, cancel)
                continue
            raise ModelError(last, transient=True) from exc
        if 200 <= status < 300:
            try:
                return json.loads(raw.decode("utf-8") or "{}")
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ModelError(f"{host} answered with something that is not JSON", status=status,
                                 transient=True) from exc
        text = raw.decode("utf-8", errors="replace")[:600]
        last = f"{host} answered {status}: {text}"
        if status in _RETRY_STATUS and attempt < retries:
            _pause(_backoff(attempt, _retry_after(resp_headers)), sleep, cancel)
            continue
        if status in (400, 413, 422) and _OVERFLOW.search(text):
            raise ContextOverflow(last, status=status)
        raise ModelError(last, status=status, transient=status in _RETRY_STATUS)
    raise ModelError(last, transient=True)


def _pause(seconds: float, sleep: Callable[[float], None], cancel: threading.Event | None) -> None:
    """The wait before a retry: on the run's cancel event when there is one, which wakes it at once."""
    if cancel is None:
        sleep(seconds)
    elif cancel.wait(seconds):
        raise ModelError("cancelled")


def _retry_after(headers: dict) -> float | None:
    for key, value in (headers or {}).items():
        if key.lower() == "retry-after":
            try:
                return min(60.0, float(value))
            except (TypeError, ValueError):
                return None
    return None


def _backoff(attempt: int, hint: float | None) -> float:
    if hint is not None:
        return hint
    return min(30.0, 0.8 * (2 ** attempt)) * (0.75 + random.random() / 2)


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_think(text: str) -> str:
    """Drop ``<think>…</think>`` blocks some local reasoning models put into their answer; the reasoning before a
    lone ``</think>`` too (the server put ``<think>`` into the prompt, as Qwen3's template does), and reasoning
    the output limit cut off before it closed."""
    text = _THINK.sub("", text or "")
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.I)[-1]
    if text.lstrip().lower().startswith("<think>"):
        return ""
    return text.strip()
