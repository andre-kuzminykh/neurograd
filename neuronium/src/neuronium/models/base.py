"""Provider-neutral model types and the one HTTP helper every live adapter uses."""
from __future__ import annotations

import base64
import http.client
import json
import random
import re
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = ["ToolCall", "Image", "Message", "ToolSpec", "ModelRequest", "Usage", "ModelResponse", "Model",
           "ModelError", "post_json", "strip_think", "merge_extra", "REQUEST_PARAMS", "image_of", "IMAGE_TYPES",
           "MAX_IMAGE_BYTES"]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


# the pictures every provider with vision takes (OpenAI, Anthropic, vLLM's and llama.cpp's multimodal servers)
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
# the largest picture sent: Anthropic refuses one over 5 MB, and base64 adds a third
MAX_IMAGE_BYTES = 3_750_000


@dataclass
class Image:
    """A picture a model that sees is shown (NG-905): its media type, its bytes in base64 and the name it goes by
    (a file's path). The text a message carries is what every model reads; a model without vision is told the name
    instead of the picture (``Ctx.call``)."""

    media_type: str
    data: str  # base64
    name: str = ""
    width: int = 0
    height: int = 0

    @property
    def tokens(self) -> int:
        """An estimate of what the picture costs in a prompt: about one token per 750 pixels, as Anthropic counts,
        and providers scale a large one down to about 1,600; a size that could not be read counts as that."""
        if self.width <= 0 or self.height <= 0:
            return 1600
        return max(85, min(1600, self.width * self.height // 750))

    def url(self) -> str:
        """The picture as a ``data:`` URL (OpenAI's ``image_url``)."""
        return f"data:{self.media_type};base64,{self.data}"


def image_of(data: bytes, name: str = "") -> Image | None:
    """The picture in ``data`` when it is a PNG, a JPEG, a WebP or a GIF, with its size read from its header; None
    for anything else."""
    kind, size = _picture(data)
    if kind is None:
        return None
    return Image(kind, base64.b64encode(data).decode("ascii"), name, *size)


def _picture(data: bytes) -> tuple[str | None, tuple[int, int]]:
    try:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png", struct.unpack(">II", data[16:24])
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return "image/gif", struct.unpack("<HH", data[6:10])
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            chunk = data[12:16]
            if chunk == b"VP8X":
                return "image/webp", (int.from_bytes(data[24:27], "little") + 1,
                                      int.from_bytes(data[27:30], "little") + 1)
            if chunk == b"VP8L":
                bits = int.from_bytes(data[21:25], "little")
                return "image/webp", ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
            if chunk == b"VP8 ":
                w, h = struct.unpack("<HH", data[26:30])
                return "image/webp", (w & 0x3FFF, h & 0x3FFF)
            return "image/webp", (0, 0)
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg", _jpeg_size(data)
    except struct.error:
        pass
    return None, (0, 0)


def _jpeg_size(data: bytes) -> tuple[int, int]:
    """A JPEG's size from its first start-of-frame marker; (0, 0) when none is found."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7 or marker == 0xFF:
            i += 1 if marker == 0xFF else 2
            continue
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + length
    return 0, 0


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    images: list[Image] = field(default_factory=list)  # a user's or a tool's pictures, for a model that sees (NG-905)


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


class Declined(ModelError):
    """The provider's own safeguard would not answer this request. The same request gets the same answer, so it is not
    sent again: what it asks for has to change. A prompt that has a model write out its reasoning is one that some
    providers decline (Anthropic calls it ``reasoning_extraction``)."""


# what a safeguard says, whatever the status it comes with (Anthropic itself answers 200 with a ``stop_reason``)
_DECLINED = re.compile(r"safeguards? flagged|content[_ ]filter|content[_ ]policy|usage polic|reasoning_extraction", re.I)


class CallCut(ModelError):
    """The answer reached the model's output limit in the middle of a call of a tool: no whole call is there to
    make, and the same request would be cut at the same place. The tool loop says so to the model and asks for a
    smaller call (NG-1211). A provider that returns what was written of the call says it with ``cut_off``."""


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
              cancel: threading.Event | None = None, own: bool = False) -> dict[str, Any]:
    """POST JSON and decode the JSON answer; retry rate limits and server errors with backoff.

    With ``cancel`` (the calling run's, ``ModelRequest.cancel``), the wait before a retry, up to a minute on a
    provider's ``Retry-After``, ends as soon as the run is cancelled, with ``ModelError("cancelled")``, and no
    request is sent after that. A request already on the wire runs to its answer or its ``timeout``.

    ``own``: the model runs on a server of the person's. One that gave no answer in time is still at work on it, and
    asking again would only make it slower, so the error says what to change instead."""
    send = transport or _urllib_transport
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Accept": "application/json", **headers}
    host = urllib.parse.urlsplit(url).netloc or url
    last = ""
    for attempt in range(retries + 1):
        try:
            status, raw, resp_headers = send(url, hdrs, body, timeout)
        except (OSError, http.client.HTTPException) as exc:  # the second: an answer cut off on the way
            late = isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)
            last = f"{host} gave no answer in {timeout:g} seconds" if late else f"cannot reach {host}: {exc}"
            if late and own:
                raise ModelError(f"{last}: the model is too slow for this. Give it longer (`model.timeout`, in seconds) or "
                                 "take a smaller one") from exc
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
        last = f"{host} answered {status}: {_in_words(raw) or text}"
        if _DECLINED.search(text):
            raise Declined(last, status=status)
        if status in _RETRY_STATUS and attempt < retries:
            _pause(_backoff(attempt, _retry_after(resp_headers)), sleep, cancel)
            continue
        if status in (400, 413, 422) and _OVERFLOW.search(text):
            raise ContextOverflow(last, status=status)
        raise ModelError(last, status=status, transient=status in _RETRY_STATUS)
    raise ModelError(last, transient=True)


def _in_words(raw: bytes) -> str:
    """What a provider says went wrong, out of the JSON it says it in, with its own word for the kind; "" when there is
    no such message."""
    try:
        said = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        return ""
    if isinstance(said, dict) and isinstance(said.get("error"), (dict, str)):
        said = said["error"]
    if isinstance(said, str):
        return " ".join(said.split())[:600]
    if not isinstance(said, dict) or not isinstance(said.get("message"), str) or not said["message"].strip():
        return ""
    kind = next((str(said[k]) for k in ("type", "code") if isinstance(said.get(k), str) and said[k]), "")
    return " ".join(said["message"].split())[:600] + (f" ({kind[:60]})" if kind else "")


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
