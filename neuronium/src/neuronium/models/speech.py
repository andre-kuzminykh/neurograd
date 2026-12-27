"""Speech to text, for a voice message: any OpenAI-compatible ``/audio/transcriptions`` endpoint.

The config's ``speech`` section: ``provider`` ``openai`` (OpenAI, a gateway, Groq at its ``/openai/v1``, or a local
server such as speaches at ``base_url``), ``name`` the model (``whisper-1`` by default), ``language`` a hint ("ru",
"en"; empty: detected), ``api_key_env`` the variable with the key (default ``OPENAI_API_KEY``; a local server may
ask for none). No provider: no transcription, and the caller says how to turn it on. Standard library only.
"""
from __future__ import annotations

import http.client
import json
import re
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable

Transport = Callable[[str, "bytes | None", "dict[str, str]", float], "tuple[int, bytes]"]
MAX_AUDIO = 25 * 1024 * 1024  # OpenAI's limit for one file


class SpeechError(Exception):
    pass


def urllib_transport(url: str, data: bytes | None, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - the configured endpoint
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(100_000)


def enabled(cfg: dict[str, Any] | None) -> bool:
    return str((cfg or {}).get("provider") or "").strip().lower() not in ("", "none", "off")


def transcribe(cfg: dict[str, Any], secret: Callable[[str], str], audio: bytes, filename: str = "voice.ogg", *,
               transport: Transport | None = None) -> str:
    """The text of ``audio``; SpeechError with a sentence a person can act on when it cannot be had."""
    provider = str(cfg.get("provider") or "").strip().lower()
    if not enabled(cfg):
        raise SpeechError("speech to text is off: set speech.provider (see `neuronium setup`)")
    if provider not in ("openai", "openai-compatible", "groq", "local"):
        raise SpeechError(f"unknown speech provider {provider!r} (openai, groq, local)")
    if len(audio) > MAX_AUDIO:
        raise SpeechError("the recording is longer than a transcription takes at once (25 MB)")
    base = str(cfg.get("base_url") or {"groq": "https://api.groq.com/openai/v1"}.get(provider)
               or "https://api.openai.com/v1").rstrip("/")
    var = str(cfg.get("api_key_env") or ("GROQ_API_KEY" if provider == "groq" else
                                         "" if provider == "local" else "OPENAI_API_KEY"))
    key = secret(var) if var else ""
    if var and not key and provider != "local":
        raise SpeechError(f"speech to text needs a key in {var}")
    model = str(cfg.get("name") or ("whisper-large-v3" if provider == "groq" else "whisper-1"))
    fields = {"model": model, "response_format": "json"}
    if cfg.get("language"):
        fields["language"] = str(cfg["language"])
    boundary = uuid.uuid4().hex
    body = bytearray()
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    safe = re.sub(r'["\r\n]', "_", filename) or "voice.ogg"
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{safe}\"\r\n"
             "Content-Type: application/octet-stream\r\n\r\n").encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    send = transport or urllib_transport
    try:
        status, raw = send(f"{base}/audio/transcriptions", bytes(body), headers, float(cfg.get("timeout") or 120))
    except (OSError, http.client.HTTPException) as exc:
        raise SpeechError(f"cannot reach the speech model: {type(exc).__name__}") from None
    try:
        data = json.loads(raw or b"{}")
    except ValueError:
        data = {}
    if status != 200:
        why = {401: "the key was refused", 413: "the recording is too long", 429: "too many requests for now"}
        raise SpeechError(f"the speech model said: {why.get(status, f'HTTP {status}')}")
    text = " ".join(str((data or {}).get("text") or "").split())
    if not text:
        raise SpeechError("nothing was heard in the recording")
    return text
