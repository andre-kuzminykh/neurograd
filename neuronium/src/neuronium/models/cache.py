"""A response cache for benchmarks: the same request to the same model gets the same answer, from disk.

A benchmark that compares two harness variants should spend its noise budget on the variants, not on the model
sampling differently between them; and a rerun of a benchmark should cost nothing and change nothing. Requests
are keyed by the model's name and everything it is sent (messages, tools, JSON mode, temperature, purpose), so a
different model or a different prompt is a different key — a cache never hides a change of what was asked.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..store import Store, loads
from ..util import canonical_json, now
from .base import Model, ModelRequest, ModelResponse, ToolCall, Usage


class CachedModel(Model):
    def __init__(self, inner: Model, store: Store, *, namespace: str = "") -> None:
        self.inner = inner
        self.store = store
        self.namespace = namespace
        self.name = inner.name
        self.offline = inner.offline
        self.hits = 0
        self.misses = 0
        store.execute("CREATE TABLE IF NOT EXISTS model_cache (key TEXT PRIMARY KEY, model TEXT, response TEXT, "
                      "created TEXT)")

    def key(self, request: ModelRequest) -> str:
        body = {"ns": self.namespace, "model": self.inner.name, "purpose": request.purpose, "json": request.json,
                "temperature": request.temperature, "max_tokens": request.max_tokens,
                **{k: v for k, v in (("top_p", request.top_p), ("seed", request.seed), ("stop", request.stop),
                                     ("reasoning_effort", request.reasoning_effort),
                                     ("extra", request.extra or None)) if v is not None},
                "tools": [{"name": t.name, "parameters": t.parameters} for t in request.tools],
                "messages": [{"role": m.role, "content": m.content, "name": m.name, "tool_call_id": m.tool_call_id,
                              "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in m.tool_calls]}
                             for m in request.messages]}
        return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()

    def complete(self, request: ModelRequest) -> ModelResponse:
        key = self.key(request)
        row = self.store.one("SELECT response FROM model_cache WHERE key=?", [key])
        if row:
            self.hits += 1
            return _response(loads(row["response"], {}) or {})
        response = self.inner.complete(request)
        self.misses += 1
        self.store.insert("model_cache", {"key": key, "model": self.inner.name, "response": _dump(response),
                                          "created": now()}, replace=True)
        return response


def _dump(r: ModelResponse) -> str:
    return json.dumps({"text": r.text, "model": r.model, "finish": r.finish,
                       "usage": [r.usage.input_tokens, r.usage.output_tokens, r.usage.cached_tokens,
                                 r.usage.cache_write_tokens],
                       "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in r.tool_calls]},
                      ensure_ascii=False)


def _response(d: dict[str, Any]) -> ModelResponse:
    usage = list(d.get("usage") or []) + [0, 0, 0, 0]  # entries written before the cache fields have two
    return ModelResponse(text=str(d.get("text") or ""), model=str(d.get("model") or ""),
                         finish=str(d.get("finish") or ""),
                         usage=Usage(int(usage[0]), int(usage[1]), int(usage[2]), int(usage[3])),
                         tool_calls=[ToolCall(str(c.get("id") or ""), str(c["name"]), dict(c.get("arguments") or {}))
                                     for c in d.get("tool_calls") or []])
