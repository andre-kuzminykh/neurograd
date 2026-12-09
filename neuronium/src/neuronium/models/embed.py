"""Text embeddings: a deterministic offline hashing embedder and an OpenAI-compatible client.

The hashing embedder (words + character trigrams, signed feature hashing) needs no model and no network;
it is lexical, not semantic — plug a real embedding model for semantic recall.
"""
from __future__ import annotations

import math
import zlib
from array import array
from typing import Any, Callable, Mapping, Sequence

from ..util import tokenize
from .base import Transport, post_json


class HashingEmbedder:
    name = "hashing"
    offline = True
    min_similarity = 0.2  # hash collisions and stray trigrams: unrelated short texts stay below it (p99.9)

    def __init__(self, dim: int = 1024) -> None:
        self.dim = int(dim)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in tokenize(text):
            self._add(vec, "w:" + word, 1.0)
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                self._add(vec, "t:" + padded[i:i + 3], 0.35)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _add(self, vec: list[float], feature: str, weight: float) -> None:
        h = zlib.crc32(feature.encode("utf-8"))
        vec[h % self.dim] += weight if (h >> 31) & 1 else -weight


class OpenAICompatEmbedder:
    offline = False

    def __init__(self, name: str, base_url: str, api_key: str = "", *, transport: Transport | None = None,
                 batch: int = 64, timeout: float = 60.0) -> None:
        if not name:
            raise ValueError("an embedding model needs a name (embeddings.name or NEURONIUM_EMBED_MODEL)")
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.transport = transport
        self.batch = batch
        self.timeout = timeout
        self.dim = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        for i in range(0, len(texts), self.batch):
            chunk = list(texts[i:i + self.batch])
            data = post_json(f"{self.base_url}/embeddings", headers, {"model": self.name, "input": chunk},
                             timeout=self.timeout, transport=self.transport)
            rows = sorted(data.get("data") or [], key=lambda r: r.get("index", 0))
            out.extend([list(map(float, r["embedding"])) for r in rows])
        if out:
            self.dim = len(out[0])
        return out


def build_embedder(cfg: Mapping[str, Any], secret: Callable[[str], str]) -> Any:
    provider = (cfg.get("provider") or "hashing").lower()
    if provider in ("hashing", "offline", ""):
        return HashingEmbedder(int(cfg.get("dim") or 1024))
    base = cfg.get("base_url") or ("http://localhost:11434/v1" if provider == "ollama" else "https://api.openai.com/v1")
    key = secret(cfg.get("api_key_env") or "") or secret("NEURONIUM_API_KEY") or secret("OPENAI_API_KEY")
    return OpenAICompatEmbedder(cfg.get("name") or "", base, key)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def pack(vec: Sequence[float]) -> bytes:
    return array("f", vec).tobytes()


def unpack(blob: bytes) -> list[float]:
    return list(floats(blob))


def floats(blob: bytes) -> "array[float]":
    """A packed vector as a float32 array, for vectors held in memory: a list of Python floats takes eight times
    the room (32 bytes a number, not 4) — 2.6 GB for the 81,000 vectors of a 12,000-passage graph."""
    arr = array("f")
    arr.frombytes(blob)
    return arr
