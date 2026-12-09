"""Which model serves which role.

Roles let a cheap model do the leaves and a strong one plan and judge (model routing per task pays: a
router over several models beat a single strong model at equal cost). Purposes map onto roles; the
config's ``roles`` section overrides the default model per role.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping

from .anthropic import AnthropicModel
from .base import Model
from .offline import EchoModel
from .openai_compat import DEFAULT_BASE_URLS, OpenAICompatModel

PURPOSE_ROLES = {
    "plan": "planner", "repair": "planner", "replan": "planner",
    "verify": "critic", "thought.score": "critic", "rag.judge": "critic", "eval": "critic",
    "checklist": "critic", "security": "critic", "skill.judge": "critic",
    "gradient": "learner", "update": "learner", "reflect": "learner", "distill": "learner", "diagnose": "learner",
    "extract": "extractor", "compact": "summarizer",
}

OPENAI_LIKE = {"openai", "openai-compatible", "ollama", "vllm", "lmstudio", "llamacpp"}


def role_of(purpose: str) -> str:
    if purpose in PURPOSE_ROLES:
        return PURPOSE_ROLES[purpose]
    return PURPOSE_ROLES.get(purpose.split(".")[0], "worker")


def build_model(cfg: Mapping[str, Any], secret: Callable[[str], str]) -> Model:
    provider = (cfg.get("provider") or "offline").strip().lower()
    if provider in ("offline", "echo", ""):
        return EchoModel()
    name = (cfg.get("name") or "").strip()
    timeout = float(cfg.get("timeout") or 120)
    max_tokens = int(cfg.get("max_tokens") or 2048)
    if provider in OPENAI_LIKE:
        base = (cfg.get("base_url") or DEFAULT_BASE_URLS.get(provider) or DEFAULT_BASE_URLS["openai"]).strip()
        key = secret(cfg.get("api_key_env") or "") or secret("NEURONIUM_API_KEY")
        if not key and provider in ("openai",):
            key = secret("OPENAI_API_KEY")
        return OpenAICompatModel(name, base, key, timeout=timeout, json_mode=bool(cfg.get("json_mode", True)),
                                 max_tokens=max_tokens)
    if provider == "anthropic":
        key = secret(cfg.get("api_key_env") or "") or secret("NEURONIUM_API_KEY") or secret("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("the anthropic provider needs a key: set ANTHROPIC_API_KEY or model.api_key_env")
        return AnthropicModel(name, key, (cfg.get("base_url") or "").strip() or "https://api.anthropic.com/v1",
                              timeout=timeout, max_tokens=max_tokens)
    raise ValueError(f"unknown model provider {provider!r} (offline, openai, ollama, vllm, lmstudio, anthropic)")


class Router:
    """Resolves a role to a model; one instance per engine, models built lazily and cached."""

    def __init__(self, config: Mapping[str, Any], secret: Callable[[str], str], *,
                 override: Model | None = None, roles: Mapping[str, Model] | None = None) -> None:
        self.config = config
        self.secret = secret
        self.override = override
        self.fixed = dict(roles or {})
        self._cache: dict[str, Model] = {}
        self._lock = threading.Lock()
        self.wrap: Callable[[Model], Model] | None = None  # e.g. a benchmark's response cache around every model
        self._wrapped: dict[int, Model] = {}

    def for_role(self, role: str) -> Model:
        model = self._resolve(role)
        if self.wrap is None:
            return model
        with self._lock:
            if id(model) not in self._wrapped:
                self._wrapped[id(model)] = self.wrap(model)
            return self._wrapped[id(model)]

    def unwrap(self) -> None:
        with self._lock:
            self.wrap = None
            self._wrapped.clear()

    def _resolve(self, role: str) -> Model:
        if role in self.fixed:
            return self.fixed[role]
        if self.override is not None:
            return self.override
        with self._lock:
            if role not in self._cache:
                base = dict(self.config.get("model") or {})
                role_cfg = (self.config.get("roles") or {}).get(role)
                if role_cfg:
                    base.update(role_cfg)
                self._cache[role] = build_model(base, self.secret)
            return self._cache[role]

    def for_purpose(self, purpose: str) -> Model:
        return self.for_role(role_of(purpose))

    @property
    def offline(self) -> bool:
        return self.for_role("worker").offline

    def describe(self) -> dict[str, Any]:
        model = self.config.get("model") or {}
        return {"provider": model.get("provider", "offline"), "name": model.get("name") or "",
                "base_url": model.get("base_url") or "", "roles": sorted((self.config.get("roles") or {}).keys()),
                "offline": self.offline}
