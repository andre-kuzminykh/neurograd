"""Which model serves which role.

Roles let a cheap model do the leaves and a strong one plan and judge (model routing per task pays: a
router over several models beat a single strong model at equal cost). Purposes map onto roles; the
config's ``roles`` section overrides the default model per role (an entry named after a purpose, such as
``guard``, serves that purpose alone, in place of its role's), and each role may set its own request
parameters (``temperature``, ``max_tokens``, ``top_p``, ``seed``, ``stop``, ``reasoning_effort``, ``extra``)
and connection settings (``timeout``, ``retries``, ``cache``). ``"temperature": null`` says the model takes
no sampling parameters at all.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping

from .anthropic import AnthropicModel
from .base import REQUEST_PARAMS, Model
from .offline import EchoModel
from .openai_compat import DEFAULT_BASE_URLS, OpenAICompatModel

PURPOSE_ROLES = {
    "plan": "planner", "repair": "planner", "replan": "planner",
    "verify": "critic", "guard": "critic", "thought.score": "critic", "rag.judge": "critic", "eval": "critic",
    "checklist": "critic", "security": "critic", "skill.judge": "critic",
    "gradient": "learner", "update": "learner", "reflect": "learner", "distill": "learner", "diagnose": "learner",
    "extract": "extractor", "compact": "summarizer",
    "direct": "worker",  # the fast path: one answer, or a request for a plan
}

OPENAI_LIKE = {"openai", "openai-compatible", "ollama", "vllm", "sglang", "lmstudio", "llamacpp"}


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
    retries = int(cfg["retries"]) if cfg.get("retries") is not None else 3
    if provider in OPENAI_LIKE:
        base = (cfg.get("base_url") or DEFAULT_BASE_URLS.get(provider) or DEFAULT_BASE_URLS["openai"]).strip()
        key = secret(cfg.get("api_key_env") or "") or secret("NEURONIUM_API_KEY")
        if not key and provider in ("openai",):
            key = secret("OPENAI_API_KEY")
        # absent: the engine's deterministic default 0.0; null: the model takes none
        temperature = cfg["temperature"] if "temperature" in cfg else 0.0
        return OpenAICompatModel(name, base, key, timeout=timeout, json_mode=bool(cfg.get("json_mode", True)),
                                 max_tokens=max_tokens, retries=retries,
                                 temperature=None if temperature is None else float(temperature),
                                 token_param=str(cfg.get("token_param") or "max_tokens"))
    if provider == "anthropic":
        key = secret(cfg.get("api_key_env") or "") or secret("NEURONIUM_API_KEY") or secret("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("the anthropic provider needs a key: set ANTHROPIC_API_KEY or model.api_key_env")
        temperature = cfg.get("temperature")  # absent or null: none sent (current Claude models reject it)
        return AnthropicModel(name, key, (cfg.get("base_url") or "").strip() or "https://api.anthropic.com/v1",
                              timeout=timeout, max_tokens=max_tokens, retries=retries,
                              temperature=None if temperature is None else float(temperature),
                              cache=cfg.get("cache", True))
    raise ValueError(f"unknown model provider {provider!r} "
                     "(offline, openai, openai-compatible, ollama, vllm, sglang, llamacpp, lmstudio, anthropic)")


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
                self._cache[role] = build_model(self.settings(role), self.secret)
            return self._cache[role]

    def settings(self, role: str) -> dict[str, Any]:
        """The model section with the role's own section over it. A role on another provider inherits nothing:
        one provider's endpoint, key variable or parameters would be wrong for the other."""
        base = dict(self.config.get("model") or {})
        role_cfg = (self.config.get("roles") or {}).get(role)
        if isinstance(role_cfg, Mapping):
            own = str(role_cfg.get("provider") or "").strip().lower()
            if own and own != str(base.get("provider") or "offline").strip().lower():
                return dict(role_cfg)
            base.update(role_cfg)
        return base

    def params(self, role: str) -> dict[str, Any]:
        """The request parameters the role's config sets (only those it sets: the rest stay the code's or the
        provider's). A ``null`` temperature is kept: it means the model takes none."""
        cfg = self.settings(role)
        return {k: cfg[k] for k in REQUEST_PARAMS if k in cfg}

    def vision(self, role: str) -> bool:
        """Whether the role's model sees pictures: ``vision: true`` in its config (or the model section's) says so
        (NG-905). A model it is not set for is told a picture's name, never sent the picture."""
        return bool(self.settings(role).get("vision"))

    def role_for(self, purpose: str) -> str:
        """The role a purpose is served in: a ``roles`` entry named after the purpose itself, else its role. The
        check before an action can then run on a stronger model while the rest of the critic's work does not."""
        roles = self.config.get("roles") or {}
        return purpose if isinstance(roles, Mapping) and isinstance(roles.get(purpose), Mapping) else role_of(purpose)

    def for_purpose(self, purpose: str) -> Model:
        return self.for_role(self.role_for(purpose))

    @property
    def offline(self) -> bool:
        return self.for_role("worker").offline

    def describe(self) -> dict[str, Any]:
        model = self.config.get("model") or {}
        roles = self.config.get("roles") or {}
        return {"provider": model.get("provider", "offline"), "name": model.get("name") or "",
                "base_url": model.get("base_url") or "", "roles": sorted(roles.keys()),
                "role_models": {r: self.role_line(r) for r in sorted(roles)}, "offline": self.offline}

    def role_line(self, role: str) -> dict[str, Any]:
        """What serves a role: provider, model name and the parameters its config sets (never a key)."""
        cfg = self.settings(role)
        line = {"provider": cfg.get("provider", "offline"), "name": cfg.get("name") or ""}
        line.update({k: cfg[k] for k in (*REQUEST_PARAMS, "timeout", "retries", "cache", "vision") if k in cfg})
        return line
