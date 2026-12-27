"""Which model serves which role.

Roles let a cheap model do the leaves and a strong one plan and judge (model routing per task pays: a
router over several models beat a single strong model at equal cost). Purposes map onto roles; the
config's ``roles`` section overrides the default model per role (an entry named after a purpose, such as
``guard``, serves that purpose alone, in place of its role's), and each role may set its own request
parameters (``temperature``, ``max_tokens``, ``top_p``, ``seed``, ``stop``, ``reasoning_effort``, ``extra``)
and connection settings (``timeout``, ``retries``, ``cache``). ``"temperature": null`` says the model takes
no sampling parameters at all.

The config's ``models`` section names models a run may choose instead of ``model`` (a chat's /model): a run's
``_model`` names one, which takes the place of the ``model`` section for that run, under the roles' own sections
as ``model`` would be (a role that names its own model keeps it). An entry on another provider inherits nothing;
``note`` says what the entry is for and is never sent. An unknown name is the default. An entry may say how work is done
on it: ``harness``, settings that take the place of the workspace's in a run on it, and ``roles``, in place of the
config's (a small model that does the work is no judge of it: its critic may be another one, or nobody).
"""
from __future__ import annotations

import ipaddress
import threading
import urllib.parse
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
    "ways": "learner", "ways.choose": "critic",
    "extract": "extractor", "compact": "summarizer",
    "employee.draft": "planner", "preference": "extractor", "preference.propose": "learner",
    "direct": "worker",  # the fast path: one answer, or a request for a plan
}

OWN = {"ollama", "vllm", "sglang", "lmstudio", "llamacpp"}  # servers a person runs
OPENAI_LIKE = {"openai", "openai-compatible", *OWN}
PATIENCE = {True: 600, False: 120}  # seconds for one answer; a person's own server first: a plan can take minutes there


def apart(entry: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """An entry of the config's ``models`` in its parts: the model, the harness of a run on it (settings, never the
    private keys that say whose run it is), its roles."""
    harness, roles = entry.get("harness"), entry.get("roles")
    return ({k: v for k, v in entry.items() if k not in ("note", "harness", "roles")},
            {k: v for k, v in harness.items() if not str(k).startswith("_")} if isinstance(harness, Mapping) else {},
            dict(roles) if isinstance(roles, Mapping) else {})


def role_of(purpose: str) -> str:
    if purpose in PURPOSE_ROLES:
        return PURPOSE_ROLES[purpose]
    return PURPOSE_ROLES.get(purpose.split(".")[0], "worker")


def is_own(provider: str, base_url: str) -> bool:
    """Whether a model runs on a server of the person's: by its provider, or by an address of this computer or network."""
    host = (urllib.parse.urlsplit(base_url).hostname or "").lower()
    try:
        near = ipaddress.ip_address(host).is_private
    except ValueError:
        near = bool(host) and ("." not in host or host.endswith((".local", ".lan", ".internal")))
    return provider in OWN or near


def base_url(cfg: Mapping[str, Any]) -> str:
    """Where an OpenAI-compatible model is asked."""
    provider = str(cfg.get("provider") or "").strip().lower()
    return str(cfg.get("base_url") or DEFAULT_BASE_URLS.get(provider) or DEFAULT_BASE_URLS["openai"]).strip()


def patience(cfg: Mapping[str, Any]) -> float:
    """How many seconds one answer is waited for: as the config says, or by where the model runs."""
    return cfg.get("timeout") or PATIENCE[is_own(str(cfg.get("provider") or "").strip().lower(), base_url(cfg))]


def build_model(cfg: Mapping[str, Any], secret: Callable[[str], str]) -> Model:
    provider = (cfg.get("provider") or "offline").strip().lower()
    if provider in ("offline", "echo", ""):
        return EchoModel()
    name = (cfg.get("name") or "").strip()
    timeout = float(patience(cfg))
    max_tokens = int(cfg.get("max_tokens") or 2048)
    retries = int(cfg["retries"]) if cfg.get("retries") is not None else 3
    if provider in OPENAI_LIKE:
        base = base_url(cfg)
        key = secret(cfg.get("api_key_env") or "") or secret("NEURONIUM_API_KEY")
        if not key and provider in ("openai",):
            key = secret("OPENAI_API_KEY")
        # absent: the engine's deterministic default 0.0; null: the model takes none
        temperature = cfg["temperature"] if "temperature" in cfg else 0.0
        return OpenAICompatModel(name, base, key, timeout=timeout, own=is_own(provider, base), json_mode=bool(cfg.get("json_mode", True)),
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
        self.callers: dict[str, Model] = {}  # a run's own model, brought by its caller (NG-1204), while the run lasts
        self._wrapped: dict[int, Model] = {}

    def preset(self, name: Any) -> str | None:
        """A name in the config's ``models``, or of a model a run's caller brought; None (the default ``model``) for
        any other."""
        if str(name or "") in self.callers:
            return str(name)
        models = self.config.get("models") or {}
        return str(name) if name and isinstance(models, Mapping) and isinstance(models.get(str(name)), Mapping) \
            else None

    def presets(self) -> dict[str, dict[str, Any]]:
        """The config's ``models``: name → its section."""
        models = self.config.get("models") or {}
        return {str(k): dict(v) for k, v in models.items() if isinstance(v, Mapping)} if isinstance(models, Mapping) \
            else {}

    def harness(self, preset: Any) -> dict[str, Any]:
        """The harness settings the config gives a run on this entry of ``models``."""
        name = self.preset(preset)
        return apart(self.presets()[name])[1] if name is not None and name not in self.callers else {}

    def for_role(self, role: str, preset: str | None = None) -> Model:
        model = self._resolve(role, self.preset(preset))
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

    def _resolve(self, role: str, preset: str | None = None) -> Model:
        if preset in self.callers:  # it serves every role of its run, before the config's and a test's
            return self.callers[preset]
        if role in self.fixed:
            return self.fixed[role]
        if self.override is not None:
            return self.override
        key = f"{preset}\x00{role}" if preset else role
        with self._lock:
            if key not in self._cache:
                self._cache[key] = build_model(self.settings(role, preset), self.secret)
            return self._cache[key]

    def settings(self, role: str, preset: str | None = None) -> dict[str, Any]:
        """The model section (or the ``models`` entry a run chose) with the role's own section over it. A role or
        an entry on another provider inherits nothing: one provider's endpoint, key variable or parameters would be
        wrong for the other. A model its run's caller brought says its own limits, and no role's section applies."""
        brought = self.callers.get(str(preset or ""))
        if brought is not None:
            describe = getattr(brought, "settings", None)
            return dict(describe()) if callable(describe) else {"provider": "caller", "name": brought.name}
        base = dict(self.config.get("model") or {})
        chosen, roles = self.presets().get(self.preset(preset) or ""), dict(self.config.get("roles") or {})
        if chosen is not None:
            chosen, _, own_roles = apart(chosen)
            roles.update(own_roles)
            own = str(chosen.get("provider") or "").strip().lower()
            same = not own or own == str(base.get("provider") or "offline").strip().lower()
            base = {**base, **chosen} if same else chosen
        role_cfg = roles.get(role)
        if isinstance(role_cfg, Mapping):
            own = str(role_cfg.get("provider") or "").strip().lower()
            if own and own != str(base.get("provider") or "offline").strip().lower():
                return dict(role_cfg)
            base.update(role_cfg)
        return base

    def params(self, role: str, preset: str | None = None) -> dict[str, Any]:
        """The request parameters the role's config sets (only those it sets: the rest stay the code's or the
        provider's). A ``null`` temperature is kept: it means the model takes none."""
        cfg = self.settings(role, preset)
        return {k: cfg[k] for k in REQUEST_PARAMS if k in cfg}

    def vision(self, role: str, preset: str | None = None) -> bool:
        """Whether the role's model sees pictures: ``vision: true`` in its config (or the model section's) says so
        (NG-905). A model it is not set for is told a picture's name, never sent the picture."""
        return bool(self.settings(role, preset).get("vision"))

    def role_for(self, purpose: str) -> str:
        """The role a purpose is served in: a ``roles`` entry named after the purpose itself, else its role. The
        check before an action can then run on a stronger model while the rest of the critic's work does not."""
        roles = self.config.get("roles") or {}
        return purpose if isinstance(roles, Mapping) and isinstance(roles.get(purpose), Mapping) else role_of(purpose)

    def for_purpose(self, purpose: str, preset: str | None = None) -> Model:
        return self.for_role(self.role_for(purpose), preset)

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
        if "timeout" in line:
            line["timeout"] = patience(cfg)
        return line
