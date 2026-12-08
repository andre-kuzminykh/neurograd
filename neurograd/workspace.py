"""Where a workspace lives and how it is configured.

A workspace is a ``.neurograd/`` folder: ``config.json``, the SQLite memory, eval suites and
exported skills. Like git, the nearest one above the current folder wins; without one the global
``~/.neurograd`` is used, so ``neurograd run`` works anywhere.

Secrets never live in the config: it names the *environment variable* that holds a key
(``api_key_env``), and MCP / API settings refer to variables as ``${NAME}``.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Mapping

DIRNAME = ".neurograd"

DEFAULT_CONFIG: dict[str, Any] = {
    "model": {"provider": "offline", "name": "", "base_url": "", "api_key_env": "",
              "timeout": 120, "json_mode": True, "max_tokens": 2048},
    "roles": {},
    "embeddings": {"provider": "hashing", "dim": 1024, "name": "", "base_url": "", "api_key_env": "",
                   "min_similarity": None},
    "harness": {
        "engine": "auto", "strategy": "cot", "k": 3, "verify": True, "max_depth": 1, "max_ops": 12,
        "max_total_ops": 60, "max_llm_calls": 80, "max_seconds": 900, "max_replans": 1,
        "max_edits": 3, "max_turns": 12, "parallel": 4, "tool_top_k": 12, "use_memory": True,
        "use_cases": True, "use_playbook": True, "skill_threshold": 0.55, "context_tokens": 24000,
        "max_foreach": 20, "refine": True,
    },
    "ingest": {"extract": "auto", "chunk_chars": 1200, "overlap": 150, "max_llm_chunks": 200,
               "max_file_bytes": 5_000_000},
    "memory": {"episodes": True, "rag_types": ["chunk", "note"]},
    "trace": {"full": True, "max_chars": 20000},
    "permissions": {"mode": "ask", "allow": [], "deny": []},
    "mcp_servers": {},
    "apis": {},
    "learn": {"gate": "eval", "no_eval": "low-risk", "promote_after": 2, "retire_after": 3,
              "auto_skills": True, "max_prompt_rules": 8, "tolerance": 0.0, "on_feedback": "auto",
              "crystallize_min_score": 0.7, "max_gradients": 8, "explore": True},
    "server": {"host": "127.0.0.1", "port": 8765, "token_env": "NEUROGRAD_API_TOKEN",
               "approval_timeout": 300},
}

# Environment variables that override the config at load time (never written back).
ENV_OVERRIDES = {
    "NEUROGRAD_PROVIDER": ("model", "provider"),
    "NEUROGRAD_MODEL": ("model", "name"),
    "NEUROGRAD_BASE_URL": ("model", "base_url"),
    "NEUROGRAD_API_KEY_ENV": ("model", "api_key_env"),
    "NEUROGRAD_EMBED_PROVIDER": ("embeddings", "provider"),
    "NEUROGRAD_EMBED_MODEL": ("embeddings", "name"),
    "NEUROGRAD_EMBED_BASE_URL": ("embeddings", "base_url"),
    "NEUROGRAD_PERMISSIONS": ("permissions", "mode"),
}


def deep_merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Workspace:
    def __init__(self, home: Path, project_root: Path, config: dict[str, Any] | None = None,
                 *, env: Mapping[str, str] | None = None) -> None:
        self.home = Path(home)
        self.project_root = Path(project_root)
        self.env = dict(os.environ if env is None else env)
        file_cfg = {}
        cfg_path = self.home / "config.json"
        if config is None and cfg_path.exists():
            try:
                file_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise ValueError(f"cannot read {cfg_path}: {exc}") from exc
        self.file_config = config if config is not None else file_cfg
        self.config = deep_merge(DEFAULT_CONFIG, self.file_config)
        for var, (section, key) in ENV_OVERRIDES.items():
            value = self.env.get(var, "").strip()
            if value:
                self.config[section][key] = value

    # -- locations -------------------------------------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.home / "neurograd.db"

    @property
    def evals_dir(self) -> Path:
        return self.home / "evals"

    @property
    def skills_dir(self) -> Path:
        return self.home / "skills"

    # -- discovery ---------------------------------------------------------------------------------
    @classmethod
    def find(cls, start: str | Path | None = None, explicit: str | Path | None = None,
             env: Mapping[str, str] | None = None) -> "Workspace":
        environ = dict(os.environ if env is None else env)
        if explicit:
            home = Path(explicit).expanduser().resolve()
            if home.name != DIRNAME and (home / DIRNAME).is_dir():
                home = home / DIRNAME
            return cls(home, home.parent if home.name == DIRNAME else home, env=environ)
        if environ.get("NEUROGRAD_HOME"):
            home = Path(environ["NEUROGRAD_HOME"]).expanduser().resolve()
            return cls(home, Path(start or os.getcwd()).resolve(), env=environ)
        here = Path(start or os.getcwd()).resolve()
        for folder in [here, *here.parents]:
            if (folder / DIRNAME).is_dir():
                return cls(folder / DIRNAME, folder, env=environ)
        return cls(Path.home() / DIRNAME, here, env=environ)

    @classmethod
    def init(cls, path: str | Path = ".", env: Mapping[str, str] | None = None) -> "Workspace":
        root = Path(path).expanduser().resolve()
        home = root / DIRNAME
        home.mkdir(parents=True, exist_ok=True)
        (home / "evals").mkdir(exist_ok=True)
        (home / "skills").mkdir(exist_ok=True)
        cfg = home / "config.json"
        if not cfg.exists():
            starter = {"model": {"provider": "offline"}, "permissions": {"mode": "ask"},
                       "mcp_servers": {}, "apis": {}}
            cfg.write_text(json.dumps(starter, indent=2) + "\n", encoding="utf-8")
        ignore = home / ".gitignore"
        if not ignore.exists():
            ignore.write_text("# the memory database holds what you paste — keep it out of git\n"
                              "neurograd.db*\n", encoding="utf-8")
        return cls(home, root, env=env)

    # -- config editing ------------------------------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.config
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        """Set a key in the saved config (and the live one)."""
        parts = dotted.split(".")
        for target in (self.file_config, self.config):
            node = target
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
        self.home.mkdir(parents=True, exist_ok=True)
        (self.home / "config.json").write_text(json.dumps(self.file_config, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")

    def secret(self, var_name: str) -> str:
        """A secret by the name of the variable that holds it ('' when unset)."""
        return self.env.get(var_name, "") if var_name else ""

    def expand(self, value: str) -> str:
        """Replace ``${NAME}`` with environment values (for MCP env and API headers)."""
        import re

        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: self.env.get(m.group(1), ""), value)
