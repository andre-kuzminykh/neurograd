"""Where a workspace lives and how it is configured.

A workspace is a ``.neuronium/`` folder: ``config.json``, the SQLite memory, eval suites and
exported skills. Like git, the nearest one above the current folder wins; without one the global
``~/.neuronium`` is used, so ``neuronium run`` works anywhere.

The engine was called Neurograd before it became Neuronium, the first framework of the Neurograd family. A
``.neurograd/`` folder (and its ``neurograd.db``) is still found, and every ``NEUROGRAD_*`` variable is read when
its ``NEURONIUM_*`` name is unset, so existing workspaces and shells keep working.

Secrets never live in the config: it names the *environment variable* that holds a key
(``api_key_env``), and MCP / API settings refer to variables as ``${NAME}``.
"""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

DIRNAME = ".neuronium"
LEGACY_DIRNAME = ".neurograd"  # the engine's name before Neuronium
LEGACY_PREFIX = ("NEURONIUM_", "NEUROGRAD_")

DEFAULT_CONFIG: dict[str, Any] = {
    # model.timeout: seconds one answer is waited for; 0: 600 from a server of the person's, 120 from others
    "model": {"provider": "offline", "name": "", "base_url": "", "api_key_env": "",
              "timeout": 0, "json_mode": True, "max_tokens": 2048},
    "roles": {},
    "embeddings": {"provider": "hashing", "dim": 1024, "name": "", "base_url": "", "api_key_env": "",
                   "min_similarity": None},
    "harness": {
        "engine": "auto", "strategy": "cot", "k": 3, "verify": True, "max_depth": 1, "max_ops": 12,
        "max_total_ops": 60, "max_llm_calls": 80, "max_seconds": 900, "max_total_tokens": 0, "max_replans": 1,
        "max_edits": 3, "max_turns": 0, "parallel": 4, "tool_top_k": 12, "tool_show_all": 24,
        "use_memory": True, "use_cases": True, "use_playbook": True, "skill_threshold": 0.55, "context_tokens": 0,
        # items of a list one step works on: max_foreach where each costs a model call, max_rows where it is a call of
        # a tool or code
        "max_foreach": 20, "max_rows": 1000, "refine": True,
        # a task longer than one plan is planned in parts of at most max_ops steps, max_windows parts at most
        # (the budget above still caps the whole run); an answer cut off at the output limit is continued
        # max_continues times (text) or asked once more with twice the limit, up to max_tokens_cap (JSON);
        # a value one step reads whole is shortened to input_chars characters, head and tail kept (0: never);
        # the tool loop has no turn cap unless max_turns sets one: the budget above stops it, with room to answer
        "max_windows": 10, "max_continues": 2, "max_tokens_cap": 8192, "input_chars": 48000,
        # a task that needs no tools is answered in one call (the responder hands it to the planner otherwise)
        "fast_path": True,
        # acceptance checklists: "given" uses the caller's and the skill's; "auto" also has a model write one
        "checklist": "given", "improve_target": 1.0, "improve_max_iter": 3, "improve_patience": 1,
        # the skill graph: tokens of skills shown to the planner; a model judges the uncertain band if enabled
        "skill_tokens": 1200, "skill_judge": False, "skill_judge_band": 0.15,
        # a model checks each call of a tool that changes something against the context's rules before it
        # runs: true for every tool whose risk is not "read", a list for the tools it names, false for none
        "guard": False,
        # the rules a run follows, as text: the check above then judges each call by a checklist a model makes
        # of them once (guard_checklist), kept in checklist_dir (default: the workspace's checklists/)
        "rules": "", "guard_checklist": True, "checklist_dir": "",
        # the checklist's conditions as tests a model writes once and the engine evaluates with no model, over the
        # call's arguments and what the tools returned: a test the records show false holds the call back
        "guard_code": False,
        # the loop names the tools that act (true; or the tools a list names) and asks the person's yes before
        # them, every detail and amount said
        "confirm_writes": False,
        # which results the check after a run judges: "any", "tools" (the run called a tool), "writes" (it called
        # one that acts: one the guard names, else one whose risk is not "read")
        "verify_after": "any",
        # how many times an answer its check fails goes back to work, with the tools and what the check found: the tool
        # loop goes on (NG-1207), the planner plans the steps a plan still needs (NG-1401); 0: the answer is only
        # rewritten, once, as text (refine)
        "check_rounds": 1,
        # a loop turn whose calls change something is asked again of the ``writer`` role's model (roles.writer),
        # and its answer is the turn: the stronger model where an error costs most, the cheaper one elsewhere
        "write_model": False,
        # cheap first: a loop turn whose answer code finds wrong in form, with no model (nothing in it, a call
        # written as text, a tool not offered, arguments missing or of the wrong type), is asked again of the
        # ``cascade`` role's model (roles.cascade), and its answer is the turn
        "cascade": False,
        # seconds a tool call may take when the tool has no time limit of its own (all but shell, python, http_get,
        # web search, HTTP APIs and MCP); a tool's own entry wins, 0 means none. A call past it is an error the model
        # reads, and the call is left to finish on its own
        "tool_timeouts": {"default": 300},
        # the tool loop's system message ends with the project's instructions: these files in each folder from the
        # repository's root down to the project's folder, the root's first, instructions_chars at most ([]: none);
        # its first user turn states today's date, the working folder, the system and the permission mode
        "instructions": ["AGENTS.md", "NEURONIUM.md"], "instructions_chars": 32000, "environment": True,
        # in the tool loop a file that exists is changed (fs_write over it, fs_edit) only after the run read it, and
        # while it is as the run read it: another program's change since is read again first
        "read_before_edit": True,
        # the times a subscription's on_stop may send the tool loop on for another turn, per run (loop_hooks)
        "hook_continues": 3,
        # a tool loop step whose model call failed in a way a later attempt may fix (the network, a rate limit, a
        # server's error), once the request's own retries are spent, is asked again this many times, with a pause
        "step_retries": 5,
        # the tool loop's top run may ask the person a question (ask_person) when an approver can answer one; it
        # waits ask_wait seconds (a plan's human step too), then goes on, and a later answer reaches its next turn
        "ask_person": True, "ask_wait": 120,
        # a run's answer says what it changed in the working folder (workspace.changes): the files added, modified
        # and deleted, by any tool, and the lines the file tools changed; the folder is walked before the run's
        # first call that may change it, and again at its end
        "changes": True,
        # the tool loop's model may keep a list of the steps it works by (the ``steps`` call): what is done, what it
        # does now, what is ahead; the page, a messenger's status and the API show it. It is offered where a list can
        # help: to a long task from the start, to any other from its third turn
        "steps": True,
        # a run writes what it does as it does it: the tool loop its conversation before each request to its model, a
        # plan, a skill or a process the state of each operation, and each call that may act before it is made, so that
        # one whose process died can go on (`neuronium resume`)
        "transcript": True,
    },
    "ingest": {"extract": "auto", "chunk_chars": 1200, "overlap": 150, "max_llm_chunks": 200,
               "max_file_bytes": 5_000_000},
    # links: retrieval follows names — the documents the question and the best passages name by title
    "memory": {"episodes": True, "rag_types": ["chunk", "note"], "links": True, "link_seeds": 5},
    # plug-ins' own data (Pygmalion's records) searched for them, apart from the data graph: backend "sqlite" (a
    # file of its own at path, relative to the workspace's folder) or "pgvector" (PostgreSQL; the connection string
    # in the variable dsn_env names); min_similarity: the floor of a vector hit (the embedder's own when unset)
    "passages": {"backend": "sqlite", "path": "passages.db", "dsn_env": "NEURONIUM_PG_DSN", "min_similarity": None},
    "trace": {"full": True, "max_chars": 20000},
    # the files that the steps of a run pass on (docs/BY-HAND.md) are removed after so many days (0: never)
    "files": {"keep_days": 30},
    # a run of the tool loop whose process died is "interrupted" when `neuronium serve` starts; auto: the server
    # continues it, once, and again only after a continuation that finished a turn, max_auto times at most
    "resume": {"auto": False, "max_auto": 3},
    "permissions": {"mode": "ask", "allow": [], "deny": []},
    "mcp_servers": {},
    "apis": {},
    # how the steps of a process sign in to other services: a name of yours → {"hosts": ["api.shop.example"],
    # "headers": {"X-Key": "${SHOP_KEY}"}} (also "query", "basic": [user, password]). ${NAME} is read from the
    # environment or secrets.env; a secret goes to the connection's own hosts only (``connections.py``)
    "connections": {},
    # subscriptions to the agent's events, in order: [{"name", "use": "module:attr", "options", "required"}]
    # (agent/hooks.py): code between the model and the tools that may refuse, ask, rewrite or shorten
    "loop_hooks": [],
    # web_search: provider "tavily" (TAVILY_API_KEY), "brave" (BRAVE_API_KEY) or "searxng" (a server of your own at
    # base_url); none: no web_search tool. api_key_env names another variable; k: results a search returns
    "search": {"provider": "", "api_key_env": "", "base_url": "", "k": 5, "timeout": 20},
    # coding agents as tools: "claude" (Claude Code, the tool claude_code) and "codex" (Codex), each run with the
    # person's own login to it; an entry may set command, model, level (read | edit | full), timeout, args, env
    "agents": {},
    "learn": {"gate": "eval", "no_eval": "low-risk", "promote_after": 2, "retire_after": 3,
              "promote_by": "count", "promote_target": 0.6, "holdout": 0.0, "noise_runs": 0, "window": 0,
              "cost_weight": 0.0,
              "auto_skills": True, "max_prompt_rules": 8, "tolerance": 0.0, "on_feedback": "auto",
              "crystallize_min_score": 0.7, "max_gradients": 8, "explore": True, "lesson_min_relevance": 0.15,
              # a version's results on the gate's cases, reused by its later edits while nothing they depend on
              # changes (graph, docs, models, harness, plug-ins, engine), for this many hours
              "baseline_cache": True, "baseline_cache_hours": 24},
    "server": {"host": "127.0.0.1", "port": 8765, "token_env": "NEURONIUM_API_TOKEN",
               "approval_timeout": 300},
    # the agent from a chat (`neuronium telegram`): the bot's token stays in the variable token_env names; only
    # the Telegram user ids in allow_users may use it (none: nobody; `neuronium telegram pair` adds one); admins
    # may change a chat's mode (none: every allowed user); mode "ask" asks before an action with buttons,
    # "auto" allows it, "read-only" refuses it (asked only when permissions.mode is "ask"); history: the latest
    # exchanges a run reads word for word, within about six tenths of context_tokens (the older ones since 🆕 as a
    # summary); engine: "auto", "plan" or "loop" (as `neuronium run --engine`); language: "en" or "ru";
    # api_url: Telegram's Bot API, or a Bot API server of your own; status_every: seconds between updates of the
    # message that says what a task is doing (0: none, "typing…" alone)
    # slack (`neuronium slack`): the same over Socket Mode. token_env: the bot's token (xoxb-…), app_token_env: the
    # app's (xapp-…, with connections:write); allow_users: "T…:U…", a workspace and a user in it; language: "auto"
    # answers in the one a person writes in; api_url: Slack's own, or a test's server on this computer
    "channels": {"telegram": {"token_env": "TELEGRAM_BOT_TOKEN", "allow_users": [], "admins": [], "mode": "ask",
                              "history": 20, "context_tokens": 6000, "max_runs_per_hour": 30,
                              "approval_timeout": 300,
                              "deny_reply": True, "engine": "auto", "language": "en", "status_every": 3,
                              "api_url": "https://api.telegram.org"},
                 "slack": {"token_env": "SLACK_BOT_TOKEN", "app_token_env": "SLACK_APP_TOKEN", "allow_users": [],
                           "admins": [], "history": 20, "context_tokens": 6000, "deny_reply": True, "engine": "auto",
                           "language": "auto", "status_every": 5, "api_url": "https://slack.com/api"}},
    # AI employees and the people who use them (``neuronium.company``, docs/COMPANY.md): who they are is kept in the
    # workspace's company.db, not here; approval_timeout: seconds an employee's action waits for a person's yes;
    # keep_days: what was said to them, and the files sent, are deleted after so many days (0: never)
    "company": {"approval_timeout": 1800, "keep_days": 30},
    # who decides in this workspace: opaque ids only (never a name or an e-mail address)
    "identity": {"person": "local", "team": "", "company": ""},
    # Computer Use (neuronium.desktop): off unless enabled. backend "mock" (a fixture desktop, fixture its JSON) or a
    # factory "module:attr"; mode read-only | dry-run | act; apps {id: read | act | [operations]} (none: none);
    # actions: the acting operations allowed (none: none); approve / deny / keys / limits: see desktop/policy.py;
    # approver: who says yes on the computer itself ("terminal" or "none"); minutes: a session's length
    "desktop": {"enabled": False, "backend": "mock", "fixture": "", "device": "local", "mode": "act", "apps": {},
                "actions": [], "approver": "terminal", "indicator": "terminal", "minutes": 30, "coordinates": False,
                "action_timeout": 15},
    # plug-ins from other frameworks of the family: {name: {"use": "module:attr", "options": {...}}}
    "plugins": {},
    # the security suite: injection probes in the gates (a model is needed to measure them)
    "security": {"probe_skill_edits": True, "max_probes": 8},
    # static processes: shadow pairs needed before approval, the window that drift compares, repairs at run time; and
    # what one run of a process may spend, for it works on more than a task does: the harness's own limit of the same
    # name stands where it is larger
    "processes": {"min_shadow": 5, "drift_window": 10, "repair": False, "max_total_ops": 5000, "max_llm_calls": 500,
                  "max_seconds": 3600, "max_foreach": 500, "max_rows": 5000},
    # typed business records: an ER schema file ("demo" for the bundled one), the evidence gate's grounding
    # floor, and the precision below which an answer check is advice instead of a verdict
    "records": {"schema": "", "k": 8, "min_grounded": 0.8, "noisy_at": 0.7},
}

# Environment variables that override the config at load time (never written back).
ENV_OVERRIDES = {
    "NEURONIUM_PROVIDER": ("model", "provider"),
    "NEURONIUM_MODEL": ("model", "name"),
    "NEURONIUM_BASE_URL": ("model", "base_url"),
    "NEURONIUM_API_KEY_ENV": ("model", "api_key_env"),
    "NEURONIUM_EMBED_PROVIDER": ("embeddings", "provider"),
    "NEURONIUM_EMBED_MODEL": ("embeddings", "name"),
    "NEURONIUM_EMBED_BASE_URL": ("embeddings", "base_url"),
    "NEURONIUM_PERMISSIONS": ("permissions", "mode"),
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
        self._outer = frozenset(self.env)  # a variable set in the environment wins over the file
        self._seen = self._marks() if config is None else None
        self.env.update({k: v for k, v in read_env_file(self.home / SECRETS_FILE).items() if k not in self._outer})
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
            value = env_value(self.env, var).strip()
            if value:
                self.config[section][key] = value

    def _marks(self) -> tuple[int, ...]:
        """When the settings and the secrets were last written."""
        def at(name: str) -> int:
            try:
                return (self.home / name).stat().st_mtime_ns
            except OSError:
                return 0
        return at("config.json"), at(SECRETS_FILE)

    def reread(self) -> None:
        """Takes in the connections and the secrets that another command wrote meanwhile: ``neuronium connect`` beside a
        server that runs. The other settings are read when a program starts; a config given in code is left alone."""
        if self._seen is None or self._seen == (now := self._marks()):
            return
        try:
            made = json.loads((self.home / "config.json").read_text(encoding="utf-8")) if now[0] else {}
        except (OSError, ValueError):  # it is being written: the next call sees it whole
            return
        self._seen = now
        self.config["connections"] = self.file_config["connections"] = dict(made.get("connections") or {}) if isinstance(made, dict) else {}
        self.env.update({k: v for k, v in read_env_file(self.home / SECRETS_FILE).items() if k not in self._outer})

    # -- locations -------------------------------------------------------------------------------
    @property
    def db_path(self) -> Path:
        legacy = self.home / "neurograd.db"
        current = self.home / "neuronium.db"
        return legacy if legacy.exists() and not current.exists() else current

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
        names = (DIRNAME, LEGACY_DIRNAME)
        if explicit:
            home = Path(explicit).expanduser().resolve()
            if home.name not in names:
                inner = next((home / n for n in names if (home / n).is_dir()), None)
                home = inner or home
            return cls(home, home.parent if home.name in names else home, env=environ)
        if env_value(environ, "NEURONIUM_HOME"):
            home = Path(env_value(environ, "NEURONIUM_HOME")).expanduser().resolve()
            return cls(home, Path(start or os.getcwd()).resolve(), env=environ)
        here = Path(start or os.getcwd()).resolve()
        for folder in [here, *here.parents]:
            for name in names:
                if (folder / name).is_dir():
                    return cls(folder / name, folder, env=environ)
        legacy = Path.home() / LEGACY_DIRNAME
        home = legacy if legacy.is_dir() and not (Path.home() / DIRNAME).is_dir() else Path.home() / DIRNAME
        return cls(home, here, env=environ)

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
                              f"neuronium.db*\ncompany.db*\nstaff/\n{SECRETS_FILE}\n", encoding="utf-8")
        return cls(home, root, env=env)

    def save_secret(self, name: str, value: str) -> Path:
        """A key into the workspace's own secrets file (``secrets.env``, readable by its owner alone, kept out of
        git), never into the config: the engine reads it as environment variables, under any set in the
        environment itself."""
        if not ENV_NAME.fullmatch(name or ""):
            raise ValueError(f"not a variable name: {name!r}")
        value = (value or "").strip()
        if not value or any(c in value for c in "\r\n\0"):
            raise ValueError(f"{name}: an empty value, or one with a line break")
        path = self.home / SECRETS_FILE
        self.home.mkdir(parents=True, exist_ok=True)
        current = read_env_file(path)
        current[name] = value
        text = "# keys for this workspace, read as environment variables; never share or commit this file\n" + \
            "".join(f"{k}={v}\n" for k, v in current.items())
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(path, 0o600)
        ignore = self.home / ".gitignore"
        lines = ignore.read_text(encoding="utf-8").splitlines() if ignore.exists() else []
        if SECRETS_FILE not in lines:
            ignore.write_text("\n".join([*lines, SECRETS_FILE]) + "\n", encoding="utf-8")
        self.env[name] = value
        return path

    def forget_secret(self, name: str) -> bool:
        """Takes a key out of ``secrets.env``; whether it was there."""
        path = self.home / SECRETS_FILE
        kept = read_env_file(path)
        if kept.pop(name, None) is None:
            return False
        lines = [line for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip().removeprefix("export ").split("=", 1)[0].strip() != name]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if name not in self._outer:
            self.env.pop(name, None)
        return True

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
        return env_value(self.env, var_name) if var_name else ""

    def expand(self, value: str) -> str:
        """Replace ``${NAME}`` with environment values (for MCP env and API headers)."""
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: self.env.get(m.group(1), ""), value)


SECRETS_FILE = "secrets.env"
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def read_env_file(path: Path) -> dict[str, str]:
    """``NAME=value`` lines (a ``#`` line is a comment; quotes around a value are dropped); none when absent."""
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if ENV_NAME.fullmatch(name) and value:
            out[name] = value
    return out


def env_value(env: Mapping[str, str], name: str) -> str:
    """``env[name]``; for a ``NEURONIUM_*`` name that is unset, its legacy ``NEUROGRAD_*`` twin."""
    value = env.get(name, "")
    if not value and name.startswith(LEGACY_PREFIX[0]):
        value = env.get(LEGACY_PREFIX[1] + name[len(LEGACY_PREFIX[0]):], "")
    return value
