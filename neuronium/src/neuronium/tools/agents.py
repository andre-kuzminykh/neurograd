"""Coding agents as tools: Claude Code (``claude``) and Codex (``codex``) given a task in a folder.

Neuronium plans, asks and answers; a coding agent writes and runs the code. Set in the config's ``agents`` section,
one entry per agent, ``claude`` (the tool ``claude_code``) or ``codex`` (the tool ``codex``); no entry, no tool:

    "agents": {"claude": {"command": "claude"}, "codex": {"command": "codex", "level": "read"}}

An entry may set ``command`` (the program, with words before the task, e.g. ``npx @openai/codex``), ``model``,
``level``, ``timeout`` (seconds, default 1500), ``args`` (more words for the program) and ``env``.

``level`` is what the agent may do in its folder, set by the person and never by the model: ``read`` (look and
answer: Claude Code's plan mode, Codex's read-only sandbox), ``edit`` (the default: Claude Code edits files without
asking and runs no command; Codex edits and runs commands in its sandbox, writing in the folder alone) or ``full``
(no limits: Claude Code's ``bypassPermissions``, Codex without its sandbox). The tool's risk is ``exec``: the
permissions ask a person before each task, unless they allow the tool.

Each program runs with the person's own login to it (a subscription, or a key the program keeps), never with
Neuronium's keys: it sees the harmless variables a command sees, its own login variable (``CLAUDE_CODE_OAUTH_TOKEN``,
``CODEX_API_KEY``) and the ones its entry's ``env`` names (a key named there is passed on purpose, from the
environment or the secrets file). A task stops at ``/stop``, at its
``timeout`` and before the run's own time is up, and the program and every process it started are stopped.
The answer is the agent's last message and the files it created, changed or deleted in the folder.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from .base import Tool, ToolCtx, ToolError, schema
from ..util import head_tail
from .builtin import SAFE_ENV, SECRET_NAME, _stop_group, confine

AGENTS = {  # config entry → (tool name, the name a person knows, the program)
    "claude": ("claude_code", "Claude Code", "claude"),
    "codex": ("codex", "Codex", "codex"),
}
# the program's own login, set for it alone (``claude setup-token`` on a computer with no browser; a Codex key):
# passed on; a provider key such as ANTHROPIC_API_KEY, which Neuronium itself may use, is not
LOGIN_ENV = {"claude": ("CLAUDE_CODE_OAUTH_TOKEN",), "codex": ("CODEX_API_KEY",)}
NOISE = ("Reading additional input from stdin",)  # what a program says that tells a person nothing
LEVELS = ("read", "edit", "full")
PASS_ENV = SAFE_ENV | {"CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME",
                       "XDG_STATE_HOME", "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS", "HTTPS_PROXY", "HTTP_PROXY",
                       "NO_PROXY", "https_proxy", "http_proxy", "no_proxy"}
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".neuronium", ".mypy_cache",
             ".pytest_cache", ".ruff_cache", ".tox", ".next", "dist", "build", "target"}
SCAN_LIMIT = 20_000  # files looked at for what changed; a bigger tree is reported as such
ANSWER_LIMIT = 12_000
MARGIN = 60.0  # seconds kept for the run to answer after the agent
FILES_SHOWN = 30


def claude_argv(cmd: list[str], task: str, level: str, model: str, extra: list[str]) -> list[str]:
    mode = {"read": "plan", "edit": "acceptEdits", "full": "bypassPermissions"}[level]
    argv = [*cmd, "-p", "--output-format", "json", "--permission-mode", mode]
    return argv + (["--model", model] if model else []) + extra + [task]


def codex_argv(cmd: list[str], task: str, level: str, model: str, extra: list[str], folder: Path,
               last: Path) -> list[str]:
    argv = [*cmd, "exec", "--skip-git-repo-check", "--cd", str(folder), "--output-last-message", str(last)]
    argv += ["--dangerously-bypass-approvals-and-sandbox"] if level == "full" else \
        ["--sandbox", "read-only" if level == "read" else "workspace-write"]
    return argv + (["--model", model] if model else []) + extra + [task]


def snapshot(folder: Path, limit: int = SCAN_LIMIT) -> dict[str, tuple[int, int]] | None:
    """Every file under ``folder`` (the usual build, cache and version-control folders left out) with its time and
    size; None past ``limit`` files."""
    seen: dict[str, tuple[int, int]] = {}
    for top, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in files:
            path = Path(top) / name
            try:
                st = path.stat()
            except OSError:
                continue
            seen[path.relative_to(folder).as_posix()] = (st.st_mtime_ns, st.st_size)
            if len(seen) > limit:
                return None
    return seen


def changes(before: dict[str, tuple[int, int]] | None, after: dict[str, tuple[int, int]] | None) -> str:
    if before is None or after is None:
        return f"(the folder has more than {SCAN_LIMIT} files: what changed was not listed)"
    parts = []
    for label, names in (("created", sorted(set(after) - set(before))),
                         ("changed", sorted(n for n in after if n in before and after[n] != before[n])),
                         ("deleted", sorted(set(before) - set(after)))):
        if names:
            more = f", and {len(names) - FILES_SHOWN} more" if len(names) > FILES_SHOWN else ""
            parts.append(f"{label} ({len(names)}): {', '.join(names[:FILES_SHOWN])}{more}")
    return "files " + "; ".join(parts) if parts else "no files changed"


def run_program(argv: list[str], cwd: Path, env: dict[str, str], timeout: float, cancelled: Callable[[], str],
                poll: float = 0.25) -> tuple[int, str, str, str]:
    """Run until the program ends, ``cancelled()`` says why to stop, or ``timeout``: (exit code, output, errors,
    why it was stopped or ''). The program and every process it started are stopped at the end either way."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(argv, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                    start_new_session=True)
        except FileNotFoundError as exc:
            raise ToolError(f"the program {argv[0]!r} was not found") from exc
        deadline, why = time.monotonic() + timeout, ""
        while True:
            try:
                code = proc.wait(timeout=poll)
                break
            except subprocess.TimeoutExpired:
                why = cancelled() or (f"the time limit of {timeout:.0f}s" if time.monotonic() > deadline else "")
                if why:
                    _stop_group(proc.pid)
                    code = proc.wait()
                    break
        _stop_group(proc.pid)  # what it left running in the background
        out.seek(0)
        err.seek(0)
        return code, out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace"), why


def claude_answer(stdout: str) -> tuple[str, bool, str]:
    """(the answer, whether it is an error, a note such as the cost) from ``--output-format json``."""
    for line in reversed(stdout.strip().splitlines()):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and ("result" in data or data.get("type") == "result"):
            note = []
            if data.get("num_turns"):
                note.append(f"{data['num_turns']} turns")
            if data.get("total_cost_usd"):
                note.append(f"${float(data['total_cost_usd']):.2f}")
            return str(data.get("result") or ""), bool(data.get("is_error")) or \
                str(data.get("subtype") or "success") != "success", ", ".join(note)
    return stdout.strip(), False, ""


def agent_tools(cfg: dict[str, Any], secret: Callable[[str], str],
                run: Callable[..., tuple[int, str, str, str]] = run_program) -> list[Tool]:
    tools = []
    for key, entry in (cfg or {}).items():
        if key not in AGENTS:
            raise ValueError(f"unknown coding agent {key!r} in agents ({', '.join(AGENTS)})")
        if entry is None or entry is False or (isinstance(entry, dict) and entry.get("enabled") is False):
            continue
        tools.append(_tool(key, entry if isinstance(entry, dict) else {}, secret, run))
    return tools


def _tool(key: str, entry: dict[str, Any], secret: Callable[[str], str],
          run: Callable[..., tuple[int, str, str, str]]) -> Tool:
    tool_name, title, program = AGENTS[key]
    cmd = shlex.split(str(entry.get("command") or program))
    level = str(entry.get("level") or "edit").lower()
    if level not in LEVELS:
        raise ValueError(f"agents.{key}.level must be one of {', '.join(LEVELS)}, not {level!r}")
    model = str(entry.get("model") or "")
    extra = [str(a) for a in entry.get("args") or []]
    limit = float(entry.get("timeout") or 1500)
    named = [*LOGIN_ENV[key], *(str(n) for n in entry.get("env") or [])]

    def environment() -> dict[str, str]:
        env = {k: v for k, v in os.environ.items()
               if (k in PASS_ENV or k.startswith("LC_")) and not SECRET_NAME.search(k)}
        for name in named:  # the person's own choice for this program, keys included
            value = os.environ.get(name) or secret(name)
            if value:
                env[name] = value
        env["NEURONIUM"] = "1"
        return env

    def fn(args: dict[str, Any], t: ToolCtx) -> str:
        task = str(args.get("task") or "").strip()
        if not task:
            raise ToolError(f"{tool_name}: an empty task")
        if task.startswith("-"):
            task = "Task: " + task  # never read as an option of the program
        folder = confine(t.root, str(args.get("folder") or "."))
        folder.mkdir(parents=True, exist_ok=True)
        budget = t.ctx.budget if t.ctx is not None else None
        timeout = limit
        if budget is not None:
            left = budget.left()["seconds"] - MARGIN
            if left < 60:
                raise ToolError(f"{tool_name}: too little of this task's time is left for {title} "
                                "(raise harness.max_seconds)")
            timeout = min(timeout, left)
        before = snapshot(folder)
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="neuronium-agent-") as tmp:
            last = Path(tmp) / "last-message.txt"
            argv = claude_argv(cmd, task, level, model, extra) if key == "claude" else \
                codex_argv(cmd, task, level, model, extra, folder, last)
            try:
                code, out, err, why = run(argv, folder, environment(), timeout,
                                          (lambda: budget.cancelled) if budget is not None else (lambda: ""))
            except ToolError as exc:
                raise ToolError(f"{tool_name}: {exc}; install {title} and log in to it, or set "
                                f"agents.{key}.command") from exc
            answer = last.read_text(encoding="utf-8", errors="replace").strip() if last.is_file() else ""
        files = changes(before, snapshot(folder))
        took = time.monotonic() - started
        if key == "claude":
            answer, failed, note = claude_answer(out)
        else:
            answer, failed, note = answer or out.strip(), False, ""
        if why:
            raise ToolError(f"{title} was stopped ({why}) after {took:.0f}s; {files}")
        if code != 0 or failed:
            said = "\n".join(line for line in err.splitlines() if line.strip() and not line.startswith(NOISE))
            detail = (said or answer or out.strip() or f"exit {code}")[-1500:]
            raise ToolError(f"{title} failed (exit {code}): {detail}; {files}")
        head = f"{title} finished in {took:.0f}s" + (f" ({note})" if note else "") + f" in {folder.name or '.'}"
        return f"{head}; {files}\n\n{head_tail(answer or '(no answer)', ANSWER_LIMIT)}"

    return Tool(tool_name,
                f"Hand a programming task to {title}, a coding agent: it reads the code in a folder, writes and "
                "changes files there and runs them on its own, then says what it did; the answer lists the files "
                "it changed. Use it to build, fix, test or explain software, not for one command. It does not see "
                "this conversation: give the whole task, with what is wanted, the constraints and how to check it.",
                schema({"task": {"type": "string", "description": "the whole task, as to a new colleague"},
                        "folder": {"type": "string", "description": "the folder inside the workspace to work in "
                                                                    "(made if missing; default: the workspace)"}},
                       ["task"]),
                fn, "exec", source="agent", meta={"agent": key, "level": level, "timed": True})
