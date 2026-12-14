"""Coding agents as tools (``agents`` in the config): Claude Code and Codex given a task in a folder. A stand-in
program plays both (it records how it was called and with which variables, writes files and answers), so the
real path runs: the process, its folder, its environment, /stop, the time limit and the files it changed."""
from __future__ import annotations

import json
import os
import shlex
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from neuronium.events import Budget
from neuronium.tools.agents import agent_tools
from neuronium.tools.base import ToolCtx, ToolError

FAKE = r'''
import json, os, pathlib, subprocess, sys, time
argv = sys.argv[1:]
task = argv[-1]
record = pathlib.Path(__file__).with_suffix(".json")
codex = argv[0] == "exec"
folder = pathlib.Path(argv[argv.index("--cd") + 1]) if codex else pathlib.Path.cwd()
info = {"argv": argv, "cwd": os.getcwd(), "env": dict(os.environ)}
if "sleep" in task:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    info["child"] = child.pid
record.write_text(json.dumps(info))
if "sleep" in task:
    time.sleep(60)
if "slowly" in task:  # long enough for a status message to show it
    time.sleep(0.5)
if "fail" in task:
    print("Reading additional input from stdin...", file=sys.stderr)  # what the real Codex says first
    print("boom: not logged in", file=sys.stderr)
    sys.exit(1)
(folder / "hello.py").write_text("print('hello')\n")
if (folder / "old.txt").exists():
    (folder / "old.txt").write_text("changed, and longer than before\n")
if codex:
    print("[progress] thinking... editing hello.py")
    pathlib.Path(argv[argv.index("--output-last-message") + 1]).write_text("Codex: wrote hello.py")
else:
    print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "Wrote hello.py",
                      "num_turns": 3, "total_cost_usd": 0.0}))
'''


@pytest.fixture
def fake(tmp_path: Path):
    """``fake()`` → (the command for an ``agents`` entry, a function reading how the stand-in was last called)."""
    script = tmp_path / "bin" / "fake_agent.py"
    script.parent.mkdir()
    script.write_text(FAKE)

    def last() -> dict[str, Any]:
        return json.loads(script.with_suffix(".json").read_text())
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}", last


def tool(cfg: dict[str, Any], secrets: dict[str, str] | None = None):
    [t] = agent_tools(cfg, lambda name: (secrets or {}).get(name, ""))
    return t


class Ctx:
    def __init__(self, budget: Budget) -> None:
        self.budget = budget


def call(t, root: Path, budget: Budget | None = None, **args: Any) -> str:
    root = root if root.name == "work" else root / "work"  # the stand-in's own record stays outside the workspace
    root.mkdir(parents=True, exist_ok=True)
    return t.fn(args, ToolCtx(root, Ctx(budget) if budget is not None else None))  # type: ignore[arg-type]


def test_claude_code_works_in_its_folder_with_its_own_login_and_answers_with_the_files_it_changed(
        tmp_path: Path, fake, monkeypatch) -> None:
    command, last = fake
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-123456")  # would bill the API instead of the login
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-123456")
    root = tmp_path / "work"
    (root / "app").mkdir(parents=True)
    (root / "app" / "old.txt").write_text("old\n")
    t = tool({"claude": {"command": command, "model": "opus"}})
    out = call(t, root, task="add hello.py", folder="app")
    seen = last()
    assert seen["argv"] == ["-p", "--output-format", "json", "--permission-mode", "acceptEdits", "--model", "opus",
                            "add hello.py"]
    assert Path(seen["cwd"]) == (root / "app").resolve()
    assert "ANTHROPIC_API_KEY" not in seen["env"] and "OPENAI_API_KEY" not in seen["env"]
    assert seen["env"]["HOME"] == os.environ["HOME"] and seen["env"]["NEURONIUM"] == "1"
    assert out.startswith("Claude Code finished in ") and "(3 turns) in app" in out
    assert "files created (1): hello.py; changed (1): old.txt" in out and out.endswith("Wrote hello.py")
    assert (t.name, t.risk, t.source) == ("claude_code", "exec", "agent")  # a person is asked before it runs


def test_codex_answers_with_its_last_message_and_the_level_is_the_persons_setting(tmp_path: Path, fake) -> None:
    command, last = fake
    root = tmp_path / "work"
    root.mkdir()
    out = call(tool({"codex": {"command": command}}), root, task="write hello", folder="new/project")
    argv = last()["argv"]
    assert argv[:5] == ["exec", "--skip-git-repo-check", "--cd", str((root / "new" / "project").resolve()),
                        "--output-last-message"]
    assert argv[6:] == ["--sandbox", "workspace-write", "write hello"]
    assert out.endswith("Codex: wrote hello.py") and "[progress]" not in out  # its last message, not its log
    assert "files created (1): hello.py" in out and (root / "new" / "project" / "hello.py").is_file()
    call(tool({"codex": {"command": command, "level": "read"}}), root, task="explain")
    assert last()["argv"][6:8] == ["--sandbox", "read-only"]
    call(tool({"codex": {"command": command, "level": "full"}}), root, task="anything")
    assert "--dangerously-bypass-approvals-and-sandbox" in last()["argv"] and "--sandbox" not in last()["argv"]
    call(tool({"claude": {"command": command, "level": "read"}}), root, task="review")
    assert last()["argv"][4] == "plan"
    assert "level" not in tool({"claude": {"command": command}}).parameters["properties"]  # never the model's


def test_a_key_named_for_the_agent_is_passed_on_purpose(tmp_path: Path, fake) -> None:
    command, last = fake
    t = tool({"claude": {"command": command, "env": ["ANTHROPIC_API_KEY"]}}, {"ANTHROPIC_API_KEY": "sk-ant-own"})
    call(t, tmp_path, task="hi")
    assert last()["env"]["ANTHROPIC_API_KEY"] == "sk-ant-own"


def test_the_programs_own_login_variable_is_passed(tmp_path: Path, fake, monkeypatch) -> None:
    """Regression: on a computer with no browser Claude Code logs in with ``claude setup-token``, whose token is in
    CLAUDE_CODE_OAUTH_TOKEN, and Codex can use CODEX_API_KEY; both were stripped as secrets, so the program said it
    was not logged in."""
    command, last = fake
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat-own-123456")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-123456")
    call(tool({"claude": {"command": command}}), tmp_path, task="hi")
    assert last()["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat-own-123456"
    assert "ANTHROPIC_API_KEY" not in last()["env"]  # Neuronium's own provider key stays out
    monkeypatch.setenv("CODEX_API_KEY", "codex-own-123456")
    call(tool({"codex": {"command": command}}), tmp_path, task="hi")
    assert last()["env"]["CODEX_API_KEY"] == "codex-own-123456" and "CLAUDE_CODE_OAUTH_TOKEN" not in last()["env"]


def test_stop_ends_the_agent_and_every_process_it_started(tmp_path: Path, fake) -> None:
    command, last = fake
    budget = Budget(max_seconds=3600)
    threading.Timer(1.0, budget.cancel).start()
    started = time.monotonic()
    with pytest.raises(ToolError, match=r"Claude Code was stopped \(cancelled by a person\) after \d+s; "
                                        r"no files changed"):
        call(tool({"claude": {"command": command}}), tmp_path, budget, task="sleep long")
    assert time.monotonic() - started < 15
    child = last()["child"]
    for _ in range(50):
        if not Path(f"/proc/{child}").exists() or "Z" in Path(f"/proc/{child}/stat").read_text().split()[2]:
            break
        time.sleep(0.1)
    else:
        pytest.fail("a process the agent started was left running")


def test_the_time_limit_and_the_runs_own_time(tmp_path: Path, fake) -> None:
    command, _ = fake
    with pytest.raises(ToolError, match="stopped \\(the time limit of 1s\\)"):
        call(tool({"codex": {"command": command, "timeout": 1}}), tmp_path, Budget(max_seconds=3600), task="sleep")
    with pytest.raises(ToolError, match="too little of this task's time is left .*raise harness.max_seconds"):
        call(tool({"codex": {"command": command}}), tmp_path, Budget(max_seconds=100), task="anything")


def test_a_failure_or_a_missing_program_says_what_to_do(tmp_path: Path, fake) -> None:
    command, _ = fake
    with pytest.raises(ToolError, match="Claude Code failed \\(exit 1\\): boom: not logged in; no files changed"):
        call(tool({"claude": {"command": command}}), tmp_path, task="fail")
    with pytest.raises(ToolError, match="the program '/nowhere/codex' was not found; install Codex and log in to it"):
        call(tool({"codex": {"command": "/nowhere/codex"}}), tmp_path, task="x")
    with pytest.raises(ToolError, match="outside the workspace"):
        call(tool({"codex": {"command": command}}), tmp_path / "work", task="x", folder="../elsewhere")


def test_a_task_is_never_read_as_an_option(tmp_path: Path, fake) -> None:
    command, last = fake
    call(tool({"claude": {"command": command}}), tmp_path, task="--dangerously-skip-permissions do it")
    assert last()["argv"][-1] == "Task: --dangerously-skip-permissions do it"


def test_the_config_turns_agents_on_and_off(make_engine, fake) -> None:
    command, last = fake
    assert agent_tools({}, lambda n: "") == [] and agent_tools({"codex": {"enabled": False}}, lambda n: "") == []
    with pytest.raises(ValueError, match="unknown coding agent 'gemini'"):
        agent_tools({"gemini": {}}, lambda n: "")
    with pytest.raises(ValueError, match="level must be one of read, edit, full"):
        agent_tools({"claude": {"level": "root"}}, lambda n: "")
    e, _ = make_engine(config={"agents": {"claude": {"command": command}, "codex": {"command": command}}})
    assert {"claude_code", "codex"} <= set(e.tools.names())
    denied = e.tools.call("claude_code", {"task": "x"}, approver=lambda req: False)  # the person said no
    assert not denied.ok and "was not allowed (exec)" in denied.error
    with pytest.raises(FileNotFoundError):
        last()  # never started
    e2, _ = make_engine()
    assert "claude_code" not in e2.tools.names()  # no entry, no tool


def test_the_telegram_status_names_the_agent() -> None:
    from neuronium.channels.telegram import TEXT, phrase

    key, values = phrase({"type": "tool.call", "data": {"tool": "claude_code", "args": {"task": "x"}}})
    assert TEXT["en"][key].format(**values) == "Claude Code is working on the code"
    key, values = phrase({"type": "tool.call", "data": {"tool": "codex", "args": {}}})
    assert TEXT["ru"][key].format(**values) == "Codex работает над кодом"
