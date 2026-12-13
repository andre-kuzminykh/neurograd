"""The built-in tools that run what a model wrote (``shell``, ``python``) and write files: what they let through,
what they leave behind, and what a failure leaves."""
from __future__ import annotations

import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from neuronium.models.openai_compat import parse_response
from neuronium.tools import builtin
from neuronium.tools.base import ToolCtx, ToolError
from neuronium.tools.builtin import fs_write, python_run, shell

posix = pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")


class _Ctx:
    """The two things a tool asks of a run: a harness setting, and an event."""

    def __init__(self, **harness: Any) -> None:
        self.harness, self.events = harness, []

    def h(self, key: str, default: Any = None) -> Any:
        return self.harness.get(key, default)

    def emit(self, type: str, **data: Any) -> dict[str, Any]:
        self.events.append((type, data))
        return {"type": type, "data": data}


def _gone(pid: int) -> bool:
    """Whether a process no longer runs: gone, or a zombie no init has reaped yet."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False
    return state in ("Z", "X")


def test_shell_and_python_never_see_a_secret_from_the_environment(tmp_path, monkeypatch) -> None:
    """Regression: ``shell`` passed the whole environment and ``python`` inherited it (``-I`` drops only PYTHON*
    variables), so code a model wrote could read and print the provider's API key."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("REPORT_FOLDER", "reports")
    monkeypatch.setenv("UNLISTED", "x")
    ctx = _Ctx(shell_env=["REPORT_FOLDER", "OPENAI_API_KEY"])
    seen = shell({"command": "env"}, ToolCtx(tmp_path, ctx))  # type: ignore[arg-type]
    ran = python_run({"code": "import os; print(sorted(os.environ.items()))"}, ToolCtx(tmp_path, ctx))  # type: ignore[arg-type]
    for out in (seen, ran):
        assert "sk-test-not-a-real-key" not in out and "OPENAI_API_KEY" not in out
        assert "NEURONIUM" in out and "REPORT_FOLDER" in out and "UNLISTED" not in out
    assert ("tool.env_refused", {"names": ["OPENAI_API_KEY"]}) in ctx.events
    plain = shell({"command": "env"}, ToolCtx(tmp_path))
    assert "OPENAI_API_KEY" not in plain and "REPORT_FOLDER" not in plain and "PATH=" in plain


@posix
def test_shell_returns_when_the_command_ends_and_stops_what_it_left_behind(tmp_path) -> None:
    """Regression: ``sleep 30 & echo hi`` held the output pipe open, so the call waited for its timeout, said it
    timed out, and the ``sleep`` lived on."""
    started = time.monotonic()
    out = shell({"command": "sleep 30 & echo $! > pid; echo hi", "timeout": 10}, ToolCtx(tmp_path))
    assert time.monotonic() - started < 4
    assert out.startswith("exit 0\nhi") and "were stopped" in out
    assert _gone(int((tmp_path / "pid").read_text()))
    assert "were stopped" not in shell({"command": "echo plain"}, ToolCtx(tmp_path))


@posix
def test_a_timeout_stops_the_command_and_every_process_it_started(tmp_path) -> None:
    """Regression: at a timeout only the shell was stopped; what it had started lived on."""
    started = time.monotonic()
    with pytest.raises(ToolError, match="timed out after 1s"):
        shell({"command": "sleep 30 & echo $! > pid; sleep 30", "timeout": 1}, ToolCtx(tmp_path))
    assert time.monotonic() - started < 5
    assert _gone(int((tmp_path / "pid").read_text()))


@posix
def test_python_returns_when_its_code_ends_and_stops_the_processes_it_started(tmp_path) -> None:
    code = "import subprocess; p = subprocess.Popen(['sleep', '30']); open('pid', 'w').write(str(p.pid)); print('ok')"
    started = time.monotonic()
    out = python_run({"code": code, "timeout": 10}, ToolCtx(tmp_path))
    assert time.monotonic() - started < 6
    assert out.startswith("exit 0\nok") and "were stopped" in out
    assert _gone(int((tmp_path / "pid").read_text()))


def test_fs_write_keeps_the_permissions_and_a_failed_write_keeps_the_old_text(tmp_path, monkeypatch) -> None:
    """Regression: ``write_text`` empties a file before it writes, so a process stopped in between left it cut."""
    old = tmp_path / "notes.txt"
    old.write_text("old text", encoding="utf-8")
    old.chmod(0o644)
    fs_write({"path": "notes.txt", "content": "new text"}, ToolCtx(tmp_path))
    assert old.read_text(encoding="utf-8") == "new text" and stat.S_IMODE(old.stat().st_mode) == 0o644
    fs_write({"path": "new.txt", "content": "fresh"}, ToolCtx(tmp_path))
    mask = os.umask(0)
    os.umask(mask)
    assert stat.S_IMODE((tmp_path / "new.txt").stat().st_mode) == 0o666 & ~mask
    def fail(*_: Any) -> None:
        raise OSError("disk full")
    monkeypatch.setattr(builtin.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        fs_write({"path": "notes.txt", "content": "lost"}, ToolCtx(tmp_path))
    assert old.read_text(encoding="utf-8") == "new text"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.txt", "notes.txt"]  # no temporary file left


def test_prompt_cache_hits_count_in_deepseeks_format_as_in_openais() -> None:
    """Regression: DeepSeek reports cache hits as ``usage.prompt_cache_hit_tokens``; only OpenAI's
    ``prompt_tokens_details.cached_tokens`` was read, so its cache share read 0 and its cost too high."""
    choice = [{"message": {"content": "ok"}, "finish_reason": "stop"}]
    deepseek = parse_response({"choices": choice, "usage": {"prompt_tokens": 2000, "completion_tokens": 10,
                                                            "prompt_cache_hit_tokens": 1792,
                                                            "prompt_cache_miss_tokens": 208}}, "m")
    openai = parse_response({"choices": choice, "usage": {"prompt_tokens": 2000, "completion_tokens": 10,
                                                          "prompt_tokens_details": {"cached_tokens": 1536}}}, "m")
    assert (deepseek.usage.cached_tokens, openai.usage.cached_tokens) == (1792, 1536)
