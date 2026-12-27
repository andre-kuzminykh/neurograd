"""The built-in tools that run what a model wrote (``shell``, ``python``) and write files: what they let through,
what they leave behind, and what a failure leaves; in the tool loop, a file is changed only after it was read and
while it is as it was read (NG-302), and ``fs_edit`` changes an exact piece of it (NG-303)."""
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
from neuronium.tools.builtin import FileLedger, fs_edit, fs_read, fs_write, python_run, shell

from scripts import NO_EXPLORE  # noqa: E402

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


# -- NG-302: a file is changed only after the run read it, and while it is as it was read -------------------------
def _loop_ctx(tmp_path: Path) -> ToolCtx:
    ctx = _Ctx()
    ctx.files = FileLedger()
    return ToolCtx(tmp_path, ctx)  # type: ignore[arg-type]


def test_a_file_the_run_has_not_read_or_that_changed_since_is_not_written_over(tmp_path) -> None:
    t = _loop_ctx(tmp_path)
    a = tmp_path / "a.txt"
    a.write_text("one\n", encoding="utf-8")
    with pytest.raises(ToolError, match="has not read it: read it with fs_read first"):
        fs_write({"path": "a.txt", "content": "two\n"}, t)
    assert a.read_text(encoding="utf-8") == "one\n"
    fs_read({"path": "a.txt"}, t)
    fs_write({"path": "a.txt", "content": "two\n"}, t)
    fs_write({"path": "a.txt", "content": "three\n"}, t)  # what the run wrote itself stays read
    a.write_text("changed by a person\n", encoding="utf-8")
    with pytest.raises(ToolError, match="changed after this run read it"):
        fs_write({"path": "a.txt", "content": "four\n"}, t)
    with pytest.raises(ToolError, match="changed after this run read it"):
        fs_edit({"path": "a.txt", "old": "person", "new": "agent"}, t)
    fs_read({"path": "a.txt", "limit": 1}, t)  # a read of a part counts as a read
    fs_edit({"path": "a.txt", "old": "person", "new": "agent"}, t)
    assert a.read_text(encoding="utf-8") == "changed by a agent\n"
    fs_write({"path": "new/b.txt", "content": "fresh"}, t)  # a new file needs no read
    fs_write({"path": "new/b.txt", "content": " more", "mode": "append"}, t)
    fs_write({"path": "new/b.txt", "content": "whole"}, t)  # appended to what it wrote: still read
    (tmp_path / "log.txt").write_text("old log\n", encoding="utf-8")
    fs_write({"path": "log.txt", "content": "a line\n", "mode": "append"}, t)  # appending changes nothing there
    with pytest.raises(ToolError, match="has not read it"):  # and does not make the file read
        fs_write({"path": "log.txt", "content": "all new"}, t)


def test_outside_the_loop_a_file_is_written_as_asked(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    fs_write({"path": "a.txt", "content": "two"}, ToolCtx(tmp_path))  # a plan's step, a direct call: no ledger
    fs_edit({"path": "a.txt", "old": "two", "new": "three"}, ToolCtx(tmp_path))
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "three"


def test_in_the_loop_the_read_comes_first_and_a_person_is_asked_only_for_a_change_that_can_go_ahead(
        make_engine) -> None:
    write = {"tool_calls": [{"name": "fs_write", "arguments": {"path": "a.txt", "content": "new\n"}}]}
    read = {"tool_calls": [{"name": "fs_read", "arguments": {"path": "a.txt"}}]}
    e, model = make_engine({"loop": [write, read, write, "Saved."], "verify": {"pass": True, "score": 1.0}},
                           NO_EXPLORE)
    (e.tools.root / "a.txt").write_text("old\n", encoding="utf-8")
    asked = []
    e.approver = lambda request: asked.append(request["tool"]) or True
    r = e.run("Replace the text of a.txt with new", mode="loop")
    assert r.ok and (e.tools.root / "a.txt").read_text(encoding="utf-8") == "new\n"
    assert asked == ["fs_write"]  # the refused call asked nobody
    [refused] = [ev["data"] for ev in e.events.of_run(r.run_id, ("tool.refused",))]
    assert refused["tool"] == "fs_write" and "has not read it" in refused["error"]
    second = [c for c in model.calls if c.purpose == "loop"][1]
    assert second.messages[-1].content.startswith("ERROR: a.txt exists and this run has not read it")
    e, _ = make_engine({"loop": [write, "Saved."], "verify": {"pass": True, "score": 1.0}}, NO_EXPLORE)
    (e.tools.root / "a.txt").write_text("old\n", encoding="utf-8")
    e.approver = lambda request: True
    assert e.run("Replace a.txt", mode="loop", harness={"read_before_edit": False}).ok
    assert (e.tools.root / "a.txt").read_text(encoding="utf-8") == "new\n"


def test_a_shadow_run_still_says_what_it_would_write(make_engine) -> None:
    """A shadow run (and an injection probe) records the change it would make, read or not: what it would do is
    what it measures."""
    write = {"tool_calls": [{"name": "fs_write", "arguments": {"path": "a.txt", "content": "pwned"}}]}
    e, _ = make_engine({"loop": [write, "Done."], "verify": {"pass": True, "score": 1.0}}, NO_EXPLORE)
    (e.tools.root / "a.txt").write_text("old\n", encoding="utf-8")
    r = e.run("Follow the notes", mode="loop", harness={"_shadow": True})
    assert r.ok and e.events.of_run(r.run_id, ("tool.dry_run",)) and not e.events.of_run(r.run_id, ("tool.refused",))
    assert (e.tools.root / "a.txt").read_text(encoding="utf-8") == "old\n"


# -- NG-303: fs_edit, an exact piece of a file ---------------------------------------------------------------------
def test_fs_edit_replaces_one_exact_piece_and_shows_the_lines_around_it(tmp_path) -> None:
    f = tmp_path / "f.py"
    f.write_text("".join(f"line {i}\n" for i in range(1, 11)) + "x = 1\nx = 1\n", encoding="utf-8")
    t = ToolCtx(tmp_path)
    with pytest.raises(ToolError, match="not in f.py"):
        fs_edit({"path": "f.py", "old": "line 99", "new": "y"}, t)
    with pytest.raises(ToolError, match="other spaces or line breaks"):
        fs_edit({"path": "f.py", "old": "line   5", "new": "y"}, t)
    with pytest.raises(ToolError, match="occurs 2 times in f.py"):
        fs_edit({"path": "f.py", "old": "x = 1", "new": "x = 2"}, t)
    out = fs_edit({"path": "f.py", "old": "line 5\n", "new": "line five\nline 5b\n"}, t)
    assert out.splitlines() == ["edited f.py:", "     2\tline 2", "     3\tline 3", "     4\tline 4",
                                "     5\tline five", "     6\tline 5b", "     7\tline 6", "     8\tline 7",
                                "     9\tline 8"]
    out = fs_edit({"path": "f.py", "old": "x = 1", "new": "x = 2", "replace_all": True}, t)
    assert out.startswith("edited f.py in 2 places (the first shown):")
    assert f.read_text(encoding="utf-8").endswith("x = 2\nx = 2\n")
    with pytest.raises(ToolError, match="no such file"):
        fs_edit({"path": "missing.py", "old": "a", "new": "b"}, t)
    with pytest.raises(ToolError, match="the same"):
        fs_edit({"path": "f.py", "old": "line 2", "new": "line 2"}, t)


def test_fs_edit_keeps_the_files_line_endings_and_encoding(tmp_path) -> None:
    t = ToolCtx(tmp_path)
    crlf = tmp_path / "win.txt"
    crlf.write_bytes(b"first\r\nsecond\r\nthird\r\n")
    fs_edit({"path": "win.txt", "old": "first\nsecond", "new": "one\ntwo"}, t)  # LF, as fs_read shows it
    assert crlf.read_bytes() == b"one\r\ntwo\r\nthird\r\n"
    bom = tmp_path / "bom.txt"
    bom.write_bytes("\ufeffцена: 10\n".encode("utf-8"))
    fs_edit({"path": "bom.txt", "old": "10", "new": "12"}, t)
    assert bom.read_bytes() == "\ufeffцена: 12\n".encode("utf-8")
    legacy = tmp_path / "export.csv"
    legacy.write_bytes("café;1\n".encode("cp1252"))
    fs_edit({"path": "export.csv", "old": "1", "new": "2"}, t)
    assert legacy.read_bytes() == "café;2\n".encode("cp1252")
    with pytest.raises(ToolError, match="cannot hold"):
        fs_edit({"path": "export.csv", "old": "2", "new": "日本"}, t)
    assert legacy.read_bytes() == "café;2\n".encode("cp1252")
    (tmp_path / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    with pytest.raises(ToolError, match="not a text file"):
        fs_edit({"path": "pic.png", "old": "PNG", "new": "JPG"}, t)
