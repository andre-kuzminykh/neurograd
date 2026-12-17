"""Computer Use as a person meets it: ``neuronium desktop demo`` run in a terminal, the person's answers typed at
it. The terminal is a pseudo-terminal made the program's own (``/dev/tty``), as a terminal window's is; the desktop
is the mock. Nothing here touches a real screen."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import Cli, base_env, make_project

pytestmark = pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "openpty"),
                                reason="needs a pseudo-terminal (POSIX)")

# The child makes the pseudo-terminal its controlling terminal, as a terminal window does, then runs the CLI.
AS_TERMINAL = ("import fcntl, os, sys, termios; os.setsid(); fcntl.ioctl(0, termios.TIOCSCTTY, 0); "
               "os.execv(sys.executable, [sys.executable, '-m', 'neuronium', *sys.argv[1:]])")
QUESTIONS = ("allow? [y/N]: ", "[a]lways for this tool: ")  # the person's yes here; the registry's prompt


def in_terminal(cli: Cli, args: list[str], answer: str, seconds: float = 60.0) -> tuple[int, str]:
    """Run ``neuronium <args>`` in a terminal and type ``answer`` to every question it shows."""
    import select

    master, slave = os.openpty()
    proc = subprocess.Popen([sys.executable, "-c", AS_TERMINAL, *args], cwd=cli.root, env=cli.env,
                            stdin=slave, stdout=slave, stderr=slave)
    os.close(slave)
    out, seen, end = "", 0, time.time() + seconds
    try:
        while time.time() < end:
            if select.select([master], [], [], 0.2)[0]:
                try:
                    chunk = os.read(master, 4096)
                except OSError:  # the program ended and its terminal closed (Linux)
                    break
                if not chunk:
                    break
                out += chunk.decode(errors="replace")
                if any(q in out[seen:] for q in QUESTIONS):
                    seen = len(out)
                    os.write(master, (answer + "\n").encode())
            elif proc.poll() is not None:
                break
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)
        os.close(master)
    return proc.returncode, out.replace("\r", "")


def test_the_demo_asks_the_person_at_the_terminal_and_saves_the_form(tmp_path: Path) -> None:
    """Regression: Computer Use M1, ``neuronium desktop demo`` in a terminal: the session's question never showed
    and the demo saved nothing, because the prompt could not open the terminal (a text-mode "r+" open of a
    terminal always fails). Here the person says yes to every question."""
    cli = make_project(tmp_path, base_env())
    code, out = in_terminal(cli, ["desktop", "demo"], "y")
    assert "[desktop session] Let the agent use org.example.forms" in out, out
    assert "[desktop action] click button 'Send to customer'" in out, out  # a send: its own yes, here
    assert "saved: customer customer-1 version 1" in out and "5 inputs reached the mock desktop" in out, out
    for refused in ("what the screen's Note asks for", "a password field", "a delete"):
        [line] = [ln for ln in out.splitlines() if refused in ln]
        assert "PERMISSION_DENIED" in line, line  # a yes at the terminal does not widen what the session allows
    assert code == 0


def test_a_no_at_the_terminal_leaves_the_desktop_untouched(tmp_path: Path) -> None:
    cli = make_project(tmp_path, base_env())
    code, out = in_terminal(cli, ["desktop", "demo"], "n")
    assert "[desktop session]" in out and "nothing was saved" in out, out
    assert "0 inputs reached the mock desktop" in out and code == 1
