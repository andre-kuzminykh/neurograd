"""Fixtures for the end-to-end journeys: the engine runs as a real subprocess (the CLI, ``serve``, ``mcp
serve``) against the scripted model server in ``fake_llm``. Nothing here talks to the internet."""
from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # the Neuronium framework folder
SRC = REPO / "src"  # its package, run uninstalled
sys.path.insert(0, str(HERE))

from fake_llm import FakeLLM  # noqa: E402

KEY = "dummy-key-for-the-fake-model"
TOKEN = "e2e-api-token"
# Ctrl-C as a terminal gives it: a suite started in the background (`cmd &` in a script) hands its children an
# ignored SIGINT, and Python then installs no Ctrl-C handler, so a bot is started with the default one.
AS_FOREGROUND = ("import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); "
                 "os.execv(sys.executable, [sys.executable, '-m', 'neuronium', *sys.argv[1:]])")


@pytest.fixture
def fake() -> Iterator[FakeLLM]:
    server = FakeLLM().start()
    yield server
    server.stop()
    assert not server.unknown, "the fake model saw prompts it does not recognize:\n" + "\n".join(server.unknown)


def base_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("NEURONIUM_", "NEUROGRAD_", "OPENAI_", "ANTHROPIC_")) and k not in ("PYTHONPATH",)}
    local = "127.0.0.1,localhost"
    env["NO_PROXY"] = env["no_proxy"] = local + ("," + env["NO_PROXY"] if env.get("NO_PROXY") else "")
    env.update(PYTHONPATH=str(SRC), NO_COLOR="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    env.update(extra)
    return env


class Cli:
    """``cli("run", "task")`` runs ``python -m neuronium run task`` in the project folder."""

    def __init__(self, root: Path, env: dict[str, str]) -> None:
        self.root = root
        self.env = env

    def __call__(self, *args: str, stdin: str | None = None, ok: bool = True, timeout: float = 90,
                 **env: str) -> subprocess.CompletedProcess:
        proc = subprocess.run([sys.executable, "-m", "neuronium", *args], cwd=self.root, env={**self.env, **env},
                              input=stdin, capture_output=True, text=True, timeout=timeout)
        if ok and proc.returncode != 0:
            raise AssertionError(f"neuronium {' '.join(args)} exited {proc.returncode}\n--- stdout\n{proc.stdout}"
                                 f"\n--- stderr\n{proc.stderr}")
        return proc

    def json(self, *args: str, ok: bool = True, **env: str) -> Any:
        out = self(*args, "--json", ok=ok, **env).stdout
        try:
            return json.loads(out)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"neuronium {' '.join(args)} --json printed no JSON:\n{out}") from exc


@contextlib.contextmanager
def running(cli: Cli, *command: str) -> Iterator[subprocess.Popen]:
    """A messenger's bots as a process, ended with Ctrl-C (and killed when that does not do)."""
    proc = subprocess.Popen([sys.executable, "-c", AS_FOREGROUND, *command], cwd=cli.root, env=cli.env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        yield proc
        proc.send_signal(signal.SIGINT)
        assert proc.wait(30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def make_project(tmp_path: Path, env: dict[str, str], config: dict[str, Any] | None = None) -> Cli:
    root = tmp_path / "project"
    root.mkdir()
    cli = Cli(root, env)
    cli("init")
    if config is not None:
        path = root / ".neuronium" / "config.json"
        merged = {**json.loads(path.read_text(encoding="utf-8")), **config}
        path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return cli


def model_env(fake: FakeLLM, provider: str = "openai", **extra: str) -> dict[str, str]:
    """The documented quick connection: the model chosen by environment variables, the key never in a file."""
    return base_env(NEURONIUM_PROVIDER=provider, NEURONIUM_MODEL="fake-model", NEURONIUM_BASE_URL=fake.base_url,
                    NEURONIUM_API_KEY=KEY, **extra)


def tool_config(fake: FakeLLM) -> dict[str, Any]:
    """A workspace config with integrations: an MCP server and a declarative HTTP API (its token from the env)."""
    return {
        "permissions": {"mode": "ask", "allow": ["api__crm"]},
        "mcp_servers": {"demo": {"command": sys.executable, "args": [str(HERE / "demo_mcp_server.py")]}},
        "apis": {"crm": {"description": "Find a client in the CRM by name", "method": "GET",
                         "url": fake.root + "/crm/clients?q={q}", "headers": {"Authorization": "Bearer ${CRM_TOKEN}"},
                         "params": {"q": "the client's name"}}},
        "learn": {"explore": False},
        "server": {"approval_timeout": 60},
    }


# == the HTTP server ===========================================================================================

class Api:
    def __init__(self, base: str, token: str) -> None:
        self.base = base
        self.token = token

    def request(self, method: str, path: str, body: Any = None, *, token: str | None = None) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token if token is None else token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"null")

    def get(self, path: str, **kw: Any) -> Any:
        status, body = self.request("GET", path, **kw)
        assert status == 200, f"GET {path} → {status}: {body}"
        return body

    def post(self, path: str, body: Any = None, expect: int = 200) -> Any:
        status, got = self.request("POST", path, body if body is not None else {})
        assert status == expect, f"POST {path} → {status} (expected {expect}): {got}"
        return got

    def wait_run(self, rid: str, timeout: float = 60) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            got = self.get(f"/runs/{rid}")
            if not got["running"] and got["run"]["status"] != "running":
                return got
            time.sleep(0.1)
        raise AssertionError(f"run {rid} did not finish in {timeout}s")

    def sse(self, path: str, timeout: float = 60) -> list[tuple[str, Any]]:
        """Read a Server-Sent Events stream to its ``end`` event: [(event, data)]."""
        req = urllib.request.Request(self.base + path, headers={"Authorization": f"Bearer {self.token}"})
        events: list[tuple[str, Any]] = []
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            assert resp.headers["Content-Type"].startswith("text/event-stream")
            name, data = "", ""
            for raw in resp:
                line = raw.decode("utf-8").rstrip("\n")
                if line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: "):
                    data = line[6:]
                elif not line and name:
                    events.append((name, json.loads(data) if data else None))
                    if name == "end":
                        break
                    name, data = "", ""
        return events


@pytest.fixture
def serve():
    """``serve(cli)`` starts ``neuronium serve`` on a free port in the project and returns an :class:`Api`."""
    procs: list[subprocess.Popen] = []

    def start(cli: Cli) -> Api:
        proc = subprocess.Popen([sys.executable, "-m", "neuronium", "serve", "--port", "0"], cwd=cli.root,
                                env={**cli.env, "NEURONIUM_API_TOKEN": TOKEN}, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, text=True)
        procs.append(proc)
        lines: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=lambda: [lines.put(line) for line in proc.stderr], daemon=True).start()  # type: ignore[union-attr]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                if proc.poll() is not None:
                    raise AssertionError(f"neuronium serve exited {proc.returncode}")
                continue
            m = re.search(r"API on (http://127\.0\.0\.1:\d+/v1)", line)
            if m:
                return Api(m.group(1), TOKEN)
        raise AssertionError("neuronium serve did not report its address")

    yield start
    for proc in procs:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


# == the MCP server ============================================================================================

class McpSession:
    def __init__(self, cli: Cli) -> None:
        self.proc = subprocess.Popen([sys.executable, "-m", "neuronium", "mcp", "serve"], cwd=cli.root, env=cli.env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.inbox: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self.next = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:  # type: ignore[union-attr]
            if line.strip():
                self.inbox.put(json.loads(line))

    def send(self, msg: dict[str, Any]) -> None:
        self.proc.stdin.write(json.dumps(msg) + "\n")  # type: ignore[union-attr]
        self.proc.stdin.flush()  # type: ignore[union-attr]

    def request(self, method: str, params: dict[str, Any] | None = None, timeout: float = 90) -> dict[str, Any]:
        self.next += 1
        rid = self.next
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                msg = self.inbox.get(timeout=0.5)
            except queue.Empty:
                assert self.proc.poll() is None, f"the MCP server exited {self.proc.returncode}"
                continue
            if msg.get("id") == rid:
                return msg
        raise AssertionError(f"no answer to {method} in {timeout}s")

    def call(self, tool: str, **arguments: Any) -> tuple[str, bool]:
        msg = self.request("tools/call", {"name": tool, "arguments": arguments})
        assert "result" in msg, msg
        return "".join(c.get("text", "") for c in msg["result"]["content"]), bool(msg["result"].get("isError"))

    def close(self) -> int:
        self.proc.stdin.close()  # type: ignore[union-attr]
        return self.proc.wait(30)
