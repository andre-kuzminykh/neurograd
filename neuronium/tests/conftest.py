"""Shared fixtures. The suite is offline and deterministic: live keys in the environment are removed, so a
configured machine can never turn a test into a paid API call."""
from __future__ import annotations

import copy
import socket
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # the suite runs from a checkout, uninstalled

_NAMES = ("PROVIDER", "MODEL", "BASE_URL", "API_KEY_ENV", "EMBED_PROVIDER", "EMBED_MODEL", "EMBED_BASE_URL",
          "PERMISSIONS", "HOME", "API_KEY", "API_TOKEN")
# the legacy NEUROGRAD_* names are read as fallbacks, so they must go too
LIVE_VARS = tuple(f"{p}_{n}" for p in ("NEURONIUM", "NEUROGRAD") for n in _NAMES) + ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in LIVE_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")


@pytest.fixture
def engine(tmp_path: Path):
    from neuronium import Engine

    e = Engine(tmp_path, config={}, env={})
    yield e
    e.close()


@pytest.fixture
def make_engine(tmp_path: Path):
    """``make_engine(handlers, config=None, **kw)`` → (engine, scripted model): a 'real' model that answers
    from a script by purpose, so the online code paths run deterministically.

    The fast path is off here unless a test turns it on (``config={"harness": {"fast_path": True}}``): a script
    written for the planner would otherwise be answered by the responder's catch-all."""
    from neuronium import Engine, ScriptedModel

    made = []

    def make(handlers: dict[str, Any] | None = None, config: dict[str, Any] | None = None, **kw: Any):
        model = ScriptedModel(copy.deepcopy(handlers or {}))  # lists of answers are consumed: copy them
        cfg = {"model": {"provider": "openai", "name": "test-model"}, "harness": {"fast_path": False}}
        for key, value in (config or {}).items():
            cfg[key] = {**cfg.get(key, {}), **value} if isinstance(value, dict) else value
        root = tmp_path / f"ws{len(made)}"
        root.mkdir()
        e = Engine(root, config=cfg, model=model, env={}, **kw)
        made.append(e)
        return e, model

    yield make
    for e in made:
        e.close()


@pytest.fixture
def make_company(make_engine):
    """``make_company(handlers, config=None, **kw)`` → (the company, its scripted model, its clock): ``company.build``,
    closed after the test."""
    from company import build

    made = []

    def make(handlers: dict[str, Any] | None = None, config: dict[str, Any] | None = None, **kw: Any):
        out = build(make_engine, handlers, config, **kw)
        made.append(out[0])
        return out

    yield make
    for c in made:
        c.close()


class FakeCtx:
    """Just enough of a run context for the graph runtime."""

    def __init__(self, **harness: Any) -> None:
        from neuronium.events import Budget

        self.harness = harness
        self.node: str | None = None
        self.events: list[tuple[str | None, str, dict[str, Any]]] = []
        self.depth = 0  # a top run: it reads what the person adds as it runs (nothing, unless a test says it)
        self.budget = Budget()
        self.run_id, self.skills = "run_fake", ()

    def h(self, key: str, default: Any = None) -> Any:
        return self.harness.get(key, default)

    def emit(self, type: str, **data: Any) -> None:
        self.events.append((self.node, type, data))

    wishes: tuple[str, ...] = ()  # nobody's: the runtime alone
    item, again, acting = -1, "", None

    def with_node(self, node: str | None, *, final: bool = True) -> "FakeCtx":
        return self.at(node=node)

    def at(self, **place: Any) -> "FakeCtx":
        c = copy.copy(self)
        c.__dict__.update(place)
        return c

    def types(self) -> list[str]:
        return [t for _, t, _ in self.events]


@pytest.fixture
def fake_ctx():
    return FakeCtx


@pytest.fixture
def cut_off():
    """A server on this computer whose connections end in the middle of an answer: the first one, then ``whole`` is sent
    (every one while ``whole`` is empty). ``asked`` counts them."""
    listening = socket.create_server(("127.0.0.1", 0))
    server = SimpleNamespace(url=f"http://127.0.0.1:{listening.getsockname()[1]}", whole=b"", asked=0)

    def serve() -> None:
        while True:
            try:
                conn, _ = listening.accept()
            except OSError:
                return
            with conn, conn.makefile("rb") as read:
                size = 0
                while (line := read.readline().strip().lower()):
                    size = int(line.partition(b":")[2]) if line.startswith(b"content-length") else size
                read.read(size)
                server.asked += 1
                body = server.whole if server.whole and server.asked > 1 else b'{"ok": tr'
                length = len(body) if body == server.whole else 500
                conn.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: %d\r\n\r\n%s" % (length, body))
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield server
    listening.shutdown(socket.SHUT_RDWR)
    listening.close()
    thread.join(5)
