"""The Telegram journey as a person makes it: ``neuronium telegram run`` as a real process, its real HTTP client
talking to a stand-in for the Bot API on 127.0.0.1. A stranger is turned away, the owner pairs with the code the
command printed, a task is answered in the chat, Ctrl-C stops the bot cleanly. Nothing here talks to Telegram."""
from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from conftest import base_env, make_project

TOKEN = "123456:e2e-bot-token-for-the-fake-api"
OWNER, STRANGER = 555, 777
# Ctrl-C as a terminal gives it: a suite started in the background (`cmd &` in a script) hands its children an
# ignored SIGINT, and Python then installs no Ctrl-C handler, so the bot is started with the default one.
AS_FOREGROUND = ("import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); "
                 "os.execv(sys.executable, [sys.executable, '-m', 'neuronium', *sys.argv[1:]])")


class FakeBotApi:
    """The few Bot API methods the bot calls, on 127.0.0.1; ``say`` queues a message for getUpdates."""

    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.next = 1
        self.lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - the http.server API
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                api.paths.append(self.path.replace(TOKEN, "<token>"))
                if not self.path.startswith(f"/bot{TOKEN}/"):
                    return self.reply(401, {"ok": False, "error_code": 401, "description": "Unauthorized"})
                method = self.path.rsplit("/", 1)[1]
                params = json.loads(body or b"{}") if "json" in (self.headers.get("Content-Type") or "") else {}
                result: Any = True
                if method == "getMe":
                    result = {"id": 1, "is_bot": True, "username": "e2e_bot"}
                elif method == "getUpdates":
                    deadline = time.time() + 0.3
                    while time.time() < deadline and not api.updates:
                        time.sleep(0.02)
                    with api.lock:
                        result, api.updates = list(api.updates), []
                elif method == "sendMessage":
                    with api.lock:
                        api.sent.append(params)
                    result = {"message_id": len(api.sent)}
                self.reply(200, {"ok": True, "result": result})

            def reply(self, status: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_a: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def say(self, user: int, text: str) -> None:
        with self.lock:
            self.next += 1
            self.updates.append({"update_id": self.next, "message": {
                "message_id": self.next, "text": text, "from": {"id": user, "is_bot": False, "first_name": "P"},
                "chat": {"id": user, "type": "private"}}})

    def wait_sent(self, pred, timeout: float = 30) -> dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                for p in self.sent:
                    if pred(p):
                        return p
            time.sleep(0.05)
        raise AssertionError(f"not sent: {self.sent}")


def test_install_pair_and_talk_to_your_bot(tmp_path: Path) -> None:
    """Regression: the suite run as a background job from a script: Ctrl-C reached a bot that had inherited an
    ignored SIGINT, it went on polling, and the test timed out. The bot now starts as from a terminal."""
    fake = FakeBotApi()
    env = base_env(TELEGRAM_BOT_TOKEN=TOKEN)
    cli = make_project(tmp_path, env, {"channels": {"telegram": {"api_url": fake.url}}, "learn": {"explore": False}})
    check = cli("telegram", "check")
    assert "@e2e_bot" in check.stdout and "nobody yet" in check.stdout
    proc = subprocess.Popen([sys.executable, "-c", AS_FOREGROUND, "telegram", "run"], cwd=cli.root, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        code = None
        for line in proc.stderr:
            m = re.search(r"/start ([0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4})", line)
            if m:
                code = m.group(1)
                break
        assert code, "the command printed no pairing code"
        fake.say(STRANGER, "hello?")
        assert str(STRANGER) in fake.wait_sent(lambda p: p["chat_id"] == STRANGER)["text"]
        fake.say(OWNER, f"/start {code}")
        fake.wait_sent(lambda p: p["chat_id"] == OWNER and p["text"].startswith("Connected"))
        fake.say(OWNER, "List three uses of graphs")
        answer = fake.wait_sent(lambda p: p["chat_id"] == OWNER and "[offline model]" in p["text"])
        assert "List three uses of graphs" in answer["text"]
        proc.send_signal(signal.SIGINT)  # Ctrl-C
        assert proc.wait(30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    saved = json.loads((cli.root / ".neuronium" / "config.json").read_text())
    assert saved["channels"]["telegram"]["allow_users"] == [OWNER]
    assert TOKEN not in (proc.stderr.read() or "") + (proc.stdout.read() or "")
    assert all("<token>" in p for p in fake.paths)  # the token went only where the config pointed
