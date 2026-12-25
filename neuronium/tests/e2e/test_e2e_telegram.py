"""The Telegram journey as a person makes it: ``neuronium telegram run`` as a real process, its real HTTP client
talking to a stand-in for the Bot API on 127.0.0.1. A stranger is turned away, the owner pairs with the code the
command printed, a task is answered in the chat, Ctrl-C stops the bot cleanly; and a company in the same bot: a
colleague invited by a code asks an employee, the owner allows what it does. Nothing here talks to Telegram."""
from __future__ import annotations

import contextlib
import json
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

from conftest import Cli, base_env, make_project, model_env

TOKEN, OWN_TOKEN = "123456:e2e-bot-token-for-the-fake-api", "654321:e2e-token-of-an-employees-own-bot"
OWNER, STRANGER = 555, 777
# Ctrl-C as a terminal gives it: a suite started in the background (`cmd &` in a script) hands its children an
# ignored SIGINT, and Python then installs no Ctrl-C handler, so the bot is started with the default one.
AS_FOREGROUND = ("import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); "
                 "os.execv(sys.executable, [sys.executable, '-m', 'neuronium', *sys.argv[1:]])")


class FakeBotApi:
    """The few Bot API methods the bots call, on 127.0.0.1; ``say`` and ``press`` queue an update for getUpdates (of one
    bot, by its token), ``sent`` is what was sent or edited in."""

    def __init__(self, tokens: tuple[str, ...] = (TOKEN,)) -> None:
        self.updates: dict[str, list[dict[str, Any]]] = {token: [] for token in tokens}
        self.sent: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.next = 1
        self.lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - the http.server API
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                token = next((t for t in api.updates if self.path.startswith(f"/bot{t}/")), "")
                api.paths.append(self.path.replace(token, "<token>") if token else self.path)
                if not token:
                    return self.reply(401, {"ok": False, "error_code": 401, "description": "Unauthorized"})
                method = self.path.rsplit("/", 1)[1]
                params = json.loads(body or b"{}") if "json" in (self.headers.get("Content-Type") or "") else {}
                result: Any = True
                if method == "getMe":
                    result = {"id": 1, "is_bot": True, "username": "e2e_bot" if token == TOKEN else "e2e_own_bot"}
                elif method == "getUpdates":
                    deadline = time.time() + 0.3
                    while time.time() < deadline and not api.updates[token]:
                        time.sleep(0.02)
                    with api.lock:
                        result, api.updates[token] = api.updates[token], []
                elif method in ("sendMessage", "editMessageText"):
                    with api.lock:
                        api.sent.append({"message_id": len(api.sent) + 1, **params, "bot": token})
                        result = {"message_id": api.sent[-1]["message_id"]}
                self.reply(200, {"ok": True, "result": result})

            def reply(self, status: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                with contextlib.suppress(OSError):  # the bot was stopped while it waited
                    self.wfile.write(raw)

            def log_message(self, *_a: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def say(self, user: int, text: str, token: str = TOKEN) -> None:
        with self.lock:
            self.next += 1
            self.updates[token].append({"update_id": self.next, "message": {
                "message_id": self.next, "text": text, "from": {"id": user, "is_bot": False, "first_name": "P"},
                "chat": {"id": user, "type": "private"}}})

    def press(self, user: int, label: str, timeout: float = 30) -> None:
        """The newest button with this label in the person's chat."""
        def under(p: dict[str, Any]) -> list[dict[str, Any]]:
            rows = (p.get("reply_markup") or {}).get("inline_keyboard") or []
            return [b for row in rows for b in row if label in b["text"]]
        self.wait_sent(lambda p: p["chat_id"] == user and under(p), timeout)
        with self.lock:
            p = [p for p in self.sent if p["chat_id"] == user and under(p)][-1]
            self.next += 1
            self.updates[p["bot"]].append({"update_id": self.next, "callback_query": {
                "id": str(self.next), "from": {"id": user}, "data": under(p)[0]["callback_data"],
                "message": {"message_id": p["message_id"], "chat": {"id": user, "type": "private"}}}})

    def wait_sent(self, pred, timeout: float = 30) -> dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                for p in self.sent:
                    if pred(p):
                        return p
            time.sleep(0.05)
        raise AssertionError(f"not sent: {self.sent}")


@contextlib.contextmanager
def running(cli: Cli, *command: str) -> Iterator[subprocess.Popen]:
    """The bots as a process, ended with Ctrl-C (and killed when that does not do)."""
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


def test_install_pair_and_talk_to_your_bot(tmp_path: Path) -> None:
    """Regression: the suite run as a background job from a script: Ctrl-C reached a bot that had inherited an
    ignored SIGINT, it went on polling, and the test timed out. The bot now starts as from a terminal."""
    fake = FakeBotApi()
    env = base_env(TELEGRAM_BOT_TOKEN=TOKEN)
    cli = make_project(tmp_path, env, {"channels": {"telegram": {"api_url": fake.url}}, "learn": {"explore": False}})
    check = cli("telegram", "check")
    assert "@e2e_bot" in check.stdout and "nobody yet" in check.stdout
    with running(cli, "telegram", "run") as proc:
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
    saved = json.loads((cli.root / ".neuronium" / "config.json").read_text())
    assert saved["channels"]["telegram"]["allow_users"] == [OWNER]
    assert TOKEN not in (proc.stderr.read() or "") + (proc.stdout.read() or "")
    assert all("<token>" in p for p in fake.paths)  # the token went only where the config pointed


def test_a_company_in_telegram(tmp_path: Path, fake: Any) -> None:
    """The five-minute path of docs/COMPANY.md (NG-1335): two employees, one with a bot of its own, a colleague invited
    by a code, an action the owner allows by a button, and the record of it all."""
    bots = FakeBotApi((TOKEN, OWN_TOKEN))
    env = model_env(fake, TELEGRAM_BOT_TOKEN=TOKEN, SUPPLIERS_BOT_TOKEN=OWN_TOKEN)
    cli = make_project(tmp_path, env, {"channels": {"telegram": {"api_url": bots.url, "allow_users": [OWNER]}},
                                       "learn": {"explore": False}})
    cli("employee", "add", "Reports", "--does", "Writes the status report", "--tools", "files", "--approvers",
        "role:owner")
    cli("employee", "add", "Suppliers", "--does", "Answers suppliers", "--telegram-token-env", "SUPPLIERS_BOT_TOKEN")
    invited = cli.json("people", "invite", "--role", "member", "--name", "Anna")
    check = cli("telegram", "check").stdout
    assert "employees:  Reports, Suppliers" in check and "@e2e_own_bot of Suppliers" in check and "1 owner" in check
    with running(cli, "telegram", "run") as proc:
        bots.say(STRANGER, "Reports: write the status report")
        assert str(STRANGER) in bots.wait_sent(lambda p: p["chat_id"] == STRANGER)["text"]
        bots.say(STRANGER, f"/start {invited['code']}")
        bots.wait_sent(lambda p: p["chat_id"] == STRANGER and "Welcome" in p["text"])
        bots.say(STRANGER, "Reports: write the status report")
        bots.wait_sent(lambda p: p["chat_id"] == OWNER and "asks for a yes" in p["text"])
        assert not list(cli.root.rglob("report.txt"))
        bots.press(OWNER, "Allow")
        answer = bots.wait_sent(lambda p: p["chat_id"] == STRANGER and "report.txt" in p["text"] and "Answer" not in p[
            "text"] and "needs a yes" not in p["text"] and "⏳" not in p["text"])
        assert answer["bot"] == TOKEN and (cli.root / "staff" / "reports" / "report.txt").is_file()
        bots.say(STRANGER, "what do you do? /help", token=OWN_TOKEN)
        assert bots.wait_sent(lambda p: p["chat_id"] == STRANGER and p["bot"] == OWN_TOKEN)
    assert TOKEN not in proc.stderr.read() and OWN_TOKEN not in (cli.root / ".neuronium" / "config.json").read_text()
    anna = next(p["id"] for p in cli.json("people", "list") if p["name"] == "Anna")
    seen = [(a["who"], a["action"], a["verdict"]) for a in cli.json("audit", "--limit", "50")]
    assert any(who == anna for who, _, _ in seen) and any(verdict == "deny" for _, _, verdict in seen)
