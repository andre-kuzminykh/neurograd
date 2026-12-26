"""``neuronium setup``: the agent set up by questions, with no network (every outside call is a stand-in). Keys go
to the workspace's secrets file, readable by its owner alone and kept out of git, never to the config; the engine
reads them as environment variables, under the environment itself."""
from __future__ import annotations

import json
import re
import stat
from pathlib import Path
from typing import Any

from neuronium.channels.telegram import Store, pairing_pending
from neuronium.cli import main
from neuronium.company import Company
from neuronium.engine import Engine
from neuronium.wizard import Wizard, list_models
from neuronium.workspace import Workspace

TOKEN = "123456:wizard-bot-token-abcdefgh"


class Script:
    """Answers in order; a question asked past the end is an error, so a test says every answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.asked.append(prompt)
        assert self.answers, f"unexpected question: {prompt}"
        return self.answers.pop(0)


def telegram(url, data, headers, timeout):
    assert url.endswith(f"/bot{TOKEN}/getMe")
    return 200, json.dumps({"ok": True, "result": {"username": "my_agent_bot"}}).encode()


def models(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    assert url == "https://openrouter.ai/api/v1/models?limit=1000"
    assert headers["Authorization"] == "Bearer or-key-123456"
    names = [f"vendor/model-{i}" for i in range(40)] + ["acme/fast", "acme/smart"]
    return 200, json.dumps({"data": [{"id": n} for n in names]}).encode()


def search(url, data, headers, timeout):
    assert headers["Authorization"] == "Bearer tvly-key-123456"
    return 200, json.dumps({"results": [{"title": "t", "url": "https://x.example", "content": "c"}]}).encode()


def test_the_whole_setup_by_questions_with_keys_kept_out_of_the_config(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path, env={})
    said: list[str] = []
    ran: list[list[str]] = []
    checked: list[dict[str, Any]] = []

    def check(w: Workspace) -> tuple[bool, str]:
        checked.append(json.loads((w.home / "config.json").read_text())["model"])
        return True, "ok"
    wizard = Wizard(ws, ask=Script("2",            # Русский
                                   "3",            # OpenRouter
                                   "acme",         # narrow the 42 models
                                   "2",            # acme/smart
                                   "1",            # Tavily
                                   "",             # let it search without asking: yes
                                   "д",            # hand code tasks to Claude Code (found here; Codex is not)
                                   "3",            # voice: skip
                                   "д",            # connect Telegram
                                   "д"),           # start the service
                    ask_secret=Script("or-key-123456", "tvly-key-123456", TOKEN),
                    say=said.append, http=models, check_model=check, telegram_transport=telegram,
                    search_transport=search, run=lambda cmd, **kw: ran.append(cmd) or type("R", (), {"returncode": 0}),
                    platform="linux", executable="/opt/venv/bin/python", unit_dir=tmp_path / "units", systemd=True,
                    which=lambda name: "/usr/local/bin/claude" if name == "claude" else None)
    assert wizard.run() == 0
    config = json.loads((ws.home / "config.json").read_text())
    assert config["model"] == {"provider": "openai-compatible", "base_url": "https://openrouter.ai/api/v1",
                               "api_key_env": "OPENROUTER_API_KEY", "name": "acme/smart"}
    assert checked == [config["model"]]  # checked by one real call, as saved
    assert config["search"]["provider"] == "tavily"
    assert config["permissions"]["allow"] == ["web_search", "http_get"]
    assert config["agents"] == {"claude": {"command": "claude"}}  # what it found and the person took
    assert config["harness"]["max_seconds"] == 3600  # time for a coding agent's task
    assert config["channels"]["telegram"]["language"] == "ru" and "speech" not in config
    raw = json.dumps(config)
    assert "or-key" not in raw and "tvly-key" not in raw and TOKEN not in raw  # no key in the config
    secrets = ws.home / "secrets.env"
    assert stat.S_IMODE(secrets.stat().st_mode) == 0o600
    assert "OPENROUTER_API_KEY=or-key-123456" in secrets.read_text() and f"TELEGRAM_BOT_TOKEN={TOKEN}" in \
        secrets.read_text()
    assert "secrets.env" in (ws.home / ".gitignore").read_text().split()
    unit = (tmp_path / "units" / "neuronium-telegram.service").read_text()
    assert f"WorkingDirectory={tmp_path}" in unit and "ExecStart=/opt/venv/bin/python -m neuronium telegram run" in unit
    assert ["systemctl", "--user", "enable", "--now", "neuronium-telegram.service"] in ran
    store = Store(ws.home / "telegram.db")
    assert pairing_pending(store)  # the code it printed waits for the bot
    store.close()
    shown = "\n".join(said)
    assert "/start " in shown and "@my_agent_bot" in shown and "or-key" not in shown and TOKEN not in shown
    fresh = Workspace(ws.home, tmp_path, env={})
    assert fresh.secret("TAVILY_API_KEY") == "tvly-key-123456"  # the engine reads the file as variables


def test_slack_is_set_up_by_questions_of_its_own(tmp_path: Path) -> None:
    """NG-1330: the manifest to paste, the two tokens (each checked by one call, a wrong one asked for again), a service,
    and a code that lets the owner in."""
    from slack_server import APP, BOT, Slack

    slack, said, ran = Slack(), [], []
    ws = Workspace.init(tmp_path, env={})
    ws.set("channels.slack.api_url", slack.url)

    def wizard(answers: Script, *secrets: str) -> Wizard:
        return Wizard(ws, ask=answers, ask_secret=Script(*secrets), say=said.append, platform="linux", systemd=True,
                      executable="/opt/venv/bin/python", unit_dir=tmp_path / "units",
                      run=lambda cmd, **kw: ran.append(cmd) or type("R", (), {"returncode": 0}))
    assert wizard(Script("1", "y"), APP, BOT, APP).run("slack") == 0  # the first is the wrong one of the two
    shown = "\n".join(said)
    assert '"socket_mode_enabled": true' in shown and "has to be the bot's (xoxb-…)" in shown
    assert "@neuronium in the workspace Acme" in shown and BOT not in shown and APP not in shown
    code = re.search(r"direct message:  ([A-Z0-9]{5}-[A-Z0-9]{5})", shown).group(1)  # type: ignore[union-attr]
    unit = (tmp_path / "units" / "neuronium-slack.service").read_text()
    assert "Description=Neuronium in Slack" in unit and "ExecStart=/opt/venv/bin/python -m neuronium slack run" in unit
    assert ["systemctl", "--user", "enable", "--now", "neuronium-slack.service"] in ran
    assert "journalctl --user -u neuronium-slack" in shown
    kept = (ws.home / "secrets.env").read_text()
    assert f"SLACK_BOT_TOKEN={BOT}" in kept and f"SLACK_APP_TOKEN={APP}" in kept
    assert BOT not in (ws.home / "config.json").read_text()

    company = Company(Engine(workspace=Workspace(ws.home, tmp_path, env={})))
    assert company.use_invite(code, "slack", "T1:UOLGA", name="Olga").role == "owner"  # type: ignore[union-attr]
    company.close(), company.engine.close()
    said.clear()
    assert wizard(Script("2", "н"), "", "").run("slack") == 0  # Enter keeps both; the owner is known: no code
    assert "рабочем пространстве Acme" in "\n".join(said) and not re.search(r"[A-Z0-9]{5}-[A-Z0-9]{5}", "\n".join(said[2:]))
    assert wizard(Script("1"), "xoxb-wrong", "xoxb-wrong", "xoxb-wrong").run("slack") == 0  # and it ends
    slack.stop()


def test_the_environment_wins_over_the_secrets_file(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path, env={})
    ws.save_secret("OPENAI_API_KEY", "from-file")
    assert Workspace(ws.home, tmp_path, env={"OPENAI_API_KEY": "from-env"}).secret("OPENAI_API_KEY") == "from-env"
    assert Workspace(ws.home, tmp_path, env={}).secret("OPENAI_API_KEY") == "from-file"
    ws.save_secret("OPENAI_API_KEY", "changed")
    assert (ws.home / "secrets.env").read_text().count("OPENAI_API_KEY=") == 1


def test_a_model_on_this_computer_needs_no_key_and_a_failed_check_offers_another_try(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path, env={})
    answers = iter([(False, "connection refused"), (True, "ok")])

    def ollama(url, headers):
        assert url == "http://localhost:11434/v1/models?limit=1000" and "Authorization" not in headers
        return 200, json.dumps({"data": [{"id": "local-a"}, {"id": "local-b"}]}).encode()
    said: list[str] = []
    wizard = Wizard(ws, ask=Script("1", "6", "1", "", "6", "2", "4", "3", "n"), ask_secret=Script(),
                    say=said.append, http=ollama, check_model=lambda w: next(answers), systemd=False,
                    which=lambda name: None)
    assert wizard.run() == 0
    assert json.loads((ws.home / "config.json").read_text())["model"] == {"provider": "ollama", "name": "local-b"}
    assert any("connection refused" in s for s in said) and not (ws.home / "secrets.env").exists()


def test_when_the_service_lists_no_models_a_name_is_typed() -> None:
    def refused(url, headers):
        return 401, b""
    try:
        list_models({"provider": "openai"}, "k", refused)
    except RuntimeError as exc:
        assert str(exc) == "the key was refused"
    else:  # pragma: no cover
        raise AssertionError("no error")


def test_telegram_run_keeps_a_pairing_code_setup_printed(tmp_path: Path, capsys, monkeypatch) -> None:
    """Regression: `telegram run` made a new code whenever nobody was allowed, so the code `setup` had just
    printed stopped working the moment the service started the bot."""
    from neuronium.channels import telegram as tg
    from neuronium.channels.telegram import new_pairing_code

    assert main(["init", str(tmp_path)]) == 0
    store = Store(tmp_path / ".neuronium" / "telegram.db")
    code = new_pairing_code(store)
    before = store.get("pair")
    store.close()
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)

    def fake(url, data, headers, timeout):
        method = url.rsplit("/", 1)[1]
        if method == "getUpdates":
            raise KeyboardInterrupt  # Ctrl-C at the first poll
        result = {"username": "my_agent_bot"} if method == "getMe" else True
        return 200, json.dumps({"ok": True, "result": result}).encode()
    monkeypatch.setattr(tg, "urllib_transport", fake)
    capsys.readouterr()
    assert main(["-w", str(tmp_path), "telegram", "run"]) == 0
    err = capsys.readouterr().err
    assert "send it the /start code you were given" in err and code not in err
    store = Store(tmp_path / ".neuronium" / "telegram.db")
    assert store.get("pair") == before
    store.close()


def test_a_key_kept_from_the_shell_is_saved_for_the_service(tmp_path: Path) -> None:
    """Regression: a key set with ``export`` and kept with Enter was used by the check but never saved, so the bot's
    systemd service, which does not see the shell's variables, started without it."""
    ws = Workspace.init(tmp_path, env={"OPENAI_API_KEY": "sk-from-shell-123456"})
    wizard = Wizard(ws, ask=Script(), ask_secret=Script(""), say=lambda text: None)
    assert wizard.secret("OPENAI_API_KEY") == "sk-from-shell-123456"
    assert Workspace(ws.home, tmp_path, env={}).secret("OPENAI_API_KEY") == "sk-from-shell-123456"
    ws.save_secret("OPENAI_API_KEY", "sk-in-the-file-123456")
    before = (ws.home / "secrets.env").read_text()
    assert Wizard(ws, ask=Script(), ask_secret=Script(""), say=lambda text: None).secret("OPENAI_API_KEY")
    assert (ws.home / "secrets.env").read_text() == before  # one already in the file is left as it is
