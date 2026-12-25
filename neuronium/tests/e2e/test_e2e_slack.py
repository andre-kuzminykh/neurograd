"""The Slack journey as a person makes it (NG-1330): ``neuronium slack run`` as a real process, its real HTTP client and
WebSocket talking to a training Slack on 127.0.0.1. The owner gets in with the code the command printed; a stranger is
turned away; a colleague asks an employee in a channel, the owner allows what it does with a button; a file goes there and
one comes back; Ctrl-C stops it all cleanly. Nothing here talks to Slack."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterator

import pytest
from conftest import base_env, make_project, model_env, running
from slack_server import APP, BOT, Slack

OWN_BOT, OWN_APP = "xoxb-training-token-of-an-own-bot", "xapp-training-token-of-an-own-app"
OWNER, ANNA, STRANGER = "UOWNER", "UANNA", "UVERA"
VARS = {"SLACK_BOT_TOKEN": BOT, "SLACK_APP_TOKEN": APP}


@pytest.fixture
def slack() -> Iterator[Slack]:
    server = Slack(apps=((BOT, APP, "UBOT", "neuronium"), (OWN_BOT, OWN_APP, "UOWN", "suppliers")))
    server.people.update({OWNER: "Olga", STRANGER: "Vera"})
    yield server
    server.stop()
    assert server.wrong == [], server.wrong
    assert server.slowest() < 3  # Slack gives up on an envelope after that


def _until_said(proc: Any, pattern: str) -> str:
    for line in proc.stderr:
        m = re.search(pattern, line)
        if m:
            return m.group(m.lastindex or 0)
    raise AssertionError(f"the command did not say {pattern}")


def test_make_the_app_get_in_and_talk(tmp_path: Path, slack: Slack) -> None:
    config = {"channels": {"slack": {"api_url": slack.url}}, "learn": {"explore": False}}
    cli = make_project(tmp_path, base_env(), config)
    app = json.loads(cli("slack", "manifest").stdout)
    assert app["settings"]["socket_mode_enabled"] is True and "chat:write" in app["oauth_config"]["scopes"]["bot"]
    missing = cli("slack", "check", ok=False)
    assert missing.returncode == 2 and "neuronium setup slack" in missing.stderr
    half = cli("slack", "run", ok=False, SLACK_BOT_TOKEN=BOT)
    assert half.returncode == 2 and "SLACK_APP_TOKEN is not set" in half.stderr
    swapped = cli("slack", "check", ok=False, SLACK_BOT_TOKEN=APP, SLACK_APP_TOKEN=BOT)
    assert swapped.returncode == 1 and "has to be" in swapped.stderr and APP not in swapped.stderr
    assert "@neuronium in Acme" in cli("slack", "check", **VARS).stdout
    cli.env.update(VARS)
    with running(cli, "slack", "run") as proc:
        code = _until_said(proc, r"([A-Z0-9]{5}-[A-Z0-9]{5})")
        slack.say(STRANGER, "hello?")
        assert f"T1:{STRANGER}" in slack.wait_text("T1:", "DVERA")
        slack.say(OWNER, code)
        slack.wait_text("Welcome", "DOWNER")
        slack.say(OWNER, "List three uses of graphs")
        assert "List three uses of graphs" in slack.wait_text("[offline model]", "DOWNER")
    said = proc.stderr.read() + proc.stdout.read()
    assert not any(token in said for token in (BOT, APP)) and "Traceback" not in said
    assert not any(token in (cli.root / ".neuronium" / "config.json").read_text() for token in (BOT, APP))
    [olga] = [p for p in cli.json("people", "list") if p["role"] == "owner"]
    assert olga["handles"] == {"slack": [f"T1:{OWNER}"]} or f"T1:{OWNER}" in json.dumps(olga)
    assert "1 owner" in cli("slack", "check").stdout


def test_a_company_in_slack(tmp_path: Path, slack: Slack, fake: Any) -> None:
    """Two employees, one with an app of its own, a colleague invited by a code, an action the owner allows with a button,
    a file each way, and the record of it all."""
    env = model_env(fake, **VARS, SUPPLIERS_SLACK_BOT=OWN_BOT, SUPPLIERS_SLACK_APP=OWN_APP)
    cli = make_project(tmp_path, env, {"channels": {"slack": {"api_url": slack.url, "allow_users": [f"T1:{OWNER}"]}},
                                       "learn": {"explore": False}})
    cli("employee", "add", "Reports", "--does", "Writes the status report", "--tools", "files,send", "--approvers",
        "role:owner")
    cli("employee", "add", "Suppliers", "--does", "Answers suppliers", "--slack-token-env", "SUPPLIERS_SLACK_BOT",
        "--slack-app-token-env", "SUPPLIERS_SLACK_APP")
    own = json.loads(cli("slack", "manifest", "--employee", "suppliers").stdout)
    assert own["display_information"] == {"name": "Suppliers", "description": "Answers suppliers"}
    code = cli.json("people", "invite", "--role", "member", "--name", "Anna")["code"]
    check = cli("slack", "check").stdout
    assert "@suppliers in Acme of Suppliers" in check and "employees:  Reports, Suppliers" in check and "1 owner" in check
    with running(cli, "slack", "run") as proc:
        slack.say(ANNA, "Reports: write the status report", "C1")
        slack.wait_text(f"T1:{ANNA}", "C1", ANNA)  # nobody knows them yet, and only they are told so
        slack.say(ANNA, code)
        slack.wait_text("Welcome", "DANNA")
        slack.say(ANNA, "Reports: write the status report", "C1", files=[("notes.txt", "text/plain", b"17 orders")])
        slack.wait_text("asks for a yes", "DOWNER")
        assert not list(cli.root.rglob("report.txt"))
        slack.press(OWNER, "Allow", "DOWNER")
        answer = slack.wait(lambda: next((m for m in slack.seen("C1") if "Saved the status report" in m["text"]), None))
        assert slack.messages["C1", answer["thread"]]["text"].endswith("Reports: write the status report")
        assert (cli.root / "staff" / "reports" / "report.txt").is_file()
        assert [p.read_bytes() for p in (cli.root / "staff" / "reports" / "people").rglob("notes.txt")] == [b"17 orders"]
        slack.disconnect()  # as Slack does from time to time
        slack.say(ANNA, "what is new?", to="UOWN")
        assert slack.wait(lambda: [m for m in slack.seen(slack.home(ANNA, "UOWN")) if m["by"] == "UOWN" and not m["blocks"][
            0]["text"]["text"].startswith("⏳") and "Thinking" not in m["text"]])
        time.sleep(0.2)
    said = proc.stderr.read() + proc.stdout.read()
    assert not any(token in said for token in (BOT, APP, OWN_BOT, OWN_APP)) and "Traceback" not in said
    anna = next(p["id"] for p in cli.json("people", "list") if p["name"] == "Anna")
    seen = [(a["who"], a["action"], a["verdict"]) for a in cli.json("audit", "--limit", "50")]
    assert any(who == anna for who, _, _ in seen) and any(verdict == "deny" for _, _, verdict in seen)
