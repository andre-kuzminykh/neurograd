"""``neuronium connect``: a service is connected by questions in the terminal (NG-1608). Nothing outside this computer is asked."""
from __future__ import annotations

import json
import os
import socket
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from test_apps import service, use  # noqa: F401 - fixtures
from test_cli import ws  # noqa: F401 - a fixture

from neuronium.cli import main
from neuronium.connect import Connect, language
from neuronium.connections import Connections
from neuronium.tools.base import ToolCtx, ToolError
from neuronium.workspace import Workspace, read_env_file


@pytest.fixture
def connect(ws, service):  # noqa: F811
    """``connect("telegram", secrets=["…"], answers=["…"])``: what it gave back, and what was said and asked on the way."""
    there = Workspace.find(None, str(ws))

    def one(name: str, *, secrets: list[str] = [], answers: list[str] = [], lang: str = "en", browser: Any = None, port: int = 0, **more: Any) -> tuple[int, str]:  # noqa: B006
        said: list[str] = []
        left = {"ask": list(answers), "secret": list(secrets)}

        def asked(kind: str):
            def ask(question: str) -> str:
                said.append(question)
                if not left[kind]:
                    raise EOFError
                return left[kind].pop(0)
            return ask
        made = Connect(there, ask=asked("ask"), ask_secret=asked("secret"), say=lambda t: said.append(str(t)), lang=lang, browser=browser or (lambda url: False), port=port or _free())
        code = made.make(name, **more)
        assert not left["ask"] and not left["secret"], f"it did not ask for {left}"
        return code, "\n".join(said)
    one.ws, one.service, one.all = there, service, Connections(there)

    def at(name: str, app: str) -> None:  # the service of this test in place of the real one
        there.set(f"connections.{name}", {"app": app, "base": service.url, "token": f"{service.url}/pass"})
    one.at = at
    return one


def _free() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_service_is_connected_by_its_token(connect) -> None:
    connect.at("telegram", "telegram")
    connect.service.on("GET /getMe", {"ok": True, "result": {"username": "shop_bot"}})
    code, said = connect("telegram", secrets=["77:secret-token"])
    assert code == 0 and "It works: @shop_bot." in said and "secret-token" not in said and "BotFather" in said
    kept = read_env_file(connect.ws.home / "secrets.env")
    assert kept["TELEGRAM_TOKEN"] == "77:secret-token" and os.stat(connect.ws.home / "secrets.env").st_mode & 0o077 == 0
    assert "secret-token" not in (connect.ws.home / "config.json").read_text() and connect.all.missing("telegram") == []
    code, said = connect("telegram", lang="ru", secrets=[""])  # Enter keeps the one there is
    assert code == 0 and "(Enter: оставить прежнее)" in said and "Работает: @shop_bot." in said
    assert read_env_file(connect.ws.home / "secrets.env")["TELEGRAM_TOKEN"] == "77:secret-token"


def test_what_a_service_does_not_take_is_told_and_kept(connect) -> None:
    connect.at("telegram", "telegram")
    connect.service.on("GET /getMe", (401, {"ok": False, "description": "Unauthorized: 77:secret-token"}))
    code, said = connect("telegram", secrets=["77:secret-token"])
    assert code == 1 and "Telegram does not take it: " in said and "To change it: neuronium connect telegram" in said and "secret-token" not in said
    with pytest.raises(ToolError, match="This one is needed"):
        connect("slack", secrets=["", "", ""])
    with pytest.raises(ToolError, match="there is no app 'slak': slack?"):
        connect("ours", app="slak")
    with pytest.raises(ToolError, match="called by letters, digits"):
        connect("a b/c")


def test_a_service_with_an_address_of_ones_own_under_a_name_of_ones_own(connect) -> None:
    connect.service.on("GET /rest/api/2/myself", {"displayName": "Ann"})
    code, said = connect("бухгалтерия", app="jira", answers=[connect.service.url, "ann@post.example"], secrets=["jira-token"])
    assert code == 0 and "It works: Ann." in said
    assert connect.ws.config["connections"]["бухгалтерия"] == {"app": "jira", "values": {"site": connect.service.url, "email": "ann@post.example"}}
    (name,) = [k for k in read_env_file(connect.ws.home / "secrets.env") if k.startswith("C_") and k.endswith("_TOKEN")]
    connect.ws.set("connections.shop", {"app": "jira", "values": {"site": connect.service.url}})
    assert connect.all.missing("бухгалтерия") == [] and connect.all.missing("shop") == ["SHOP_EMAIL", "SHOP_TOKEN"]
    made = Connect(connect.ws, say=(told := []).append, lang="en")
    made.show()
    assert any("бухгалтерия" in t and "ready" in t for t in told) and any("shop" in t and "SHOP_TOKEN is not set" in t for t in told)
    assert made.remove("бухгалтерия") == 0 and "бухгалтерия" not in connect.all.all() and name not in read_env_file(connect.ws.home / "secrets.env")


def _browser(port: int, seen: dict[str, Any], **more: str) -> Any:
    """A person in a browser: allows it on the page of the service, which leads back to this computer."""
    def visit(url: str) -> bool:
        seen.update({k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).items()}, page=url.partition("?")[0])
        back = f"http://127.0.0.1:{port}/?" + urllib.parse.urlencode({"code": "code-1", "state": seen["state"], **more})
        if more.get("only") != "address":
            urllib.request.urlopen(back).read()
        seen["back"] = back
        return True
    return visit


def test_a_sign_in_through_a_browser_is_brought_back_to_the_terminal(connect) -> None:
    connect.at("office", "outlook")
    connect.service.on("POST /pass", {"access_token": "pass-1", "refresh_token": "right-1", "expires_in": 3600}).on("GET /me", {"mail": "ann@shop.example"})
    port, seen = _free(), {}
    code, said = connect("office", answers=["the-client", "", ""], secrets=["the-secret"], browser=_browser(port, seen), port=port)
    assert code == 0 and "It works: ann@shop.example." in said and "The browser is opening this address" in said
    assert seen["page"] == "https://login.microsoftonline.com/common/oauth2/v2.0/authorize" and seen["client_id"] == "the-client" and "Mail.Send" in seen["scope"]
    assert seen["code_challenge_method"] == "S256" and seen["redirect_uri"] == "http://localhost:8719"
    asked = next(s for s in connect.service.seen if s.path == "/pass").form
    assert (asked["grant_type"], asked["code"], asked["client_secret"]) == ("authorization_code", "code-1", "the-secret") and len(asked["code_verifier"]) >= 43
    kept = read_env_file(connect.ws.home / "secrets.env")
    assert (kept["OFFICE_CLIENT_SECRET"], kept["OFFICE_REFRESH"]) == ("the-secret", "right-1") and connect.ws.config["connections"]["office"]["values"] == {"client_id": "the-client"}


def test_the_address_of_a_browser_on_another_computer_is_pasted(connect) -> None:
    connect.at("office", "outlook")
    connect.service.on("POST /pass", {"access_token": "pass-1", "refresh_token": "right-1"}).on("GET /me", {"mail": "ann@shop.example"})
    seen: dict[str, Any] = {}
    answers = iter([lambda: "the-client", lambda: "", lambda: seen["back"]])  # (the address is known only when the page was opened)
    port = _free()
    made = Connect(connect.ws, ask=lambda q: next(answers)(), ask_secret=lambda q: "the-secret", say=lambda t: None, lang="en", browser=_browser(port, seen, only="address"), port=port)
    assert made.make("office") == 0 and connect.all.missing("office") == []
    for answer, why in (("http://localhost:8719/?code=c&state=another", "is not the one that was asked for|another"), ("http://localhost:8719/?error=access_denied&error_description=No", "No|denied"),
                        ("", "the browser has not brought an answer")):
        with pytest.raises(ToolError, match=why):
            connect("office", answers=["", "", *([answer] if answer else [])], secrets=[""])


def test_a_service_without_a_description_is_connected_by_its_address(connect) -> None:
    code, said = connect("till", answers=["api.till.example/v1", "2", "X-Till-Key"], secrets=["k-123456"])
    assert code == 0 and connect.ws.config["connections"]["till"] == {"hosts": ["api.till.example"], "headers": {"X-Till-Key": "${TILL_KEY}"}} and "seen at the first request" in said
    assert connect.all.sign("till").headers == {"X-Till-Key": "k-123456"}
    connect("till", answers=["http://localhost:8080", "3", "robot"], secrets=["pw-123456"])
    assert connect.ws.config["connections"]["till"] == {"hosts": ["http://localhost:8080"], "basic": ["robot", "${TILL_PASSWORD}"]}
    connect("till", answers=["", "4", "token"], secrets=[""])
    assert connect.ws.config["connections"]["till"] == {"hosts": ["http://localhost:8080"], "query": {"token": "${TILL_KEY}"}}
    connect("till", answers=["", "5"])
    assert connect.ws.config["connections"]["till"] == {"hosts": ["http://localhost:8080"]}


def test_an_engine_that_runs_beside_sees_a_new_connection_at_once(connect) -> None:
    from neuronium import Engine, ScriptedModel
    connect.service.on("GET /getMe", {"ok": True, "result": {"username": "shop_bot"}}).on("POST /sendMessage", {"ok": True, "result": {}})
    e = Engine(connect.ws.home, model=ScriptedModel({}), env={})
    send, t = e.tools.get("app__telegram__send"), ToolCtx(e.tools.root)
    try:
        with pytest.raises(ToolError, match="Telegram is not connected: neuronium connect telegram"):
            send.check({"chat": 1, "text": "Hi"}, t)
        connect.at("telegram", "telegram")
        connect("telegram", secrets=["77:secret-token"])
        send.check({"chat": 1, "text": "Hi"}, t)
        assert send.fn({"chat": 1, "text": "Hi"}, t) == {"ok": True, "result": {}} and connect.service.seen[-1].line == "POST /sendMessage"
        Connect(connect.ws, say=lambda text: None).remove("telegram")
        with pytest.raises(ToolError, match="Telegram is not connected"):
            send.check({"chat": 1, "text": "Hi"}, t)
    finally:
        e.close()


def test_the_commands_name_apps_and_connections(ws, capsys, monkeypatch) -> None:  # noqa: F811
    monkeypatch.chdir(ws)

    def said(*args: str) -> tuple[int, str, str]:
        capsys.readouterr()
        code = main(list(args))
        return (code, *capsys.readouterr())
    code, out, _ = said("apps", "--lang", "en")
    assert code == 0 and "google_sheets" in out and "* tables" in out and "  slack" in out
    code, out, _ = said("apps", "google", "--lang", "ru")
    assert code == 0 and "app__gmail__send" in out and "app__google_sheets__add" in out and "to*" in out
    assert {a["name"] for a in json.loads(said("apps", "--json")[1])} >= {"slack", "tables"}
    assert said("apps", "nothing")[0] != 0
    assert "Nothing is connected yet" in said("connect", "--lang", "en")[1] and json.loads(said("connect", "--json")[1]) == []
    code, _, err = said("connect", "slack", "--app", "slak")
    assert code == 1 and "slack?" in err
    assert (language({"LANG": "ru_RU.UTF-8"}), language({"LC_ALL": "C", "LANG": "ru_RU.UTF-8"}), language({})) == ("ru", "en", "en")
