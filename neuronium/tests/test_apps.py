"""Apps described as data (NG-1608): what a description may say, how an action becomes a request, how a connection signs in,
and what is said when it cannot. Every service here is one of the test's own on this computer: none was asked for real."""
from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path
from typing import Any, Iterator

import pytest
from service import Service
from test_by_hand import NO_EXPLORE, by_hand
from test_rows import START

from neuronium.apps import BadApp, app_from, app_tools, apps_of
from neuronium.apps.sign import private_key
from neuronium.connections import variable
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import ToolCtx, ToolError
from neuronium.workspace import read_env_file


@pytest.fixture
def service() -> Iterator[Service]:
    made = Service()
    yield made
    made.close()


@pytest.fixture
def use(make_engine, service):
    """``use("slack", "send", channel=…)``: what an action gives, with the app at the test's own service."""
    e, _ = make_engine({}, NO_EXPLORE)
    apps = apps_of(None)

    def signed(name: str, how: str = "", **more: Any) -> dict[str, Any]:
        app = apps[name]
        way = app.ways[how or next(iter(app.ways))]
        values = {f: "http://127.0.0.1" if v.kind == "site" else f"{f}-of-{name}" for f, v in way.ask.items() if v.need}
        return {"app": name, "base": service.url, "token": f"{service.url}/pass", **({"how": how} if how else {}),
                "values": {**values, **({"refresh": f"right-of-{name}"} if way.oauth2 else {})}, **more}

    def one(name: str, action: str, zone: str = "", /, **a: Any) -> Any:
        there = e.workspace.config["connections"]
        if apps[name].ways and not any(c["app"] in (name, apps[name].family) for c in there.values()):
            there[name] = signed(name)
        tool = e.tools.get(f"app__{name}__{action}")
        ctx = e.open_run("test").at(harness={"zone": zone}) if zone else None
        t = ToolCtx(e.tools.root, ctx)
        tool.check(a, t)
        return tool.fn(a, t)
    service.on("POST /pass", {"access_token": "pass-1", "expires_in": 3600})
    one.engine, one.signed, one.connections = e, signed, e.workspace.config["connections"]
    return one


# -- the descriptions that come with Neuronium -----------------------------------------------------------------------------------------
def test_every_app_that_comes_with_it_is_described_whole_in_two_languages() -> None:
    apps = apps_of(None)
    assert len(apps) >= 39 and {"google_sheets", "gmail", "slack", "telegram", "notion", "airtable", "postgres", "tables", "mail"} <= set(apps)
    for app in apps.values():
        said = [app.title, app.about, *(a.title for a in app.actions.values()), *(f.title for a in app.actions.values() for f in a.fields.values()),
                *(w.title for w in app.ways.values()), *(f.title for w in app.ways.values() for f in w.ask.values())]
        assert all(en and ru for en, ru in said), app.name
        hints = [x.help for a in app.actions.values() for x in (a, *a.fields.values())] + [w.help for w in app.ways.values()]
        assert all(bool(en) == bool(ru) for en, ru in hints), app.name
        assert app.actions and (not app.ways or app.check), f"{app.name} cannot say whether a connection works"
        assert not app.base or app.hosts, f"{app.name}: a secret would have nowhere to go"
        assert app.name in ("rss", "tables") or app.ways, app.name


def test_a_description_that_cannot_be_used_says_why() -> None:
    good = {"app": "shop", "title": "Shop", "hosts": ["api.shop.example"], "base": "https://api.shop.example",
            "actions": {"make": {"title": "Make an order", "request": "POST /orders/{client}", "need": ["client"], "fields": {"client": {"title": "Client"}}}}}
    assert set(app_from(good).actions) == {"make", "request"} and app_from(good).title == ("Shop", "Shop")

    def wrong(**change: Any) -> str:
        with pytest.raises(BadApp) as exc:
            app_from({**good, **change})
        return str(exc.value)

    def action(**change: Any) -> str:
        return wrong(actions={"make": {**good["actions"]["make"], **change}})
    assert "small letters" in wrong(app="My shop") and "colour is not known" in wrong(colour="red") and "has no title" in wrong(title="")
    assert 'is to have a "request" (POST /path)' in action(request="") and "no function 'shop.make'" in action(request="", does="shop.make")
    assert "the field 'goods' is not described" in action(need=["client", "goods"])
    assert "its address has order" in action(request="POST /orders/{order}")
    assert "neither needed nor allowed" in action(need=[], request="POST /orders")
    assert "cannot be read" in action(json={"a": "=client +"}) and "begins with" in action(gives="$json.id")
    assert "of the kind 'colour'" in action(fields={"client": {"title": "Client", "kind": "colour"}})
    assert "in brackets" in action(fields={"client": {"title": "Client", "cut": "\\d+"}})
    assert '"check" is to be a request' in wrong(check="is it there")


def test_a_workspace_has_apps_of_its_own_and_one_that_is_wrong_is_named(make_engine, service) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    folder = e.workspace.home / "apps"
    folder.mkdir()
    (folder / "shop.json").write_text(json.dumps({
        "app": "shop", "title": ["Our shop", "Наш магазин"], "hosts": ["{site}"], "base": "{site}/api",
        "ways": {"key": {"title": "A key", "ask": {"site": {"title": "Address", "kind": "site"}, "key": {"title": "Key", "secret": True}}, "headers": {"X-Key": "{key}"}}},
        "actions": {"orders": {"title": "Orders", "request": "GET /orders", "may": ["city"], "rows": "=$json.orders", "fields": {"city": {"title": "City"}}}}}))
    (folder / "bad.json").write_text("{")
    e.workspace.config["connections"]["shop"] = {"app": "shop", "values": {"site": service.url, "key": "${SHOP_KEY}"}}
    e.workspace.env["SHOP_KEY"] = "k-123456"
    service.on("GET /api/orders", {"orders": [{"id": 1}, {"id": 2}]})
    assert e.tools.get("app__shop__orders").fn({"city": "Oslo"}, ToolCtx(e.tools.root)) == [{"id": 1}, {"id": 2}]
    assert service.seen[-1].query == {"city": "Oslo"} and service.seen[-1].headers["x-key"] == "k-123456"
    assert "bad.json" in e.connections.apps.wrong and e.connections.apps["shop"].own


# -- an action becomes a request --------------------------------------------------------------------------------------------------------
def test_the_tools_of_apps_stand_in_processes_only(make_engine) -> None:
    e, model = make_engine({}, NO_EXPLORE)
    assert len(app_tools(e.connections.apps, e.connections)) == len(e.tools.list("app")) > 300
    assert not [t.name for t in e.tools.offered() if t.source == "app"]
    risks = {n: e.tools.get(f"app__{n}").risk for n in ("slack__send", "gmail__list", "tables__add", "tables__find", "github__issues")}
    assert risks == {"slack__send": "write", "gmail__list": "network", "tables__add": "internal", "tables__find": "read", "github__issues": "network"}
    sql, any_ = e.tools.get("app__postgres__query"), e.tools.get("app__github__request")
    assert [sql.risk_of({"query": q}) for q in ("SELECT * FROM orders WHERE id = $1", "DELETE FROM orders", "SELECT drop_all()")] == ["network", "write", "write"]
    assert [any_.risk_of({"method": m, "path": "/x"}) for m in ("GET", "POST")] == ["network", "write"]


def test_a_field_that_is_missing_or_of_another_kind_is_told_before_anything_is_sent(use, service) -> None:
    for a, why in (({"text": "Hi"}, "Slack: channel is missing"), ({"channel": "C1", "everyone": "perhaps"}, "everyone is to be yes or no, not 'perhaps'")):
        with pytest.raises(ToolError, match=why):
            use("slack", "send", **a)
    with pytest.raises(ToolError, match="is one of open, closed, all, not 'odd'"):
        use("github", "issues", repository="a/b", state="odd")
    with pytest.raises(ToolError, match="'half past' is no time"):
        use("google_calendar", "make", start="half past")
    with pytest.raises(ToolError, match="file is to be a file that the row carries"):
        use("jira", "attach", issue="A-1", file="bill.pdf")
    assert not [s for s in service.seen if s.path != "/pass"]


def test_a_list_goes_page_after_page_up_to_what_was_asked_for(use, service) -> None:
    def page(sent: Any) -> Any:
        begin = int(sent.query.get("pageToken") or 0)
        many = int(sent.query["pageSize"])
        return {"files": [{"id": n} for n in range(begin, begin + many)], "nextPageToken": str(begin + many)}
    service.on("GET /drive/v3/files", page)
    assert len(use("google_drive", "list")) == 100 and [s.query["pageSize"] for s in service.seen if "pageSize" in s.query] == ["100"]
    service.seen.clear()
    assert len(use("google_drive", "list", limit=1500)) == 1500
    assert [(s.query["pageSize"], s.query.get("pageToken")) for s in service.seen] == [("1000", None), ("500", "1000")]
    service.on("GET /drive/v3/files", {"files": [{"id": 1}], "nextPageToken": "2"}, {"files": [{"id": 2}], "nextPageToken": "3"}, {"files": []})
    assert use("google_drive", "list", all=True) == [{"id": 1}, {"id": 2}]


def test_a_next_page_may_be_named_by_a_header_or_by_an_address(use, service) -> None:
    link = {"Link": f'<{service.url}/more?page=2>; rel="next", <{service.url}/more?page=9>; rel="last"'}
    service.on("GET /repos/me/shop/issues", (200, [{"number": 1}], link)).on("GET /more", [{"number": 2}])
    assert use("github", "issues", repository="https://github.com/me/shop/issues?q=is%3Aopen", all=True) == [{"number": 1}, {"number": 2}]
    assert [s.query for s in service.seen] == [{"state": "open", "per_page": "100"}, {"page": "2"}]
    service.on("GET /me/chats", {"value": [{"id": "a"}], "@odata.nextLink": f"{service.url}/me/chats2"}).on("GET /me/chats2", {"value": [{"id": "b"}]})
    assert use("teams", "chats", all=True) == [{"id": "a"}, {"id": "b"}]


def test_what_a_service_says_is_wrong_is_told_with_what_helps_and_without_the_secret(use, service) -> None:
    service.on("POST /chat.postMessage", {"ok": False, "error": "not_in_channel"})
    with pytest.raises(ToolError, match="Slack: not_in_channel \\("):
        use("slack", "send", channel="C1", text="Hi")
    service.on("GET /me", (401, {"error": {"message": "token token-of-facebook has expired"}}))
    with pytest.raises(ToolError) as exc:
        use("facebook", "request", path="/me")
    assert "neuronium connect facebook" in str(exc.value) and "token-of-facebook" not in str(exc.value)
    service.on("GET /crm/v3/owners", {"results": [{"said": "the key token-of-hubspot"}]})
    assert use("hubspot", "owners") == [{"said": "the key [hidden]"}]


def test_a_time_without_a_zone_is_the_one_of_the_process(use, service) -> None:
    use("google_calendar", "make", "Europe/Moscow", start="2026-12-30T10:00", title="Meeting")
    assert service.seen[-1].json == {"summary": "Meeting", "start": {"dateTime": "2026-12-30T10:00:00.000+03:00"}, "end": {"dateTime": "2026-12-30T11:00:00.000+03:00"}}


# -- signing in -------------------------------------------------------------------------------------------------------------------------
def test_a_pass_is_asked_for_once_and_kept_until_it_ends(use, service, monkeypatch) -> None:
    for _ in range(3):
        use("gmail", "labels")
    asked = [s for s in service.seen if s.path == "/pass"]
    assert len(asked) == 1 and asked[0].form == {"grant_type": "refresh_token", "refresh_token": "right-of-gmail", "client_id": "client_id-of-gmail",
                                                 "client_secret": "client_secret-of-gmail"}
    assert {s.headers.get("authorization") for s in service.seen if s.path != "/pass"} == {"Bearer pass-1"}
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 3590)
    use("gmail", "labels")
    assert len([s for s in service.seen if s.path == "/pass"]) == 2


def test_a_right_that_a_service_changes_is_kept_in_the_place_of_the_old_one(use, service) -> None:
    e = use.engine
    made = use.signed("x")
    del made["values"]["refresh"]
    use.connections["x"] = made
    e.workspace.save_secret(variable("x", "refresh"), "right-1")
    service.on("POST /pass", {"access_token": "a", "expires_in": 1, "refresh_token": "right-2"}, {"access_token": "b", "expires_in": 1, "refresh_token": "right-3"})
    service.on("DELETE /tweets/.*", {"data": {"deleted": True}})
    use("x", "remove", post="https://x.com/shop/status/12345")
    use("x", "remove", post="7")
    asked = [s for s in service.seen if s.path == "/pass"]
    assert [s.form["refresh_token"] for s in asked] == ["right-1", "right-2"]
    assert asked[0].headers["authorization"] == "Basic " + base64.b64encode(b"client_id-of-x:client_secret-of-x").decode()
    assert read_env_file(e.workspace.home / "secrets.env") == {"X_REFRESH": "right-3"} and service.seen[1].path == "/tweets/12345"


def test_a_sign_in_that_has_ended_says_what_to_do(use, service) -> None:
    service.on("POST /pass", (400, {"error": "invalid_grant", "error_description": "Token has been expired or revoked."}))
    with pytest.raises(ToolError, match=r"no pass: Token has been expired or revoked. \(sign in again: neuronium connect gmail\)"):
        use("gmail", "labels")


def _key() -> tuple[int, int, str]:
    """An RSA key made here, for this test alone (the repository holds none), and its PEM as Google's file has it."""
    import random
    made = random.Random(7)

    def prime(bits: int) -> int:
        while True:
            n = made.getrandbits(bits) | 1 | 1 << bits - 1
            if all(pow(b, n - 1, n) == 1 for b in (2, 3, 5, 7, 11)):
                return n
    p, q, e = prime(512), prime(512), 65537
    n, d = p * q, pow(e, -1, (p - 1) * (q - 1))

    def der(kind: int, body: bytes) -> bytes:
        size = len(body)
        return bytes([kind]) + (bytes([size]) if size < 128 else bytes([0x82]) + size.to_bytes(2, "big")) + body

    def whole(v: int) -> bytes:
        return der(2, v.to_bytes(v.bit_length() // 8 + 1, "big"))
    inner = der(0x30, b"".join(map(whole, (0, n, e, d, p, q, d % (p - 1), d % (q - 1), pow(q, -1, p)))))
    outer = der(0x30, whole(0) + der(0x30, bytes.fromhex("06092a864886f70d010101") + b"\x05\x00") + der(4, inner))
    text = base64.encodebytes(outer).decode()
    return n, e, f"-----BEGIN PRIVATE KEY-----\n{text}-----END PRIVATE KEY-----\n"


def test_an_account_of_a_service_signs_its_own_letter(use, service) -> None:
    n, e, pem = _key()
    root = Path(use.engine.tools.root)
    (root / "robot.json").write_text(json.dumps({"private_key": pem, "client_email": "robot@shop.example"}))
    use.connections["google_sheets"] = use.signed("google_sheets", "google_service", values={"key": "robot.json", "as": "ann@shop.example"})
    service.on("GET /v4/spreadsheets/T1", {"spreadsheetId": "T1", "properties": {"title": "Orders"}, "sheets": []})
    assert use("google_sheets", "about", document="T1")["name"] == "Orders"
    asked = service.seen[0].form
    head, body, mark = asked["assertion"].split(".")

    def read(part: str) -> bytes:
        return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))
    said = json.loads(read(body))
    assert asked["grant_type"].endswith("jwt-bearer") and json.loads(read(head)) == {"alg": "RS256", "typ": "JWT"}
    assert (said["iss"], said["sub"], said["scope"], said["aud"]) == ("robot@shop.example", "ann@shop.example", "https://www.googleapis.com/auth/spreadsheets",
                                                                      f"{service.url}/pass")
    import hashlib
    opened = pow(int.from_bytes(read(mark), "big"), e, n).to_bytes((n.bit_length() + 7) // 8, "big")
    assert opened.endswith(hashlib.sha256(f"{head}.{body}".encode()).digest()) and opened.startswith(b"\x00\x01\xff")
    assert private_key(pem)[0] == n
    (root / "robot.json").write_text("not a key")
    use.engine.connections.passes.clear()
    with pytest.raises(ToolError, match="the key of the account cannot be read"):
        use("google_sheets", "about", document="T1")


def test_a_step_names_its_connection_only_when_there_are_several(use, service) -> None:
    use.connections.update({"news": use.signed("telegram"), "help": use.signed("telegram", values={"token": "second"})})
    service.on("POST /sendMessage", {"ok": True, "result": {"message_id": 5}})
    with pytest.raises(ToolError, match=r"several connections to Telegram \(help, news\): say which one"):
        use("telegram", "send", chat=1, text="Hi")
    assert use("telegram", "send", chat=1, text="Hi", connection="help")["result"] == {"message_id": 5}
    use.connections["drive"] = use.signed("google_drive")
    with pytest.raises(ToolError, match="the connection 'drive' is not to Telegram"):
        use("telegram", "send", chat=1, text="Hi", connection="drive")
    with pytest.raises(ToolError, match="Airtable is not connected: neuronium connect airtable"):
        use.engine.tools.get("app__airtable__find").check({"base": "a", "table": "b"}, ToolCtx(use.engine.tools.root))


def test_the_apps_of_one_house_share_a_connection(use, service) -> None:
    use.connections["google"] = {**use.signed("gmail"), "app": "google"}
    e = use.engine
    for name, action, a in (("gmail", "labels", {}), ("google_tasks", "lists", {})):
        e.tools.get(f"app__{name}__{action}").fn(a, ToolCtx(e.tools.root))
    assert [s.path for s in service.seen] == ["/pass", "/gmail/v1/users/me/labels", "/users/@me/lists"]
    assert e.connections.app_of("google").hosts[:2] and len(e.connections.app_of("google").scopes) >= 8


# -- in a process -----------------------------------------------------------------------------------------------------------------------
def test_a_process_works_with_an_app_and_asks_before_it_acts(use, service) -> None:
    e = use.engine
    use.connections["telegram"] = use.signed("telegram")
    asked: list[dict[str, Any]] = []
    e.approver = lambda req: asked.append(req) or True
    service.on("POST /sendMessage", {"ok": True, "result": {"message_id": 5}})
    by_hand(e, "tell", [START, {"id": "keep", "kind": "tool", "tool": "app__tables__add", "args": {"table": "orders", "rows": "{{$input}}"}, "gives": "rows", "after": "start"},
                        {"id": "send", "kind": "tool", "tool": "app__telegram__send", "foreach": "$input", "gives": "rows", "after": "keep",
                         "args": {"chat": 7, "text": "{{= 'Order ' + $json.n }}"}}])
    r = e.processes.run("tell", "", inputs={"n": 3})["result"]
    assert r["ok"], r
    assert [q["tool"] for q in asked] == ["app__telegram__send"] and service.seen[-1].json["text"] == "Order 3"
    assert [row["n"] for row in use("tables", "find", "UTC", table="orders")] == [3]


def test_steps_are_held_against_what_an_action_takes(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    laid = e.processes.read({"steps": [START, {"id": "send", "kind": "tool", "tool": "app__slack__send", "after": "start", "args": {"chanel": "C1", "text": "Hi"}}]})
    assert any("app__slack__send is not given channel" in p for p in laid.problems) and any("takes no chanel; it takes channel, text" in p for p in laid.problems)
    assert isinstance(laid.graph, SkillGraph)


# -- what is written about them, and what a page and a person are told ---------------------------------------------------------------------
def test_the_document_on_apps_is_true(make_engine) -> None:
    from neuronium import apps as code
    text = (Path(__file__).parent.parent / "docs" / "APPS.md").read_text(encoding="utf-8")
    apps = apps_of(None)
    groups = text.split("| What for | Apps |")[1].split("**What has been tried.**")[0]
    assert set(re.findall(r"`(\w+)`", groups)) == set(apps) and f"{len(apps)} such apps" in text
    blocks = [json.loads(b) for b in re.findall(r"```json\n(.*?)```", text, re.S)]
    own = next(b for b in blocks if "app" in b)
    assert [a.name for a in app_from(own).actions.values()] == ["orders", "ship", "request"]
    tables = text.split("## An app of your own")[1]
    for words in (code._APP, code._ACTION, code._FIELD, code._WAY, set(code.KINDS)):
        assert not [w for w in words if f"`{w}`" not in tables]
    e, _ = make_engine({}, NO_EXPLORE)
    e.workspace.config["connections"]["telegram"] = {"app": "telegram"}
    step = next(b for b in blocks if "kind" in b)
    laid = e.processes.read({"steps": [{"id": "start", "kind": "code", "code": "start"}, {**step, "after": "start"}], "output": step["id"]})
    assert laid.problems == [], laid.problems


def test_a_page_is_told_of_apps_and_connections_and_of_no_secret(make_engine) -> None:
    from test_http import TOKEN, call

    from neuronium.serve.http import Api
    e, _ = make_engine({}, NO_EXPLORE)
    e.workspace.config["connections"].update(bot={"app": "telegram"}, shop={"hosts": ["api.shop.example"], "headers": {"X-Key": "${SHOP_KEY}"}}, odd={"app": "nothing"},
                                             db={"app": "sqlite", "values": {"path": "shop.db"}})
    e.workspace.env["SHOP_KEY"] = "k-123456"
    api = Api(e, token=TOKEN)
    apps = call(api, "GET", "/v1/apps")[1]
    assert len(apps["apps"]) >= 39 and apps["wrong"] == {} and {"name": "send", "title": ["Send a message", "Отправить сообщение"]} in next(a for a in apps["apps"] if a["name"] == "slack")["actions"]
    one = call(api, "GET", "/v1/apps/telegram")[1]
    assert one["ways"][0]["ask"][0] == {**one["ways"][0]["ask"][0], "name": "token", "secret": True, "need": True}
    assert {"name": "chat", "need": True}.items() <= next(a for a in one["actions"] if a["name"] == "send")["fields"][0].items()
    assert call(api, "GET", "/v1/apps/nothing")[0] == 404
    status, body, _ = call(api, "GET", "/v1/connections")
    assert status == 200 and "k-123456" not in json.dumps(body)
    assert {c["name"]: (c["ready"], c["missing"]) for c in body["connections"]} == {"bot": (False, ["BOT_TOKEN"]), "shop": (True, []), "odd": (False, []), "db": (True, [])}
    assert next(c for c in body["connections"] if c["name"] == "odd")["problem"].endswith("which is not known")
    tools = call(api, "GET", "/v1/tools")[1]
    assert tools["apps"] > 300 and not [t for t in tools["tools"] if t["source"] == "app"] and any(t["name"] == "http_request" for t in tools["tools"])
    assert {t["source"] for t in call(api, "GET", "/v1/tools?source=app")[1]["tools"]} == {"app"}
