"""One request over HTTP as a step of a process (NG-1608): what it sends and gives, the connection that signs it, pages, and
a request nobody answered. All of it against a server of the test's own."""
from __future__ import annotations

import gzip
import json
import re
import threading
import time
from email import message_from_bytes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest
from test_by_hand import NO_EXPLORE
from test_pictures import png

from neuronium.connections import allowed, variable
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import Done, ToolCtx, ToolError, Unsure
from neuronium.tools.http import address


class Service(BaseHTTPRequestHandler):
    """A shop: it tells what it was sent, lists goods in pages, sends on, asks for patience, and goes silent."""

    seen: list[dict[str, Any]] = []
    busy = 0

    def log_message(self, *a: Any) -> None:
        pass

    def reply(self, status: int, body: Any = b"", kind: str = "application/json", **headers: str) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        for k, v in {"Content-Type": kind, "Content-Length": str(len(data)), **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def handle_one(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        path, _, query = self.path.partition("?")
        self.seen.append({"method": self.command, "path": path, "query": query, "headers": {k.lower(): v for k, v in self.headers.items()},
                          "body": body, "host": self.server.server_port})
        if path == "/echo":
            self.reply(200, {"method": self.command, "query": query, "body": body.decode("utf-8", "replace"),
                             "type": self.headers.get("Content-Type"), "key": self.headers.get("X-Key"),
                             "auth": self.headers.get("Authorization")})
        elif path == "/goods":
            page = int(dict(p.split("=") for p in query.split("&") if p).get("page", 1))
            self.reply(200, [{"id": 2 * page - 1}, {"id": 2 * page}] if page < 4 else [])
        elif path == "/linked":
            n = int(query.partition("=")[2] or 1)
            self.reply(200, {"items": [n], "next": f"/linked?n={n + 1}" if n < 3 else None})
        elif path == "/file":
            self.reply(200, b"%PDF-1.4 bill", "application/pdf", Content_Disposition="attachment; filename*=UTF-8''%D1%81%D1%87%D1%91%D1%82.pdf")
        elif path == "/png":
            self.reply(200, png(40, 30), "image/png")
        elif path == "/packed":
            self.reply(200, gzip.compress(b'{"n": 1}'), Content_Encoding="gzip")
        elif path == "/words":
            self.reply(200, "Привет".encode("cp1251"), "text/plain; charset=windows-1251")
        elif path == "/nothing":
            self.reply(204)
        elif path == "/no":
            self.reply(422, {"error": {"message": f"no such client, key {self.headers.get('X-Key')}"}})
        elif path == "/on":
            self.reply(int(query or 302), Location=self.headers.get("X-To") or "/echo")
        elif path == "/busy":
            type(self).busy -= 1
            self.reply(429, {"error": "slow down"}, Retry_After="0") if type(self).busy >= 0 else self.reply(200, {"ok": True})
        elif path == "/silent":
            self.connection.close()
        elif path == "/slow":
            time.sleep(1)
        elif path == "/gateway":
            self.reply(504, b"<html>gateway</html>", "text/html")
        elif path == "/text":
            self.reply(200, b"made", "text/plain")
        else:
            self.reply(404, {"message": "not here"})

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = handle_one


@pytest.fixture
def shop() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    Service.seen, Service.busy = [], 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def ask(make_engine, shop):
    """``ask(path, **arguments)``: what the step gives for a request to the shop, signed when ``connection`` says so."""
    e, _ = make_engine({}, {**NO_EXPLORE, "connections": {"shop": {"hosts": [shop], "headers": {"X-Key": "${SHOP_KEY}"}},
                                                          "ledger": {"hosts": [shop], "basic": ["robot", "${LEDGER_PASSWORD}"],
                                                                     "query": {"v": "2"}},
                                                          "far": {"hosts": ["*.shop.example"], "headers": {"X-Key": "${SHOP_KEY}"}}}})
    e.workspace.env.update({"SHOP_KEY": "k-123456", "LEDGER_PASSWORD": "pw-secret"})

    def one(path: str, **a: Any) -> Any:
        return e.tools.get("http_request").fn({"url": path if "://" in path else shop + path, **a}, ToolCtx(e.tools.root))
    one.engine = e
    return one


def test_a_request_says_what_was_laid_out(ask) -> None:
    assert ask("/echo", query={"q": "a b&c", "ids": [1, 2], "none": None, "on": True})["query"] == "q=a%20b%26c&ids=1&ids=2&on=true"
    assert ask("/echo?x=1", query={"ids": [1, 2]}, arrays="brackets")["query"] == "x=1&ids%5B%5D=1&ids%5B%5D=2"
    said = ask("/echo", method="post", json={"name": "Анна"}, headers={"X-Key": "mine"})
    assert said == {"method": "POST", "query": "", "body": '{"name": "Анна"}', "type": "application/json", "key": "mine", "auth": None}
    assert ask("/echo", method="PUT", json='[1, {"a": null}]')["body"] == '[1, {"a": null}]'
    said = ask("/echo", method="POST", form={"a": "1 2", "b": ["x", "y"]})
    assert (said["body"], said["type"]) == ("a=1+2&b=x&b=y", "application/x-www-form-urlencoded")
    said = ask("/echo", method="PATCH", text="<a/>", type="application/xml")
    assert (said["body"], said["type"]) == ("<a/>", "application/xml")
    assert ask("/echo", method="DELETE")["method"] == "DELETE"


def test_what_comes_back_is_data_a_text_or_a_file(ask) -> None:
    assert ask("/packed") == {"n": 1} and ask("/words") == {"data": "Привет"} and ask("/nothing") == {}
    got = ask("/file", into="bill")["bill"]
    assert (got["name"], got["type"], got["size"]) == ("счёт.pdf", "application/pdf", 13)
    assert (ask.engine.tools.root / got["$file"]).read_bytes() == b"%PDF-1.4 bill"
    assert ask("/packed", answer="text", into="said") == {"said": '{"n": 1}'} and ask("/packed", answer="none") == {}
    whole = ask("/words", whole=True)
    assert whole["body"] == "Привет" and whole["statusCode"] == 200 and whole["headers"]["content-type"].startswith("text/plain")
    assert set(ask("/file", whole=True)) == {"data", "headers", "statusCode", "statusMessage"}
    with pytest.raises(ToolError, match="the answer is not JSON"):
        ask("/text", answer="json")
    with pytest.raises(Done, match=r"the request was done \(HTTP 200\), and the answer is not JSON"):
        ask("/text", method="POST", answer="json")


def test_a_file_goes_out_as_a_body_or_as_a_part_of_one(ask) -> None:
    card = ask("/file")["data"]
    said = ask("/echo", method="POST", file=card)
    assert (said["body"], said["type"]) == ("%PDF-1.4 bill", "application/pdf")
    ask("/echo", method="POST", parts={"client": 7, "bill": card})
    sent = Service.seen[-1]
    parts = message_from_bytes(b"Content-Type: " + sent["headers"]["content-type"].encode() + b"\r\n\r\n" + sent["body"]).get_payload()
    assert [p.get_payload(decode=True) for p in parts] == [b"7", b"%PDF-1.4 bill"]
    assert "filename" not in parts[0]["Content-Disposition"] and parts[1].get_content_type() == "application/pdf"
    with pytest.raises(ToolError, match="is to be a file that the row carries"):
        ask("/echo", method="POST", file="bill.pdf")
    with pytest.raises(ToolError, match="one body, not json and text"):
        ask("/echo", method="POST", json={"a": 1}, text="b")


def test_a_connection_signs_what_goes_to_its_own_hosts_and_nothing_else(ask, shop) -> None:
    assert ask("/echo", connection="shop")["key"] == "[hidden]" and Service.seen[-1]["headers"]["x-key"] == "k-123456"
    assert ask("/echo", connection="shop", headers={"x-key": "from outside"}) and Service.seen[-1]["headers"]["x-key"] == "k-123456"
    said = ask("/echo?q=1", connection="ledger")
    assert said["auth"] == "Basic cm9ib3Q6cHctc2VjcmV0" and said["query"] == "q=1&v=2"
    with pytest.raises(ToolError, match=r"the connection is for \*.shop.example, and the request goes to 127.0.0.1: its secret is not"):
        ask("/echo", connection="far")
    with pytest.raises(ToolError, match=r"no connection 'shopp' \(there are: far, ledger, shop\): make it with neuronium connect shopp"):
        ask("/echo", connection="shopp")
    ask.engine.workspace.env.pop("SHOP_KEY")
    with pytest.raises(ToolError, match=r"the connection 'shop' is not complete: SHOP_KEY is not set"):
        ask("/echo", connection="shop")
    assert [allowed(url, ["*.shop.example", "http://127.0.0.1:81"]) for url in (
        "https://api.shop.example/x", "http://api.shop.example/x", "https://shop.example.evil.example/", "https://api.shop.example@evil.example/",
        "http://127.0.0.1:81/a", "http://127.0.0.1:82/a")] == [True, False, False, False, True, False]
    assert variable("My shop", "key") == "MY_SHOP_KEY" and variable("1c", "key") == "C_1C_KEY"


def test_a_secret_goes_no_further_than_its_hosts_when_the_service_sends_the_request_on(ask, shop) -> None:
    """Regression: the secret header of a declared API went to whatever host the service sent the request on to."""
    other = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    there = f"http://127.0.0.1:{other.server_port}/echo"
    try:
        assert ask("/on", connection="shop")["key"] == "[hidden]"  # on the same service it does
        assert ask("/on", connection="shop", headers={"X-To": there, "Authorization": "Bearer mine", "X-Trace": "7"}) == {
            "method": "GET", "query": "", "body": "", "type": None, "key": None, "auth": None}
        assert Service.seen[-1]["host"] == other.server_port and Service.seen[-1]["headers"]["x-trace"] == "7"
        assert ask("/on", headers={"X-To": there, "X-Key": "written in the step"})["key"] is None
        from neuronium.tools.http_api import api_tools
        (tool,) = api_tools({"find": {"url": f"{shop}/on", "headers": {"X-Key": "${SHOP_KEY}", "X-To": there}}}, ask.engine.workspace.expand)
        assert json.loads(tool.fn({}, ToolCtx(ask.engine.tools.root)))["key"] is None
        assert Service.seen[-2]["headers"]["x-key"] == "k-123456"
    finally:
        other.shutdown()
        other.server_close()


def test_a_request_sent_on_is_made_as_browsers_make_it(ask) -> None:
    assert ask("/on", method="POST", json={"a": 1}) == {"method": "GET", "query": "", "body": "", "type": None, "key": None, "auth": None}
    assert ask("/on?307", method="POST", json={"a": 1})["body"] == '{"a": 1}'
    got = ask("/on", redirects=False, whole=True)
    assert got["statusCode"] == 302 and got["headers"]["location"] == "/echo"
    with pytest.raises(ToolError, match="more than 10 times"):
        ask("/on", headers={"X-To": "/on"})


def test_a_failure_says_what_the_service_said_and_shows_no_secret(ask) -> None:
    with pytest.raises(ToolError) as said:
        ask("/no", method="POST", json={}, connection="shop")
    assert str(said.value) == "HTTP 422 from 127.0.0.1: no such client, key [hidden]"
    assert ask("/no", any_status=True, whole=True)["statusCode"] == 422
    with pytest.raises(ToolError, match="HTTP 404 from 127.0.0.1: not here"):
        ask("/lost")
    with pytest.raises(ToolError, match="is no address of a service"):
        ask("ftp://x.example/a")


def test_a_service_that_asks_for_patience_is_given_it(ask) -> None:
    Service.busy = 2
    assert ask("/busy", method="POST") == {"ok": True} and len(Service.seen) == 3
    Service.busy = 9
    with pytest.raises(ToolError, match="HTTP 429 from 127.0.0.1: slow down"):
        ask("/busy")
    assert len(Service.seen) == 7


def test_a_request_that_was_sent_and_never_answered_is_not_known_to_have_failed(ask) -> None:
    for path, more, why in (("/silent", {}, "gave no answer"), ("/slow", {"timeout": 0.2}, "it took longer than 0.2 seconds"),
                            ("/gateway", {}, "HTTP 504 from 127.0.0.1")):
        with pytest.raises(Unsure, match=why) as said:
            ask(path, method="POST", **more)
        assert "Whether it was done is not known: look before sending it again" in str(said.value)
        with pytest.raises(ToolError) as said:  # one that only reads has simply failed
            ask(path, **more)
        assert not isinstance(said.value, Unsure)
    with pytest.raises(ToolError, match="cannot be reached: it takes no connections") as said:
        ask("http://127.0.0.1:9/x", method="POST")
    assert not isinstance(said.value, Unsure)  # nothing was sent


def test_a_text_with_line_ends_in_a_body_is_sent_as_json_has_it(ask) -> None:
    """Regression: a body written as a text, with a letter put into it, was refused for the letter's line ends."""
    assert json.loads(ask("/echo", method="POST", json='{"text": "Dear Ann,\n\tthank you"}')["body"]) == {"text": "Dear Ann,\n\tthank you"}


def test_a_list_is_read_page_after_page(ask) -> None:
    ids = [{"id": n} for n in range(1, 7)]
    assert ask("/goods", pages={"query": {"page": "= $pageCount + 1"}}) == ids
    assert ask("/goods", pages={"query": {"page": "= $pageCount + 1"}, "most": 2}) == ids[:4]
    assert ask("/goods", pages={"query": {"page": "= $pageCount + 1"}, "until": "= $response.body[0].id == 3"}) == ids[:4]
    assert [r["items"] for r in ask("/linked", pages={"next": "= $response.body.next"})] == [[1], [2], [3]]
    # what a formula between the pages is to know of the row, the step gives it: its own texts were filled in before
    given = {"$json": {"from": 2}, "last": 3}
    assert ask("/goods", pages={"query": {"page": "= $pageCount + $json.from"}, "until": "= $response.body[0].id >= last",
                                "given": given}) == ids[2:4]
    with pytest.raises(ToolError, match="is to say where the next page is"):
        ask.engine.tools.get("http_request").check({"url": "http://a.example", "pages": {"most": 3}}, ToolCtx(ask.engine.tools.root))


def test_the_risk_of_a_request_is_by_what_it_does(ask, shop) -> None:
    asked: list[Any] = []
    e = ask.engine
    e.approver = lambda request: asked.append((request["tool"], request["risk"])) or request["risk"] == "network"
    graph = {"id": "a", "kind": "tool", "tool": "http_request", "args": {"url": f"{shop}/echo"}, "gives": "rows"}
    out = e.run("x", graph=SkillGraph.from_plan({"steps": [graph]}))
    assert out.ok and out.output[0]["method"] == "GET"
    out = e.run("x", graph=SkillGraph.from_plan({"steps": [{**graph, "args": {**graph["args"], "method": "POST"}}]}))
    assert not out.ok and asked == [("http_request", "network"), ("http_request", "write")] and len(Service.seen) == 1


def test_no_model_is_offered_what_a_person_lays_out(ask) -> None:
    e = ask.engine
    ctx = e.open_run("x")
    offered = {t.name for t in e.tools.offered()}
    assert not {"http_request", "fs_open", "fs_save"} & {*offered, *e.agent.tool_names(ctx), *(t.name for t in e.tools.select("http request file", 99))}
    assert {"http_get", "fs_read"} <= offered and {"http_request", "fs_open"} <= set(e.tools.names())
    assert [t.name for t in e.tools.select("x", 1, include=["http_request"])][0] == "http_request"  # unless it is named


ORDER = {"id": "order", "kind": "tool", "tool": "http_request", "name": "place the order", "gives": "rows", "retries": 3}


@pytest.mark.parametrize("said, sent, ok", [("Yes, it was done", 1, True), ("No, do it now", 2, True), ("Stop here", 1, False)])
def test_a_person_says_whether_an_order_without_an_answer_was_placed(ask, shop, said, sent, ok) -> None:
    """Regression: ``retries`` sent an action again whose answer was lost, and one order was placed twice."""
    e, asked = ask.engine, []

    def answer(request: dict[str, Any]) -> Any:
        if request["kind"] == "tool":
            return True
        asked.append(request["prompt"])
        return said
    e.approver = answer
    first = {"n": 0}
    real = Service.handle_one

    def once(self: Any) -> None:
        first["n"] += 1
        if first["n"] == 1:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.connection.close()
        else:
            real(self)
    Service.do_POST = once
    try:
        out = e.run("order it", graph=SkillGraph.from_plan({"steps": [{**ORDER, "args": {"url": f"{shop}/echo", "method": "POST", "json": {"n": 1}}}]}))
    finally:
        Service.do_POST = real
    assert first["n"] == sent and out.ok is ok and len(asked) == 1
    assert "«place the order» (http_request) was sent" in asked[0] and "no answer came: 127.0.0.1 gave no answer" in asked[0]


def test_with_nobody_to_ask_it_goes_the_way_laid_out_for_errors_or_ends_the_run(ask, shop) -> None:
    e = ask.engine
    e.approver = lambda request: True if request["kind"] == "tool" else None
    e.workspace.config["harness"]["ask_wait"] = 0.1
    args = {"url": f"{shop}/silent", "method": "POST"}
    out = e.run("order it", graph=SkillGraph.from_plan({"steps": [{**ORDER, "args": args}]}))
    assert not out.ok and "nobody said whether it was done, so it was not done again" in out.error and len(Service.seen) == 1
    out = e.run("order it", graph=SkillGraph.from_plan({"steps": [
        {"id": "start", "kind": "code", "code": "start"}, {**ORDER, "args": args, "after": "start", "foreach": "$input"},
        {"id": "tell", "kind": "code", "code": "rows.set", "on_error": ["order"],
         "args": {"fields": {"why": "{{= $json.error }}"}, "keep": "none"}}], "output": "tell"}), inputs={"rows": [{"n": 1}]})
    assert out.ok and out.output[0]["why"].startswith("127.0.0.1 gave no answer") and len(Service.seen) == 2


def test_the_example_of_the_document_runs(ask, shop) -> None:
    text = (Path(__file__).parents[1] / "docs" / "BY-HAND.md").read_text(encoding="utf-8")
    said = next(b for b in re.findall(r"```json\n(.+?)```", text, re.S) if "http_request" in b)
    e = ask.engine
    e.approver = lambda request: True
    e.processes.lay_out("orders", json.loads(said.replace("https://api.shop.example/orders", f"{shop}/echo").replace("https://api.shop.example", shop)))
    out = e.processes.run("orders", "")["result"]
    assert out["ok"] and [json.loads(r["body"]) for r in out["output"]] == [{"goods": n, "count": 10} for n in range(1, 7)], out
    assert [s["query"] for s in Service.seen[:4]] == [f"state=new&page={n}" for n in range(1, 5)]
    assert {s["headers"].get("x-key") for s in Service.seen} == {"k-123456"} and "k-123456" not in str([ev["data"] for ev in e.events.of_run(out["run_id"])])
    assert not [k for k in e.tools.get("http_request").parameters["properties"] if f"`{k}`" not in text]


def test_an_address_is_written_as_addresses_are() -> None:
    assert address(" https://x.example/a b?q=я#c ", {"p": 1}) == "https://x.example/a%20b?q=%D1%8F&p=1#c"
    assert address("https://пример.рф/a", "x=1&y=") == "https://xn--e1afmkfd.xn--p1ai/a?x=1&y="
    assert address("https://x.example/%D1%8F?a=%20") == "https://x.example/%D1%8F?a=%20"


def test_a_recording_is_written_down_by_the_model_that_hears_voice_messages(make_engine, monkeypatch) -> None:
    from neuronium.models import speech

    heard: list[tuple[str, bytes]] = []
    monkeypatch.setattr(speech, "urllib_transport", lambda url, data, headers, timeout: heard.append((url, data)) or (200, b'{"text": "Good day"}'))
    e, _ = make_engine({}, {**NO_EXPLORE, "speech": {"provider": "local", "base_url": "http://127.0.0.1:9/v1", "name": "ear"}})
    (e.tools.root / "call.mp3").write_bytes(b"ID3 sound")
    steps = [{"id": "take", "kind": "tool", "tool": "fs_open", "args": {"path": "call.mp3", "into": "voice"}, "gives": "rows"},
             {"id": "hear", "kind": "tool", "tool": "listen", "args": {"file": "{{= $binary.voice }}", "language": "en"}, "foreach": "$input", "gives": "said", "after": "take"}]
    e.processes.lay_out("hear", {"steps": steps})
    out = e.processes.run("hear", "x")["result"]
    assert out["ok"] and out["output"] == [{"said": "Good day"}], out["error"]
    url, body = heard[0]
    assert url == "http://127.0.0.1:9/v1/audio/transcriptions" and b"ID3 sound" in body and b'filename="call.mp3"' in body and b'name="language"\r\n\r\nen' in body
    e.workspace.config["speech"]["provider"] = "none"
    assert "speech to text is off: set speech.provider" in e.processes.run("hear", "x")["result"]["error"]
    assert "listen" not in {t.name for t in e.tools.offered()}  # it stands only where a process is put together by hand
    e.processes.lay_out("other", {"steps": [steps[0], {**steps[1], "args": {"file": "{{= $json.path }}"}}]})
    assert '"file" is to be a recording that the row carries' in e.processes.run("other", "x")["result"]["error"]
