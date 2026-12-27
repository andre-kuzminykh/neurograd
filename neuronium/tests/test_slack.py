"""Slack (NG-1321…1330): its Web API, its markup, what comes from it, and the company's bot over a training Slack that
speaks the same methods and Socket Mode on 127.0.0.1 (``slack_server.py``). What the office itself does is in
``test_office.py``; the WebSocket in ``test_websocket.py``."""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import pytest
from company import employee, last, merged, person, until
from slack_server import APP, BOT, NEEDS, SIGN_IN, Slack
from test_office import DRAFT, last_of, writes_once

from neuronium.channels.line import LineError, Press
from neuronium.channels.slack import (SCOPES, SlackApi, SlackBot, SlackError, SlackLine, escape, manifest, message, plain,
                                      sections, to_mrkdwn)
from neuronium.channels.telegram import to_html

ANNA, BORIS, STRANGER = "UANNA", "UBORIS", "USTRANGER"


# == the Web API ==========================================================================================================
class Wire:
    """A transport that answers from a list and keeps what was asked."""

    def __init__(self, *answers: Any) -> None:
        self.answers, self.asked = list(answers), []  # type: ignore[var-annotated]

    def __call__(self, method: str, url: str, data: bytes | None, headers: dict[str, str], timeout: float, limit: int) -> Any:
        self.asked.append((method, url, data, headers))
        answer = self.answers.pop(0) if self.answers else (200, {}, {"ok": True})
        if isinstance(answer, Exception):
            raise answer
        status, got, body = answer
        return status, got, body if isinstance(body, bytes) else json.dumps(body).encode()


def api_of(*answers: Any, slept: list[float] | None = None, **kw: Any) -> tuple[SlackApi, Wire]:
    wire = Wire(*answers)
    return SlackApi(BOT, transport=wire, sleep=(slept if slept is not None else []).append, **kw), wire


def test_a_call_goes_as_a_form_with_the_token_in_its_header(  ) -> None:
    api, wire = api_of((200, {"x-oauth-scopes": "chat:write, files:read"}, {"ok": True, "ts": "1.5"}))
    assert api.call("chat.postMessage", channel="C1", text="a & b = «c»", thread_ts=None, unfurl_links=False,
                    blocks=[{"type": "section"}]) == {"ok": True, "ts": "1.5"}
    method, url, data, headers = wire.asked[0]
    assert (method, url, headers["Authorization"]) == ("POST", "https://slack.com/api/chat.postMessage", f"Bearer {BOT}")
    assert parse_qs(data.decode()) == {"channel": ["C1"], "text": ["a & b = «c»"], "unfurl_links": ["false"],
                                       "blocks": ['[{"type": "section"}]']}
    assert api.scopes == {"chat:write", "files:read"} and BOT not in url


@pytest.mark.parametrize("answer, code, words", [
    ({"ok": False, "error": "invalid_auth"}, "invalid_auth", "has to be the bot's (xoxb-…)"),
    ({"ok": False, "error": "missing_scope", "needed": "files:read"}, "missing_scope", "scope files:read"),
    ({"ok": False, "error": "channel_not_found"}, "channel_not_found", "chat.postMessage: channel_not_found"),
    ({"ok": False, "error": "invalid_blocks", "response_metadata": {"messages": [f"too long, says {BOT}"]}},
     "invalid_blocks", "too long, says [hidden]"),
    (b"<html>", "", "HTTP 200"), ([1], "", "HTTP 200")])
def test_what_slack_does_not_take_is_said_without_the_token(answer: Any, code: str, words: str) -> None:
    api, _ = api_of((200, {}, answer))
    with pytest.raises(SlackError) as exc:
        api.call("chat.postMessage", text="hi")
    assert exc.value.code == code and words in str(exc.value) and BOT not in str(exc.value)


def test_a_lost_connection_and_a_servers_error_are_tried_again() -> None:
    slept: list[float] = []
    api, wire = api_of(OSError("reset"), (503, {}, b""), (200, {}, {"ok": True}), slept=slept)
    assert api.call("auth.test")["ok"] and len(wire.asked) == 3 and slept == [1, 2]
    api, wire = api_of(*[OSError(f"no route for {BOT}")] * 9)
    with pytest.raises(SlackError, match="cannot reach Slack: no route for .hidden.") as exc:
        api.call("auth.test")
    assert exc.value.code == "unreachable" and len(wire.asked) == 4


def test_slack_is_left_alone_for_as_long_as_it_asks(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr("neuronium.channels.slack.time.monotonic", lambda: now[0])
    slept: list[float] = []
    api = SlackApi(BOT, transport=Wire((429, {"retry-after": "7"}, {"ok": False, "error": "ratelimited"})),
                   sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    assert api.call("chat.postMessage", text="hi")["ok"] and slept == [7]  # an answer waits
    api.transport = wire = Wire((429, {"retry-after": "12"}, b""))
    with pytest.raises(SlackError) as exc:
        api.call("chat.update", patient=False, text="⏳")  # a live status does not
    assert (exc.value.code, exc.value.wait) == ("ratelimited", 12) and slept == [7]
    now[0] += 11
    with pytest.raises(SlackError):
        api.call("chat.update", patient=False, text="⏳")
    assert len(wire.asked) == 1  # nor is Slack asked before the time is over
    api.call("chat.postMessage", text="another method")
    now[0] += 1
    assert api.call("chat.update", patient=False, text="⏳")["ok"] and len(wire.asked) == 3
    api.transport = Wire((429, {"retry-after": "3600"}, b""))
    with pytest.raises(SlackError, match="3600") as exc:
        api.call("chat.postMessage", text="an hour is not waited out in place")
    assert exc.value.wait == 3600 and slept == [7]


@pytest.mark.parametrize("url, ours", [
    ("https://slack.com/api/x", True), ("https://files.slack.com/files-pri/T1-F1/a.pdf", True),
    ("https://hooks.slack.com/actions/T1/1/2", True), ("wss://wss-primary.slack.com/link/?ticket=1", True),
    ("https://acme.slack-gov.com/x", True), ("http://files.slack.com/x", False), ("ws://wss-primary.slack.com/", False),
    ("https://slack.com.evil.example/x", False), ("https://evilslack.com/x", False), ("https://evil.example/slack.com", False),
    ("https://files.slack.com@evil.example/x", False), ("https://me:pw@files.slack.com/x", False),
    ("https://files.slack.com:8443/x", False), ("http://127.0.0.1/x", False), ("http://169.254.169.254/latest", False),
    ("file:///etc/passwd", False), ("", False), ("https://[::1", False)])
def test_a_token_goes_to_slacks_own_hosts_only(url: str, ours: bool) -> None:
    assert api_of()[0].ours(url) is ours


def test_only_slack_or_this_computer_can_be_named_as_the_api() -> None:
    for base in ("https://evil.example/api", "http://slack.com/api", "http://10.0.0.5/api"):
        with pytest.raises(SlackError, match="api_url"):
            SlackApi(BOT, base=base)
    local = SlackApi(BOT, base="http://127.0.0.1:5005/api")
    assert local.ours("ws://127.0.0.1:5005/link") and not local.ours("http://127.0.0.1:5006/x")
    with pytest.raises(SlackError, match="no token"):
        SlackApi("")
    for token, app, words in ((APP, False, "has to be the bot's"), (BOT, True, "has to be the app's own")):
        with pytest.raises(SlackError, match=words):  # taken for each other
            SlackApi(token, app=app)


# -- files (NG-1326) -------------------------------------------------------------------------------------------------------
FILE = "https://files.slack.com/files-pri/T1-F1/download/a.pdf"


def test_a_file_is_fetched_with_the_token_and_only_from_slack() -> None:
    api, wire = api_of((200, {"content-type": "application/pdf"}, b"%PDF"))
    assert api.download(FILE, 4) == b"%PDF" and wire.asked[0][3] == {"Authorization": f"Bearer {BOT}"}
    api, wire = api_of((302, {"location": "https://evil.example/steal"}, b""), (200, {}, b"never"))
    with pytest.raises(SlackError, match="not at Slack's own address"):
        api.download(FILE, 4)
    assert len(wire.asked) == 1  # the token went nowhere else
    api, wire = api_of((302, {"location": "/elsewhere/a.pdf"}, b""), (200, {}, b"%PDF"))
    assert api.download(FILE, 4) == b"%PDF" and wire.asked[1][1] == "https://files.slack.com/elsewhere/a.pdf"
    api, _ = api_of(*[(302, {"location": FILE}, b"")] * 9)
    with pytest.raises(SlackError, match="too many redirects"):
        api.download(FILE, 4)
    with pytest.raises(SlackError, match="not at Slack's own address"):
        api_of()[0].download("http://169.254.169.254/latest/meta-data")


def test_the_sign_in_page_is_not_taken_for_the_file() -> None:
    html = {"content-type": "text/html; charset=utf-8"}
    with pytest.raises(SlackError, match="lacks the scope files:read") as exc:
        api_of((200, html, SIGN_IN))[0].download(FILE, 4000)
    assert exc.value.code == "missing_scope"
    assert api_of((200, html, b"<html>mine</html>"))[0].download(FILE, 17) == b"<html>mine</html>"  # a page somebody sent
    with pytest.raises(SlackError, match="too large"):
        api_of((200, {}, b"x" * 11))[0].download(FILE, 11, limit=10)
    with pytest.raises(SlackError, match="HTTP 404"):
        api_of((404, {}, b""))[0].download(FILE, 11)


def test_a_file_cut_off_on_the_way_is_fetched_again_and_a_name_may_have_a_space(cut_off) -> None:
    cut_off.whole = b"17 orders"
    api = SlackApi(BOT, base=f"{cut_off.url}/api", sleep=lambda s: None)
    assert api.download(f"{cut_off.url}/files/orders list.csv") == b"17 orders" and cut_off.asked == 2
    cut_off.whole = b""
    with pytest.raises(SlackError, match="in the middle of the answer"):
        api.download(f"{cut_off.url}/files/orders.csv")


def test_a_file_is_sent_in_three_steps_and_its_bytes_without_the_token() -> None:
    to = {"ok": True, "upload_url": "https://files.slack.com/upload/v1/abc", "file_id": "F9"}
    api, wire = api_of((200, {}, to), (200, {}, b"OK - 5"))
    api.upload("отчёт.csv", b"a;b;c", channel_id="C1", thread_ts="17.5", initial_comment=None)
    asked, sent, done = wire.asked
    assert parse_qs(asked[2].decode()) == {"filename": ["отчёт.csv"], "length": ["5"]}
    assert sent[1:] == ("https://files.slack.com/upload/v1/abc", b"a;b;c", {"Content-Type": "application/octet-stream"})
    assert parse_qs(done[2].decode()) == {"files": [json.dumps([{"id": "F9", "title": "отчёт.csv"}], ensure_ascii=False)],
                                          "channel_id": ["C1"], "thread_ts": ["17.5"]}
    api, wire = api_of((200, {}, {**to, "upload_url": "https://evil.example/up"}))
    with pytest.raises(SlackError, match="not its own"):
        api.upload("a.csv", b"secret", channel_id="C1")
    assert len(wire.asked) == 1


# == the markup (NG-1327) ===================================================================================================
@pytest.mark.parametrize("md, slack", [
    ("**Total:** 5", "*Total:* 5"), ("*maybe*", "_maybe_"), ("***both***", "*_both_*"), ("__under__", "*under*"),
    ("~~old~~ new", "~old~ new"), ("**жир**ный", "*жир*\u200bный"), ("a **5**%", "a *5*%"),
    ("# Plan for **May**", "*Plan for May*"), ("### Note ###", "*Note*"), ("#17 is late", "#17 is late"),
    ("- one\n* two\n  + three", "• one\n• two\n  • three"), ("a\n\n---\n\nb", "a\n\nb"),
    ("> said\n> so", "> said\n> so"), ("snake_case and 5*3*2 and 2 * 3", "snake_case and 5*3*2 and 2 * 3"),
    ("1 < 2 && 3 > 2", "1 &lt; 2 &amp;&amp; 3 &gt; 2"), ("`a <b> **c**`", "`a &lt;b&gt; **c**`"),
    ("```python\nif a < b:\n    **x**\n```", "```if a &lt; b:\n    **x**```"), ("```one line```", "```one line```"),
    ("[the docs](https://a.example/x?y=1&z=2)", "<https://a.example/x?y=1&amp;z=2|the docs>"),
    ("![chart](https://a.example/c.png)", "<https://a.example/c.png|chart>"),
    ("[**bold** words](https://a.example/w_(x))", "<https://a.example/w_(x)|bold words>"),
    ("see https://a.example/w_(x).", "see <https://a.example/w_(x)>."), ("<https://a.example/x>", "<https://a.example/x>"),
    ("(https://a.example/x)", "(<https://a.example/x>)"),
    ("[https://bank.example](https://evil.example)", "<https://evil.example>"),  # where it really goes
    ("[bank.example/login](https://evil.example/a)", "<https://evil.example/a|bank.example/login> (evil.example)"),
    ("[www.bank.example](https://bank.example/a)", "<https://bank.example/a|www.bank.example>"),
    ("[report.pdf](https://files.example/9)", "<https://files.example/9|report.pdf> (files.example)"),
    ("[v1.2 and 3.5](https://a.example)", "<https://a.example|v1.2 and 3.5>"),
    ("[x](javascript:alert(1))", "[x](javascript:alert(1))"),
    ("| A | B |\n|---|---|\n| 1 | **2** |", "*A · B*\n1 · *2*"), ("\x000\x00 and \x01", "0 and ")])
def test_markdown_becomes_slacks_own(md: str, slack: str) -> None:
    assert to_mrkdwn(md) == slack


def test_a_text_made_to_be_slow_is_not() -> None:
    """Regression: an answer of forty thousand "[" kept the bot busy for thirteen seconds, in Slack and in Telegram."""
    began = time.monotonic()
    for text in ("[" * 100_000, "[a" * 50_000, "](" * 50_000, "*" * 100_000, "https://a(" * 10_000):
        assert to_mrkdwn(text) or set(text) == {"*"}  # (a line of stars alone is a rule: nothing)
    assert to_html("[" * 100_000) == "[" * 100_000
    assert time.monotonic() - began < 20
    assert to_mrkdwn("see [1 [the page](https://a.example)") == "see [1 <https://a.example|the page>"
    assert to_html("see [1 [the page](https://a.example)") == 'see [1 <a href="https://a.example">the page</a>'


def test_no_answer_can_call_everybody_or_hide_a_name() -> None:
    for text in ("<!channel> come", "<!here|x>", "<@U123> look", "<#C1>", "<!subteam^S1>", "`<!channel>`",
                 "```<!channel>```", "[<!channel>](https://a.example)", "**<!everyone>**", "| <!channel> |"):
        said = to_mrkdwn(text)
        assert "<!" not in said and "<@" not in said and "<#" not in said, said
    body = message(to_mrkdwn("@channel see https://a.example"))
    assert body["blocks"][0]["text"]["verbatim"] is True  # and Slack looks for no names in it by itself
    assert escape("<!channel>") == "&lt;!channel&gt;"


def test_a_message_keeps_to_slacks_limits() -> None:
    long = "```\n" + "x" * 80 + ("\n" + "y" * 80) * 60 + "\n```\n\n" + "words " * 700
    parts = sections(to_mrkdwn(long))
    assert len(parts) > 2 and all(0 < len(p) <= 3000 and p.count("```") % 2 == 0 for p in parts)
    body = message("x" * 9000, [[("L" * 200, "co:e:" + "v" * 3000)], *[[(str(i), "co:e:x")] for i in range(60)]])
    assert len(body["blocks"]) == 50 and body["blocks"][0]["expand"] is True
    button = next(b for b in body["blocks"] if b["type"] == "actions")["elements"][0]
    assert len(button["text"]["text"]) <= 75 and len(button["value"]) <= 2000
    assert message("")["blocks"][0]["text"]["text"] == " "


def test_the_app_is_made_with_what_is_used_and_no_more() -> None:
    app = manifest()
    assert json.loads((Path(__file__).parent.parent / "examples" / "slack-manifest.json").read_text(encoding="utf-8")) == app
    assert app["oauth_config"] == {"scopes": {"bot": list(SCOPES)}} and app["settings"]["socket_mode_enabled"] is True
    needed = {scope for scope in NEEDS.values() if scope} | {"app_mentions:read", "im:history"}  # the last two: its events
    assert set(SCOPES) == needed
    own = manifest("Снабжение и логистика по всем городам страны", "отвечает поставщикам")
    assert len(own["display_information"]["name"]) <= 35 and own["display_information"]["description"] == "отвечает поставщикам"
    assert re.fullmatch(r"[a-z0-9._-]{1,80}", own["features"]["bot_user"]["display_name"])  # Slack takes no other letters


def test_what_a_person_wrote_is_read_without_slacks_marks() -> None:
    names = {"U5": "Olga"}
    assert plain("<@UBOT> Suppliers: ask <@U5>, <@U6|ann> in <#C1|general>", "UBOT", names) == \
        "Suppliers: ask @Olga, @ann in #general"
    assert plain("<@UBOT>, what is new?", "UBOT") == "what is new?" and plain("<@U7> hi", "UBOT") == "@U7 hi"
    assert plain("see <https://a.example/x|the page> and <https://b.example/?a=1&amp;b=2>") == \
        "see the page (https://a.example/x) and https://b.example/?a=1&b=2"
    assert plain("<https://a.example|a.example> <mailto:x@y.example|x@y.example> <!here> <!subteam^S1|@buyers> &lt;b&gt;") \
        == "https://a.example x@y.example @here @buyers <b>"
    assert plain("def f():\n    return  1") == "def f():\n    return  1"


# == what comes from Slack (NG-1323) ==========================================================================================
ME = {"team_id": "T1", "user_id": "UBOT", "team": "Acme", "user": "neuronium"}


def line_of(*answers: Any) -> tuple[SlackLine, Wire]:
    api, wire = api_of(*answers)
    return SlackLine(api, ME, secrets=[APP]), wire


def event(**changes: Any) -> dict[str, Any]:
    payload = {k[1:]: changes.pop(k) for k in list(changes) if k.startswith("_")}
    body = {"type": "message", "channel_type": "im", "channel": "D1", "user": "UANNA", "text": "hi", "ts": "17.1",
            "team": "T1", **changes}
    return {"team_id": "T1", "event": {k: v for k, v in body.items() if v is not None}, **payload}


MENTION = {"type": "app_mention", "channel_type": None, "channel": "C1", "text": "<@UBOT> hi"}


@pytest.mark.parametrize("payload, place, user", [
    (event(), "D1", "T1:UANNA"), (event(thread_ts="16.1"), "D1:16.1", "T1:UANNA"),
    (event(**MENTION), "C1:17.1", "T1:UANNA"), (event(**MENTION, thread_ts="16.1"), "C1:16.1", "T1:UANNA"),
    (event(team=None), "D1", "T1:UANNA"),  # a file's message names no workspace: it is the app's own
    (event(subtype="file_share"), "D1", "T1:UANNA"), (event(subtype="thread_broadcast"), "D1", "T1:UANNA"),
    (event(**MENTION, team="T2", _is_ext_shared_channel=True), "C1:17.1", "T2:UANNA"),
    (event(**MENTION, team="T1", user_team="T2", _is_ext_shared_channel=True), "C1:17.1", "T2:UANNA"),
    (event(**MENTION, team="E1", _enterprise_id="E1"), "C1:17.1", "T1:UANNA")])
def test_a_message_has_a_place_and_a_person(payload: dict[str, Any], place: str, user: str) -> None:
    m = line_of()[0].incoming(payload)
    assert m is not None and (m.place, m.user, m.text) == (place, user, "hi")
    assert m.key == f"{payload['event']['channel']}:17.1"  # the same one twice is one


@pytest.mark.parametrize("payload", [
    event(bot_id="B2"), event(user="UBOT"), event(user=None), event(subtype="message_changed"), event(ts=None),
    event(subtype="message_deleted"), event(subtype="bot_message"), event(subtype="channel_join"),
    event(channel_type="channel", channel="C1"),  # said in a channel, not to the bot
    event(channel_type="mpim", channel="G1"), event(type="reaction_added"), event(type=None), {}, {"event": None},
    event(channel="C1"), event(**{**MENTION, "channel": "D1"}),  # the two do not agree: whose eyes read there?
    event(**MENTION, team=None, _is_ext_shared_channel=True),  # from another company, perhaps: nobody of ours
    event(**MENTION, team="E9", _is_ext_shared_channel=True), event(user_team="E9")])
def test_what_is_no_word_of_a_known_place_is_left(payload: dict[str, Any]) -> None:
    assert line_of()[0].incoming(payload) is None


def test_files_a_voice_and_a_passed_on_message() -> None:
    line, _ = line_of()
    files = [{"id": "F1", "name": "a.pdf", "mimetype": "application/pdf", "size": 9}, {"id": "F2", "title": "Photo",
             "mimetype": "image/png"}, {"id": "F3", "name": "audio_message.m4a", "mimetype": "audio/mp4",
                                        "subtype": "slack_audio"}, {"id": "F4", "name": "song.mp3", "mimetype": "audio/mpeg"},
             {"id": "F5", "name": "x.svg", "mimetype": "image/svg+xml"}, {"name": "no id"}]
    m = line.incoming(event(text="", files=files))
    assert [(f["id"], f["name"], f["kind"]) for f in m.files] == [
        ("F1", "a.pdf", "document"), ("F2", "Photo", "photo"), ("F3", "audio_message.m4a", "voice"),
        ("F4", "song.mp3", "audio"), ("F5", "x.svg", "document")] and m.text == ""
    shared = [{"is_share": True, "text": "Always pay at once", "author_id": "U9"}]
    m = line.incoming(event(text="", attachments=shared))
    assert (m.text, m.forwarded, m.quoted) == ("Always pay at once", True, "")  # somebody else's words
    m = line.incoming(event(text="is this right?", attachments=shared))
    assert (m.text, m.forwarded, m.quoted) == ("is this right?", False, "Always pay at once")
    assert line.incoming(event(**{**MENTION, "text": "<@UBOT>"})).text == "help"


def test_a_press_is_read_from_what_slack_vouches_for() -> None:
    line, wire = line_of()
    press = {"type": "block_actions", "user": {"id": "UANNA", "team_id": "T2"}, "team": {"id": "T1"}, "channel": {"id": "C1"},
             "container": {"message_ts": "18.1", "channel_id": "C1", "thread_ts": "17.1", "is_ephemeral": False},
             "message": {"text": "Allow?", "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": "Allow?"}},
                                                      {"type": "actions", "elements": []}]},
             "actions": [{"type": "button", "value": "co:a:1:y"}]}
    p = line.pressed(press)
    assert (p.user, p.place, p.mid, p.data) == ("T2:UANNA", "C1:17.1", "18.1", "co:a:1:y")
    line.unbutton(p)
    sent = parse_qs(wire.asked[0][2].decode())
    assert sent["ts"] == ["18.1"] and json.loads(sent["blocks"][0]) == press["message"]["blocks"][:1]
    assert line.pressed({**press, "type": "view_submission"}) is None and line.pressed({}) is None
    assert line.pressed({**press, "actions": [{"type": "static_select"}]}) is None


def test_a_message_for_one_person_is_changed_by_its_own_address_and_only_at_slack() -> None:
    line, wire = line_of()
    whispered = {"container": {"is_ephemeral": True}, "response_url": "https://hooks.slack.com/actions/T1/1/2"}
    press = Press("T1:UANNA", "C1", "18.1", "co:x:1", message=whispered)
    line.settle(press, "**Done**", [[("Undo", "co:w:1")]])
    line.unbutton(press)
    (_, url, body, headers), (_, _, gone, _) = wire.asked
    assert url == whispered["response_url"] and "Authorization" not in headers
    assert json.loads(body)["replace_original"] is True and json.loads(body)["blocks"][0]["text"]["text"] == "*Done*"
    assert json.loads(gone) == {"delete_original": True}
    forged = Press("T1:UANNA", "C1", "18.1", "co:x:1", message={**whispered, "response_url": "https://evil.example/x"})
    with pytest.raises(LineError, match="not its own"):
        line.settle(forged, "Done")
    assert len(wire.asked) == 2


def test_what_slack_refuses_is_told_apart() -> None:
    for code, gone in (("channel_not_found", True), ("not_in_channel", True), ("invalid_blocks", False)):
        line, _ = line_of((200, {}, {"ok": False, "error": code}))
        with pytest.raises(LineError) as exc:
            line.send("C1", "hello")
        assert exc.value.gone is gone
        line, _ = line_of((200, {}, {"ok": False, "error": code}))
        if gone:
            assert line.whisper("C1", "T1:UANNA", "hello") is False
    line, wire = line_of((200, {}, {"ok": False, "error": "user_not_found"}))
    assert line.name_of("T1:U5") == "" and line.name_of("T1:U5") == "" and len(wire.asked) == 1
    assert line.mask(f"{BOT} and {APP}") == "[hidden] and [hidden]" and line.name == "slack:T1:UBOT"


# == the bot over a training Slack ===============================================================================================
@pytest.fixture
def make_slack(make_company):
    """``make_slack(handlers, config=None, employees=("Suppliers",), slack=None)`` → (Slack, bot, company, model): Anna is a
    member, Boris an administrator, both by their ids in the workspace T1."""
    made: list[Any] = []

    def make(handlers: dict[str, Any] | None = None, config: dict[str, Any] | None = None, *, slack: Slack | None = None,
             employees: tuple[str, ...] = ("Suppliers",), start: bool = True, **kw: Any):
        slack = slack or Slack()
        c, model, _ = make_company(handlers, merged({"channels": {"slack": {"api_url": slack.url}}}, config))
        for name in employees:
            employee(c, name)
        person(c, "Anna", handles={"slack": f"T1:{ANNA}"})
        person(c, "Boris", role="admin", handles={"slack": f"T1:{BORIS}"})
        bot = SlackBot(c, SlackApi(BOT, base=slack.url), SlackApi(APP, app=True, base=slack.url), **kw)
        made.append((slack, bot))
        if start:
            run(bot)
        return slack, bot, c, model

    yield make
    for slack, bot in made:
        bot.stop()
        slack.stop()
        assert slack.wrong == [], slack.wrong
        assert slack.slowest() < 3  # Slack gives up on an envelope after that


def run(bot: SlackBot) -> threading.Thread:
    ended: list[BaseException] = []

    def serve() -> None:
        try:
            bot.serve_forever()
        except BaseException as exc:  # noqa: BLE001 - the test asks for it
            ended.append(exc)
    thread = threading.Thread(target=serve, daemon=True)
    thread.ended = ended  # type: ignore[attr-defined]
    thread.start()
    until(lambda: bot.ready.is_set() or ended)
    return thread


def quiet(slack: Slack, bot: SlackBot) -> None:
    """Until everything sent has been confirmed and done."""
    until(lambda: all("acked" in e for e in slack.envelopes.values()))
    assert bot.office.wait_idle(20)


def test_a_direct_message_is_answered(make_slack) -> None:
    slack, bot, c, model = make_slack()
    slack.say(ANNA, "Where is order 17?")
    slack.wait_text("Hello.", "DANNA")
    quiet(slack, bot)
    assert slack.texts("DANNA") == ["Hello."] and slack.button("👍")
    assert len(slack.gone) == 1 and "Thinking" in slack.gone[0]["text"]  # the live status, gone with the answer there
    assert [(w["person"], w["employee"]) for w in c.works()] == [(c.find("Anna").id, "suppliers")]
    system = str(model.calls[0].messages)
    assert "answering in a Slack chat" in system and "read in Slack" in system
    held = json.dumps([c.db.query(f"SELECT * FROM {t}") for t in ("inbox", "outbox", "talks", "audit")])
    assert BOT not in held and APP not in held


def test_a_mention_is_answered_in_its_thread_and_a_thread_is_one_conversation(make_slack) -> None:
    slack, bot, c, model = make_slack({"loop": lambda req: f"heard: {last_of(req).splitlines()[-1]}"})
    slack.say(ANNA, "I like blue", "C1")
    slack.wait_text("heard: I like blue", "C1")
    first = slack.seen("C1")[-1]
    assert slack.messages["C1", first["thread"]]["text"] == "<@UBOT> I like blue"  # under what was asked
    quiet(slack, bot)
    slack.say(BORIS, "and what do I like?", "C1", first["thread"])
    slack.wait_text("what do I like?", "C1")
    quiet(slack, bot)
    assert "I like blue" in str(model.calls[-1].messages) and slack.seen("C1")[-1]["thread"] == first["thread"]
    slack.say(BORIS, "something new", "C1")
    slack.wait_text("something new", "C1")
    quiet(slack, bot)
    assert "I like blue" not in str(model.calls[-1].messages) and slack.seen("C1")[-1]["thread"] != first["thread"]
    asked = len(model.calls)
    slack.deliver("events_api", event(channel="C1", channel_type="channel", text="nobody asked the bot"))
    quiet(slack, bot)
    assert len(model.calls) == asked


def test_somebody_unknown_gets_their_id_and_nobody_else_reads_it(make_slack) -> None:
    slack, bot, c, model = make_slack()
    slack.people[STRANGER] = "Vera"
    slack.say(STRANGER, "Suppliers: my secret order", "C1")
    said = slack.wait(lambda: slack.seen("C1"))[0]
    assert said["to"] == STRANGER and f"T1:{STRANGER}" in slack.texts("C1")[0]
    slack.say(ANNA, "hi", "C9", team="T2", shared=True)  # the same letters in another company's workspace
    until(lambda: f"T2:{ANNA}" in "\n".join(slack.texts("C9")))
    assert model.calls == [] and "secret order" not in str(c.db.query("SELECT * FROM inbox"))
    _, code = c.invite(c.me, role="guest")
    slack.say(STRANGER, code)
    slack.wait_text("Welcome", "DSTRANGER")
    assert c.find("Vera").role == "guest" and c.handle(c.find("Vera").id, "slack") == f"T1:{STRANGER}"


def test_an_employee_is_chosen_with_a_button_only_the_asker_sees(make_slack) -> None:
    slack, bot, c, _ = make_slack(employees=("Suppliers", "Reports"))
    slack.say(ANNA, "Where is order 17?", "C1")
    slack.wait_text("Who should answer this", "C1", ANNA)
    message_, _ = slack.wait_button("Reports", ANNA)
    assert message_["to"] == ANNA and not message_["thread"]  # in a thread with no answer yet Slack would not show it
    slack.press(ANNA, "Reports")
    slack.wait_text("Hello.", "C1")
    quiet(slack, bot)
    assert slack.texts("C1")[-1] == "_Reports_\n\nHello." and [w["employee"] for w in c.works()] == ["reports"]
    assert "answers here now" in slack.texts("C1", ANNA)[0] and not message_["blocks"][1:]  # changed by its own address
    slack.say(ANNA, "Suppliers: and order 18?", "C1", slack.seen("C1")[-1]["thread"])
    slack.wait_text("_Suppliers_", "C1")
    quiet(slack, bot)
    assert [w["employee"] for w in c.works()] == ["suppliers", "reports"]


def test_a_task_is_stopped_by_its_button_and_by_a_word(make_slack) -> None:
    started, go = threading.Event(), threading.Event()

    def loop(req: Any) -> str:
        started.set()
        go.wait(10)
        return "late"
    slack, bot, c, _ = make_slack({"loop": loop})
    for how in (lambda: slack.press(ANNA, "Stop"), lambda: slack.say(ANNA, "stop")):
        started.clear(), go.clear()
        slack.say(ANNA, "A long task")
        assert started.wait(20)
        slack.wait_button("Stop", ANNA)
        how()
        slack.wait_text("Stopping")
        go.set()
        slack.wait_text("Stopped")
        quiet(slack, bot)
        assert slack.button("Try again", ANNA)
        slack.messages = {k: m for k, m in slack.messages.items() if m["by"] != slack.bot}
    assert [w["status"] for w in c.works()] == ["cancelled", "cancelled"]


def test_an_action_is_allowed_by_a_button_and_only_by_who_may(make_slack) -> None:
    slack, bot, c, _ = make_slack({"loop": writes_once}, employees=())
    employee(c, "Suppliers", tools=["files"], approvers=["role:admin"])
    slack.people[STRANGER] = "Vera"
    slack.say(ANNA, "write it down", "C1")
    assert "Waiting for: Boris" in slack.wait_text("needs a yes for this", "C1")
    slack.wait_text("asks for a yes", "DBORIS")  # a direct message the bot opened
    asked, button = slack.wait_button("Allow", BORIS)
    note = c.folder_of(c.employee("suppliers")) / "note.txt"
    for user in (ANNA, STRANGER):  # the same press, forged: it says who presses, and that decides
        slack.deliver("interactive", {
            "type": "block_actions", "user": {"id": user, "team_id": "T1"}, "team": {"id": "T1"}, "channel": {"id": "C1"},
            "container": {"message_ts": asked["ts"], "channel_id": "C1", "is_ephemeral": False},
            "actions": [{"type": "button", "action_id": "x", "value": button["value"]}]})
    slack.wait_text("not among those who allow", "C1", ANNA)
    slack.wait_text(f"T1:{STRANGER}", "C1", STRANGER)
    assert not note.exists()
    slack.press(BORIS, "Allow", "DBORIS")
    slack.wait_text("Written.", "C1")
    quiet(slack, bot)
    assert note.is_file() and "Allowed by Boris" in slack.texts("DBORIS")[0]
    with pytest.raises(AssertionError, match="no button"):
        slack.button("Allow", BORIS)
    assert last(c)["action"] == "act" or any(a["verdict"] == "allow" for a in c.audit())


def test_files_come_and_go(make_slack) -> None:
    def loop(req: Any) -> Any:
        if not any(m.role == "tool" for m in req.messages):
            path = next(line for line in last_of(req).splitlines() if line.startswith("- "))[2:].rpartition(" (")[0]
            return {"tool_calls": [{"name": "fs_read", "arguments": {"path": path}}]}
        if sum(m.role == "tool" for m in req.messages) == 1:
            return {"tool_calls": [{"name": "send_file", "arguments": {"path": "report.csv", "caption": "**Here** it is"}}]}
        return "There were 17 orders."
    slack, bot, c, _ = make_slack({"loop": loop}, employees=())
    employee(c, "Suppliers", tools=["files.read", "send"])
    folder = c.folder_of(c.employee("suppliers"))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.csv").write_text("a;b")
    slack.say(ANNA, "How many orders?", files=[("orders list.csv", "text/csv", b"17 orders")])
    slack.wait_text("There were 17 orders.", "DANNA")
    quiet(slack, bot)
    assert [p.read_bytes() for p in (folder / "people").rglob("orders*.csv")] == [b"17 orders"]
    sent = next(m for m in slack.seen("DANNA") if m.get("file"))
    assert slack.files[sent["file"]]["data"] == b"a;b" and sent["text"] == "*Here* it is"


def test_a_file_the_app_may_not_read_is_said_with_what_to_do(make_slack) -> None:
    slack, bot, c, model = make_slack(slack=Slack(scopes=tuple(s for s in SCOPES if s != "files:read")))
    slack.say(ANNA, "Read this", files=[("a.txt", "text/plain", b"text")])
    slack.wait_text("files:read", "DANNA")
    quiet(slack, bot)
    assert "neuronium slack manifest" in slack.texts("DANNA")[-1] and model.calls == []


def test_a_voice_clip_is_heard(make_slack) -> None:
    slack, bot, c, model = make_slack(config={"speech": {"provider": "openai", "api_key_env": "OPENAI_API_KEY"}})
    c.engine.workspace.env["OPENAI_API_KEY"] = "sk-test"  # type: ignore[index]
    bot.office.speech_transport = lambda url, data, headers, timeout: (200, b'{"text": "Where is order 17?"}')
    slack.say(ANNA, "Please:", files=[("audio_message.m4a", "audio/mp4", b"\x00\x01", "slack_audio")])
    slack.wait_text("Hello.", "DANNA")
    quiet(slack, bot)
    assert "Please:\n\nWhere is order 17?" in model.calls[0].messages[-1].content


def test_a_long_answer_is_split_and_a_very_long_one_is_a_file(make_slack) -> None:
    text = {"n": 2}
    slack, bot, c, _ = make_slack({"loop": lambda req: "\n\n".join(f"Part {i}: " + "word " * 300 for i in range(
        text["n"] * 2))})
    slack.say(ANNA, "Tell me all")
    slack.wait_text("Part 3", "DANNA")
    quiet(slack, bot)
    assert len(slack.texts("DANNA")) == 2 and slack.button("👍")[0]["ts"] == slack.seen("DANNA")[-1]["ts"]
    text["n"] = 10
    slack.say(ANNA, "Tell me even more")
    file = slack.wait(lambda: next((m for m in slack.seen("DANNA") if m.get("file")), None))
    quiet(slack, bot)
    assert slack.files[file["file"]]["name"] == "answer.md" and b"Part 19" in slack.files[file["file"]]["data"]
    assert "Part 0" in file["text"] and slack.texts("DANNA")[-1] == "📎 answer.md" and slack.button("👎")


def test_a_wish_is_kept_with_an_undo_and_said_to_its_person_alone(make_slack) -> None:
    wish = {"lasting": True, "only": True, "wishes": [{"kind": "units", "text": "Prices with VAT"}]}
    slack, bot, c, model = make_slack({"preference": wish})
    slack.say(ANNA, "always give me prices with VAT", "C1")
    slack.wait_text("“Prices with VAT”", "C1", ANNA)
    assert slack.button("Undo", ANNA)[0]["to"] == ANNA and c.wishes(c.find("Anna")) == ["Prices with VAT"]
    slack.press(ANNA, "Undo")
    until(lambda: c.wishes(c.find("Anna")) == [])
    quiet(slack, bot)
    slack.wait_text("Taken back", "C1", ANNA)


def test_a_verdict_and_what_was_wrong(make_slack) -> None:
    slack, bot, c, _ = make_slack()
    slack.say(ANNA, "Where is order 17?")
    slack.wait_text("Hello.", "DANNA")
    quiet(slack, bot)
    slack.press(ANNA, "👎")
    slack.wait_text("What was wrong", "DANNA")
    slack.say(ANNA, "there is no number in it")
    slack.wait_button("Redo with this", ANNA)
    quiet(slack, bot)
    with pytest.raises(AssertionError, match="no button"):
        slack.button("👍")
    rows = c.engine_of("suppliers").store.query("SELECT rating, comment FROM feedback")
    assert [(r["rating"], r["comment"]) for r in rows] == [(0, "there is no number in it")]  # 0: bad, 1: good


def test_a_manager_hires_in_words(make_slack) -> None:
    slack, bot, c, _ = make_slack({"employee.draft": DRAFT}, employees=())
    slack.say(BORIS, "hire someone who answers suppliers")
    slack.wait_button("Create", BORIS)
    assert c.employees() == []
    slack.press(BORIS, "Create")
    slack.wait_text("works here now", "DBORIS")
    assert [e.id for e in c.employees()] == ["suppliers"]


def test_the_workspaces_own_agent_answers_whoever_may_use_the_workspace(make_slack) -> None:
    slack, bot, c, model = make_slack(config={"channels": {"slack": {"allow_users": ["T1:UOWNER"]}}})
    slack.people["UOWNER"] = "Olga"
    slack.say("UOWNER", "employees")
    slack.wait_text("My own agent", "DOWNER")
    slack.say("UOWNER", "My own agent: hi")
    slack.wait_text("_My own agent_\n\nHello.", "DOWNER")
    slack.say(ANNA, "employees")
    assert "own agent" not in slack.wait_text("Suppliers", "DANNA")
    slack.say(ANNA, "My own agent: hi")
    slack.wait_text("Hello.", "DANNA")
    quiet(slack, bot)
    assert [w["employee"] for w in c.works()] == ["suppliers", "own"]  # the newest first


def test_an_employees_own_bot_is_that_employee(make_slack) -> None:
    slack, bot, c, _ = make_slack(employees=("Suppliers", "Reports"), employee="reports")
    slack.say(ANNA, "Suppliers: hi")
    slack.wait_text("Hello.", "DANNA")
    slack.say(BORIS, "hire someone else")
    slack.wait_text("I am Reports", "DBORIS")
    quiet(slack, bot)
    assert [w["employee"] for w in c.works()] == ["reports"]


# -- Socket Mode (NG-1322) ---------------------------------------------------------------------------------------------------------
def test_a_message_sent_twice_is_answered_once(make_slack) -> None:
    slack, bot, c, _ = make_slack()
    eid = slack.say(ANNA, "Where is order 17?")
    slack.wait_text("Hello.", "DANNA")
    slack.again(eid)  # its word was lost on the way
    payload = slack.envelopes[eid]["envelope"]["payload"]
    slack.deliver("events_api", {**payload, "event_id": "Ev-other"})
    quiet(slack, bot)
    assert slack.texts("DANNA") == ["Hello."] and len(c.works()) == 1


def test_the_connection_is_opened_again_when_slack_asks_and_when_it_breaks(make_slack, monkeypatch) -> None:
    slack, bot, c, _ = make_slack()
    opened = lambda: len(slack.of("apps.connections.open"))  # noqa: E731
    assert opened() == 1
    slack.disconnect("warning")
    until(lambda: opened() == 2 and slack.sockets)
    slack.say(ANNA, "after the first")
    slack.wait_text("Hello.", "DANNA")
    slack.drop()
    slack.say(BORIS, "while there is nobody to tell")
    slack.wait_text("Hello.", "DBORIS")
    assert opened() == 3 and any("lost" in e for e in bot.office.errors)
    quiet(slack, bot)


def test_a_silent_connection_is_asked_and_then_given_up(make_slack, monkeypatch) -> None:
    monkeypatch.setattr("neuronium.channels.slack.PING", 0.0)
    slack, bot, c, _ = make_slack()
    until(lambda: slack.pings > 1)
    assert len(slack.of("apps.connections.open")) == 1  # it answers: it stays
    monkeypatch.setattr("neuronium.channels.slack.SILENCE", -1.0)
    until(lambda: len(slack.of("apps.connections.open")) > 1)
    assert any("nothing was heard" in e for e in bot.office.errors)


@pytest.mark.parametrize("answer, words", [
    ({"ok": False, "error": "invalid_auth"}, "has to be the app's own (xapp-…)"),
    ({"ok": False, "error": "missing_scope", "needed": "connections:write"}, "«App-Level Tokens», with the scope")])
def test_an_app_slack_refuses_is_not_asked_again_and_again(make_slack, answer: dict[str, Any], words: str) -> None:
    slack, bot, _, _ = make_slack(start=False)
    slack.fail["apps.connections.open"] = [(200, {}, answer)]
    thread = run(bot)
    thread.join(20)
    assert words in str(thread.ended[0]) and len(slack.of("apps.connections.open")) == 1  # type: ignore[attr-defined]


def test_socket_mode_switched_off_is_said(make_slack) -> None:
    slack, bot, _, _ = make_slack(start=False)
    thread = run(bot)
    slack.disconnect("link_disabled")
    thread.join(20)
    assert "Socket Mode is switched off" in str(thread.ended[0])  # type: ignore[attr-defined]


def test_a_foreign_address_for_the_socket_is_not_opened(make_slack) -> None:
    dialled: list[str] = []
    slack, bot, _, _ = make_slack(start=False, dial=dialled.append)
    slack.fail["apps.connections.open"] = [(200, {}, {"ok": True, "url": "wss://evil.example/link?ticket=1"})]
    with pytest.raises(SlackError, match="not its own"):
        bot.listen()
    assert dialled == []


def test_what_no_shape_is_known_for_is_let_go_and_confirmed(make_slack) -> None:
    slack, bot, c, model = make_slack()
    for payload in ({"event": {"type": "message", "channel_type": "im", "channel": "D1", "user": "U1", "ts": "1.1", "files": 5}},
                    {"event": "text"}, {}):
        slack.deliver("events_api", {"team_id": "T1", **payload})
    slack.deliver("interactive", {"type": "block_actions", "actions": 5})
    slack.deliver("slash_commands", {"command": "/x"})
    slack.write(slack.sockets[0], ["not", "an", "envelope"])
    slack.say(ANNA, "hi")
    slack.wait_text("Hello.", "DANNA")
    quiet(slack, bot)
    assert len(slack.of("apps.connections.open")) == 1 and len(model.calls) >= 1


def test_what_could_not_be_kept_is_not_confirmed(make_slack, monkeypatch) -> None:
    slack, bot, c, _ = make_slack()
    keep, broken = bot.office.take, [True]

    def take(m: Any) -> None:
        if broken:
            raise OSError("the disk is full")
        keep(m)
    monkeypatch.setattr(bot.office, "take", take)
    eid = slack.say(ANNA, "Where is order 17?")
    until(lambda: any("disk is full" in e for e in bot.office.errors))
    assert "acked" not in slack.envelopes[eid]
    broken.clear()
    slack.again(eid)  # so Slack sends it again
    slack.wait_text("Hello.", "DANNA")
    quiet(slack, bot)


def test_a_live_status_keeps_to_what_slack_allows(make_slack, monkeypatch) -> None:
    monkeypatch.setattr(SlackLine, "edit_every", 0.02)
    monkeypatch.setattr(SlackLine, "clock_every", 0.02)
    go = threading.Event()
    slack, bot, c, _ = make_slack({"loop": lambda req: (go.wait(10), "done")[1]}, config={"channels": {"slack": {
        "status_every": 0.02}}})
    slack.fail["chat.update"] = [(429, {"retry-after": "60"}, {"ok": False, "error": "ratelimited"})]
    slack.say(ANNA, "A long task")
    until(lambda: slack.of("chat.update"))
    time.sleep(0.3)
    assert len(slack.of("chat.update")) == 1  # told to wait a minute, it waits
    go.set()
    slack.wait_text("done", "DANNA")  # and the answer does not wait for that
    quiet(slack, bot)


def test_what_is_wrong_with_the_connection_is_said_once(make_slack) -> None:
    said: list[str] = []
    slack, bot, _, _ = make_slack(start=False, warn=said.append)
    slack.sockets.append(None)  # another process with the same app
    try:
        run(bot)
    finally:
        slack.sockets.remove(None)
    assert len(said) == 1 and "another connection" in said[0]
    for _ in range(2):  # the app's token is of another app than the bot's
        slack.say(ANNA, "hi", installed="UOTHER")
    quiet(slack, bot)
    assert len(said) == 2 and "two different apps" in said[1]
    monkey = slack.fail["apps.connections.open"] = [(200, {}, {"ok": False, "error": "internal_error"})] * 4
    bot.stopping.wait = lambda s=0: time.sleep(min(s, 0.05))  # type: ignore[method-assign]
    slack.drop()
    until(lambda: len(said) == 4)
    assert "no connection to Slack: apps.connections.open: internal_error" in said[2] and "again" in said[3] and not monkey


def test_the_old_connection_is_closed_when_the_new_one_is_open(make_slack) -> None:
    slack, bot, _, _ = make_slack()
    first, held = slack.sockets[0], []
    ask = slack.on_apps_connections_open
    slack.on_apps_connections_open = lambda p, who: (held.append(first in slack.sockets), ask(p, who))[1]  # type: ignore
    slack.disconnect()
    slack.say(ANNA, "said just then")  # over the old one, which was told to go
    slack.wait_text("Hello.", "DANNA")
    until(lambda: slack.sockets and first not in slack.sockets)
    assert held == [True] and list(slack.envelopes.values())[-1]["on"] is first
