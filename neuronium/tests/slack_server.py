"""A training Slack on 127.0.0.1: the methods of the Web API the channel uses, files, response addresses, and Socket Mode
over a real WebSocket. It is strict where a bot could go wrong with the real one: which token a call has, the scopes, the
limits of blocks, a private message in a thread nobody answered in (Slack does not show it), an envelope that was not
confirmed. Nothing here talks to Slack."""
from __future__ import annotations

import itertools
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qsl, urlsplit

from websocket_server import CLOSE, PING, PONG, TEXT, accept_key, frame, read_frame

BOT, APP = "xoxb-training-bot-token", "xapp-training-app-token"
ALL = ("app_mentions:read", "chat:write", "files:read", "files:write", "im:history", "im:write", "users:read")
NEEDS = {"chat.postMessage": "chat:write", "chat.update": "chat:write", "chat.delete": "chat:write",
         "chat.postEphemeral": "chat:write", "conversations.open": "im:write", "users.info": "users:read",
         "files.info": "files:read", "files.getUploadURLExternal": "files:write",
         "files.completeUploadExternal": "files:write", "auth.test": "", "apps.connections.open": ""}
SIGN_IN = b"<!DOCTYPE html><html><head><title>Sign in | Slack</title></head><body>Sign in to your workspace</body></html>"


class Slack:
    """One workspace, ``T1``, with one app in it or several: ``(the bot's token, the app's, the bot's user id, its name)``."""

    def __init__(self, *, scopes: tuple[str, ...] = ALL,
                 apps: tuple[tuple[str, str, str, str], ...] = ((BOT, APP, "UBOT", "neuronium"),)) -> None:
        self.scopes, self.apps, self.bot = scopes, apps, apps[0][2]
        self.bots = {user: name for _, _, user, name in apps}
        self.lock = threading.RLock()
        self.count = itertools.count(1)
        self.messages: dict[tuple[str, str], dict[str, Any]] = {}  # (channel, ts) → what stands there, people's too
        self.gone: list[dict[str, Any]] = []  # messages the bot took away
        self.calls: list[tuple[str, dict[str, Any], float]] = []
        self.fail: dict[str, list[tuple[int, dict[str, str], dict[str, Any]]]] = {}
        self.wrong: list[str] = []  # what the real one would have refused, and what a bot must never do
        self.files: dict[str, dict[str, Any]] = {}
        self.people = {"UANNA": "Anna", "UBORIS": "Boris"}
        self.envelopes: dict[str, dict[str, Any]] = {}
        self.waiting: list[tuple[str, dict[str, Any]]] = []  # sent when that bot's app connects
        self.tickets: dict[str, str] = {}  # a ticket → whose bot's connection it opens
        self.sockets: list[Any] = []
        self.pings = 0
        slack = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802 - the http.server API
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path, token = urlsplit(self.path).path, (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                if path.startswith("/api/"):
                    params = {k: slack.read(v) for k, v in parse_qsl(body.decode(), keep_blank_values=True)}
                    status, headers, data = slack.api(path[5:], params, token)
                    return self.reply(status, json.dumps(data).encode(), {"Content-Type": "application/json", **headers})
                if token:
                    slack.wrong.append(f"a token was sent to {path}")
                if path.startswith("/upload/") and path[8:] in slack.files:
                    slack.files[path[8:]]["data"] = body
                    return self.reply(200, f"OK - {len(body)}".encode())
                if path.startswith("/actions/"):
                    return self.reply(200 if slack.respond(path[9:], json.loads(body)) else 404, b"ok")
                self.reply(404, b"")

            def do_GET(self) -> None:  # noqa: N802
                url = urlsplit(self.path)
                if url.path == "/link/":
                    return self.socket(dict(parse_qsl(url.query)).get("ticket", ""))
                file = slack.files.get(url.path.split("/")[2] if url.path.startswith("/files/") else "")
                if file is None:
                    return self.reply(404, b"")
                known = "files:read" in slack.scopes and self.headers.get("Authorization") in [
                    f"Bearer {a[0]}" for a in slack.apps]
                self.reply(200, file["data"] if known else SIGN_IN,
                           {"Content-Type": file["mimetype"] if known else "text/html; charset=utf-8"})

            def reply(self, status: int, raw: bytes, headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                for k, v in {"Content-Length": str(len(raw)), **(headers or {})}.items():
                    self.send_header(k, v)
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:  # the bot was stopped while it waited
                    pass

            def socket(self, ticket: str) -> None:
                with slack.lock:
                    self.who = slack.tickets.pop(ticket, "")
                if not self.who:
                    return self.reply(403, b"")
                self.send_response(101)
                for k, v in (("Upgrade", "websocket"), ("Connection", "Upgrade"),
                             ("Sec-WebSocket-Accept", accept_key(self.headers["Sec-WebSocket-Key"]))):
                    self.send_header(k, v)
                self.end_headers()
                self.close_connection = True
                slack.serve(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.root = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.url = f"{self.root}/api"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def read(value: str) -> Any:
        """Lists and flags come as JSON; anything else is a string."""
        return json.loads(value) if value[:1] in "[{" and value[-1:] in "]}" else {"true": True, "false": False}.get(
            value, value)

    def stop(self) -> None:
        self.drop()
        self.server.shutdown()
        self.server.server_close()

    # -- the Web API -------------------------------------------------------------------------------------------------------
    def api(self, method: str, p: dict[str, Any], token: str) -> tuple[int, dict[str, str], dict[str, Any]]:
        with self.lock:
            self.calls.append((method, p, time.monotonic()))
            scripted = self.fail.get(method)
            if scripted:
                return scripted.pop(0)
            who = next((a[2] for a in self.apps if token == a[method == "apps.connections.open"]), "")
            if not who:
                return 200, {}, {"ok": False, "error": "invalid_auth" if token else "not_authed"}
            if method not in NEEDS:
                return 200, {}, {"ok": False, "error": "unknown_method"}
            if NEEDS[method] and NEEDS[method] not in self.scopes:
                return 200, {}, {"ok": False, "error": "missing_scope", "needed": NEEDS[method],
                                 "provided": ",".join(self.scopes)}
            out = getattr(self, "on_" + method.replace(".", "_"))(p, who)
            if isinstance(out, str):
                self.wrong.append(f"{method}: {out}")
                return 200, {}, {"ok": False, "error": out.partition(" ")[0], "response_metadata": {"messages": [out]}}
            return 200, {"x-oauth-scopes": ",".join(self.scopes)}, {"ok": True, **out}

    def on_auth_test(self, _p: dict[str, Any], who: str) -> dict[str, Any]:
        return {"url": "https://acme.slack.com/", "team": "Acme", "user": self.bots[who], "team_id": "T1", "user_id": who,
                "bot_id": "B1", "is_enterprise_install": False}

    def on_apps_connections_open(self, _p: dict[str, Any], who: str) -> dict[str, Any]:
        ticket = f"ticket-{next(self.count)}"
        self.tickets[ticket] = who
        return {"url": f"{self.root.replace('http', 'ws')}/link/?ticket={ticket}&app_id=A1"}

    def on_conversations_open(self, p: dict[str, Any], who: str) -> dict[str, Any] | str:
        return {"channel": {"id": self.home(p["users"], who)}} if p.get("users") in self.people else "user_not_found"

    def on_users_info(self, p: dict[str, Any], _who: str) -> dict[str, Any] | str:
        name = self.people.get(p["user"])
        return {"user": {"id": p["user"], "name": name.lower(), "real_name": f"{name} Real",
                         "profile": {"display_name": name, "real_name": f"{name} Real"}}} if name else "user_not_found"

    def on_chat_postMessage(self, p: dict[str, Any], who: str) -> dict[str, Any] | str:  # noqa: N802
        bad = self.check(p)
        if bad:
            return bad
        if p.get("unfurl_links") is not False or p.get("unfurl_media") is not False:
            self.wrong.append("a message whose links Slack opens for a preview")
        return {"ts": self.put(p["channel"], p, by=who)["ts"], "channel": p["channel"]}

    def on_chat_update(self, p: dict[str, Any], who: str) -> dict[str, Any] | str:
        m = self.messages.get((p["channel"], str(p["ts"])))
        if m is None or m["by"] != who or m.get("to"):
            return "message_not_found"
        bad = self.check(p, new=False)
        if bad:
            return bad
        m.update(text=p["text"], blocks=p.get("blocks") or [], edits=m.get("edits", 0) + 1)
        return {"ts": m["ts"], "channel": m["channel"]}

    def on_chat_delete(self, p: dict[str, Any], who: str) -> dict[str, Any] | str:
        m = self.messages.get((p["channel"], str(p["ts"])))
        if m is None or m["by"] != who or m.get("to"):
            return "message_not_found"
        self.gone.append(self.messages.pop((p["channel"], str(p["ts"]))))
        return {"ts": m["ts"]}

    def on_chat_postEphemeral(self, p: dict[str, Any], who: str) -> dict[str, Any] | str:  # noqa: N802
        bad = self.check(p)
        if bad:
            return bad
        thread = str(p.get("thread_ts") or "")
        if thread and not any(m["thread"] == thread and m["channel"] == p["channel"] for m in self.messages.values()):
            self.wrong.append("a private message in a thread nobody has answered in: Slack does not show it")
        return {"message_ts": self.put(p["channel"], p, by=who, to=p["user"])["ts"]}

    def check(self, p: dict[str, Any], *, new: bool = True) -> str:
        """What Slack looks at in a message."""
        if new and p["channel"][0] not in "CDG":
            return "channel_not_found"
        if new and p.get("thread_ts") and (p["channel"], str(p["thread_ts"])) not in self.messages:
            return "thread_not_found"
        blocks, ids = p.get("blocks") or [], []
        if not p.get("text") or not blocks:
            return "no_text"
        if len(blocks) > 50 or len(p["text"]) > 40000:
            return "msg_too_long"
        for b in blocks:
            if b["type"] == "section":
                if not 0 < len(b["text"]["text"]) <= 3000 or b["text"]["type"] != "mrkdwn":
                    return "invalid_blocks a section's text"
                if new and b["text"].get("verbatim") is not True:
                    self.wrong.append("a text in which Slack looks for names to call")
            elif b["type"] == "actions":
                if not 0 < len(b["elements"]) <= 25:
                    return "invalid_blocks a row of buttons"
                for e in b["elements"]:
                    ids.append(e["action_id"])
                    if e["type"] != "button" or not 0 < len(e["text"]["text"]) <= 75 or len(e["value"]) > 2000:
                        return "invalid_blocks a button"
            else:
                return "invalid_blocks a kind of block"
        return "invalid_blocks two buttons of one name" if len(ids) != len(set(ids)) else ""

    def on_files_info(self, p: dict[str, Any], _who: str) -> dict[str, Any] | str:
        f = self.files.get(p["file"])
        return {"file": {**{k: v for k, v in f.items() if k != "data"}, "size": len(f["data"])}} if f else "file_not_found"

    def on_files_getUploadURLExternal(self, p: dict[str, Any], _who: str) -> dict[str, Any]:  # noqa: N802
        fid = f"F{next(self.count)}"
        self.files[fid] = {"id": fid, "name": p["filename"], "length": int(p["length"]), "data": b"",
                           "mimetype": "application/octet-stream"}
        return {"upload_url": f"{self.root}/upload/{fid}", "file_id": fid}

    def on_files_completeUploadExternal(self, p: dict[str, Any], who: str) -> dict[str, Any] | str:  # noqa: N802
        for f in p["files"]:
            file = self.files[f["id"]]
            if len(file["data"]) != file["length"]:
                return "file_upload_size_restricted"
            self.put(p["channel_id"], {"text": p.get("initial_comment") or "", "thread_ts": p.get("thread_ts")},
                     by=who, file=f["id"])
        return {"files": p["files"]}

    def put(self, channel: str, p: dict[str, Any], **more: Any) -> dict[str, Any]:
        with self.lock:
            ts = f"17000000{next(self.count):02d}.000100"
            m = {"channel": channel, "ts": ts, "thread": str(p.get("thread_ts") or ""), "text": p.get("text") or "",
                 "blocks": p.get("blocks") or [], **more}
            self.messages[channel, ts] = m
            return m

    def respond(self, ref: str, body: dict[str, Any]) -> bool:
        """What was sent to a response address, for the message it belongs to."""
        channel, _, ts = ref.partition("/")
        with self.lock:
            m = self.messages.get((channel, ts))
            if m is None:
                return False
            if body.get("delete_original"):
                self.gone.append(self.messages.pop((channel, ts)))
            elif body.get("replace_original"):
                bad = self.check(body, new=False)
                if bad:
                    self.wrong.append(f"response: {bad}")
                m.update(text=body["text"], blocks=body.get("blocks") or [], edits=m.get("edits", 0) + 1)
            return True

    # -- Socket Mode ---------------------------------------------------------------------------------------------------------
    def serve(self, handler: Any) -> None:
        with self.lock:
            handler.out = threading.Lock()
            self.sockets.append(handler)  # the newest of an app's is the one that is told
            first = [e for who, e in self.waiting if who == handler.who]
            self.waiting = [(who, e) for who, e in self.waiting if who != handler.who]
        self.write(handler, {"type": "hello", "num_connections": len(self.sockets), "connection_info": {"app_id": "A1"},
                             "debug_info": {"host": "applink-1", "approximate_connection_time": 18060}})
        for envelope in first:
            self.write(handler, envelope)
        try:
            while True:
                _last, kind, data, _mask = read_frame(handler.rfile.read)
                if kind == TEXT:
                    with self.lock:
                        self.envelopes[json.loads(data)["envelope_id"]].setdefault("acked", time.monotonic())
                elif kind == PING:
                    self.pings += 1
                    with handler.out:
                        handler.wfile.write(frame(PONG, data))
                elif kind == CLOSE:
                    return
        except (EOFError, OSError, ValueError):
            return
        finally:
            with self.lock:
                if handler in self.sockets:
                    self.sockets.remove(handler)
                lost = [e["envelope"] for e in self.envelopes.values() if e.get("on") is handler and "acked" not in e]
            for envelope in lost:  # what was not confirmed goes to another connection
                self.send({**envelope, "retry_attempt": 1, "retry_reason": "timeout"}, handler.who)

    def write(self, handler: Any, data: Any) -> None:
        if isinstance(data, dict) and data.get("envelope_id") in self.envelopes:
            self.envelopes[data["envelope_id"]]["on"] = handler
        try:
            with handler.out:
                handler.wfile.write(frame(TEXT, json.dumps(data)))
                handler.wfile.flush()
        except (OSError, ValueError):
            pass

    def deliver(self, kind: str, payload: dict[str, Any], to: str = "") -> str:
        """An envelope to the app of a bot (the first one's by default), or to the connection it will open; its id."""
        with self.lock:
            eid = f"envelope-{next(self.count)}"
            envelope = {"envelope_id": eid, "type": kind, "payload": payload, "accepts_response_payload": False}
            self.envelopes[eid] = {"envelope": envelope, "sent": time.monotonic()}
        self.send(envelope, to or self.bot)
        return eid

    def send(self, envelope: dict[str, Any], who: str) -> None:
        with self.lock:
            handler = next((s for s in reversed(self.sockets) if s is not None and s.who == who), None)
            if handler is None:
                self.waiting.append((who, envelope))
        if handler is not None:
            self.write(handler, envelope)

    def again(self, eid: str) -> None:
        """The same envelope once more, as Slack does when it was not confirmed in time."""
        self.write(self.sockets[-1], {**self.envelopes[eid]["envelope"], "retry_attempt": 1, "retry_reason": "timeout"})

    def disconnect(self, reason: str = "refresh_requested") -> None:
        for handler in list(self.sockets):
            self.write(handler, {"type": "disconnect", "reason": reason, "debug_info": {"host": "applink-1"}})

    def drop(self) -> None:
        """The connections break without a word."""
        import socket as sockets

        with self.lock:
            open_, self.sockets = self.sockets, []
        for handler in open_:
            try:
                handler.connection.shutdown(sockets.SHUT_RDWR)
            except OSError:
                pass

    # -- people ------------------------------------------------------------------------------------------------------------------
    def home(self, user: str, bot: str = "") -> str:
        """The direct messages of a person with a bot."""
        return f"D{user[1:]}{'' if bot in ('', self.bot) else bot[1:]}"

    def say(self, user: str, text: str, channel: str = "", thread: str = "", *, files: Any = (), team: str = "T1",
            shared: bool = False, to: str = "", installed: str = "", **event: Any) -> str:
        """Somebody writes: to a bot alone (the first one's by default), or its name in a channel. Returns the envelope's
        id. ``installed``: the bot Slack says the event is for, when it is not ``to``."""
        direct = not channel
        to = to or self.bot
        channel = channel or self.home(user, to)
        said = text if direct else f"<@{to}> {text}"
        ts = self.put(channel, {"text": said, "thread_ts": thread}, by=user)["ts"]
        kept = []
        for name, kind, data, *subtype in files:
            fid = f"F{next(self.count)}"
            file = {"id": fid, "name": name, "mimetype": kind, **({"subtype": subtype[0]} if subtype else {})}
            self.files[fid] = {**file, "data": data, "url_private_download": f"{self.root}/files/{fid}/{name}"}
            kept.append({**file, "size": len(data)})
        body = {"type": "message" if direct else "app_mention", "channel": channel, "user": user, "text": said, "ts": ts,
                "event_ts": ts, "team": team, **({"channel_type": "im"} if direct else {}),
                **({"thread_ts": thread} if thread else {}), **({"files": kept, "subtype": "file_share"} if kept else {}),
                **event}
        return self.deliver("events_api", {
            "type": "event_callback", "token": "old", "team_id": "T1", "api_app_id": "A1", "event_id": f"Ev{ts}",
            "is_ext_shared_channel": shared, "authorizations": [{"team_id": "T1", "user_id": installed or to, "is_bot": True}],
            "event": {k: v for k, v in body.items() if v is not None}}, to)

    def press(self, user: str, label: str, channel: str = "", *, team: str = "T1", value: str = "") -> str:
        """Presses the newest button with ``label`` that this person sees; ``value``: what it carries instead (forged)."""
        m, button = self.wait_button(label, user, channel)
        thread, hidden = {"thread_ts": m["thread"]} if m["thread"] else {}, bool(m.get("to"))
        payload = {"type": "block_actions", "user": {"id": user, "username": user.lower(), "team_id": team},
                   "team": {"id": "T1", "domain": "acme"}, "channel": {"id": m["channel"]}, "api_app_id": "A1",
                   "container": {"type": "message", "message_ts": m["ts"], "channel_id": m["channel"],
                                 "is_ephemeral": hidden, **thread},
                   "response_url": f"{self.root}/actions/{m['channel']}/{m['ts']}",
                   "actions": [{"type": "button", "action_id": button["action_id"], "block_id": "b1",
                                "text": button["text"], "value": value or button["value"], "action_ts": "1.1"}]}
        if not hidden:
            payload["message"] = {"ts": m["ts"], "text": m["text"], "blocks": m["blocks"], "user": m["by"], **thread}
        return self.deliver("interactive", payload, m["by"])

    def button(self, label: str, user: str = "", channel: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
        for m in reversed(self.seen(channel, user)):
            for b in m["blocks"]:
                for e in b.get("elements") or []:
                    if label in e["text"]["text"]:
                        return m, e
        raise AssertionError(f"no button {label!r} in {self.texts(channel, user)}")

    def wait_button(self, label: str, user: str = "", channel: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
        def there() -> Any:
            try:
                return self.button(label, user, channel)
            except AssertionError:
                return None
        return self.wait(there)

    # -- what stands there ----------------------------------------------------------------------------------------------------------
    def seen(self, channel: str = "", user: str = "") -> list[dict[str, Any]]:
        """The bots' messages; with ``user``, those this person sees."""
        with self.lock:
            homes = {self.home(user, bot) for bot in self.bots} if user else set()
            return [m for (c, _), m in self.messages.items() if m["by"] in self.bots and channel in ("", c)
                    and (not user or ((not m.get("to") or m["to"] == user) and (c[0] != "D" or c in homes)))]

    def texts(self, channel: str = "", user: str = "") -> list[str]:
        return ["\n".join(b["text"]["text"] for b in m["blocks"] if b["type"] == "section") or m["text"]
                for m in self.seen(channel, user)]

    def of(self, method: str) -> list[dict[str, Any]]:
        with self.lock:
            return [p for name, p, _at in self.calls if name == method]

    def wait(self, what: Callable[[], Any], timeout: float = 20.0) -> Any:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            found = what()
            if found:
                return found
            time.sleep(0.01)
        raise AssertionError(f"it did not happen; there is: {self.texts()}, wrong: {self.wrong}")

    def wait_text(self, words: str, channel: str = "", user: str = "", timeout: float = 20.0) -> str:
        return self.wait(lambda: next((t for t in reversed(self.texts(channel, user)) if words in t), ""), timeout)

    def slowest(self) -> float:
        """The longest an envelope waited for its word (Slack gives up on one after three seconds)."""
        with self.lock:
            return max([e.get("acked", time.monotonic()) - e["sent"] for e in self.envelopes.values()] or [0.0])
