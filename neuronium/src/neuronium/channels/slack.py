"""The company's AI employees in Slack (``neuronium slack run``; NG-1321…1330; docs/COMPANY.md): the same conversation as in
Telegram (``office.Office``), over what Slack has for it.

Messages and presses come over Socket Mode: Slack's own WebSocket, opened from here, so a developer's computer needs no
public address. The bot is written to in a direct message, or by its name in a channel, where the answer goes into the
thread and the thread is one conversation. Every envelope is confirmed as soon as what it brought is kept, and what comes
twice is told by its channel and time.

``SlackApi`` is the Web API with one token, which goes to Slack's own hosts and nowhere else; ``SlackLine`` is what the
office needs of Slack; ``SlackBot`` is one app: its connection and its office. What Slack sends says who wrote (a workspace
and a user id): it came over a connection Slack opened for this app alone, so it is taken as Slack vouches for it. Standard
library only.
"""
from __future__ import annotations

import contextlib
import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator
from urllib.parse import quote, urlencode, urljoin, urlsplit

from ..company.staff import make_id
from ..util import clip
from .common import HIDDEN, split, tables
from .line import Incoming, Line, LineError, Press, Rows
from .office import Office
from .websocket import SocketError, WebSocket, connect, this_computer

if TYPE_CHECKING:  # pragma: no cover
    from ..company import Company

API = "https://slack.com/api"
HOSTS = ("slack.com", "slack-gov.com")  # Slack's own, with everything under them: a token goes nowhere else
SCOPES = ("app_mentions:read", "chat:write", "files:read", "files:write", "im:history", "im:write", "users:read")
EVENTS = ("app_mention", "message.im")
SAID = (None, "", "file_share", "thread_broadcast")  # kinds of messages a person has written; any other is about one
SECTION = 2990  # characters of a block of text (Slack takes 3000)
LABEL, VALUE = 75, 2000  # characters on a button, and in what it carries
TAKES, GIVES = 20 * 1024 * 1024, 50 * 1024 * 1024  # bytes of a file from a person, and to one
REMEMBERED = 2000  # people and threads known at once
PING, SILENCE = 10.0, 40.0  # seconds without a word before Slack is asked for one, and before the line counts as dead
PATIENCE = 60.0  # the longest wait Slack may ask for that is waited out
REFUSED = {"invalid_auth", "not_authed", "account_inactive", "token_revoked", "token_expired", "not_allowed_token_type",
           "org_login_required", "invalid_app_id", "app_not_found", "forbidden_team"}
GONE = {"channel_not_found", "not_in_channel", "user_not_in_channel", "is_archived", "user_not_found", "user_disabled",
        "cannot_dm_bot", "messages_tab_disabled", "restricted_action", "user_not_visible", "thread_not_found"}

# (method, url, body, headers, seconds, the most bytes to read) → (status, headers by names in lower case, body)
Transport = Callable[[str, str, "bytes | None", "dict[str, str]", float, int], "tuple[int, dict[str, str], bytes]"]


class SlackError(Exception):
    """``code``: Slack's own word for what was wrong; ``wait``: the seconds it asked to be left alone."""

    def __init__(self, message: str, code: str = "", wait: float = 0.0) -> None:
        super().__init__(message)
        self.code, self.wait = code, wait


# == the Web API ==================================================================================================

class _Stay(urllib.request.HTTPRedirectHandler):
    """A redirect is an answer like any other: where it points is looked at before anything goes there."""

    def redirect_request(self, *_a: Any, **_kw: Any) -> None:
        return None


def urllib_transport(method: str, url: str, data: bytes | None, headers: dict[str, str], timeout: float, limit: int
                     ) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.build_opener(_Stay).open(req, timeout=timeout) as resp:  # noqa: S310 - see SlackApi.ours
            raw = resp.read(limit + 1)
            if len(raw) <= limit and len(raw) < int(resp.headers.get("Content-Length") or 0):
                raise ConnectionError("the connection ended in the middle of the answer")
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, raw
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read(limit + 1)


class SlackApi:
    """Slack's Web API with one token: the bot's (``xoxb-…``) or, with ``app``, the app's own (``xapp-…``), which opens the
    connection and does nothing else. When Slack asks to be left alone, no call of that method goes out before the time is
    over: a patient one waits, any other says so and is given up."""

    def __init__(self, token: str, *, app: bool = False, base: str = API, transport: Transport | None = None,
                 sleep: Callable[[float], Any] = time.sleep, retries: int = 3) -> None:
        self.token, self.app, self.base = token, app, (base or API).rstrip("/")
        self.transport, self.sleep, self.retries = transport or urllib_transport, sleep, retries
        self.rest: dict[str, float] = {}  # a method → when Slack takes it again
        self.scopes: set[str] | None = None  # what the token may do, once Slack has said it
        if not token or token.startswith("xox" if app else "xapp-"):
            raise SlackError(f"{'an app has two tokens, and this is the other one' if token else 'no token'}: it has to be "
                             f"{self.which}", "invalid_auth")
        if not self.ours(self.base):
            raise SlackError("channels.slack.api_url has to be an address of Slack's own (or, for a test, of this computer)")

    def ours(self, url: str) -> bool:
        """Whether an address is Slack's own, over TLS. The one server on this computer that ``api_url`` names counts too."""
        try:
            to, base = urlsplit(url), urlsplit(self.base)
            host, port = (to.hostname or "").lower(), to.port
            here = this_computer(host) and (host, port) == (base.hostname, base.port)
        except ValueError:
            return False
        if to.username is not None or to.password is not None:
            return False
        if to.scheme in ("https", "wss"):
            return port in (None, 443) and any(host == h or host.endswith(f".{h}") for h in HOSTS)
        return to.scheme in ("http", "ws") and here

    def scrub(self, text: str) -> str:
        return text.replace(self.token, HIDDEN)

    def _ask(self, method: str, url: str, data: bytes | None, headers: dict[str, str], *, timeout: float = 30.0,
             limit: int = 8 * 1024 * 1024) -> tuple[int, dict[str, str], bytes]:
        """One request, again after a lost connection or a server's error."""
        for attempt in range(self.retries + 1):
            try:
                status, got, raw = self.transport(method, url, data, headers, timeout, limit)
            except (OSError, http.client.HTTPException) as exc:  # the second: an answer cut off on the way
                if attempt == self.retries:
                    raise SlackError(self.scrub(f"cannot reach Slack: {exc}"), "unreachable") from None
            else:
                if status < 500 or attempt == self.retries:
                    return status, got, raw
            self.sleep(min(2 ** attempt, 10))
        raise SlackError("cannot reach Slack", "unreachable")  # pragma: no cover - the loop returns or raises

    def call(self, method: str, *, patient: bool = True, **params: Any) -> dict[str, Any]:
        """A method of the Web API. What is not a string goes as JSON."""
        body = urlencode({k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for k, v in params.items()
                          if v is not None}).encode()
        headers = {"Authorization": f"Bearer {self.token}",
                   "Content-Type": "application/x-www-form-urlencoded; charset=utf-8"}
        for attempt in range(self.retries + 1):
            wait = self.rest.get(method, 0.0) - time.monotonic()
            if wait > 0:
                if not patient or wait > PATIENCE or attempt == self.retries:
                    raise SlackError(f"{method}: Slack asks to wait {wait:.0f} s", "ratelimited", wait)
                self.sleep(wait)
            status, got, raw = self._ask("POST", f"{self.base}/{method}", body, headers)
            try:
                data = json.loads(raw or b"{}")
            except ValueError:
                data = {}
            data = data if isinstance(data, dict) else {}
            if got.get("x-oauth-scopes"):
                self.scopes = {s.strip() for s in got["x-oauth-scopes"].split(",")}
            code = str(data.get("error") or "")
            if status == 429 or code == "ratelimited":
                self.rest[method] = time.monotonic() + _seconds(got.get("retry-after"), 30.0)
                continue
            if data.get("ok"):
                return data
            if code in REFUSED:
                raise SlackError(f"Slack refused the token ({code}): this one has to be {self.which}", code)
            if code == "missing_scope":
                raise SlackError(f"{method}: the app may not do this without the scope {data.get('needed') or '?'}: " + (
                    f"make {self.which}" if self.app else
                    "give the app the manifest of `neuronium slack manifest`, and install it again"), code)
            more = "; ".join(str(m) for m in (data.get("response_metadata") or {}).get("messages") or [])
            raise SlackError(self.scrub(f"{method}: {code or f'HTTP {status}'}{f' ({clip(more, 300)})' if more else ''}"),
                             code)
        raise SlackError(f"{method}: Slack asks to wait", "ratelimited", max(0.0, self.rest[method] - time.monotonic()))

    @property
    def which(self) -> str:
        return ("the app's own (xapp-…): api.slack.com/apps, «Basic Information», «App-Level Tokens», with the scope "
                "connections:write") if self.app else "the bot's (xoxb-…): api.slack.com/apps, «Install App»"

    def me(self) -> dict[str, Any]:
        """Who the token is: its workspace (``team_id``), its user (``user_id``), its names."""
        return self.call("auth.test")

    def download(self, url: str, size: int = 0, limit: int = TAKES) -> bytes:
        """A file kept at Slack, with the token. Without the scope for it Slack answers with its sign-in page, as if that were
        the file: it is told by its kind and by a size that is not the file's."""
        for _ in range(4):
            url = quote(url, safe="%/:=&?~#+!$,;'@()*[]")  # a name in it may have a space
            if not self.ours(url):
                raise SlackError("the file is not at Slack's own address: it is not fetched")
            status, got, raw = self._ask("GET", url, None, {"Authorization": f"Bearer {self.token}"}, timeout=120, limit=limit)
            if status in (301, 302, 303, 307, 308):
                url = urljoin(url, got.get("location", ""))
                continue
            if status != 200:
                raise SlackError(f"cannot fetch the file: HTTP {status}")
            if len(raw) > limit:
                raise SlackError("the file is too large")
            if got.get("content-type", "").lower().startswith("text/html") and len(raw) != size:
                raise SlackError("Slack gave its sign-in page in place of the file: the app lacks the scope files:read "
                                 "(`neuronium slack manifest` has it; install the app again)", "missing_scope")
            return raw
        raise SlackError("cannot fetch the file: too many redirects")

    def socket(self) -> str:
        """The address of a new connection (with the app's token). It holds a ticket: it is opened once, and never shown."""
        url = str(self.call("apps.connections.open").get("url") or "")
        if not self.ours(url):
            raise SlackError("Slack gave an address that is not its own: it is not opened")
        return url

    def upload(self, name: str, data: bytes, **where: Any) -> None:
        """A file to a conversation: a place to put it, its bytes there (without the token), and the word that it is all."""
        to = self.call("files.getUploadURLExternal", filename=name, length=len(data))
        self.post(str(to.get("upload_url") or ""), data, "application/octet-stream")
        self.call("files.completeUploadExternal", files=[{"id": str(to.get("file_id") or ""), "title": name}], **where)

    def post(self, url: str, data: bytes, kind: str) -> None:
        """Something to an address Slack gave for it alone; no token goes along."""
        if not self.ours(url):
            raise SlackError("Slack gave an address that is not its own: nothing is sent there")
        status, _, raw = self._ask("POST", url, data, {"Content-Type": kind}, timeout=120)
        if status != 200:
            raise SlackError(f"Slack did not take it: HTTP {status} {clip(raw.decode('utf-8', 'replace'), 100)}".strip())


def _seconds(value: Any, otherwise: float) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return otherwise


# == a text as Slack shows it =======================================================================================

def escape(text: str) -> str:
    """A text in which Slack reads no mention and no link: ``<!channel>`` in a model's answer calls nobody."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_URL = r"https?://(?:[^\s<>|()\x00]|\([^\s<>|()\x00]*\))+"
_LINK = re.compile(rf"!?\[([^\[\]\n]*)\]\(({_URL})(?:\s+\"[^\"\n]*\")?\)")
_BARE = re.compile(rf"<({_URL})>|(?<![\w/]){_URL}")
_SITE = re.compile(r"(?:[\w-]+\.)+[^\W\d_]{2,}(?=[:/?#]|$)")  # words that look like a site's name
_BOLD = "\x01"


def to_mrkdwn(md: str) -> str:
    """Markdown as Slack's mrkdwn: ``**bold**`` is ``*bold*``, ``*italic*`` is ``_italic_``, a link ``<address|words>``, a
    heading a bold line, a table lines; code stays code, everything else is escaped."""
    out = []
    for i, part in enumerate(re.sub("[\x00-\x02]", "", md).split("```")):
        if i % 2:  # a code block: its first line may name the language
            first, line, rest = part.partition("\n")
            code = rest if line and re.fullmatch(r"[\w+-]*", first) else part
            out.append("```" + escape(code.strip("\n")) + "```")
        else:
            out.append(_marked(part))
    return "".join(out)


def _marked(text: str) -> str:
    held: list[str] = []

    def keep(done: str) -> str:
        held.append(done)
        return f"\x00{len(held) - 1}\x00"

    def link(m: re.Match[str]) -> str:
        label = re.sub(r"[*_`~<>|]", "", re.sub(r"\x00\d+\x00", "", m.group(1))).strip()
        # words that look like an address of their own would hide where the link goes: its site is said beside them
        if not label or "://" in label:
            return keep(f"<{_address(m.group(2))}>")
        site, looks = _site(m.group(2)), _SITE.match(label)
        hidden = looks is not None and looks.group(0).lower().removeprefix("www.") != site.removeprefix("www.")
        return keep(f"<{_address(m.group(2))}|{escape(label)}>{f' ({escape(site)})' if hidden and site else ''}")

    def bare(m: re.Match[str]) -> str:
        url = m.group(1) or m.group(0)
        end = "" if m.group(1) else re.search(r"[.,;:!?*_~'\"»”]*$", url).group(0)  # type: ignore[union-attr]
        return keep(f"<{_address(url[:len(url) - len(end)])}>") + end

    def bold(m: re.Match[str]) -> str:
        """Slack reads a mark only beside a space or a sign: a space of no width stands between it and a letter."""
        before, after = m.string[m.start() - 1:m.start()], m.string[m.end():m.end() + 1]
        return ("\u200b" if before.isalnum() else "") + f"{_BOLD}{m.group(1) or m.group(2)}{_BOLD}" + (
            "\u200b" if after.isalnum() else "")

    def line(words: str) -> str:
        return f"{_BOLD}{words.replace('**', '')}{_BOLD}" if words.strip() else words

    text = re.sub(r"`([^`\n]+)`", lambda m: keep(f"`{escape(m.group(1))}`"), text)
    text = escape(_BARE.sub(bare, _LINK.sub(link, text)))
    text = tables(text, line)
    text = re.sub(r"^([ \t]*)[-*+•][ \t]+", r"\1• ", text, flags=re.M)
    text = re.sub(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$\n?", "", text, flags=re.M)  # a rule line: nothing
    text = re.sub(r"^[ \t]*(?:&gt;[ \t]?)+", "> ", text, flags=re.M)
    text = re.sub(r"^#{1,6} +(.+?)[ \t]*#*$", lambda m: line(m.group(1)), text, flags=re.M)
    text = re.sub(r"\*\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*\*", rf"{_BOLD}_\1_{_BOLD}", text)
    text = re.sub(r"\*\*(?!\s)(.+?)(?<!\s)\*\*|(?<!\w)__(?!\s)(.+?)(?<!\s)__(?!\w)", bold, text)
    text = re.sub(r"(?<![\w*])\*(?![\s*])([^*\n]+?)(?<!\s)\*(?![\w*])", r"_\1_", text)
    text = re.sub(r"~~(?!\s)(.+?)(?<!\s)~~", r"~\1~", text).replace(_BOLD, "*")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], text)


def _site(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _address(url: str) -> str:
    return url.replace("&", "&amp;").replace("<", "%3C").replace(">", "%3E").replace("|", "%7C")


def sections(text: str) -> list[str]:
    """A text in pieces a block can hold; a code block cut in two is closed in the one and opened in the next."""
    out, inside = [], False
    for part in split(text, SECTION - 6):
        part = f"```{part}" if inside else part
        inside = part.count("```") % 2 == 1
        out.append(f"{part}```" if inside else part)
    return [p for p in out if p.strip()] or [" "]


def message(text: str, buttons: Rows | None = None) -> dict[str, Any]:
    """A message of blocks: ``text`` (in Slack's markup) and rows of buttons. Nothing in it is looked at again for names to
    call or addresses to open (``verbatim``), and no preview is fetched of what it links to."""
    blocks: list[dict[str, Any]] = [{"type": "section", "expand": True, "text": {
        "type": "mrkdwn", "text": part, "verbatim": True}} for part in sections(text)]
    for i, row in enumerate(buttons or []):
        blocks.append({"type": "actions", "elements": [
            {"type": "button", "action_id": f"co:{i}:{j}", "value": data[:VALUE],
             "text": {"type": "plain_text", "text": clip(label, LABEL), "emoji": True}}
            for j, (label, data) in enumerate(row[:25])]})
    return {"text": text[:3900], "blocks": blocks[:50]}


_REF = re.compile(r"<([^<>]*)>")


def plain(text: str, bot: str = "", names: Any = None) -> str:
    """What a person wrote, without Slack's marks: the bot's own name gone, others by theirs, an address as it is."""
    def one(m: re.Match[str]) -> str:
        what, _, label = m.group(1).partition("|")
        if what[:1] == "@":
            return f"@{label or (names or {}).get(what[1:]) or what[1:]}"
        if what[:1] == "#":
            return f"#{label or what[1:]}"
        if what[:1] == "!":  # <!here>, <!subteam^S1|@buyers>, <!date^…|18 May>
            return label or f"@{what[1:].partition('^')[0]}"
        what = what.removeprefix("mailto:")
        return what if not label or label in (what, what.partition("://")[2]) else f"{label} ({what})"
    said = re.sub(rf"<@{re.escape(bot)}(?:\|[^<>]*)?>[,:]?[ \t]?", "", text) if bot else text
    return _REF.sub(one, said).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").strip()


# == Slack as the office needs it =====================================================================================

class SlackLine(Line):
    """One bot of Slack. A place is a direct message (``D1``), a thread in one (``D1:17.5``) or in a channel (``C1:17.5``);
    a person is ``workspace:user``, since a user's id is their workspace's."""

    channel, title = "slack", "Slack"
    edit_every, clock_every = 5.0, 15.0  # Slack takes about fifty edits a minute from an app, in all its conversations
    takes, gives = TAKES, GIVES

    def __init__(self, api: SlackApi, me: dict[str, Any], *, secrets: Iterable[str] = ()) -> None:
        """``me``: what ``SlackApi.me`` answered; ``secrets``: what else is never to be sent (the app's own token)."""
        self.api, self.me = api, me
        self.name = f"slack:{me.get('team_id')}:{me.get('user_id')}"
        self.secrets = tuple(s for s in (api.token, *secrets) if s)
        self.homes: dict[str, str] = {}  # a person → their direct message with the bot
        self.names: dict[str, str] = {}
        self.fresh: OrderedDict[str, None] = OrderedDict()  # threads nobody has answered in yet

    # -- places ----------------------------------------------------------------------------------------------------------
    def private(self, place: str) -> bool:
        return place.startswith("D")

    def base(self, place: str) -> str:
        return place.partition(":")[0]

    @staticmethod
    def _at(place: str) -> dict[str, Any]:
        channel, _, thread = place.partition(":")
        return {"channel": channel, "thread_ts": thread or None}

    @contextlib.contextmanager
    def _asking(self) -> Iterator[None]:
        try:
            yield
        except SlackError as exc:
            raise LineError(str(exc), wait=exc.wait, gone=exc.code in GONE) from None

    def home(self, user: str) -> str:
        if user not in self.homes:
            with self._asking():
                opened = self.api.call("conversations.open", users=user.partition(":")[2])
            self._remember(self.homes, user, str((opened.get("channel") or {}).get("id") or ""))
        return self.homes[user]

    @staticmethod
    def _remember(kept: dict[str, str], key: str, value: str) -> None:
        if len(kept) >= REMEMBERED:
            kept.clear()
        kept[key] = value

    # -- out ---------------------------------------------------------------------------------------------------------------
    def send(self, place: str, text: str, buttons: Rows | None = None, *, ready: bool = False) -> str:
        with self._asking():
            sent = self.api.call("chat.postMessage", **self._at(place), unfurl_links=False, unfurl_media=False,
                                 **message(text if ready else to_mrkdwn(text), buttons))
        self.fresh.pop(place, None)
        return str(sent.get("ts") or "")

    def edit(self, place: str, mid: str, text: str, buttons: Rows | None = None, *, ready: bool = False) -> None:
        with self._asking():  # (a live status that Slack does not take now is left out: the next says more)
            self.api.call("chat.update", patient=not ready, channel=self.base(place), ts=mid,
                          **message(text if ready else to_mrkdwn(text), buttons))

    def delete(self, place: str, mid: str) -> None:
        with self._asking():
            self.api.call("chat.delete", channel=self.base(place), ts=mid)

    def whisper(self, place: str, user: str, text: str, buttons: Rows | None = None) -> bool:
        """A message Slack shows to one person. In a thread nobody has answered in yet it would not be shown at all: it
        stands in the channel then."""
        at = self._at(place)
        if place in self.fresh:
            at["thread_ts"] = None
        try:
            with self._asking():
                self.api.call("chat.postEphemeral", **at, user=user.partition(":")[2], **message(to_mrkdwn(text), buttons))
            return True
        except LineError as exc:
            if exc.gone:
                return False
            raise

    def _whispered(self, press: Press) -> str:
        """The address by which a message shown to one person can be changed ("" for any other): it has no other way."""
        payload = press.message or {}
        return str(payload.get("response_url") or "") if (payload.get("container") or {}).get("is_ephemeral") else ""

    def _respond(self, url: str, body: dict[str, Any]) -> None:
        with self._asking():
            self.api.post(url, json.dumps(body, ensure_ascii=False).encode(), "application/json")

    def settle(self, press: Press, text: str, buttons: Rows | None = None) -> None:
        url = self._whispered(press)
        if url:
            self._respond(url, {"replace_original": True, **message(to_mrkdwn(text), buttons)})
        else:
            self.edit(press.place, press.mid, text, buttons)

    def unbutton(self, press: Press) -> None:
        url = self._whispered(press)
        if url:  # Slack does not say what stood there: it goes whole
            self._respond(url, {"delete_original": True})
            return
        shown = (press.message or {}).get("message") or {}
        rest = [{k: v for k, v in b.items() if k != "block_id"} for b in shown.get("blocks") or []
                if b.get("type") != "actions"]
        if rest:
            with self._asking():
                self.api.call("chat.update", channel=self.base(press.place), ts=press.mid,
                              text=str(shown.get("text") or " "), blocks=rest)

    def send_file(self, place: str, name: str, data: bytes, caption: str = "", buttons: Rows | None = None) -> str:
        """Buttons do not go with a file: they stand under a line of their own."""
        at = self._at(place)
        with self._asking():
            self.api.upload(name, data, channel_id=at["channel"], thread_ts=at["thread_ts"],
                            initial_comment=to_mrkdwn(caption) or None)
        self.fresh.pop(place, None)
        return self.send(place, f"📎 {name}", buttons) if buttons else ""

    def name_of(self, user: str) -> str:
        if user not in self.names:
            try:
                who = self.api.call("users.info", user=user.partition(":")[2]).get("user") or {}
            except SlackError as exc:
                if exc.code in ("unreachable", "ratelimited"):
                    return ""  # asked again the next time
                who = {}
            profile = who.get("profile") or {}
            self._remember(self.names, user, str(profile.get("display_name") or profile.get("real_name")
                                                 or who.get("real_name") or ""))
        return self.names[user]

    def mark(self) -> tuple[Callable[[str], str], Callable[[str], str], Callable[[str], str]]:
        return (lambda s: f"*{s}*"), (lambda s: f"_{s}_"), escape

    def mask(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, HIDDEN)
        return text

    # -- in ------------------------------------------------------------------------------------------------------------------
    def fetch(self, file: dict[str, Any]) -> bytes:
        with self._asking():
            f = self.api.call("files.info", file=str(file["id"])).get("file") or {}
            url, size = str(f.get("url_private_download") or f.get("url_private") or ""), int(f.get("size") or 0)
            if f.get("is_external") or not url:
                raise LineError("Slack does not keep this file itself: send the file, not a link to it")
            if size > self.takes:
                raise LineError("the file is too large")
            return self.api.download(url, size, self.takes)

    def incoming(self, payload: dict[str, Any]) -> Incoming | None:
        """An event as the office takes it; None for one that is nothing said to the bot: another bot's or its own message,
        one that was changed or deleted, or one of somebody whose workspace Slack does not name."""
        event = payload.get("event") or {}
        channel, ts, user = str(event.get("channel") or ""), str(event.get("ts") or ""), str(event.get("user") or "")
        direct = event.get("type") == "message" and event.get("channel_type") == "im"
        if not (direct or event.get("type") == "app_mention") or event.get("subtype") not in SAID or \
                event.get("bot_id") or not channel or not ts or not user or user == self.me.get("user_id"):
            return None
        team = workspace_of(payload)
        if not team or channel.startswith("D") != direct:
            return None
        thread, who = str(event.get("thread_ts") or ""), f"{team}:{user}"
        place = f"{channel}:{thread or ts}" if not direct or thread else channel
        if direct:
            self._remember(self.homes, who, channel)
        elif not thread:
            self.fresh[place] = None
            while len(self.fresh) > REMEMBERED:
                self.fresh.popitem(last=False)
        known = {u.partition(":")[2]: name for u, name in list(self.names.items()) if name}
        text = plain(str(event.get("text") or ""), str(self.me.get("user_id") or ""), known)
        shared = "\n\n".join(plain(str(a.get("text") or a.get("fallback") or ""), names=known)
                             for a in event.get("attachments") or [] if a.get("is_share") or a.get("is_msg_unfurl")).strip()
        files = [{"id": str(f["id"]), "name": str(f.get("name") or f.get("title") or "file"), "size": int(f.get("size") or 0),
                  "kind": kind_of(f)} for f in event.get("files") or [] if f.get("id")]
        return Incoming(key=f"{channel}:{ts}", place=place, user=who, files=files,
                        text=text or shared or ("" if files else "help"),  # its name alone asks what it is
                        quoted=shared if text else "", forwarded=bool(shared and not text))

    def pressed(self, payload: dict[str, Any]) -> Press | None:
        """A press of one of the bot's buttons."""
        user, where = payload.get("user") or {}, payload.get("container") or {}
        action = next((a for a in payload.get("actions") or [] if a.get("type") == "button"), None)
        channel = str(where.get("channel_id") or (payload.get("channel") or {}).get("id") or "")
        team = str(user.get("team_id") or (payload.get("team") or {}).get("id") or "")
        if payload.get("type") != "block_actions" or action is None or not channel or not team or not user.get("id"):
            return None
        shown = payload.get("message") or {}
        thread = str(where.get("thread_ts") or shown.get("thread_ts") or "")
        return Press(f"{team}:{user['id']}", f"{channel}:{thread}" if thread else channel, str(where.get("message_ts") or ""),
                     str(action.get("value") or ""), str(shown.get("text") or ""), payload)


def workspace_of(payload: dict[str, Any]) -> str:
    """The workspace of whoever wrote, as Slack says it, "" when it does not. In a channel shared with another company a
    writer may be from there: without a word on it nobody is taken for one of ours."""
    event = payload.get("event") or {}
    team = str(event.get("user_team") or event.get("team") or "")
    if (not team and not payload.get("is_ext_shared_channel")) or (team and team == payload.get("enterprise_id")):
        team = str(payload.get("team_id") or "")
    return team if team.startswith("T") else ""


def kind_of(file: dict[str, Any]) -> str:
    kind = str(file.get("mimetype") or "")
    if file.get("subtype") == "slack_audio":  # recorded in Slack: said, not sent
        return "voice"
    if kind in ("image/png", "image/jpeg", "image/gif", "image/webp"):
        return "photo"
    return kind.partition("/")[0] if kind.startswith(("audio/", "video/")) else "document"


# == one app: its connection and its office =============================================================================

class SlackBot:
    """A Slack app: everybody the company knows writes to it, or (``employee``) to the one employee whose bot it is."""

    def __init__(self, company: "Company", api: SlackApi, app: SlackApi, *, employee: str = "",
                 dial: Callable[[str], WebSocket] = connect, warn: Callable[[str], Any] = lambda _text: None) -> None:
        self.api, self.app, self.dial, self.warn = api, app, dial, warn
        self.line = SlackLine(api, api.me(), secrets=[app.token])
        # the workspace's own agent is reached here too, by whoever may use the workspace itself
        self.office = Office(company, self.line, employee=employee, own=not employee)
        self.stopping = threading.Event()
        self.ready = threading.Event()  # Slack has said hello: what is written now arrives
        self.lost = self.greeted = self.mixed = False  # (what was said about the connection already)
        api.sleep = app.sleep = self.stopping.wait

    def start(self) -> None:
        try:
            self.office.start()
        except LineError as exc:
            raise SlackError(str(exc)) from None

    def stop(self) -> None:
        self.stopping.set()
        self.office.stop()

    def serve_forever(self) -> None:
        """Until ``stop``: a connection that ends is opened again, at once when Slack asks for it, else after a wait that
        grows. Raises when Slack refuses the app itself."""
        self.start()
        delay, before = 1.0, None
        while not self.stopping.is_set():
            self.ready.clear()
            try:
                before = self.listen(before)
            except (SlackError, SocketError) as exc:
                if isinstance(exc, SlackError) and exc.code in {*REFUSED, "missing_scope", "link_disabled"}:
                    raise
                before, delay = None, 1.0 if self.ready.is_set() else delay
                self.office.failed(exc)
                if delay > 2 and not self.lost:
                    self.lost = True
                    self.warn(f"no connection to Slack: {exc} (trying again until there is one)")
                self.stopping.wait(max(delay, getattr(exc, "wait", 0.0)))
                delay = min(delay * 2, 30.0)

    def listen(self, before: WebSocket | None = None) -> WebSocket | None:
        """One connection. It ends when it is lost (that raises) or when Slack asks for a new one: then it is returned, and
        closed once the new one is open (``before``) and what came over it meanwhile is heard."""
        try:
            ws, asked = self.dial(self.app.socket()), 0.0
            with contextlib.suppress(SocketError):
                while before is not None and (said := before.receive(0.05)) is not None:
                    self.hear(before, said)
        finally:
            if before is not None:
                before.close()
        try:
            while not self.stopping.is_set():
                said = ws.receive(1.0)
                if said is not None:
                    if self.hear(ws, said):
                        return ws
                    continue
                quiet = time.monotonic() - ws.heard
                if quiet > SILENCE:
                    raise SocketError("nothing was heard from Slack any more")
                if quiet > PING and time.monotonic() - asked > PING:
                    asked = time.monotonic()
                    ws.ping()
        except BaseException:
            ws.close()
            raise
        ws.close()
        return None

    def hear(self, ws: WebSocket, said: str) -> bool:
        """One envelope. True when Slack asks for a new connection."""
        try:
            envelope = json.loads(said)
        except ValueError:
            return False
        if not isinstance(envelope, dict):
            return False
        kind, payload = envelope.get("type"), envelope.get("payload")
        if kind == "hello":  # (a connection says it once, first of all)
            if self.lost:
                self.warn("connected to Slack again")
            elif not self.greeted and envelope.get("num_connections") not in (None, 0, 1):
                self.warn("this app has another connection open, and Slack gives each message to one of them only: stop the "
                          "other `neuronium slack run`, if there is one")
            self.greeted, self.lost = True, False
            self.ready.set()
        elif kind == "disconnect":
            if envelope.get("reason") == "link_disabled":
                raise SlackError("Socket Mode is switched off in the app's settings (api.slack.com/apps, «Socket Mode»)",
                                 "link_disabled")
            return True
        elif envelope.get("envelope_id"):
            payload, written = payload if isinstance(payload, dict) else {}, None
            if kind == "events_api":
                try:
                    self.whose(payload)
                    written = self.line.incoming(payload)
                except (TypeError, ValueError, KeyError, AttributeError) as exc:  # no shape this client knows: let go
                    self.office.failed(exc)
            if written is not None:
                try:
                    self.office.take(written)  # it is kept before it is confirmed: what is lost till then comes again
                except Exception as exc:  # noqa: BLE001 - a full disk, a locked file: not confirmed
                    self.office.failed(exc)
                    return False
            ws.send(json.dumps({"envelope_id": envelope["envelope_id"]}))
            if kind == "interactive":
                self.press(payload)
        return False

    def whose(self, payload: dict[str, Any]) -> None:
        """Says, once, that the two tokens are of two apps: what is said to one is answered by the other then."""
        bots = {a.get("user_id") for a in payload.get("authorizations") or [] if a.get("is_bot")}
        if bots and self.line.me.get("user_id") not in bots and not self.mixed:
            self.mixed = True
            self.warn("the bot's token and the app's are of two different apps: take both from the same one")

    def press(self, payload: dict[str, Any]) -> None:
        """A press, in a thread of its own; what is said to it is seen by whoever pressed alone."""
        def work() -> None:
            pressed = self.line.pressed(payload)
            said = self.office.press(pressed) if pressed is not None else ""
            if pressed is not None and said:
                with contextlib.suppress(LineError):
                    self.line.whisper(pressed.place, pressed.user, self.office.mask(said))
        self.office.job(work)


# == the app itself =====================================================================================================

def manifest(name: str = "Neuronium", about: str = "") -> dict[str, Any]:
    """What to paste at api.slack.com/apps («Create New App», «From a manifest»): an app with Socket Mode and no more rights
    than are used here. Slack takes a bot's name in small Latin letters, digits and dashes only."""
    return {
        "display_information": {"name": clip(name, 35), "description": clip(about or "AI employees of our company", 140)},
        "features": {"app_home": {"home_tab_enabled": False, "messages_tab_enabled": True,
                                  "messages_tab_read_only_enabled": False},
                     "bot_user": {"display_name": make_id(name), "always_online": False}},
        "oauth_config": {"scopes": {"bot": list(SCOPES)}},
        "settings": {"event_subscriptions": {"bot_events": list(EVENTS)}, "interactivity": {"is_enabled": True},
                     "org_deploy_enabled": False, "socket_mode_enabled": True, "token_rotation_enabled": False}}
