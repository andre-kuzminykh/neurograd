"""One request over HTTP, for the steps of a process and for the apps that are described as data (NG-1608).

``http_request`` sends what a person laid out: a method, an address, a query, headers, a body (JSON, a form, parts with
files, a text, the bytes of a file) and signs it with a connection, whose secret goes to its own hosts alone. What comes
back is data: JSON as it is, a text, or a file that the row carries on. A service that says "too many requests" is waited
for. A request that changes something is not sent again by itself when no answer came to it, for nobody knows whether it was
done (``Unsure``), nor when it was done and its answer cannot be read (``Done``).
"""
from __future__ import annotations

import http.client
import json
import re
import secrets
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping

from .. import script
from ..attached import MOST, ending_of, is_card, keep, open_card
from ..script.values import plain
from ..util import as_text, clip
from .base import Done, Tool, ToolCtx, ToolError, Unsure, schema
from .builtin import HIDDEN, may_open, near, without

if TYPE_CHECKING:  # pragma: no cover
    from ..connections import Connections, Signed

READS = ("GET", "HEAD", "OPTIONS")  # what changes nothing at the other end
METHODS = (*READS, "POST", "PUT", "PATCH", "DELETE")
AGENT = "neuronium/0.1"
SECONDS = 300.0
TEXT_MOST = 20_000_000  # bytes of an answer that is read as data
HOPS = 10  # times a service may send the request on
WAITS = 3  # times a service that asks for patience is given it, for WAIT seconds at most each
WAIT = 60.0
PAGES = 100  # pages of one list, unless the step says more or fewer
FORMS = ("auto", "json", "text", "file", "none")  # how an answer is taken
GATEWAY = (502, 504, 520, 524)  # what stands before a service says that the service itself gave it no answer
CHANGED = ("query", "json", "form", "headers")  # what the request for another page may have of its own
_TEXTUAL = re.compile(r"text/|[/+](?:xml|javascript|ecmascript|yaml|x-www-form-urlencoded|graphql|csv|html)\b", re.I)


@dataclass
class Request:
    method: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes | None = None
    timeout: float = SECONDS
    follow: bool = True
    repeats: bool = False  # it may be sent twice: it changes nothing, or the service knows a repeat


@dataclass
class Answer:
    status: int
    reason: str
    headers: dict[str, str]
    body: bytes
    url: str

    @property
    def kind(self) -> str:
        return self.headers.get("content-type", "").partition(";")[0].strip().lower()

    def text(self) -> str:
        m = re.search(r"charset=[\"']?([\w-]+)", self.headers.get("content-type", ""), re.I)
        try:
            return self.body.decode(m.group(1) if m else "utf-8-sig", errors="replace")
        except LookupError:
            return self.body.decode("utf-8", errors="replace")

    def data(self) -> Any:
        """JSON as what it says, anything else as text."""
        text = self.text()
        if self.kind.endswith(("json", "json-seq")) or self.kind in ("", "text/plain") and text.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(text)
            except ValueError:
                pass
        return text


class _Stays(urllib.request.HTTPRedirectHandler):
    """Gives a redirect back as an answer: ``send`` goes on itself, and says who may see the secrets."""

    def redirect_request(self, *a: Any, **k: Any) -> None:
        return None


def address(url: str, query: Any = None, arrays: str = "") -> str:
    """An address with what is to be added to its query, written as addresses are."""
    url = str(url or "").strip()
    if not re.match(r"https?://[^/\s]", url, re.I):
        raise ToolError(f"{clip(url, 80)!r} is no address of a service: it begins with https:// (or http://)")
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        if not host.isascii():
            url = url.replace(host, host.encode("idna").decode(), 1) if host in url else url
    except ValueError as exc:
        raise ToolError(f"the address cannot be read: {exc}") from None
    url = urllib.parse.quote(url, safe="%/:=&?~#+!$,;'@()*[]|")
    pairs = _pairs(query, arrays)
    if not pairs:
        return url
    head, mark, tail = url.partition("#")
    return head + ("&" if "?" in head else "?") + urllib.parse.urlencode(pairs, quote_via=urllib.parse.quote) + mark + tail


def _pairs(given: Any, arrays: str = "") -> list[tuple[str, str]]:
    """Names and values of a query or a form: a list gives its name many times (``arrays``: ``brackets`` → ``ids[]``,
    ``indices`` → ``ids[0]``); what is nothing is left out."""
    if isinstance(given, str):
        return urllib.parse.parse_qsl(given.lstrip("?"), keep_blank_values=True)
    if isinstance(given, list):
        given_ = [(str(p.get("name") or ""), p.get("value")) for p in given if isinstance(p, dict)]
    else:
        given_ = list((given or {}).items()) if isinstance(given, dict) else []
    out = []
    for name, value in given_:
        many = value if isinstance(value, list) else [value]
        for i, v in enumerate(many):
            if name and v is not None:
                more = "" if not isinstance(value, list) else "[]" if arrays == "brackets" else f"[{i}]" if arrays == "indices" else ""
                out.append((f"{name}{more}", _word(v)))
    return out


def _word(v: Any) -> str:
    return "true" if v is True else "false" if v is False else as_text(v)


def parts_of(t: ToolCtx, given: Any) -> tuple[bytes, str]:
    """A body of parts, as forms with files are sent, and its type."""
    mark = f"----neuronium{secrets.token_hex(12)}"
    pairs = [(str(p.get("name") or ""), p.get("value")) for p in given if isinstance(p, dict)] if isinstance(given, list) else \
        list((given or {}).items())
    out: list[bytes] = []
    for name, value in pairs:
        for v in value if isinstance(value, list) else [value]:
            if v is None:
                continue
            head = f'Content-Disposition: form-data; name="{_in_quotes(name)}"'
            if is_card(v):
                body = open_card(t, v)
                head += f'; filename="{_in_quotes(str(v.get("name") or "file"))}"\r\nContent-Type: {v.get("type") or "application/octet-stream"}'
            else:
                body = _word(v).encode("utf-8")
            out.append(f"--{mark}\r\n{head}\r\n\r\n".encode("utf-8") + body + b"\r\n")
    return b"".join(out) + f"--{mark}--\r\n".encode(), f"multipart/form-data; boundary={mark}"


def _in_quotes(name: str) -> str:
    return re.sub(r"[\r\n]", " ", name).replace('"', "%22")


def json_body(value: Any) -> bytes:
    if isinstance(value, str):  # (a text written into it may have brought line ends, which JSON has another way to write)
        text = value.strip()
        try:
            value = json.loads(text, strict=False)
        except ValueError as exc:
            at = getattr(exc, "pos", 0)
            raise ToolError(f"the body is not JSON ({exc}): …{text[max(0, at - 30):at + 30]}…") from None
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def body_of(t: ToolCtx, a: Mapping[str, Any]) -> tuple[bytes | None, str]:
    """The body that the arguments of a request describe, and its type."""
    given = [k for k in ("json", "form", "parts", "text", "file") if a.get(k) not in (None, "", {}, [])]
    if len(given) > 1:
        raise ToolError(f"a request has one body, not {' and '.join(given)}")
    kind = str(a.get("type") or "")
    if not given:
        return None, kind
    what, value = given[0], a[given[0]]
    if what == "json":
        return json_body(value), kind or "application/json"
    if what == "form":
        return urllib.parse.urlencode(_pairs(value, str(a.get("arrays") or ""))).encode(), kind or "application/x-www-form-urlencoded"
    if what == "parts":
        return parts_of(t, value)
    if what == "file":
        if not is_card(value):
            raise ToolError("\"file\" is to be a file that the row carries: {{= $binary.invoice }}")
        return open_card(t, value), kind or str(value.get("type") or "application/octet-stream")
    return as_text(value).encode("utf-8"), kind or "text/plain; charset=utf-8"


def send(req: Request, t: ToolCtx, signed: "Signed | None" = None) -> Answer:
    """The answer to a request, whatever its status. A redirect is followed as browsers do, and what ``signed`` adds goes to
    its own hosts only. Raises ``Unsure`` when a request that changes something was sent and nothing came back."""
    if signed is not None:
        fits(signed, req.url)
    url, method, body, own = req.url, req.method, req.body, dict(req.headers)
    first = _origin(url)
    for hop in range(HOPS + 1):
        there, headers = url, {"User-Agent": AGENT, "Accept": "application/json, text/plain, */*", **own}
        known = signed is not None and signed.goes_to(url)  # an address that the settings name
        if known:
            names = {h.lower() for h in signed.headers}
            headers = {**{k: v for k, v in headers.items() if k.lower() not in names}, **signed.headers}
            there = address(url, signed.query) if signed.query else url
        else:
            may_open(url, t, hop=hop > 0)
        got = _once(Request(method, there, headers, body, req.timeout, req.follow, req.repeats), t, known)
        got.url = url
        to = got.headers.get("location")
        if not req.follow or got.status not in (301, 302, 303, 307, 308) or not to:
            return got
        url = address(urllib.parse.urljoin(url, to))
        if got.status in (301, 302, 303) and method not in ("GET", "HEAD"):
            method, body = "GET", None
            own = {k: v for k, v in own.items() if not k.lower().startswith("content-")}
        if _origin(url) != first:  # what a person wrote as a header to sign in with goes no further either
            own = {k: v for k, v in own.items() if k.lower() not in ("authorization", "cookie", "proxy-authorization") and
                   not re.search(r"key|token|secret|auth", k, re.I)}
    raise ToolError(f"the service sent the request on more than {HOPS} times")


def fits(signed: "Signed", url: str) -> None:
    """Refuses a request that a connection is not for."""
    if not signed.goes_to(url):
        host = urllib.parse.urlsplit(url).hostname or "nowhere"
        raise ToolError(f"the connection is for {', '.join(signed.hosts)}, and the request goes to {host}: its secret is not "
                        "sent there")


def _origin(url: str) -> tuple[str, str, int | None]:
    p = urllib.parse.urlsplit(url)
    return p.scheme.lower(), (p.hostname or "").lower(), p.port


def _once(req: Request, t: ToolCtx, known: bool = False) -> Answer:
    """One request, sent again only when the service asks for patience before it did anything."""
    host = urllib.parse.urlsplit(req.url).hostname or "the service"
    for name, value in req.headers.items():
        if not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name) or re.search(r"[\r\n\0]", value):
            raise ToolError(f"the header {clip(name, 40)!r} cannot be sent as it is written")
    acts = req.method not in READS and not req.repeats
    for attempt in range(WAITS + 1):
        reached: list[str] = []
        opener = urllib.request.build_opener(_Stays(), *near(t, known=known, reached=reached))
        asked = urllib.request.Request(req.url, data=req.body, method=req.method,
                                       headers={k: v.encode("utf-8").decode("latin-1") for k, v in req.headers.items()})
        try:
            with opener.open(asked, timeout=req.timeout) as resp:
                got = _read(resp, resp.status, resp.reason)
        except urllib.error.HTTPError as exc:
            with exc:
                got = _read(exc, exc.code, exc.reason)
        except (OSError, http.client.HTTPException) as exc:  # (what urllib raises is an OSError too)
            why = _why(exc.reason if isinstance(exc, urllib.error.URLError) else exc, req.timeout)
            if not reached:  # there was no connection: nothing was sent
                raise ToolError(f"{host} cannot be reached: {why}") from exc
            raise _lost(f"{host} gave no answer: {why}", acts) from exc
        wait = _patience(got, attempt) if attempt < WAITS else None
        if wait is None:
            if got.status in GATEWAY and acts:
                raise _lost(f"HTTP {got.status} from {host}: what stands before the service got no answer from it", acts)
            return got
        if t.ctx is not None:
            t.ctx.emit("tool.waits", host=host, status=got.status, seconds=round(wait, 1))
            t.ctx.budget.pause(wait)
        else:  # pragma: no cover - a tool called with no run
            time.sleep(wait)
    raise AssertionError("not reached")  # pragma: no cover


def _lost(said: str, acts: bool) -> ToolError:
    """The error of a request that was sent and got no answer."""
    return Unsure(f"{said}. Whether it was done is not known: look before sending it again") if acts else ToolError(said)


def _patience(got: Answer, attempt: int) -> float | None:
    """How long a service that did nothing yet asks to wait; None when it does not, or asks for too long."""
    if got.status not in (429, 503):
        return None
    said = got.headers.get("retry-after", "").strip()
    try:
        seconds = float(said) if said else 2.0 ** attempt if got.status == 429 else None
    except ValueError:
        return None
    return None if seconds is None or not 0 <= seconds <= WAIT else max(seconds, 0.2)


def _why(exc: Any, timeout: float | None = None) -> str:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return f"it took longer than {timeout:g} seconds" if timeout else "it took too long"
    if isinstance(exc, socket.gaierror):
        return "there is no such host"
    if isinstance(exc, ConnectionRefusedError):
        return "it takes no connections"
    if isinstance(exc, http.client.IncompleteRead):
        return "the answer broke off"
    return str(exc) or type(exc).__name__


def _read(resp: Any, status: int, reason: str) -> Answer:
    raw = resp.read(MOST + 1)
    if len(raw) > MOST:
        raise ToolError(f"the answer is larger than {MOST:,} bytes")
    headers = {k.lower(): v for k, v in resp.headers.items()}
    how = headers.get("content-encoding", "").strip().lower()
    if how in ("gzip", "x-gzip", "deflate") and raw:
        try:
            made = zlib.decompressobj(47 if how != "deflate" else 15 if raw[:1] == b"\x78" else -15)
            raw = made.decompress(raw, MOST + 1)
        except zlib.error as exc:
            raise ToolError(f"the answer is packed and cannot be unpacked: {exc}") from None
        if len(raw) > MOST:
            raise ToolError(f"the answer is larger than {MOST:,} bytes")
    return Answer(status, str(reason or ""), headers, raw, "")


def failed(got: Answer, hidden: tuple[str, ...] = ()) -> ToolError:
    """What a service said was wrong."""
    host = urllib.parse.urlsplit(got.url).hostname or "the service"
    why = words_of(got.data() if len(got.body) < TEXT_MOST else "") or got.reason or "no word of why"
    return ToolError(without(f"HTTP {got.status} from {host}: {clip(why, 500)}", hidden))


def words_of(said: Any) -> str:
    """The words of an error among the ways services write them."""
    if isinstance(said, list) and said:
        return words_of(said[0])
    if isinstance(said, dict):
        for key in ("error", "message", "error_description", "detail", "errors", "description", "title", "reason", "msg"):
            if (value := said.get(key)) not in (None, "", [], {}) and not isinstance(value, bool):
                return words_of(value) or as_text(value)
        return as_text(said)
    text = as_text(said)
    return re.sub(r"\s+", " ", re.sub(r"<(style|script)\b.*?</\1>|<[^>]+>", " ", text, flags=re.S | re.I)).strip() \
        if text.lstrip()[:1] == "<" else text.strip()


def form_of(got: Answer, how: str = "auto") -> str:
    """How an answer is taken: as the step says (``FORMS``), else by its type."""
    if not got.body and how in ("auto", "json"):
        return "none"
    return how if how != "auto" else "json" if got.kind.endswith("json") else "text" if not got.kind or _TEXTUAL.search(
        got.kind) else "file"


def taken(got: Answer, t: ToolCtx, how: str = "", into: str = "data") -> Any:
    """What an answer gives the step: data, a text in the field ``into``, or a file there."""
    how = form_of(got, how)
    if how == "none":
        return {}
    if how == "file":
        return {into: keep(t, got.body, name_of(got), got.kind)}
    if len(got.body) > TEXT_MOST:
        raise ToolError(f"the answer has {len(got.body):,} bytes: take it as a file (\"answer\": \"file\")")
    if how == "json":
        text = got.text().strip()
        try:
            return json.loads(text)
        except ValueError as exc:
            if got.kind.endswith("json") and text.count("\n") and all(_is_json(line) for line in text.splitlines()[:3]):
                return [json.loads(line) for line in text.splitlines() if line.strip()]  # a record on every line
            raise ToolError(f"the answer is not JSON ({exc}): {clip(text, 200)}") from None
    return {into: got.text()}


def _is_json(line: str) -> bool:
    try:
        json.loads(line or "null")
        return True
    except ValueError:
        return False


def name_of(got: Answer) -> str:
    """What the file of an answer is called: as the service says, else as its address ends."""
    said = got.headers.get("content-disposition", "")
    if m := re.search(r"filename\*\s*=\s*([\w-]*)'[^']*'([^;]+)", said, re.I):
        return urllib.parse.unquote(m.group(2).strip().strip('"'), m.group(1) or "utf-8", "replace")
    if m := re.search(r"filename\s*=\s*(?:\"([^\"]+)\"|([^;]+))", said, re.I):
        name = (m.group(1) or m.group(2)).strip()
        try:
            return name.encode("latin-1").decode("utf-8")
        except (UnicodeDecodeError, UnicodeEncodeError):
            return name
    name = urllib.parse.unquote(urllib.parse.urlsplit(got.url).path.rstrip("/").rpartition("/")[2])
    ending = ending_of(got.kind)
    return name if "." in name[1:-1] else f"{name or 'file'}{ending}"


# -- the step ------------------------------------------------------------------------------------------------------------
def yes(value: Any, default: bool = False) -> bool:
    """A setting that is on or off, however it was written."""
    return default if value in (None, "") else str(value).strip().lower() not in ("false", "no", "off", "0")


def risk_of(a: Mapping[str, Any]) -> str:
    """What a request may do, by its method: one that reads is a ``network`` risk, any other changes something."""
    return "network" if str(a.get("method") or "GET").upper() in READS or yes(a.get("repeat")) else "write"


def http_tool(connections: "Connections") -> Tool:
    def run(a: dict[str, Any], t: ToolCtx) -> Any:
        return request(a, t, connections)

    def check(a: dict[str, Any], t: ToolCtx) -> None:
        """What cannot go ahead is refused before a person is asked to allow it."""
        if str(a.get("method") or "GET").upper() not in METHODS:
            raise ToolError(f"there is no method {a['method']!r}: there are {', '.join(METHODS)}")
        if str(a.get("answer") or "auto").lower() not in FORMS:
            raise ToolError(f"an answer is taken as {', '.join(FORMS)}, not {a['answer']!r}")
        pages = a.get("pages")
        if pages and not (isinstance(pages, dict) and (pages.get("next") or any(isinstance(pages.get(k), dict) for k in CHANGED))):
            raise ToolError("\"pages\" is to say where the next page is (next) or what its request has of its own (query, "
                            "json, form, headers)")
        url = address(str(a.get("url") or ""))
        if a.get("connection"):
            fits(connections.sign(str(a["connection"])), url)
    return Tool("http_request", "Send one request to a service over HTTP, signed with a connection, and give what it answers.",
                schema({"method": {"type": "string", "enum": list(METHODS), "default": "GET"},
                        "url": {"type": "string", "description": "the address, https://…"},
                        "query": {"type": "object", "description": "what is added to the address after ?"},
                        "headers": {"type": "object"},
                        "json": {"description": "the body as JSON: a record, a list, or a text that is JSON"},
                        "form": {"type": "object", "description": "the body as a form (x-www-form-urlencoded)"},
                        "parts": {"type": "object", "description": "the body in parts (multipart); a file that the row carries is one"},
                        "text": {"type": "string", "description": "the body as a text"},
                        "file": {"description": "the body is the bytes of a file that the row carries"},
                        "type": {"type": "string", "description": "the content type of the body, when it is not the usual one"},
                        "connection": {"type": "string", "description": "the name of the connection that signs it"},
                        "answer": {"type": "string", "enum": list(FORMS), "default": "auto"},
                        "into": {"type": "string", "description": "the field for a text or a file (data)"},
                        "whole": {"type": "boolean", "description": "give the status and the headers too"},
                        "any_status": {"type": "boolean", "description": "an answer that says it failed is an answer"},
                        "timeout": {"type": "number", "description": f"seconds ({SECONDS:g})"},
                        "redirects": {"type": "boolean", "default": True},
                        "arrays": {"type": "string", "enum": ["", "brackets", "indices"]},
                        "repeat": {"type": "boolean", "description": "it may be sent twice: it changes nothing"},
                        "pages": {"type": "object", "description": "how to ask for the next page"}}, ["url"]),
                run, "write", meta={"timed": True, "by_hand": True}, check=check, risk_for=risk_of)


def request(a: Mapping[str, Any], t: ToolCtx, connections: "Connections") -> Any:
    """What ``http_request`` does: the request that the arguments describe, and page after page when they say how."""
    method, into, follow = str(a.get("method") or "GET").upper(), str(a.get("into") or "data"), yes(a.get("redirects"), True)
    asked = str(a.get("answer") or "auto").lower()
    signed = connections.sign(str(a["connection"])) if a.get("connection") else None
    hidden = signed.secrets if signed is not None else ()
    pages = a.get("pages") if isinstance(a.get("pages"), dict) and a.get("pages") else None
    more = _changed(pages, {**_given(pages), "$response": {"body": {}, "headers": {}, "statusCode": 0}, "$pageCount": 0,
                            "$request": {"url": a.get("url")}}) if pages else {}
    out: list[Any] = []
    for page in range(max(1, int(pages.get("most") or PAGES)) if pages else 1):
        given = {**a, **({"url": more["url"], "query": {}} if more.get("url") else {}),
                 **{k: {**(a.get(k) if isinstance(a.get(k), dict) else {}), **more[k]} for k in CHANGED if more.get(k)}}
        body, kind = body_of(t, given)
        headers = {k: v for k, v in _pairs(given.get("headers"))}
        if body is not None and kind and "content-type" not in {k.lower() for k in headers} or a.get("parts"):
            headers = {**{k: v for k, v in headers.items() if k.lower() != "content-type"}, "Content-Type": kind}
        url = address(str(given.get("url") or ""), given.get("query"), str(a.get("arrays") or ""))
        try:
            got = send(Request(method, url, headers, body, float(a.get("timeout") or SECONDS), follow, risk_of(a) == "network"),
                       t, signed)
        except ToolError as exc:
            raise type(exc)(without(str(exc), hidden)) from None
        for secret in hidden:  # a service that says it back does not bring it into what is kept of the run
            got.body = got.body.replace(secret.encode("utf-8"), HIDDEN.encode())
        if pages is not None and _empty(pages, got):
            break
        if not 200 <= got.status < 300 and not yes(a.get("any_status")) and (follow or got.status >= 400):
            raise failed(got, hidden)
        how = form_of(got, asked)
        try:
            value = taken(got, t, how, into)
        except ToolError as exc:
            raise exc if risk_of(a) == "network" else Done(f"the request was done (HTTP {got.status}), and {exc}") from None
        if yes(a.get("whole")):
            value = {**(value if how == "file" else {"body": value[into] if how == "text" else value}), "headers": got.headers,
                     "statusCode": got.status, "statusMessage": got.reason}
        if pages is None:
            return value
        out += value if isinstance(value, list) else [value]
        more = _next(pages, got, page + 1)
        if not more:
            break
        if t.ctx is not None and (pause := float(pages.get("pause") or 0)) > 0:
            t.ctx.budget.pause(min(pause, WAIT))
    return out


def _seen(got: Answer, page: int) -> dict[str, Any]:
    """What the formulas of ``pages`` know: the last answer and how many pages came."""
    return {"$response": {"body": got.data() if len(got.body) <= TEXT_MOST else "", "headers": got.headers, "statusCode": got.status},
            "$pageCount": page, "$request": {"url": got.url}}


def _given(pages: Mapping[str, Any]) -> dict[str, Any]:
    """What the formulas of ``pages`` know of the row the step is at: they are counted between the pages, when the step's own
    texts were filled in long ago, so the step says in ``given`` what they are to be given."""
    return dict(pages["given"]) if isinstance(pages.get("given"), dict) else {}


def _said(formula: Any, names: dict[str, Any]) -> Any:
    """A formula of ``pages`` (it begins with "="), or a value as it is."""
    if not isinstance(formula, str) or not formula.startswith("="):
        return formula
    try:
        return plain(script.value(formula[1:].strip(), names, lenient=True))
    except (script.ScriptError, script.Thrown, script.Limit) as exc:
        raise ToolError(f"the formula for the next page failed: {exc}") from None


def _empty(pages: Mapping[str, Any], got: Answer) -> bool:
    """Whether what came is no page any more: the status that says there are no more, or nothing in it."""
    if str(got.status) in str(pages.get("status") or "").replace(" ", "").split(","):
        return True
    return 200 <= got.status < 300 and (not got.body or len(got.body) < 200 and got.data() in (None, "", [], {}))


def _next(pages: Mapping[str, Any], got: Answer, page: int) -> dict[str, Any]:
    """What the request for the next page has: another address (``next``), or other fields of the query, the body or the
    headers; nothing when this page was the last (``until``) or there is no word of another."""
    names = {**_given(pages), **_seen(got, page)}
    if pages.get("until") not in (None, "") and script.truthy(_said(pages["until"], names)):
        return {}
    if pages.get("next") not in (None, ""):
        url = _said(pages["next"], names)
        if not isinstance(url, str) or not url.strip():
            return {}
        url = urllib.parse.urljoin(got.url, url.strip())
        return {"url": url} if url != got.url else {}
    return _changed(pages, names)


def _changed(pages: Mapping[str, Any], names: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The fields that a page of its own has in the query, the body or the headers; one that comes to nothing is left out."""
    made = {k: {n: v for n, formula in pages[k].items() if (v := _said(formula, names)) not in (None, "")}
            for k in CHANGED if isinstance(pages.get(k), dict)}
    return {k: v for k, v in made.items() if v}

