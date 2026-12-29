"""Apps: the services that the steps of a process work with, described as data (NG-1608).

An app is a file of JSON: which hosts it has, how a connection signs in to it, and what can be done there (``actions``), each
with the fields a person fills in and the request that is made of them. ``catalog/`` holds the ones that come with Neuronium,
``.neuronium/apps/`` of a workspace the ones of its owner. Every action is a tool for the steps of a process put together by
hand (``app__slack__send``); no model is offered it by itself.

An action is one line of a request, and fields::

    "send": {"title": ["Send a message", "Отправить сообщение"], "request": "POST /chat.postMessage",
             "need": ["channel", "text"], "may": ["thread"]}

A field goes into the body (into the query, where the request only reads) under its own name, or where its ``to`` says; one
that the address has in braces, or that a formula of the request reads, goes there alone. A text that begins with ``=`` is a
formula of the everyday language of formulas (``script``) over the fields. What no description can say (a letter with files,
the rows of a table by the names of its columns) is a function of ``does``.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

from .. import script
from ..attached import is_card
from ..connections import Connections, Signed, host_of
from ..script.dates import moment
from ..script.values import plain, undefined
from ..tools.base import Done, Tool, ToolCtx, ToolError, schema
from ..tools.builtin import HIDDEN, without
from ..tools.http import PAGES, READS, SECONDS, Answer, Request, _pairs, address, body_of, failed, form_of, send, taken
from ..util import as_text, clip

if TYPE_CHECKING:  # pragma: no cover
    from ..workspace import Workspace

PREFIX = "app__"
KINDS = {"text": "string", "long": "string", "number": "number", "yesno": "boolean", "choice": "string", "list": "array",
         "record": "object", "date": "string", "file": "", "any": ""}  # what a field holds, and its type for a schema
BODIES = ("query", "json", "form", "parts", "headers", "text", "file")  # where what is sent may stand
LIMIT = 100  # rows of a list, unless the step says more or fewer
NAME = re.compile(r"[a-z][a-z0-9_]*")
_PLACE = re.compile(r"\{([A-Za-z_]\w*)\}")
Doer = Callable[["Api", dict[str, Any]], Any]
DOES: dict[str, Doer] = {}  # what is done by a function here, by the name a description calls it


class BadApp(ValueError):
    """A description of an app cannot be used; the message says why."""


def does(name: str) -> Callable[[Doer], Doer]:
    def kept(f: Doer) -> Doer:
        DOES[name] = f
        return f
    return kept


@dataclass(frozen=True)
class Field:
    """One thing that a person fills in."""

    name: str
    title: tuple[str, str]
    help: tuple[str, str] = ("", "")
    kind: str = "text"
    need: bool = False
    choices: tuple[Any, ...] = ()
    usual: Any = None
    cut: str = ""  # a pattern: what of a pasted address is meant (the number of a document)
    to: str = ""  # where it goes: ``thread_ts``, ``message.body``, ``query:limit``
    make: str = ""  # a formula for what is sent of it (``value``)

    def read(self, value: Any) -> Any:
        """A value as its kind has it; None: there is none. (An empty list is one: no guests, no rows.)"""
        if value is None or isinstance(value, str) and not value.strip():
            return None
        try:
            if self.kind == "number" and not isinstance(value, (int, float)):
                n = float(str(value).strip().replace(" ", ""))
                return int(n) if n.is_integer() else n
            if self.kind == "yesno" and not isinstance(value, bool):
                return YESNO[str(value).strip().lower()]
            if self.kind == "list" and not isinstance(value, list):
                text = value.strip() if isinstance(value, str) else ""
                return _read(text) if text[:1] == "[" else [v for one in text.split(",") if (v := one.strip())] if text else [value]
            if self.kind in ("record", "any") and isinstance(value, str) and value.strip()[:1] in ("{", "["):
                return _read(value) if self.kind == "record" else _read(value, value)
        except (ValueError, KeyError):
            raise ToolError(f"{self.name} is to be {_KIND[self.kind]}, not {clip(as_text(value), 80)!r}") from None
        if self.kind == "record" and not isinstance(value, (dict, list)) or self.kind == "file" and not is_card(value):
            raise ToolError(f"{self.name} is to be {_KIND[self.kind]}, not {clip(as_text(value), 80)!r}")
        if self.kind in ("text", "long", "date") and not isinstance(value, str):
            value = as_text(value) if not isinstance(value, bool) else ("true" if value else "false")
        if self.cut and isinstance(value, str) and (m := re.search(self.cut, value)):
            return next((g for g in m.groups() if g), value)
        if self.choices and value not in self.choices:
            near = next((c for c in self.choices if str(c).lower() == str(value).strip().lower()), None)
            if near is None:
                raise ToolError(f"{self.name} is one of {', '.join(map(str, self.choices))}, not {clip(as_text(value), 80)!r}")
            return near
        return value

    def schema(self) -> dict[str, Any]:
        kind = KINDS[self.kind]
        return {**({"type": kind} if kind else {}), "description": self.title[0] + (f": {self.help[0]}" if self.help[0] else ""),
                **({"enum": list(self.choices)} if self.choices else {}), **({"default": self.usual} if self.usual is not None else {})}

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "title": list(self.title), "kind": self.kind, **({"help": list(self.help)} if any(self.help) else {}),
                **({"need": True} if self.need else {}), **({"choices": list(self.choices)} if self.choices else {}),
                **({"usual": self.usual} if self.usual is not None else {})}


YESNO = {**dict.fromkeys(("true", "yes", "on", "1", "1.0", "да"), True), **dict.fromkeys(("false", "no", "off", "0", "0.0", "нет"), False)}
_KIND = {"number": "a number", "yesno": "yes or no", "list": "a list", "record": "a record", "file": "a file that the row carries"}


def _read(text: str, other: Any = ...) -> Any:
    try:
        return json.loads(text, strict=False)
    except ValueError:
        if other is ...:
            raise
        return other


@dataclass(frozen=True)
class Action:
    """What can be done in an app."""

    name: str
    title: tuple[str, str]
    fields: Mapping[str, Field]
    help: tuple[str, str] = ("", "")
    method: str = "GET"
    path: str = ""
    sends: Mapping[str, Any] = field(default_factory=dict)  # what goes with the request beside the fields (``BODIES``)
    body: str = "json"  # where the fields go by themselves
    placed: frozenset[str] = frozenset()  # the fields that the address or a formula takes
    answer: str = "auto"  # how the answer is taken (``http.FORMS``)
    gives: str = ""  # a formula: what the step gives of the answer (``$json``)
    rows: str = ""  # a formula: the rows of one page of a list
    pages: Mapping[str, Any] = field(default_factory=dict)  # how to ask for the next page
    size: tuple[str, int, int] = ("", 0, 1)  # what says how many rows a page is to have, the most of them and the fewest
    does: str = ""
    reads: bool = False  # it changes nothing there
    again: bool = False  # doing it twice is the same as doing it once
    inside: bool = False  # it stays in the workspace

    @property
    def risk(self) -> str:
        return ("read" if self.reads else "internal") if self.inside else "network" if self.reads else "write"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "title": list(self.title), "risk": self.risk, **({"help": list(self.help)} if any(self.help) else {}),
                "fields": [f.to_dict() for f in self.fields.values()]}


@dataclass(frozen=True)
class Way:
    """One way to sign in to an app: what is asked of its owner, and what of it goes with a request."""

    name: str
    title: tuple[str, str]
    ask: Mapping[str, Field]
    secret: frozenset[str]
    help: tuple[str, str] = ("", "")
    headers: Mapping[str, str] = field(default_factory=dict)
    query: Mapping[str, str] = field(default_factory=dict)
    basic: tuple[str, str] | None = None
    oauth2: Mapping[str, Any] | None = None  # through a browser, or by an account of a service (``sign``)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "title": list(self.title), **({"help": list(self.help)} if any(self.help) else {}),
                "ask": [{**f.to_dict(), **({"secret": True} if f.name in self.secret else {})} for f in self.ask.values()],
                **({"browser": True} if self.oauth2 and not self.oauth2.get("grant") else {})}


@dataclass(frozen=True)
class App:
    name: str
    title: tuple[str, str]
    actions: Mapping[str, Action]
    ways: Mapping[str, Way] = field(default_factory=dict)
    about: tuple[str, str] = ("", "")
    docs: str = ""
    family: str = ""  # the connection that several apps of one house share (``google``)
    hosts: tuple[str, ...] = ()
    base: str = ""
    scopes: tuple[str, ...] = ()  # what a sign-in through a browser is to allow
    check: str = ""  # a request that says whether a connection works
    who: str = ""  # a formula: whose it is, from the answer to it
    fault: str = ""  # a formula: what an answer that looks fine says is wrong
    hints: Mapping[str, str] = field(default_factory=dict)  # a word of an error, and what to do about it
    headers: Mapping[str, str] = field(default_factory=dict)  # what goes with every request
    own: bool = False  # it is described in the workspace

    # -- what a connection knows (``connections``) --------------------------------------------------------------------------
    @property
    def of(self) -> str:
        """The name of the connections to it."""
        return self.family or self.name

    @property
    def values(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(v for w in self.ways.values() for v in w.ask))

    def way(self, made: Mapping[str, Any]) -> Way | None:
        """How a connection signs in: as it says (``how``), else the first way there is."""
        if not self.ways:
            return None
        how = str(made.get("how") or next(iter(self.ways)))
        if how not in self.ways:
            raise ToolError(f"{self.title[0]} is not signed in to by {how!r}: there are {', '.join(self.ways)}")
        return self.ways[how]

    def needs(self, made: Mapping[str, Any]) -> list[str]:
        """The values that a connection is to have."""
        way = self.way(made)
        return [] if way is None else [*(f.name for f in way.ask.values() if f.need), *(["refresh"] if way.oauth2 and not way.oauth2.get("grant") else [])]

    def sign(self, connections: Connections, name: str, made: Mapping[str, Any]) -> Signed:
        """What a connection adds to a request."""
        way = self.way(made)
        if way is None:
            return Signed(hosts=self.hosts)
        values = {k: way.ask[k].usual if not v and k in way.ask and way.ask[k].usual is not None else v
                  for k, v in connections.values(name, self).items()}
        values = {k: _cleaned(v, way.ask[k].kind if k in way.ask else "") for k, v in values.items()}
        hidden = {values[k] for k in way.secret if values.get(k)}
        if way.oauth2:
            from .sign import access
            values["access"] = access(connections, name, made, self, way, values)
            hidden.add(values["access"])
        hosts = [_filled(h, values) for h in self.hosts]
        if made.get("base"):  # one's own server of the same kind, or what stands before it
            hosts.append("{0.scheme}://{0.netloc}".format(urllib.parse.urlsplit(str(made["base"]))))
        said = {"headers": {**self.headers, **way.headers}, "query": way.query, **({"basic": way.basic} if way.basic else {})}
        signed = connections.plain(said, tuple(h for h in hosts if h), values)
        base = str(made.get("base") or "").rstrip("/") or _filled(self.base, values)
        return replace(signed, values={**values, "base": base}, secrets=tuple(v for v in hidden if len(v) >= 6))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "title": list(self.title), "about": list(self.about), "of": self.of, **({"docs": self.docs} if self.docs else {}),
                "ways": [w.to_dict() for w in self.ways.values()], "actions": [a.to_dict() for a in self.actions.values()],
                **({"own": True} if self.own else {})}


def _filled(text: str, values: Mapping[str, str]) -> str:
    return _PLACE.sub(lambda m: str(values.get(m.group(1), "")), text)


def _cleaned(value: Any, kind: str) -> str:
    """The address of a site as it stands in an address: without what a person copied with it."""
    said = str(value or "").strip()
    if kind == "site" and said:
        said = said if "://" in said else f"https://{said}"
        parts = urllib.parse.urlsplit(said)
        return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"
    return urllib.parse.urlsplit(said if "://" in said else f"https://{said}").netloc if kind == "host" and said else said


# -- one call --------------------------------------------------------------------------------------------------------------------
def _when(run: Any, args: list[Any]) -> Any:
    """``$time(value)``: a time as services take it (``2026-12-28T10:00:00.000+03:00``), whatever form it was written in."""
    day = None if not args or args[0] in (None, "", undefined) else moment(args[0], run.zone)
    if day is not None and not day.valid:
        raise ToolError(f"{clip(as_text(args[0]), 60)!r} is no time")
    return day.iso() if day is not None else None


def _day(run: Any, args: list[Any]) -> Any:
    """``$day(value)``: the day of a time; ``$day(value, 1)``: the one after it."""
    day = _when(run, args)
    if day is None:
        return None
    made = moment(day, run.zone)
    return made.moved({"days": args[1]}).iso(part="day") if made is not None and len(args) > 1 else day[:10]


def _is_day(run: Any, args: list[Any]) -> bool:
    """``$isDay(value)``: whether a time was written as a day alone."""
    return bool(args) and bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_text(args[0]).strip()))


HELPS = {"$time": script.Native(_when, "$time"), "$day": script.Native(_day, "$day"), "$isDay": script.Native(_is_day, "$isDay")}


class Api:
    """The requests of one call to an app: signed, and with what the app says of failures."""

    def __init__(self, app: App, signed: Signed, t: ToolCtx, name: str = "") -> None:
        self.app, self.signed, self.t, self.name = app, signed, t, name
        self.base = signed.values.get("base") or app.base
        self.zone = str(t.ctx.h("zone", "") or "") if t.ctx is not None else ""  # where a time without a zone is meant
        self.last: Answer | None = None  # the last answer, for what its headers say

    def send(self, line: str, *, answer: str = "auto", into: str = "data", repeat: bool = False, timeout: float = SECONDS,
             raw: bytes | None = None, **what: Any) -> Any:
        """What one request gives (``"GET /files"``; a whole address goes there). ``what``: the query, the headers and the
        body, as ``http_request`` takes them; ``raw``: the bytes of a body. ``repeat``: it changes nothing, or may be done
        twice."""
        method, _, path = line.partition(" ")
        method, reads = method.upper(), method.upper() in READS or repeat
        url = path if re.match(r"https?://", path) else self.base + path
        empty = what.get("json") == {} and method not in READS and not any(what.get(k) for k in ("form", "parts", "text", "file"))
        body, kind = (raw, str(what.get("type") or "")) if raw is not None else (b"{}", "application/json") if empty else body_of(self.t, what)
        headers = {**dict(_pairs(what.get("headers"))), **({"Content-Type": kind} if body is not None and kind else {})}
        hidden = self.signed.secrets
        try:
            got = send(Request(method, address(url, what.get("query"), str(what.get("arrays") or "")), headers, body, timeout, True, reads),
                       self.t, self.signed if self.signed.hosts else None)
        except ToolError as exc:
            raise type(exc)(without(str(exc), hidden)) from None
        for secret in hidden:
            got.body = got.body.replace(secret.encode("utf-8"), HIDDEN.encode())
        self.last = got
        if not 200 <= got.status < 300:
            raise self._told(str(failed(got, hidden)), got.status)
        try:
            value = taken(got, self.t, form_of(got, answer), into)
        except ToolError as exc:
            raise exc if reads else Done(f"the request was done (HTTP {got.status}), and {exc}") from None
        why = self.count(self.app.fault, {"$json": value}) if self.app.fault and isinstance(value, dict) else None
        if why:
            raise self._told(f"{self.app.title[0]}: {clip(as_text(why), 500)}")
        return value

    def _told(self, said: str, status: int = 0) -> ToolError:
        """What an app says is wrong, and what is known to help."""
        hint = next((h for word, h in self.app.hints.items() if word in said), "")
        if not hint and status == 401:
            hint = f"it does not take the secret of the connection: neuronium connect {self.name}" if self.name else ""
        return ToolError(f"{said} ({hint})" if hint else said)

    def count(self, formula: Any, names: Mapping[str, Any]) -> Any:
        """A formula of a description (it begins with "="), or a value as it is; what a formula cannot find is nothing."""
        if not isinstance(formula, str) or not formula.startswith("="):
            return formula
        try:
            return plain(script.value(formula[1:].strip(), {**HELPS, **names}, script.Run(zone=self.zone), lenient=True))
        except (script.ScriptError, script.Thrown, script.Limit) as exc:
            raise ToolError(f"the description of {self.app.title[0]} counts something wrong: {exc}") from None

    def made(self, value: Any, names: Mapping[str, Any]) -> Any:
        """What a description says is sent, counted; what comes to nothing is left out."""
        if isinstance(value, dict):
            return {k: v for k, one in value.items() if (v := self.made(one, names)) is not None}
        if isinstance(value, list):
            return [v for one in value if (v := self.made(one, names)) is not None]
        return self.count(value, names)

    # -- an action that is a request ---------------------------------------------------------------------------------------------
    def do(self, action: Action, given: dict[str, Any]) -> Any:
        if action.does:
            return DOES[action.does](self, given)
        names = {**{k: undefined if v is None else v for k, v in given.items()},  # (a field that is not filled in is sent by no formula)
                 "$values": {k: v for k, v in self.signed.values.items() if v not in self.signed.secrets}}
        sent: dict[str, Any] = {k: self.made(v, names) for k, v in action.sends.items()}
        for f in action.fields.values():
            value = given.get(f.name)
            if f.name in action.placed or value is None or f.to == "-":  # (it is only read by the formulas of others)
                continue
            where, _, to = (f.to or f.name).rpartition(":")
            _put(sent.setdefault(where or action.body, {}), to, self.count(f.make, {**names, "value": value}) if f.make else value)
        path = _PLACE.sub(lambda m: urllib.parse.quote(as_text(given.get(m.group(1)) or ""), safe=""), action.path)
        if action.method not in READS and action.body == "json" and not any(k in sent for k in ("json", "form", "parts", "text", "file")):
            sent["json"] = {}
        line = f"{action.method} {path}"
        if not action.rows:
            value = self.send(line, answer=action.answer, into=str(given.get("into") or "data"), repeat=action.reads or action.again, **sent)
            return self.count(action.gives, {**names, "$json": value}) if action.gives else value
        return self._listed(action, line, sent, names)

    def _listed(self, action: Action, line: str, sent: dict[str, Any], names: Mapping[str, Any]) -> list[Any]:
        """The rows of a list, page after page, up to as many as were asked for."""
        most = None if names.get("all") else max(1, int(names.get("limit") or LIMIT))
        rows: list[Any] = []
        for page in range(1, PAGES + 1):
            if action.size[0]:
                where, _, to = action.size[0].rpartition(":")
                _put(sent.setdefault(where or action.body, {}), to, action.size[1] if most is None else max(action.size[2], min(action.size[1], most - len(rows))))
            value = self.send(line, repeat=True, **sent)
            assert self.last is not None
            seen = {**names, "$json": value, "$headers": self.last.headers, "$page": page}
            found = self.count(action.rows, seen)
            rows += found if isinstance(found, list) else [found] if found is not None else []
            if most is not None and len(rows) >= most:
                return rows[:most]
            seen["$count"] = len(rows)
            more = next_page(self, action.pages, seen) if found else {}
            if not more:
                break
            if more.get("next"):
                line, sent = f"{action.method} {more['next']}", {k: v for k, v in sent.items() if k == "headers"}
                action = replace(action, size=("", 0, 1))
            for where, fields_ in more.items():
                if where != "next":
                    for to, v in fields_.items():
                        _put(sent.setdefault(where, {}), to, v)
        return rows


def next_page(api: Api, pages: Mapping[str, Any], seen: Mapping[str, Any]) -> dict[str, Any]:
    """What the request for the next page has: another address, or other fields; nothing when there are no more."""
    if pages.get("next") == "link":  # where the headers of the answer name it, as GitHub does
        m = re.search(r'<([^>]+)>\s*;[^,]*\brel="?next"?', str(seen["$headers"].get("link") or ""))
        return {"next": m.group(1)} if m else {}
    if pages.get("next"):
        url = api.count(pages["next"], seen)
        return {"next": url} if isinstance(url, str) and url.strip() else {}
    made = {k: {n: v for n, one in pages[k].items() if (v := api.count(one, seen)) not in (None, "", False)}
            for k in ("query", "json", "form") if isinstance(pages.get(k), dict)}
    return {k: v for k, v in made.items() if v}


def _put(record: Any, to: str, value: Any) -> None:
    """Writes a value into a record at a place in it: ``message.body``."""
    if not isinstance(record, dict) or value is None:
        return
    *inner, last = to.split(".")
    for part in inner:
        record = record.setdefault(part, {})
        if not isinstance(record, dict):
            return
    record[last] = value


# -- reading a description -----------------------------------------------------------------------------------------------------------
_APP = {"app", "title", "about", "docs", "family", "hosts", "base", "ways", "scopes", "check", "who", "fault", "hints", "headers", "fields",
        "actions", "pages", "size", "note", "inside", "same"}
_ACTION = {"title", "help", "request", "need", "may", "fields", "answer", "gives", "rows", "pages", "size", "does", "reads", "again", "body",
           "note", *BODIES}
_FIELD = {"title", "help", "kind", "choices", "usual", "cut", "to", "make", "secret", "need"}
_WAY = {"title", "help", "ask", "headers", "query", "basic", "oauth2"}
_ANY = {"method": {"title": ["Method", "Метод"], "kind": "choice", "choices": ["GET", "POST", "PUT", "PATCH", "DELETE"], "usual": "GET"},
        "path": {"title": ["Path", "Путь"], "help": ["what comes after the address of the service: /items",
                                                     "то, что идёт после адреса сервиса: /items"]},
        "query": {"title": ["What is added after ?", "Что добавить после ?"], "kind": "record"},
        "json": {"title": ["The body", "Тело запроса"], "kind": "any"},
        "into": {"title": ["The field for the file", "Поле для файла"], "usual": "data"},
        "limit": {"title": ["How many at most", "Сколько, не больше"], "kind": "number", "usual": LIMIT},
        "all": {"title": ["All there are", "Все, что есть"], "kind": "yesno"}}  # fields that mean the same everywhere


def app_from(data: Any, *, shared: Mapping[str, Any] | None = None, own: bool = False) -> App:
    """An app as its description says; ``BadApp`` says what is wrong with it."""
    if not isinstance(data, dict) or not NAME.fullmatch(str(data.get("app") or "")):
        raise BadApp("a description of an app is a record with its name (\"app\"): small letters, digits and _")
    name = data["app"]
    _known(data, _APP, f"the app {name}")
    known = data.get("fields") or {}
    actions = {}
    for word, said in (data.get("actions") or {}).items():
        if not NAME.fullmatch(word) or "__" in word:
            raise BadApp(f"the action {word!r} is to be called by small letters, digits and _")
        actions[word] = _action(word, said, known, data)
    if data.get("base") and "request" not in actions:  # whatever the service can do that is not described
        actions["request"] = Action("request", ("Any request", "Любой запрос"), {
            k: _field(k, _ANY[k], need=k == "path") for k in ("method", "path", "query", "json", "into")}, does="any.request",
            help=("What the service can do and is not here", "То, что сервис умеет, а здесь не описано"))
    ways = {word: _way(word, said, shared or {}) for word, said in _ways(data.get("ways"), shared or {}).items()}
    for word in ("title", "actions"):
        if not data.get(word):
            raise BadApp(f"the app {name} has no {word}")
    pages = [str(v) for v in (data.get("check") or "", data.get("who") or "", data.get("fault") or "")]
    for formula in pages[1:]:
        _readable(formula, f"the app {name}")
    if pages[0] and pages[0] not in DOES and not re.match(r"(GET|POST) ", pages[0]):
        raise BadApp(f"the app {name}: \"check\" is to be a request that changes nothing: GET /me")
    return App(name, _two(data["title"]), actions, ways, _two(data.get("about")), str(data.get("docs") or ""), str(data.get("family") or ""),
               tuple(str(h) for h in data.get("hosts") or ()), str(data.get("base") or "").rstrip("/"), tuple(data.get("scopes") or ()),
               *pages, hints=dict(data.get("hints") or {}), headers=dict(data.get("headers") or {}), own=own)


def _known(data: Mapping[str, Any], known: Iterable[str], where: str) -> None:
    if odd := sorted(set(data) - set(known)):
        raise BadApp(f"{where}: {', '.join(odd)} {'is' if len(odd) == 1 else 'are'} not known (there are: {', '.join(sorted(known))})")


def _two(said: Any) -> tuple[str, str]:
    """Words in two languages: English and Russian; one text is for both."""
    if isinstance(said, (list, tuple)) and len(said) == 2:
        return str(said[0]), str(said[1])
    return str(said or ""), str(said or "")


def _field(name: str, said: Any, *, need: bool = False) -> Field:
    if not isinstance(said, dict):
        raise BadApp(f"the field {name!r} is not described")
    _known(said, _FIELD, f"the field {name}")
    kind = str(said.get("kind") or ("choice" if said.get("choices") else "text"))
    if kind not in KINDS and kind not in ("site", "host"):
        raise BadApp(f"the field {name} is of the kind {kind!r}: there are {', '.join(KINDS)}")
    if not said.get("title"):
        raise BadApp(f"the field {name} has no title")
    _readable(str(said.get("make") or ""), f"the field {name}")
    try:
        if not re.compile(str(said.get("cut") or "()")).groups:
            raise BadApp(f"the field {name}: \"cut\" is to have what is meant in brackets: /d/([\\w-]+)")
    except re.error as exc:
        raise BadApp(f"the field {name}: \"cut\" is no pattern: {exc}") from None
    return Field(name, _two(said["title"]), _two(said.get("help")), kind, need or bool(said.get("need")), tuple(said.get("choices") or ()),
                 said.get("usual"), str(said.get("cut") or ""), str(said.get("to") or ""), str(said.get("make") or ""))


def _action(name: str, said: Any, known: Mapping[str, Any], app: Mapping[str, Any]) -> Action:
    where = f"the action {app['app']}.{name}"
    if not isinstance(said, dict):
        raise BadApp(f"{where} is to be a record")
    _known(said, _ACTION, where)
    if not said.get("title"):
        raise BadApp(f"{where} has no title")
    if bool(said.get("does")) == bool(said.get("request")):
        raise BadApp(f"{where} is to have a \"request\" (POST /path), or the function that does it (\"does\")")
    if said.get("does") and said["does"] not in DOES:
        raise BadApp(f"{where}: there is no function {said['does']!r}")
    own = said.get("fields") or {}
    needed, more = list(said.get("need") or ()), list(said.get("may") or ())
    if said.get("rows") or said.get("does") and "limit" in more:
        more += [w for w in ("limit", "all") if w not in more]
    if said.get("answer") == "file" and "into" not in more:
        more.append("into")
    fields = {}
    for word in dict.fromkeys([*needed, *more]):
        mine = own.get(word) or {}
        # (one that the action, or the app, names itself has nothing to do with the common one of the same name)
        there = known.get(word) or ({} if isinstance(mine, dict) and mine.get("title") else _ANY.get(word) or {})
        if word not in own and not there:
            raise BadApp(f"{where}: the field {word!r} is not described")
        fields[word] = _field(word, {**there, **mine} if isinstance(mine, dict) else mine, need=word in needed)
    if odd := sorted(set(own) - set(fields)):
        raise BadApp(f"{where}: {', '.join(odd)} is described and neither needed nor allowed (\"need\", \"may\")")
    method, _, path = str(said.get("request") or "").partition(" ")
    sends = {k: said[k] for k in BODIES if k in said}
    rows = str(said.get("rows") or "")
    read = {"into", "limit", "all"} | set(_PLACE.findall(path)) | {n for f in _formulas(sends) for n in _names(f, where)}
    if odd := sorted(set(_PLACE.findall(path)) - set(fields)):
        raise BadApp(f"{where}: its address has {', '.join(odd)}, which is no field of it")
    for formula in (rows, str(said.get("gives") or "")):
        _readable(formula, where)
    pages = (said.get("pages") or app.get("pages") or {}) if rows else {}
    for formula in _formulas(pages):
        _readable(formula, where)
    size = (said.get("size") or app.get("size") or ("", 0)) if rows else ("", 0)
    size = (str(size[0]), int(size[1]), int(size[2]) if len(size) > 2 else 1)
    method = method.upper()
    return Action(name, _two(said["title"]), fields, _two(said.get("help")), method or "GET", path, sends,
                  str(said.get("body") or ("query" if method in (*READS, "DELETE") else next((k for k in ("form", "parts") if k in sends), "json"))),
                  frozenset(w for w in read if not (fields[w].to if w in fields else "")), str(said.get("answer") or "auto"),
                  str(said.get("gives") or ""), rows, pages, size, str(said.get("does") or ""),
                  bool(said.get("reads", not said.get("does") and method in READS)), bool(said.get("again")), bool(app.get("inside")))


def _formulas(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.startswith("=") else []
    found = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [f for v in found for f in _formulas(v)]


def _names(formula: str, where: str) -> Iterable[str]:
    _readable(formula, where)
    return script.reads(formula[1:].strip())[0]


def _readable(formula: str, where: str) -> None:
    if formula and not formula.startswith("="):
        raise BadApp(f"{where}: {clip(formula, 60)!r} is to be a formula: it begins with \"=\"")
    try:
        if formula:
            script.reads(formula[1:].strip())
    except script.ScriptError as exc:
        raise BadApp(f"{where}: the formula {clip(formula, 80)!r} cannot be read: {exc}") from None


def _ways(said: Any, shared: Mapping[str, Any]) -> dict[str, Any]:
    """The ways to sign in: described here, or the names of ones that several apps have."""
    if isinstance(said, list):
        if odd := [w for w in said if w not in shared]:
            raise BadApp(f"there is no way to sign in called {odd[0]!r}: there are {', '.join(shared)}")
        return {str(w): shared[w] for w in said}
    return dict(said or {})


def _way(name: str, said: Any, shared: Mapping[str, Any]) -> Way:
    if not isinstance(said, dict):
        raise BadApp(f"the way to sign in {name!r} is to be a record")
    _known(said, _WAY, f"the way to sign in {name}")
    ask = {k: _field(k, {"need": True, **v}) for k, v in (said.get("ask") or {}).items()}
    basic = said.get("basic")
    return Way(name, _two(said.get("title") or name), ask, frozenset(k for k, v in (said.get("ask") or {}).items() if v.get("secret")),
               _two(said.get("help")), dict(said.get("headers") or {}), dict(said.get("query") or {}),
               (str(basic[0]), str(basic[1])) if basic else None, said.get("oauth2"))


# -- the apps there are ----------------------------------------------------------------------------------------------------------------
class Apps(dict[str, App]):
    """The apps of a workspace by their names. ``wrong``: the files of its own that cannot be read, and why."""

    def __init__(self) -> None:
        super().__init__()
        self.wrong: dict[str, str] = {}

    def house(self, name: str) -> list[App]:
        """The apps that a connection may be to: one, or all of a family (``google``)."""
        return [a for a in self.values() if name in (a.name, a.family)]


def apps_of(home: Path | None = None) -> Apps:
    """The apps that come with Neuronium, and the ones described in a workspace (``.neuronium/apps``)."""
    from . import databases, google, letters, notion, others  # noqa: F401 - what descriptions name in ``does``
    found = Apps()
    for app in _packaged():
        found[app.name] = app
    for file in sorted((home / "apps").glob("*.json")) if home is not None and (home / "apps").is_dir() else ():
        try:
            app = app_from(json.loads(file.read_text(encoding="utf-8")), shared=_shared(), own=True)
        except (OSError, ValueError) as exc:
            found.wrong[file.name] = str(exc)
            continue
        found[app.name] = app
    return found


_KEPT: list[App] = []


def _packaged() -> list[App]:
    if not _KEPT:
        said = {f.name[:-5]: json.loads(f.read_text(encoding="utf-8")) for f in resources.files(__package__).joinpath("catalog").iterdir()
                if f.name.endswith(".json") and not f.name.startswith("_")}
        for name in sorted(said):  # (one that does the same as another takes its fields and its actions)
            other = said.get(str(said[name].get("same") or ""), {})
            _KEPT.append(app_from({**{k: other[k] for k in ("fields", "actions") if k in other}, **said[name]}, shared=_shared()))
    return _KEPT


def _shared() -> dict[str, Any]:
    return json.loads(resources.files(__package__).joinpath("catalog/_ways.json").read_text(encoding="utf-8"))


def tried(app: App, connections: Connections, name: str, t: ToolCtx) -> str:
    """Asks an app whether it takes a connection (``ToolError``: why not), and gives whose it is, where the app says."""
    signed, way = connections.sign(name, app), app.way(connections.get(name))
    if not app.check or way is not None and way.oauth2 and way.oauth2.get("grant"):
        return ""  # (an account of a service was given its pass a moment ago: that is the answer)
    where = app.check.partition(" ")[2]
    if "://" in where:
        signed = replace(signed, hosts=(*signed.hosts, host_of(where)))
    api = Api(app, signed, t, name)
    try:
        got = DOES[app.check](api, {}) if app.check in DOES else api.send(app.check, repeat=True)
        return as_text(api.count(app.who, {"$json": got}) or "") if app.who else ""
    except ToolError as exc:
        raise type(exc)(without(str(exc), signed.secrets)) from None


# -- as tools ------------------------------------------------------------------------------------------------------------------------------
def app_tools(apps: Apps, connections: Connections) -> list[Tool]:
    return [_tool(app, action, connections) for app in apps.values() for action in app.actions.values()]


def tool_name(app: str, action: str) -> str:
    return f"{PREFIX}{app}__{action}"


def _tool(app: App, action: Action, connections: Connections) -> Tool:
    def ready(a: Mapping[str, Any]) -> dict[str, Any]:
        given = {f.name: f.read(a.get(f.name)) for f in action.fields.values()}
        given = {k: action.fields[k].usual if v is None else v for k, v in given.items()}
        if missing := [f.name for f in action.fields.values() if f.need and given[f.name] is None]:
            raise ToolError(f"{app.title[0]}: {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing")
        return given

    def check(a: dict[str, Any], t: ToolCtx) -> None:
        ready(a)
        if app.ways:
            connections.named(app, str(a.get("connection") or ""), complete=True)

    def run(a: dict[str, Any], t: ToolCtx) -> Any:
        given = ready(a)
        name = connections.named(app, str(a.get("connection") or "")) if app.ways else ""
        signed = connections.sign(name, app) if name else Signed(hosts=app.hosts)
        try:
            return Api(app, signed, t, name).do(action, given)
        except ToolError as exc:
            raise type(exc)(without(str(exc), signed.secrets)) from None

    def risk(a: Mapping[str, Any]) -> str:
        if action.does == "any.request":
            return "network" if str(a.get("method") or "GET").upper() in READS else action.risk
        if action.does == "sql.query":
            from .databases import only_reads
            return "network" if only_reads(as_text(a.get("query") or "")) else action.risk
        return action.risk
    fields = {f.name: f.schema() for f in action.fields.values()}
    if app.ways:
        fields["connection"] = {"type": "string", "description": f"the name of the connection to {app.title[0]}, when there are several"}
    return Tool(tool_name(app.name, action.name), f"{app.title[0]}: {action.title[0]}" + (f". {action.help[0]}" if action.help[0] else ""),
                schema(fields, [f.name for f in action.fields.values() if f.need]), run, action.risk, source="app",
                meta={"by_hand": True, "timed": True, "app": app.name, "action": action.name}, check=check, risk_for=risk)


@does("any.request")
def any_request(api: Api, a: dict[str, Any]) -> Any:
    """Whatever a service can do that is not described: a request to it, signed."""
    path = str(a["path"])
    return api.send(f"{a['method']} {path if '://' in path or path[:1] == '/' else '/' + path}", into=str(a.get("into") or "data"),
                    **{k: a[k] for k in ("query", "json") if a.get(k) is not None})
