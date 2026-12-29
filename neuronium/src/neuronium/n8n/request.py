"""The node of n8n that sends a request, as a step ``http_request`` here."""
from __future__ import annotations

import json
import re
from typing import Any

from .. import script
from . import texts
from .canvas import Node
from .lay import CannotBe, Laying, maker
from .texts import as_code, field, group, is_counted, text

# how the general credentials sign, by the name of their kind there
SIGNS = {"httpHeaderAuth": "header", "headerAuth": "header", "httpBearerAuth": "bearer", "httpQueryAuth": "query", "queryAuth": "query",
         "httpBasicAuth": "basic", "basicAuth": "basic", "httpCustomAuth": "custom", "httpTemplatedCustomAuth": "custom",
         "httpMultipleHeadersAuth": "header", "oAuth2Api": "oauth2", "oAuth2": "oauth2", "oAuth1Api": "oauth1", "oAuth1": "oauth1",
         "httpDigestAuth": "digest", "digestAuth": "digest"}
KEYS = re.compile(r"^(authorization|cookie|.*(api[-_]?key|token|secret).*)$", re.I)
_KNOWN = {"$response", "$pageCount", "$request"}  # what the formulas for the next page are given


@maker("httpRequest")
def request(n: Node, b: Laying) -> None:
    args = arguments(n, b)
    more = args.pop("$", {})
    b.tool(n, "http_request", args, **more)


def arguments(n: Node, b: Laying) -> dict[str, Any]:
    """The arguments of a request; under ``$``, what the step is told beside them (so many at once, one every so often)."""
    has, options = n.has, n.has.get("options") or {}
    old = n.version < 3
    url = has.get("url") if has.get("url") is not None else _joined(has.get("baseUrl"), has.get("path"))
    if not str(url or "").strip("= "):
        raise CannotBe("it does not say where the request goes")
    args: dict[str, Any] = {"method": text(has.get("requestMethod" if old else "method") or "GET"), "url": _address(url)}
    if args["method"] == "GET":
        del args["method"]
    args.update(_old_settings(n) if old else _settings(n))
    response = _inside(options.get("response"), "response") if not old else {
        "fullResponse": options.get("fullResponse"), "neverError": options.get("ignoreResponseCode"),
        "responseFormat": {"string": "text"}.get(str(has.get("responseFormat") or "json"), has.get("responseFormat") or "json"),
        "outputPropertyName": has.get("dataPropertyName")}
    form = str(response.get("responseFormat") or "autodetect")
    if form not in ("autodetect", ""):
        args["answer"] = form
    if form != "json" and response.get("outputPropertyName") not in (None, "", "data"):
        args["into"] = field(response["outputPropertyName"])
    if response.get("fullResponse"):
        args["whole"] = True
    if response.get("neverError") or options.get("neverError"):
        args["any_status"] = True
    if isinstance(options.get("timeout"), (int, float)):
        args["timeout"] = options["timeout"] / 1000 if options["timeout"] % 1000 else options["timeout"] // 1000
    elif is_counted(options.get("timeout")):
        args["timeout"] = texts.formula(f"{as_code(options['timeout'])} / 1000")
    redirect = _inside(options.get("redirect"), "redirect")
    if redirect.get("followRedirects") is False and "redirect" in options:
        args["redirects"] = False
    arrays = {"brackets": "brackets", "indicesBrackets": "indices"}.get(str(options.get("queryParameterArrays") or ""))
    if arrays:
        args["arrays"] = arrays
    pages = _pages(_inside(options.get("pagination"), "pagination"))
    if pages:
        args["pages"] = pages
    if options.get("allowUnauthorizedCerts"):
        b.say(n, "there it goes on when a service cannot prove who it is (its certificate is not valid); here it does not")
    if options.get("proxy"):
        b.say(n, "there it goes through a proxy of its own; here through the one of the machine, when it has one")
    if has.get("provideSslCertificates"):
        raise CannotBe("it proves who it is with a certificate of its own")
    _sign(n, b, args, host_of(url))
    pace = _inside(options.get("batching"), "batch")
    more: dict[str, Any] = {}
    if pace:
        size, rest = _count(pace.get("batchSize"), 50), _count(pace.get("batchInterval"), 1000)
        more = {"at_once": max(1, size), "pace": round(rest / 1000 / max(1, size), 3)} if size > 0 else {}
    return {**args, **({"$": more} if more else {})}


def _inside(value: Any, name: str) -> dict[str, Any]:
    """``{"response": {"response": {…}}}``: a group of settings that a person opened there."""
    found = value.get(name) if isinstance(value, dict) else None
    return found if isinstance(found, dict) else {}


def _joined(base: Any, path: Any) -> Any:
    return f"{str(base or '').rstrip('/')}/{str(path or '').lstrip('/=')}" if base else None


def _address(url: Any) -> Any:
    made = text(url)
    return made.strip() if isinstance(made, str) else made


def host_of(url: Any) -> str:
    """The host of an address, as far as it is written out; "" when it is counted."""
    m = re.match(r"=?\s*https?://([^/?#\s]+)", str(url or ""), re.I)
    host = m.group(1).rpartition("@")[2].partition(":")[0].lower() if m else ""
    return host if re.fullmatch(r"[\w.-]+\.[a-z]{2,}|localhost", host) else ""


# -- what is sent ---------------------------------------------------------------------------------------------------------------
def _settings(n: Node) -> dict[str, Any]:
    has = n.has
    out: dict[str, Any] = {}
    if has.get("sendQuery"):
        out["query"] = _json(has.get("jsonQuery")) if has.get("specifyQuery") == "json" else _record(group(has.get("queryParameters"), "parameters"))
    if has.get("sendHeaders"):
        out["headers"] = _json(has.get("jsonHeaders")) if str(has.get("specifyHeaders")).strip("=") == "json" else \
            _record(group(has.get("headerParameters"), "parameters"))
    if has.get("sendBody"):
        out.update(_body(n))
    if out.get("json") not in (None, "", {}) and isinstance(out.get("headers"), dict):  # it is said by itself
        out["headers"] = {k: v for k, v in out["headers"].items() if not (k.lower() == "content-type" and v == "application/json")}
    return {k: v for k, v in out.items() if v not in (None, "", {}, [])}


def _body(n: Node) -> dict[str, Any]:
    has = n.has
    kind = str(has.get("contentType") or "json")
    given = group(has.get("bodyParameters"), "parameters")
    if kind == "json":
        if str(has.get("specifyBody") or "keypair").strip("=") == "json":
            return {"json": _json(has.get("jsonBody", '={\n  "my_field_1": "value"\n}'), kept=True)}
        return {"json": _record(given)}
    if kind == "form-urlencoded":
        return {"form": text(has.get("body")) if has.get("specifyBody") == "string" else _record(given)}
    if kind == "multipart-form-data":
        return {"parts": _parts(given)}
    if kind == "binaryData":
        return {"file": _file(has.get("inputDataFieldName") or "data")}
    said = str(has.get("rawContentType") or "text/html")
    return {"text": text(has.get("body")), "type": text(has.get("rawContentType") or "text/html") if "/" in said or is_counted(said) else
            "application/json" if said.lower() == "json" else said}


def _file(name: Any) -> str:
    name = str(name or "data").strip()
    return texts.formula(f"$binary.{name}" if re.fullmatch(r"[A-Za-z_]\w*", name) else f"$binary[{as_code(name)}]")


def _parts(given: list[dict[str, Any]]) -> Any:
    pairs = [(field(p.get("name")), _file(p.get("inputDataFieldName") or "data") if p.get("parameterType") == "formBinaryData" else
              text(p.get("value", ""))) for p in given]
    pairs = [p for p in pairs if p[0]]
    return dict(pairs) if len({k for k, _ in pairs}) == len(pairs) else [{"name": k, "value": v} for k, v in pairs]


def _record(given: list[dict[str, Any]]) -> dict[str, Any]:
    """``[{"name", "value"}]`` as a record; what has no name is left out."""
    return {str(name): text(p.get("value", "")) for p in given if (name := text(p.get("name")))}


def _json(value: Any, kept: bool = False) -> Any:
    """What was written as JSON: a record when it can be read as it stands; one with formulas in it stays a text that is
    filled in (``kept``), or is read once it is."""
    if isinstance(value, (dict, list)):
        return text(value)
    said = str(value or "").strip()
    if not is_counted(said):
        try:
            return json.loads(said.removeprefix("=") or "{}", strict=False)
        except ValueError:
            return text(said) if kept else formula_of(said)
    return text(said) if kept or texts.code_of(said) else formula_of(said)


def formula_of(said: str) -> str:
    return texts.formula(f"JSON.parse({as_code(said)})")


def _old_settings(n: Node) -> dict[str, Any]:
    """The first two versions of the node named its settings in another way."""
    has, options = n.has, n.has.get("options") or {}
    out: dict[str, Any] = {}
    written = bool(has.get("jsonParameters"))
    for name, key in (("query", "queryParameters"), ("headers", "headerParameters")):
        out[name] = _json(has.get(f"{key}Json")) if written and has.get(f"{key}Json") else _record(group(has.get(f"{key}Ui"), "parameter"))
    kind = str(options.get("bodyContentType") or "json")
    given = _json(has.get("bodyParametersJson"), kept=True) if written else _record(group(has.get("bodyParametersUi"), "parameter"))
    if has.get("sendBinaryData"):
        out["file"] = _file(str(has.get("binaryPropertyName") or "data").rpartition(":")[2])
    elif given not in ("", {}, None):
        out[{"json": "json", "form-urlencoded": "form", "multipart-form-data": "parts"}.get(kind, "text")] = given
        if kind == "raw":
            out["type"] = options.get("bodyContentCustomMimeType") or "text/plain"
    if options.get("useQueryString"):
        out["arrays"] = "brackets"
    return {k: v for k, v in out.items() if v not in (None, "", {}, [])}


# -- page after page --------------------------------------------------------------------------------------------------------------------
def _pages(said: dict[str, Any]) -> dict[str, Any]:
    mode = str(said.get("paginationMode") or "updateAParameterInEachRequest")
    if not said or mode == "off":
        return {}
    out: dict[str, Any] = {}
    given: dict[str, Any] = {}  # what the formulas read of the row
    if mode == "responseContainsNextURL":
        out["next"] = _paged(said.get("nextURL"), given)
        if not out["next"]:
            return {}
    else:
        for p in group(said.get("parameters"), "parameters"):
            where = {"body": "json", "headers": "headers"}.get(str(p.get("type") or "qs"), "query")
            if (name := field(p.get("name"))):
                out.setdefault(where, {})[name] = _paged(p.get("value"), given)
        if not out:
            return {}
    when = str(said.get("paginationCompleteWhen") or "responseIsEmpty")
    if when == "receiveSpecificStatusCodes" and said.get("statusCodesWhenComplete"):
        out["status"] = str(said["statusCodesWhenComplete"])
    elif when == "other" and said.get("completeExpression"):
        out["until"] = _paged(said["completeExpression"], given)
    if said.get("limitPagesFetched"):
        most = said.get("maxRequests", 100)
        out["most"] = most if isinstance(most, int) else text(most)
    if _count(said.get("requestInterval"), 0):
        out["pause"] = _count(said["requestInterval"], 0) / 1000
    if given:
        out["given"] = given
    return out


def _paged(value: Any, given: dict[str, Any]) -> Any:
    """A formula that is counted for every page (it begins with "="). What it reads of the row and of other steps is counted
    before the first request (``given``), and it names that."""
    if not is_counted(value):
        return text(value)
    code = as_code(value)
    code = code[1:-1] if texts.code_of(value) is not None else code
    try:
        names, steps = script.reads(code, "formula")
    except script.ScriptError:
        return "= " + code
    for step in re.findall(r"\$\(\s*(?:'[^']*'|\"[^\"]*\")\s*\)(?:\??\.[A-Za-z_]\w*(?:\([^()]*\))?|\[[^\[\]]*\])*", code) if steps else []:
        name = given.setdefault("$", {}).setdefault(step, f"given{len(given['$']) + 1}")
        code = code.replace(step, name)
        given[name] = texts.formula(step)
    given.pop("$", None)
    given.update({name: texts.formula(name) for name in sorted(names - _KNOWN) if name in ("$json", "$itemIndex", "$input", "$binary")})
    return "= " + code


# -- who sends it -------------------------------------------------------------------------------------------------------------------------
def _sign(n: Node, b: Laying, args: dict[str, Any], host: str) -> None:
    has = n.has
    how = str(has.get("authentication") or "none")
    if how == "genericCredentialType":
        kind = str(has.get("genericAuthType") or "")
        name = connection(b, n, SIGNS.get(kind, "header"), n.sign.get(kind, ""), host, kind)
    elif how == "predefinedCredentialType":
        kind = str(has.get("nodeCredentialType") or "")
        name = connection(b, n, app_of(kind), n.sign.get(kind, ""), host, kind)
    elif how in SIGNS:
        name = connection(b, n, SIGNS[how], next(iter(n.sign.values()), ""), host, how)
    else:
        name = ""
    if name:
        args["connection"] = name
        if not host:
            b.say(n, "its address is counted, so it does not say to which host its connection signs in: say so in the connection")
    for what, value in (args.get("headers") or {}).items() if isinstance(args.get("headers"), dict) else ():
        if KEYS.match(what) and isinstance(value, str) and "{{" not in value and value.strip():
            b.say(n, f"its key stands in the step itself (the header {what}): put it into a connection")


def app_of(kind: str) -> str:
    """The app that a credential of its own is for: ``openAiApi`` → ``openai``."""
    return re.sub(r"(OAuth2?Api|OAuth2|Api|AppToken|Token|Account)+$", "", kind).lower() or "service"


def connection(b: Laying, n: Node, how: str, called: str, host: str, kind: str) -> str:
    """The name of the connection that a node signs with, and what is known of it. The names that n8n gives by itself say
    nothing ("Header Auth account 2"): then it is called by the host."""
    general = how in SIGNS.values()
    if general and (not called or re.match(r"(header|bearer|query|basic|custom|unnamed|digest|oauth\d?)\b", called, re.I)):
        name = re.sub(r"^(?:www|api|app|backend|rest)\.|\.[a-z]+$", "", re.sub(r"^(?:www|api|app|backend|rest)\.", "", host)).replace(".", "_") or \
            (called or kind)
    elif general:
        name = called
    else:
        name = how
    return b.book.need(n, name, how, host, called)


def _count(value: Any, other: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return other
