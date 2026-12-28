"""Declarative HTTP API tools: an integration without writing code.

    "apis": {
      "crm_find_client": {
        "description": "Find a client in the CRM by name or tax id",
        "method": "GET",
        "url": "https://crm.internal/api/clients?q={query}",
        "headers": {"Authorization": "Bearer ${CRM_TOKEN}"},
        "params": {"query": "name or tax id"}
      }
    }

``{param}`` in the URL is filled (URL-encoded) from the call's arguments; ``${NAME}`` in headers is read
from the environment, so no secret is ever written in the config, and goes to the host of the ``url`` only. GET is a
``network`` risk, any other method a ``write`` — the default policy asks before it runs.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from typing import Any, Callable

from ..connections import Signed
from ..util import head_tail
from .base import Tool, ToolCtx, ToolError, schema
from .http import Request, failed, send

_PARAM = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def api_tools(apis: dict[str, dict[str, Any]], expand: Callable[[str], str]) -> list[Tool]:
    tools = []
    for name, spec in (apis or {}).items():
        if spec and not spec.get("disabled"):
            tools.append(_api_tool(name, spec, expand))
    return tools


def _api_tool(name: str, spec: dict[str, Any], expand: Callable[[str], str]) -> Tool:
    method = str(spec.get("method") or "GET").upper()
    url_tpl = str(spec.get("url") or "")
    params = spec.get("params") or {p: "value" for p in _PARAM.findall(url_tpl)}
    props = {p: {"type": "string", "description": str(d)} for p, d in params.items()}
    required = [p for p in _PARAM.findall(url_tpl)]
    risk = spec.get("risk") or ("network" if method == "GET" else "write")
    timeout = float(spec.get("timeout") or 30)
    parts = urllib.parse.urlsplit(_PARAM.sub("x", url_tpl))  # the headers go to this service, and on to no other
    host = f"{parts.scheme.lower()}://{parts.netloc.rpartition('@')[2].lower()}"

    def run(args: dict[str, Any], t: ToolCtx) -> str:
        used = set()

        def fill(m: re.Match) -> str:
            used.add(m.group(1))
            return urllib.parse.quote(str(args.get(m.group(1), "")), safe="")

        url = _PARAM.sub(fill, url_tpl)
        rest = {k: v for k, v in args.items() if k not in used}
        body = None
        if method == "GET" and rest:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode({k: str(v) for k, v in rest.items()})
        elif method != "GET":
            body = json.dumps(rest if spec.get("body") is None else _render(spec["body"], args),
                              ensure_ascii=False).encode("utf-8")
        mine = {str(k): expand(str(v)) for k, v in (spec.get("headers") or {}).items()}
        signed = Signed(mine, hosts=(host,), secrets=tuple(v for k, v in mine.items() if "${" in str(spec["headers"][k])))
        try:
            got = send(Request(method, url, {} if body is None else {"Content-Type": "application/json"}, body, timeout,
                               repeats=risk in ("read", "network")), t, signed)
        except ToolError as exc:
            raise type(exc)(f"{name}: {exc}") from None
        if not 200 <= got.status < 300:
            raise ToolError(f"{name}: {failed(got, signed.secrets)}")
        said = got.data()
        return head_tail(said if isinstance(said, str) else json.dumps(said, ensure_ascii=False, indent=1),
                         int(spec.get("max_chars") or 20_000))

    return Tool(f"api__{name}"[:64], str(spec.get("description") or f"{method} {url_tpl}"),
                schema(props, required), run, risk, source="api",
                meta={"method": method, "url": url_tpl, "timed": True})


def _render(template: Any, args: dict[str, Any]) -> Any:
    if isinstance(template, str):
        return _PARAM.sub(lambda m: str(args.get(m.group(1), "")), template)
    if isinstance(template, dict):
        return {k: _render(v, args) for k, v in template.items()}
    if isinstance(template, list):
        return [_render(v, args) for v in template]
    return template
