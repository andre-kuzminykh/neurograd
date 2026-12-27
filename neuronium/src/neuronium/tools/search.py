"""``web_search``: the web searched through a search API, for research a page address cannot start.

Set in the config's ``search`` section: ``provider`` is ``tavily`` (key in ``TAVILY_API_KEY``), ``brave`` (key in
``BRAVE_API_KEY``) or ``searxng`` (a SearXNG server of your own at ``base_url``, with its JSON format on; no key).
No provider, no tool. The key is read from the variable ``api_key_env`` names (or the provider's usual one) at each
call, never kept in the config, and never appears in a result or an error. A search sends its query to the
provider, so the tool's risk is ``network``: the permissions ask before it runs, unless they allow it.
"""
from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from .base import Tool, ToolCtx, ToolError, schema

Transport = Callable[[str, "bytes | None", "dict[str, str]", float], "tuple[int, bytes]"]
PROVIDERS = {"tavily": "TAVILY_API_KEY", "brave": "BRAVE_API_KEY", "searxng": ""}
MAX_K = 10


def urllib_transport(url: str, data: bytes | None, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - the configured provider's URL
            return resp.status, resp.read(2_000_000)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(200_000)


def _text(value: Any) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", str(value or ""))).split())


def search_tools(cfg: dict[str, Any], secret: Callable[[str], str], transport: Transport | None = None) -> list[Tool]:
    provider = str((cfg or {}).get("provider") or "").strip().lower()
    if not provider or provider == "none":
        return []
    if provider not in PROVIDERS:
        raise ValueError(f"unknown search provider {provider!r} ({', '.join(PROVIDERS)})")
    send = transport or urllib_transport
    timeout = float(cfg.get("timeout") or 20)
    default_k = max(1, min(MAX_K, int(cfg.get("k") or 5)))
    var = str(cfg.get("api_key_env") or PROVIDERS[provider])
    base = str(cfg.get("base_url") or "").rstrip("/")
    if provider == "searxng" and not base:
        raise ValueError("the searxng search provider needs search.base_url (your SearXNG server)")

    def run(args: dict[str, Any], t: ToolCtx) -> str:
        query = " ".join(str(args.get("query") or "").split())
        if not query:
            raise ToolError("web_search: an empty query")
        k = max(1, min(MAX_K, int(args.get("k") or default_k)))
        key = secret(var) if var else ""
        if var and not key:
            raise ToolError(f"web_search is not set up: the {provider} key is not in {var}")
        if provider == "tavily":
            url = base or "https://api.tavily.com"
            status, raw = send(f"{url}/search", json.dumps({"query": query, "max_results": k, "search_depth": "basic",
                                                            "include_answer": False}).encode(),
                               {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}, timeout)
        elif provider == "brave":
            url = base or "https://api.search.brave.com/res/v1"
            status, raw = send(f"{url}/web/search?{urllib.parse.urlencode({'q': query, 'count': k})}", None,
                               {"Accept": "application/json", "X-Subscription-Token": key}, timeout)
        else:
            status, raw = send(f"{base}/search?{urllib.parse.urlencode({'q': query, 'format': 'json'})}", None,
                               {"Accept": "application/json"}, timeout)
        try:
            data = json.loads(raw or b"{}")
        except ValueError:
            data = {}
        if status != 200 or not isinstance(data, dict):
            why = {401: "the key was refused", 403: "the key was refused, or the format is off",
                   429: "too many searches for now"}.get(status, f"HTTP {status}")
            raise ToolError(f"web_search ({provider}): {why}")
        if provider == "brave":
            items = [{"title": r.get("title"), "url": r.get("url"), "snippet": r.get("description")}
                     for r in ((data.get("web") or {}).get("results") or [])]
        else:
            items = [{"title": r.get("title"), "url": r.get("url"), "snippet": r.get("content")}
                     for r in data.get("results") or []]
        items = [i for i in items if i.get("url")][:k]
        if not items:
            return f"no results for: {query}"
        t.found += [i["url"] for i in items]
        lines = [f"{n}. {_text(i['title']) or i['url']}\n   {i['url']}\n   {_text(i['snippet'])[:500]}"
                 for n, i in enumerate(items, 1)]
        return f"results for: {query}\n\n" + "\n\n".join(lines) + \
            "\n\n(snippets only: open a page with http_get to read it)"

    return [Tool("web_search", "Search the web: the top results (title, address, a snippet) for a query. Use it to "
                               "find sources for a question; open the pages that matter with http_get.",
                 schema({"query": "string", "k": "integer"}, ["query"]), run, "network",
                 meta={"timed": True})]
