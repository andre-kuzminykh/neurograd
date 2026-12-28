"""Notion: a table's row as a record with the names of its columns, and the text of a page as Markdown.

Notion keeps every value in a wrapping of its own kind. Here a row is written as ``{"Name": "Ann", "Status": "Done"}``: what
kind a column is of is looked up in the table, and read back the same way.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from ..tools.base import ToolError
from ..tools.http import yes
from ..util import as_text
from . import LIMIT, Api, does
from .databases import conditions

TEXT_MOST = 1900  # letters of one piece of text, a little under what Notion takes
AT_ONCE = 100  # blocks of one request
DEEP = 4  # blocks inside blocks that are read
ID = re.compile(r"([0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12})", re.I)


def number(said: Any) -> str:
    """The number of a page or a table, out of its address too."""
    text = as_text(said).split("?v=")[0]
    found = ID.findall(text)
    if not found:
        raise ToolError(f"{text[:80]!r} is no page and no table of Notion: copy its address from the browser")
    return found[-1].replace("-", "").lower()


# -- values ---------------------------------------------------------------------------------------------------------------------------
def words(parts: Any) -> str:
    return "".join(str(p.get("plain_text") if p.get("plain_text") is not None else (p.get("text") or {}).get("content") or "") for p in parts or [])


def plain(prop: Mapping[str, Any]) -> Any:
    """A value of a page without its wrapping."""
    kind = str(prop.get("type") or "")
    v = prop.get(kind)
    if kind in ("title", "rich_text"):
        return words(v)
    if kind in ("select", "status"):
        return (v or {}).get("name")
    if kind == "multi_select":
        return [o.get("name") for o in v or []]
    if kind == "date":
        return None if not v else v.get("start") if not v.get("end") else {"start": v.get("start"), "end": v["end"]}
    if kind in ("people", "created_by", "last_edited_by"):
        found = [p.get("name") or (p.get("person") or {}).get("email") or p.get("id") for p in (v if isinstance(v, list) else [v] if v else [])]
        return found if kind == "people" else (found or [None])[0]
    if kind == "files":
        return [(f.get("file") or f.get("external") or {}).get("url") for f in v or []]
    if kind == "relation":
        return [r.get("id") for r in v or []]
    if kind == "formula":
        return plain(v) if (v or {}).get("type") == "date" else (v or {}).get((v or {}).get("type") or "")
    if kind == "rollup":
        inner = (v or {}).get("type") or ""
        return [plain(p) for p in v.get("array") or []] if inner == "array" else plain(v) if inner == "date" else (v or {}).get(inner)
    if kind == "unique_id":
        return "-".join(as_text(x) for x in ((v or {}).get("prefix"), (v or {}).get("number")) if x is not None)
    return v


def pieces(text: Any) -> list[dict[str, Any]]:
    said = as_text(text if text is not None else "")
    return [{"type": "text", "text": {"content": said[i:i + TEXT_MOST]}} for i in range(0, len(said), TEXT_MOST)]


def wrapped(kind: str, value: Any, name: str) -> dict[str, Any]:
    """A value as a column of a kind takes it."""
    empty = value in (None, "", [])
    several = value if isinstance(value, list) else [v.strip() for v in as_text(value).split(",") if v.strip()] if not empty else []
    if kind in ("title", "rich_text"):
        return {kind: pieces(value)}
    if kind == "number":
        try:
            return {kind: None if empty else value if isinstance(value, (int, float)) else float(as_text(value).replace(" ", "").replace(",", "."))}
        except ValueError:
            raise ToolError(f"{name} is to be a number, not {as_text(value)[:60]!r}") from None
    if kind in ("select", "status"):
        return {kind: None if empty else {"name": as_text(value)}}
    if kind == "multi_select":
        return {kind: [{"name": as_text(v)} for v in several]}
    if kind == "date":
        if isinstance(value, dict):
            return {kind: {k: v for k, v in value.items() if k in ("start", "end", "time_zone") and v}}
        start, _, end = as_text(value or "").partition("/")
        return {kind: None if empty else {"start": start.strip(), **({"end": end.strip()} if end.strip() else {})}}
    if kind == "checkbox":
        return {kind: yes(value)}
    if kind in ("url", "email", "phone_number"):
        return {kind: None if empty else as_text(value)}
    if kind in ("people", "relation"):
        return {kind: [v if isinstance(v, dict) else {"id": number(v) if kind == "relation" else as_text(v)} for v in several]}
    if kind == "files":
        return {kind: [v if isinstance(v, dict) else {"name": as_text(v).rpartition("/")[2][:100] or "file", "external": {"url": as_text(v)}} for v in several]}
    raise ToolError(f"{name} is counted by Notion itself ({kind}): nothing can be written there")


def _columns(api: Api, table: str) -> dict[str, str]:
    """What kind each column of a table is of."""
    return {n: str(p.get("type")) for n, p in (api.send(f"GET /databases/{table}").get("properties") or {}).items()}


def _filled(row: Mapping[str, Any], columns: Mapping[str, str]) -> dict[str, Any]:
    small = {n.strip().lower(): n for n in columns}
    out = {}
    for name, value in row.items():
        if (real := name if name in columns else small.get(str(name).strip().lower())) is None:
            raise ToolError(f"there is no column {name!r}: there are {', '.join(map(repr, columns))}")
        out[real] = wrapped(columns[real], value, real)
    return out


def row_of(page: Mapping[str, Any], style: str = "") -> dict[str, Any]:
    """A page as a record: its number, its name, its address, and the columns of its table."""
    if page.get("object") == "database":
        return {"id": page.get("id"), "name": words(page.get("title")), "url": page.get("url")}
    props = page.get("properties") or {}
    name = next((words(p.get("title")) for p in props.values() if p.get("type") == "title"), "")
    made = {_snake(k) if style == "property" else k: plain(p) for k, p in props.items()}
    return {"id": page.get("id"), "name": name, "url": page.get("url"), **made}


def _snake(name: str) -> str:
    said = re.sub(r"[^\x20-\x7e]", " ", name)
    said = re.sub(r"([a-z0-9])([A-Z])|([A-Z])([A-Z][a-z])", lambda m: f"{m.group(1) or m.group(3)}_{m.group(2) or m.group(4)}", said)
    return "property_" + re.sub(r"[^A-Za-z0-9]+", "_", said).strip("_").lower()


# -- a table --------------------------------------------------------------------------------------------------------------------------
_ASKS = {"=": "equals", "!=": "does_not_equal", "has": "contains", "starts": "starts_with", "ends": "ends_with", "empty": "is_empty",
         "filled": "is_not_empty", ">": "greater_than", "<": "less_than", ">=": "greater_than_or_equal_to", "<=": "less_than_or_equal_to"}
_DATES = {"=": "equals", ">": "after", "<": "before", ">=": "on_or_after", "<=": "on_or_before", "empty": "is_empty", "filled": "is_not_empty"}


def _filter(a: Mapping[str, Any], columns: Mapping[str, str]) -> dict[str, Any] | None:
    found = []
    for name, asks, value in conditions(a.get("where")):
        kind = columns.get(name)
        if kind is None:
            raise ToolError(f"there is no column {name!r}: there are {', '.join(map(repr, columns))}")
        if asks in ("true", "false"):
            asks, value = "=", asks == "true"
        dates = kind in ("date", "created_time", "last_edited_time")
        word = (_DATES if dates else _ASKS).get(asks)
        if kind in ("multi_select", "people", "relation") and asks in ("=", "!="):
            word = "contains" if asks == "=" else "does_not_contain"
        if word is None or kind in ("rollup", "formula", "files") and asks not in ("empty", "filled"):
            raise ToolError(f"the column {name!r} ({kind}) cannot be asked {asks!r}")
        said = True if asks in ("empty", "filled") else yes(value) if kind == "checkbox" else wrapped("number", value, name)["number"] if kind == "number" else \
            as_text(value if value is not None else "")
        found.append({"property": name, "title" if kind == "title" else kind: {word: said}})
    return None if not found else found[0] if len(found) == 1 else {"or" if a.get("any") else "and": found}


@does("notion.find")
def find(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    table = number(a["table"])
    columns = _columns(api, table) if a.get("where") else {}
    body: dict[str, Any] = {k: v for k, v in (("filter", a.get("filter") or _filter(a, columns)), ("sorts", a.get("order") and [{
        **({"timestamp": a["order"]} if a["order"] in ("created_time", "last_edited_time") else {"property": a["order"]}),
        "direction": "descending" if a.get("down") else "ascending"}])) if v}
    return [p if a.get("full") else row_of(p, str(a.get("style") or "")) for p in _all(api, f"POST /databases/{table}/query", body, a)]


def _all(api: Api, line: str, body: dict[str, Any], a: Mapping[str, Any]) -> list[dict[str, Any]]:
    most = None if a.get("all") else int(a.get("limit") or LIMIT)
    out: list[dict[str, Any]] = []
    where = "json" if line.startswith("POST") else "query"
    while True:
        said = {**body, "page_size": 100 if most is None else min(100, most - len(out))}
        got = api.send(line, repeat=True, **{where: said})
        out += got.get("results") or []
        if not got.get("has_more") or not got.get("next_cursor") or most is not None and len(out) >= most:
            return out if most is None else out[:most]
        body = {**body, "start_cursor": got["next_cursor"]}


def _icon(said: Any) -> dict[str, Any] | None:
    text = as_text(said or "").strip()
    return None if not text else {"type": "external", "external": {"url": text}} if "://" in text else {"type": "emoji", "emoji": text}


def _new(api: Api, a: Mapping[str, Any], parent: dict[str, Any], props: dict[str, Any]) -> dict[str, Any]:
    made = blocks(as_text(a.get("text") or ""))
    said = {"parent": parent, "properties": props, "icon": _icon(a.get("icon")), "children": made[:AT_ONCE]}
    got = api.send("POST /pages", json={k: v for k, v in said.items() if v or k == "properties"})
    _write(api, got["id"], made[AT_ONCE:])
    return got if a.get("full") else row_of(got, str(a.get("style") or ""))


@does("notion.add")
def add(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """A row of a table, with a text inside it."""
    table = number(a["table"])
    columns = _columns(api, table)
    row = dict(a.get("row") or {})
    if a.get("title") is not None:
        row[next((n for n, k in columns.items() if k == "title"), "Name")] = a["title"]
    return _new(api, a, {"database_id": table}, _filled(row, columns))


@does("notion.make")
def make(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """A page inside another."""
    return _new(api, a, {"page_id": number(a["parent"])}, {"title": {"title": pieces(a["title"])}})


@does("notion.change")
def change(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    page = number(a["page"])
    columns = {n: str(p.get("type")) for n, p in (api.send(f"GET /pages/{page}").get("properties") or {}).items()}
    said = {"properties": _filled(a.get("row") or {}, columns), "icon": _icon(a.get("icon"))}
    got = api.send(f"PATCH /pages/{page}", json={k: v for k, v in said.items() if v}, repeat=True)
    return got if a.get("full") else row_of(got, str(a.get("style") or ""))


# -- the text of a page ---------------------------------------------------------------------------------------------------------------
@does("notion.page")
def page_(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    page = number(a["page"])
    got = api.send(f"GET /pages/{page}")
    made = got if a.get("full") else row_of(got, str(a.get("style") or ""))
    return {**made, "text": markdown(_children(api, page))} if a.get("text", True) else made


def _children(api: Api, block: str, deep: int = 0) -> list[dict[str, Any]]:
    found = _all(api, f"GET /blocks/{block}/children", {}, {"all": True})
    for b in found:
        if b.get("has_children") and deep < DEEP and b.get("type") not in ("child_page", "child_database"):
            b["_inside"] = _children(api, str(b["id"]).replace("-", ""), deep + 1)
    return found


@does("notion.write")
def write(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """Adds a text at the end of a page."""
    made = blocks(as_text(a["text"]))
    _write(api, number(a["page"]), made)
    return {"id": number(a["page"]), "blocks": len(made)}


def _write(api: Api, page: str, made: list[dict[str, Any]]) -> None:
    for i in range(0, len(made), AT_ONCE):
        api.send(f"PATCH /blocks/{page}/children", json={"children": made[i:i + AT_ONCE]})


_MARKS = re.compile(r"\*\*(?P<bold>.+?)\*\*|~~(?P<gone>.+?)~~|`(?P<code>[^`]+)`|\[(?P<text>[^\]]+)\]\((?P<url>https?://[^)\s]+)\)|"
                    r"(?<![\w*])\*(?!\s)(?P<slant>.+?)(?<!\s)\*(?![\w*])")


def rich(line: str) -> list[dict[str, Any]]:
    """A line of Markdown as Notion has it: pieces, each with its look."""
    out: list[dict[str, Any]] = []
    at = 0
    for m in _MARKS.finditer(line):
        out += pieces(line[at:m.start()])
        kind = next(k for k in ("bold", "gone", "code", "text", "slant") if m.group(k) is not None)
        for p in pieces(m.group(kind)):
            if kind == "text":
                p["text"]["link"] = {"url": m.group("url")}
            else:
                p["annotations"] = {{"gone": "strikethrough", "slant": "italic"}.get(kind, kind): True}
            out.append(p)
        at = m.end()
    return out + pieces(line[at:])


_LINES = ((re.compile(r"(#{1,6})\s+(.*)"), "heading"), (re.compile(r"\s*[-*+]\s+\[([ xX])\]\s+(.*)"), "to_do"), (re.compile(r"\s*()[-*+•]\s+(.*)"), "bulleted_list_item"),
          (re.compile(r"\s*(\d+)[.)]\s+(.*)"), "numbered_list_item"), (re.compile(r"(>)\s?(.*)"), "quote"))


def blocks(text: str) -> list[dict[str, Any]]:
    """Markdown as the blocks of a page."""
    out: list[dict[str, Any]] = []

    def put(kind: str, **what: Any) -> None:
        out.append({"object": "block", "type": kind, kind: what})
    code: list[str] | None = None
    name = ""
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.strip().startswith("```"):
            if code is None:
                code, name = [], line.strip()[3:].strip().lower()
            else:
                put("code", rich_text=pieces("\n".join(code)), language=name if name in _LANGUAGES else "plain text")
                code = None
            continue
        if code is not None:
            code.append(line)
        elif re.fullmatch(r"\s*(?:-{3,}|\*{3,}|_{3,})\s*", line):
            put("divider")
        elif line.strip():
            found = next(((m, kind) for mark, kind in _LINES if (m := mark.fullmatch(line))), None)
            if found is None:
                put("paragraph", rich_text=rich(line.strip()))
                continue
            m, kind = found
            if kind == "heading":
                put(f"heading_{min(3, len(m.group(1)))}", rich_text=rich(m.group(2)))
            else:
                put(kind, rich_text=rich(m.group(2)), **({"checked": m.group(1) in "xX"} if kind == "to_do" else {}))
    if code:
        put("code", rich_text=pieces("\n".join(code)), language="plain text")
    return out


_LANGUAGES = {"bash", "c", "css", "diff", "docker", "go", "graphql", "html", "java", "javascript", "json", "kotlin", "markdown", "php", "python", "ruby", "rust",
              "shell", "sql", "swift", "typescript", "xml", "yaml"}


def _marked(parts: Any) -> str:
    out = []
    for p in parts or []:
        said, look = words([p]), p.get("annotations") or {}
        if look.get("code"):
            said = f"`{said}`"
        for on, mark in (("bold", "**"), ("italic", "*"), ("strikethrough", "~~")):
            said = f"{mark}{said}{mark}" if look.get(on) and said.strip() else said
        link = p.get("href") or ((p.get("text") or {}).get("link") or {}).get("url")
        out.append(f"[{said}]({link})" if link else said)
    return "".join(out)


def markdown(found: list[dict[str, Any]], deep: int = 0) -> str:
    """The blocks of a page as Markdown."""
    out: list[str] = []
    counted = 0
    for b in found:
        kind = str(b.get("type") or "")
        what = b.get(kind) or {}
        said = _marked(what.get("rich_text"))
        counted = counted + 1 if kind == "numbered_list_item" else 0
        pad = "  " * deep
        inside = b.get("_inside") or []
        if kind.startswith("heading_"):
            line = "#" * int(kind[-1]) + " " + said
        elif kind == "table":
            rows = [[_marked(c) for c in (r.get("table_row") or {}).get("cells") or []] for r in inside]
            line = "\n".join("| " + " | ".join(r) + " |" + ("\n|" + "---|" * len(r) if i == 0 else "") for i, r in enumerate(rows))
            inside = []
        else:
            line = {"bulleted_list_item": f"- {said}", "numbered_list_item": f"{counted}. {said}", "to_do": f"- [{'x' if what.get('checked') else ' '}] {said}",
                    "quote": f"> {said}", "code": f"```{what.get('language') or ''}\n{words(what.get('rich_text'))}\n```", "divider": "---",
                    "equation": f"$${what.get('expression') or ''}$$", "child_page": f"[[{what.get('title') or ''}]]",
                    "child_database": f"[[{what.get('title') or ''}]]", "bookmark": str(what.get("url") or ""), "embed": str(what.get("url") or "")}.get(kind, said)
            if kind in ("image", "file", "pdf", "video"):
                url = (what.get("file") or what.get("external") or {}).get("url") or ""
                line = f"{'!' if kind == 'image' else ''}[{_marked(what.get('caption')) or kind}]({url})"
        out.append("\n".join(pad + part for part in line.split("\n")))
        if inside:
            out.append(markdown(inside, deep + (kind.endswith("list_item") or kind == "to_do")))
        last = kind.endswith("list_item") or kind == "to_do"
        if not last:
            out.append("")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n") if not deep else "\n".join(out).rstrip("\n")
