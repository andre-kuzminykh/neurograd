"""What the apps of Google need beyond one request: the rows of a table by the names of its columns, letters, files, documents."""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.parse
from typing import Any, Iterable

from ..attached import is_card, keep, open_card
from ..script.dates import moment
from ..tools.base import ToolError
from ..tools.http import name_of
from ..util import as_text
from . import LIMIT, Api, does
from .letters import answer_to, compose, parsed, short_letter

ROW = "row_number"  # the field that says in which row of the table a record stands
SIZE_AT_ONCE = 5_000_000  # bytes of a file that goes up in one request
FOLDER = "application/vnd.google-apps.folder"
# what a document of Google is saved as, unless the step says so
SAVED = {"document": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
         "spreadsheet": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
         "presentation": "application/vnd.openxmlformats-officedocument.presentationml.presentation", "drawing": "image/png",
         "script": "application/vnd.google-apps.script+json"}
_TABS: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}  # the sheets of a document, as they were a moment ago
TABS_LAST = 60.0


# -- tables -----------------------------------------------------------------------------------------------------------------------
def _tabs(api: Api, document: str, fresh: bool = False) -> list[dict[str, Any]]:
    had = _TABS.get((api.base, document))
    if had and not fresh and had[0] > time.monotonic():
        return had[1]
    got = api.send(f"GET /v4/spreadsheets/{_part(document)}", query={"fields": "sheets.properties"})
    found = [s["properties"] for s in got.get("sheets") or [] if isinstance(s, dict) and s.get("properties")]
    if len(_TABS) > 200:
        _TABS.clear()
    _TABS[api.base, document] = (time.monotonic() + TABS_LAST, found)
    return found


def _part(said: str) -> str:
    return urllib.parse.quote(said, safe="")


def _tab(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """One sheet of a document: by its name, by its number (``gid=0``), or the first one."""
    said = str(a.get("sheet") or "").strip()
    gid = re.search(r"\bgid=(\d+)", said)
    for fresh in (False, True):
        tabs = _tabs(api, a["document"], fresh)
        for i, tab in enumerate(tabs):
            if not said and i == 0 or gid and str(tab.get("sheetId", 0)) == gid.group(1) or not gid and tab.get("title") == said:
                return tab
    raise ToolError(f"there is no sheet {said!r} in the document: there are {', '.join(repr(t.get('title')) for t in tabs) or 'none'}")


def _title(api: Api, a: dict[str, Any]) -> str:
    """The name of the sheet, as an address of its cells begins."""
    said = str(a.get("sheet") or "").strip()
    name = said if said and not re.search(r"\bgid=\d", said) else str(_tab(api, a).get("title") or "")
    return "'" + name.replace("'", "''") + "'"


def column(i: int) -> str:
    """The letters of a column by its place: 0 → A, 26 → AA."""
    out = ""
    i += 1
    while i:
        i, rest = divmod(i - 1, 26)
        out = chr(65 + rest) + out
    return out


def _cells(api: Api, a: dict[str, Any], where: str, shown: bool = False) -> list[list[Any]]:
    got = api.send(f"GET /v4/spreadsheets/{_part(a['document'])}/values/{_part(where)}", query={
        "valueRenderOption": "FORMATTED_VALUE" if shown else "UNFORMATTED_VALUE", "dateTimeRenderOption": "FORMATTED_STRING"})
    return [row if isinstance(row, list) else [] for row in got.get("values") or []]


def _names(row: Iterable[Any]) -> list[str]:
    return [as_text(v).strip() if v not in (None, "") else "" for v in row]


def _said(v: Any) -> str:
    """A value as text, to be compared: 5 and "5" are the same."""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(int(v)) if isinstance(v, float) and v.is_integer() else "" if v is None else as_text(v)


def _cell(v: Any) -> Any:
    """A value as it goes into a cell."""
    return "" if v is None else v if isinstance(v, (str, int, float, bool)) else json.dumps(v, ensure_ascii=False)


def _records(rows: Any) -> list[dict[str, Any]]:
    found = [rows] if isinstance(rows, dict) else rows if isinstance(rows, list) else []
    if any(not isinstance(r, dict) for r in found):
        raise ToolError("the rows are to be records: the name of each column, and what goes into it")
    return found


def asked_of(where: Any) -> list[tuple[str, Any]]:
    """What rows are looked for by: ``{"Status": "new"}``, or ``[{"column": "Status", "value": "new"}]``."""
    if isinstance(where, dict):
        return [(str(where["column"]), where.get("value"))] if set(where) <= {"column", "value"} and where.get("column") else \
            [(str(k), v) for k, v in where.items()]
    return [(str(w.get("column")), w.get("value")) for w in where or [] if isinstance(w, dict) and w.get("column")]


@does("sheets.read")
def read_rows(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    head = int(a.get("header") or 1)
    first = int(a.get("first") or head + 1)
    rows = _cells(api, a, a.get("range") and f"{_title(api, a)}!{a['range']}" or _title(api, a), bool(a.get("shown")))
    if len(rows) < head:
        return []
    names = _names(rows[head - 1])
    wide = max([len(names), *map(len, rows[first - 1:])], default=0)
    names += [""] * (wide - len(names))
    asked = asked_of(a.get("where"))
    if odd := [c for c, _ in asked if c not in names and c != ROW]:
        raise ToolError(f"there is no column {odd[0]!r}: there are {', '.join(repr(n) for n in names if n) or 'none'}")
    together = any if a.get("any") else all
    out: list[dict[str, Any]] = []
    for at, row in enumerate(rows[first - 1:], first):
        if all(c in ("", None) for c in row):
            continue
        made = {ROW: at, **{n or f"column_{column(i)}": row[i] if i < len(row) else "" for i, n in enumerate(names) if n or i < len(row) and row[i] != ""}}
        if not asked or together(_said(made.get(c)) == _said(v) for c, v in asked):
            out.append(made)
            if a.get("limit") and not a.get("all") and len(out) >= int(a["limit"]):
                break
    return out


def _head(api: Api, a: dict[str, Any], rows: list[dict[str, Any]], names: list[str], title: str) -> list[str]:
    """The names of the columns, with the new ones that the rows bring written after them."""
    known = set(names)
    more = [k for k in dict.fromkeys(k for r in rows for k in r) if k not in known and k != ROW]
    if more and names and a.get("extra") == "refuse":
        raise ToolError(f"there is no column {more[0]!r}: there are {', '.join(repr(n) for n in names if n)}")
    if not more or names and a.get("extra") == "skip":
        return names
    at = int(a.get("header") or 1)
    made = [*names, *more]
    _put(api, a, [{"range": f"{title}!{column(len(names))}{at}", "values": [more]}])
    return made


def _put(api: Api, a: dict[str, Any], data: list[dict[str, Any]]) -> None:
    """Writes cells. Where the sheet has not as many rows or columns, they are added first."""
    said = {"valueInputOption": "RAW" if a.get("raw") else "USER_ENTERED", "data": data}
    line = f"POST /v4/spreadsheets/{_part(a['document'])}/values:batchUpdate"
    try:
        api.send(line, json=said, repeat=True)
    except ToolError as exc:
        if "exceeds grid limits" not in str(exc):
            raise
        tab = _tab(api, a)
        size = _tabs(api, a["document"], True) and _tab(api, a).get("gridProperties") or {}
        rows, wide = 0, 0
        for one in data:
            m = re.search(r"!([A-Z]+)(\d+)$", one["range"])
            if m:
                begin = sum((ord(c) - 64) * 26 ** i for i, c in enumerate(reversed(m.group(1)))) - 1
                rows, wide = max(rows, int(m.group(2)) + len(one["values"]) - 1), max(wide, begin + max(map(len, one["values"])))
        more = [{"appendDimension": {"sheetId": tab.get("sheetId", 0), "dimension": what, "length": need - int(size.get(has) or 0)}}
                for what, has, need in (("ROWS", "rowCount", rows), ("COLUMNS", "columnCount", wide)) if need > int(size.get(has) or 0)]
        if not more:
            raise
        api.send(f"POST /v4/spreadsheets/{_part(a['document'])}:batchUpdate", json={"requests": more})
        api.send(line, json=said, repeat=True)


@does("sheets.append")
def append_rows(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    """Adds rows after the last one, each value under the name of its column; a sheet with no names gets them."""
    rows = _records(a["rows"])
    if not rows:
        return []
    title, head = _title(api, a), int(a.get("header") or 1)
    names = _names((_cells(api, a, f"{title}!{head}:{head}", True) or [[]])[0])
    names = _head(api, a, rows, names, title)
    _add(api, a, rows, names, title)
    return rows


def _add(api: Api, a: dict[str, Any], rows: list[dict[str, Any]], names: list[str], title: str) -> None:
    values = [[_cell(r.get(n)) if n else "" for n in names] for r in rows]
    got = api.send(f"POST /v4/spreadsheets/{_part(a['document'])}/values/{_part(title)}:append", json={"values": values}, query={
        "valueInputOption": "RAW" if a.get("raw") else "USER_ENTERED", "insertDataOption": "INSERT_ROWS"})
    where = str((got.get("updates") or {}).get("updatedRange") or "")
    m = re.search(r"!([A-Z]+)(\d+)", where)
    if m and m.group(1) != "A":  # the rows above it had nothing in their first columns: the service began further to the right
        api.send(f"POST /v4/spreadsheets/{_part(a['document'])}/values/{_part(where)}:clear", json={}, repeat=True)
        _put(api, a, [{"range": f"{title}!A{m.group(2)}", "values": values}])


@does("sheets.update")
def update_rows(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    return _changed(api, a, add=False)


@does("sheets.upsert")
def put_rows(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    return _changed(api, a, add=True)


def _changed(api: Api, a: dict[str, Any], add: bool) -> list[dict[str, Any]]:
    """Writes what the rows bring into the rows of the table that they are found by, and leaves the rest of them as it is."""
    rows = _records(a["rows"])
    if not rows:
        return []
    by = a.get("by") or [ROW]
    title, head = _title(api, a), int(a.get("header") or 1)
    first = int(a.get("first") or head + 1)
    there = _cells(api, a, title) if by != [ROW] or add else _cells(api, a, f"{title}!{head}:{head}", True)
    names = _names(there[head - 1 if by != [ROW] or add else 0]) if len(there) >= (head if by != [ROW] or add else 1) else []
    if odd := [c for c in by if c != ROW and c not in names and not (add and not names)]:
        raise ToolError(f"there is no column {odd[0]!r} to find the row by: there are {', '.join(repr(n) for n in names if n) or 'none'}")
    names = _head(api, a, rows, names, title)
    places = {n: i for i, n in reversed(list(enumerate(names))) if n}
    found: dict[tuple[str, ...], int] = {}
    if by != [ROW]:
        for at, row in enumerate(there[first - 1:], first):
            found.setdefault(tuple(_said(at if c == ROW else row[places[c]] if places[c] < len(row) else "") for c in by), at)
    data, new, out = [], [], []
    for row in rows:
        key = tuple(_said(row.get(c)) for c in by)
        at = found.get(key) if by != [ROW] else int(key[0]) if key[0].isdigit() else None
        if not any(key):
            at = None
        if at is None:
            if add:
                new.append(row)
            elif not any(key):
                raise ToolError(f"a row does not say which one it changes: it has nothing in {', '.join(by)}")
            out.append({**row, ROW: None})
            continue
        out.append({**row, ROW: at})
        cells = sorted((places[k], _cell(v)) for k, v in row.items() if k in places and k not in by and v is not None)
        while cells:  # what stands side by side goes together
            side = [cells.pop(0)]
            while cells and cells[0][0] == side[-1][0] + 1:
                side.append(cells.pop(0))
            data.append({"range": f"{title}!{column(side[0][0])}{at}", "values": [[v for _, v in side]]})
    if data:
        _put(api, a, data)
    if new:
        _add(api, a, new, names, title)
    return out


@does("sheets.clear")
def clear(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    title = _title(api, a)
    if a.get("range"):
        where = f"{title}!{a['range']}"
    elif a.get("keep_header") or a.get("from_row"):
        begin = int(a.get("from_row") or int(a.get("header") or 1) + 1)
        count = int(a.get("count") or 0)
        where = f"{title}!A{begin}:ZZZ{begin + count - 1 if count else ''}"
    else:
        where = title
    api.send(f"POST /v4/spreadsheets/{_part(a['document'])}/values/{_part(where)}:clear", json={}, repeat=True)
    return {"cleared": where}


@does("sheets.delete")
def delete(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """Takes rows or columns out: what stands after them moves up."""
    what = a.get("what") or "rows"
    begin = a["start"]
    if what == "columns" and not str(begin).isdigit():
        begin = sum((ord(c) - 64) * 26 ** i for i, c in enumerate(reversed(str(begin).strip().upper())))
    at, count = int(begin), int(a.get("count") or 1)
    api.send(f"POST /v4/spreadsheets/{_part(a['document'])}:batchUpdate", json={"requests": [{"deleteDimension": {"range": {
        "sheetId": _tab(api, a).get("sheetId", 0), "dimension": what.upper(), "startIndex": at - 1, "endIndex": at - 1 + count}}}]})
    return {"deleted": count, "what": what, "start": at}


@does("sheets.drop")
def drop(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    tab = _tab(api, a)
    api.send(f"POST /v4/spreadsheets/{_part(a['document'])}:batchUpdate", json={"requests": [{"deleteSheet": {"sheetId": tab.get("sheetId", 0)}}]})
    _TABS.pop((api.base, a["document"]), None)
    return {"deleted": tab.get("title")}


# -- letters -----------------------------------------------------------------------------------------------------------------------
MAIL = "/gmail/v1/users/me"


def _raw(letter: Any) -> str:
    return base64.urlsafe_b64encode(letter.as_bytes()).decode()


def _own(api: Api) -> str:
    return str(api.send(f"GET {MAIL}/profile").get("emailAddress") or "")


@does("gmail.send")
def send_letter(api: Api, a: dict[str, Any]) -> Any:
    letter = compose(a, api.t, sender=f"{a['sender']} <{_own(api)}>" if a.get("sender") else "")
    return api.send(f"POST {MAIL}/messages/send", json={"raw": _raw(letter), **({"threadId": a["thread"]} if a.get("thread") else {})})


@does("gmail.reply")
def reply(api: Api, a: dict[str, Any]) -> Any:
    was = _was(api, a["message"])
    own = _own(api)
    letter = compose({**a, **answer_to(was["headers"], own, bool(a.get("everyone")))}, api.t, sender=f"{a['sender']} <{own}>" if a.get("sender") else "")
    return api.send(f"POST {MAIL}/messages/send", json={"raw": _raw(letter), "threadId": was["threadId"]})


def _was(api: Api, message: str) -> dict[str, Any]:
    got = api.send(f"GET {MAIL}/messages/{_part(message)}", query={"format": "metadata", "metadataHeaders": [
        "Message-ID", "References", "Subject", "From", "Reply-To", "To", "Cc"]})
    return {"threadId": got.get("threadId"), "headers": {str(h.get("name")).lower(): h.get("value") for h in (got.get("payload") or {}).get("headers") or []}}


@does("gmail.draft")
def draft(api: Api, a: dict[str, Any]) -> Any:
    more: dict[str, Any] = {}
    if a.get("thread"):  # a draft in a conversation answers the last letter of it
        got = api.send(f"GET {MAIL}/threads/{_part(a['thread'])}", query={"format": "minimal"})
        last = [m.get("id") for m in got.get("messages") or []][-1:]
        said = answer_to(_was(api, last[0])["headers"], "", False) if last else {}
        more = {k: v for k, v in said.items() if k not in ("to", "cc", "subject") or not a.get(k)}
    letter = compose({**a, **more}, api.t, needed=False)
    return api.send(f"POST {MAIL}/drafts", json={"message": {"raw": _raw(letter), **({"threadId": a["thread"]} if a.get("thread") else {})}})


@does("gmail.get")
def get_letter(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    return _letter(api, str(a["message"]), a, _labels(api) if not a.get("full") else {})


def _labels(api: Api) -> dict[str, str]:
    return {str(v.get("id")): str(v.get("name")) for v in api.send(f"GET {MAIL}/labels").get("labels") or []}


def _letter(api: Api, message: str, a: dict[str, Any], labels: dict[str, str]) -> dict[str, Any]:
    """A letter: in short (who, to whom, what about, how it begins), or whole, with its text and its files."""
    if not a.get("full"):
        got = api.send(f"GET {MAIL}/messages/{_part(message)}", query={"format": "metadata", "metadataHeaders": ["From", "To", "Cc", "Bcc", "Subject", "Date"]})
        return short_letter(got, labels)
    got = api.send(f"GET {MAIL}/messages/{_part(message)}", query={"format": "raw"})
    raw = base64.urlsafe_b64decode(str(got.pop("raw", "")) + "===")
    return {**{k: got.get(k) for k in ("id", "threadId", "labelIds", "sizeEstimate") if k in got}, **parsed(raw, api.t, files=str(a.get("files") or ""))}


@does("gmail.list")
def list_letters(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    """The letters that a search finds, the latest first."""
    asked = [str(a["query"])] if a.get("query") else []
    asked += [f"from:({a['sender']})"] if a.get("sender") else []
    asked += [f"{word}:{_seconds(a[key], api.zone)}" for key, word in (("after", "after"), ("before", "before")) if a.get(key)]
    asked += ["is:unread"] if a.get("unread") else []
    query = {"q": " ".join(asked), "labelIds": a.get("labels") or [], **({"includeSpamTrash": True} if a.get("spam") else {})}
    most = None if a.get("all") else int(a.get("limit") or LIMIT)
    found: list[str] = []
    while most is None or len(found) < most:
        got = api.send(f"GET {MAIL}/messages", query={**query, "maxResults": min(500, most - len(found)) if most else 500})
        found += [m["id"] for m in got.get("messages") or []]
        if not got.get("nextPageToken") or not got.get("messages"):
            break
        query["pageToken"] = got["nextPageToken"]
    labels = _labels(api) if found and not a.get("full") else {}
    return [_letter(api, one, a, labels) for one in found]


def _seconds(value: Any, zone: str) -> str:
    """A moment as Gmail's search has it: seconds, for a date alone says nothing of the hour."""
    said = moment(value, zone)
    return str(int(said.ms // 1000)) if said is not None and said.valid else as_text(value).replace("-", "/")


@does("gmail.thread")
def get_thread(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    got = api.send(f"GET {MAIL}/threads/{_part(a['thread'])}", query={"format": "full" if a.get("full") else "metadata"})
    if a.get("full"):
        return got
    labels = _labels(api)
    return {**got, "messages": [short_letter(m, labels) for m in got.get("messages") or []]}


# -- files -----------------------------------------------------------------------------------------------------------------------------
@does("drive.upload")
def upload(api: Api, a: dict[str, Any]) -> Any:
    """Puts a file there: a new one, or in the place of one that is there (``target``)."""
    card = a.get("file")
    if card is None and a.get("text") is None:
        raise ToolError("there is no file to put there")
    body = open_card(api.t, card) if is_card(card) else as_text(a["text"]).encode("utf-8")
    kind = str(card.get("type") or "application/octet-stream") if is_card(card) else str(a.get("type") or "text/plain")
    said: dict[str, Any] = {k: v for k, v in (("name", a.get("name") or (card or {}).get("name") if not a.get("target") else a.get("name")),
                                              ("description", a.get("about"))) if v}
    if a.get("folder") and not a.get("target"):
        said["parents"] = [a["folder"]]
    if a.get("convert"):
        said["mimeType"] = {"text/csv": "application/vnd.google-apps.spreadsheet",
                            SAVED["spreadsheet"]: "application/vnd.google-apps.spreadsheet"}.get(kind, "application/vnd.google-apps.document")
    query = {"supportsAllDrives": True, "fields": a.get("returns") or "*"}
    line = f"PATCH /upload/drive/v3/files/{_part(a['target'])}" if a.get("target") else "POST /upload/drive/v3/files"
    if len(body) > SIZE_AT_ONCE:
        api.send(line, query={**query, "uploadType": "resumable"}, json=said, answer="none", headers={
            "X-Upload-Content-Type": kind, "X-Upload-Content-Length": str(len(body))})
        assert api.last is not None
        where = api.last.headers.get("location") or ""
        return api.send(f"PUT {where}", raw=body, type=kind)
    whole, mark = _two_parts(said, body, kind)
    return api.send(line, query={**query, "uploadType": "multipart"}, raw=whole, type=f"multipart/related; boundary={mark}")


def _two_parts(said: dict[str, Any], body: bytes, kind: str) -> tuple[bytes, str]:
    """What is said of a file and its bytes in one body, and the mark that stands between them."""
    mark = "neuronium-part"
    while mark.encode() in body:
        mark += "-x"
    head = f"--{mark}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{json.dumps(said)}\r\n--{mark}\r\nContent-Type: {kind}\r\n\r\n"
    return head.encode() + body + f"\r\n--{mark}--".encode(), mark


@does("drive.download")
def download(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """The bytes of a file; a document of Google is saved in another form first."""
    about = api.send(f"GET /drive/v3/files/{_part(a['file'])}", query={"supportsAllDrives": True, "fields": "id,name,mimeType,size,webViewLink"})
    into, kind = str(a.get("into") or "data"), str(about.get("mimeType") or "")
    line, query = f"GET /drive/v3/files/{_part(a['file'])}", {"alt": "media", "supportsAllDrives": True}
    if kind == FOLDER:
        raise ToolError(f"{about.get('name')!r} is a folder: there is no file to take")
    if kind.startswith("application/vnd.google-apps."):
        what = kind.rpartition(".")[2]
        line, query = line + "/export", {"mimeType": str(a.get("as") or SAVED.get(what) or "application/pdf")}
    got = api.send(line, query=query, answer="file", into=into)
    card = got.get(into)
    if is_card(card) and api.last is not None:
        name = str(a.get("name") or about.get("name") or name_of(api.last))
        ending = ENDINGS.get(str(query.get("mimeType") or ""), "")
        card = keep(api.t, open_card(api.t, card), name if not ending or name.lower().endswith(ending) else name + ending, str(card.get("type") or ""))
    return {**about, into: card}


ENDINGS = {SAVED["document"]: ".docx", SAVED["spreadsheet"]: ".xlsx", SAVED["presentation"]: ".pptx", "application/pdf": ".pdf", "text/csv": ".csv",
           "text/plain": ".txt", "text/html": ".html", "image/png": ".png", "image/jpeg": ".jpg", "image/svg+xml": ".svg", "text/markdown": ".md"}


@does("drive.move")
def move(api: Api, a: dict[str, Any]) -> Any:
    was = api.send(f"GET /drive/v3/files/{_part(a['file'])}", query={"fields": "parents", "supportsAllDrives": True})
    return api.send(f"PATCH /drive/v3/files/{_part(a['file'])}", json={}, repeat=True, query={
        "addParents": a["folder"], "removeParents": ",".join(was.get("parents") or []), "supportsAllDrives": True, "fields": "*"})


# -- documents ---------------------------------------------------------------------------------------------------------------------------
@does("docs.get")
def get_document(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    got = api.send(f"GET /v1/documents/{_part(a['document'])}")
    if a.get("full"):
        return got
    return {"documentId": got.get("documentId"), "title": got.get("title"), "content": "".join(_words((got.get("body") or {}).get("content")))}


@does("docs.make")
def make_document(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """A document out of a text: its Markdown (headings, lists, tables) becomes the look of the document."""
    kind = {"html": "text/html", "plain": "text/plain"}.get(str(a.get("look") or ""), "text/markdown")
    said = {"name": a["title"], "mimeType": "application/vnd.google-apps.document", **({"parents": [a["folder"]]} if a.get("folder") else {})}
    query = {"supportsAllDrives": True, "fields": "id,name,webViewLink,parents,createdTime"}
    if not a.get("text"):
        got = api.send("POST https://www.googleapis.com/drive/v3/files" if api.base == api.app.base else "POST /drive/v3/files", query=query, json=said)
    else:
        whole, mark = _two_parts(said, as_text(a["text"]).encode("utf-8"), f"{kind}; charset=UTF-8")
        got = api.send("POST https://www.googleapis.com/upload/drive/v3/files" if api.base == api.app.base else "POST /upload/drive/v3/files",
                       query={**query, "uploadType": "multipart"}, raw=whole, type=f"multipart/related; boundary={mark}")
    return {**got, "documentId": got.get("id"), "title": got.get("name")}


def _words(content: Any) -> list[str]:
    """The text of a document, the cells of its tables too."""
    out: list[str] = []
    for part in content or []:
        for e in (part.get("paragraph") or {}).get("elements") or []:
            out.append(str((e.get("textRun") or {}).get("content") or ""))
        for row in (part.get("table") or {}).get("tableRows") or []:
            out.append("\t".join("".join(_words(cell.get("content"))).rstrip("\n") for cell in row.get("tableCells") or []) + "\n")
    return out
