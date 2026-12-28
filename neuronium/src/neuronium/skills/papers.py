"""Steps on files and on texts with marks: ``file.read``, ``file.make``, ``html.pick``, ``convert`` (NG-1703).

A row carries a file as a field (``neuronium.attached``). ``file.read`` gives what is in it: the rows of a table (CSV,
Excel), the records of a JSON file, the text of anything else that has one (PDF, Word, a page, a letter). ``file.make``
makes one of the rows, or of a text for each row. ``html.pick`` takes parts of a page by selectors, ``convert`` turns a
page into Markdown and back, XML into records and back. None asks a model, and none leaves the run's own folder: a file is
sent or saved by a step that asks for the right to (``http_request``, ``fs_save``).
"""
from __future__ import annotations

import base64
import codecs
import csv
import io
import json
import re
import zipfile
from typing import TYPE_CHECKING, Any, Callable
from xml.sax.saxutils import escape

from ..attached import MOST, ending_of, keep, kind_of_name, path_of_card
from ..markup import SelectorError, from_xml, page, table_html, to_html, to_markdown, to_xml
from ..script.library import bytes_of
from ..script.world import SECOND, file_in, is_card, with_file
from ..tools.base import ToolCtx
from ..tools.documents import decode_text, is_binary, kind_of, pdf_pages, read_document, sheets
from ..util import as_text
from .flow import Rows, read, rows
from .rows import RowsError, as_row, copied, drop, get, listed, path_of, put

if TYPE_CHECKING:  # pragma: no cover
    from .flow import Place
    from .rows import At

LONGEST = 5_000_000  # characters of a text that is turned into another, or taken apart
TABLES = ("csv", "tsv", "xlsx")
NAMES = {"text": "text.txt", "html": "page.html", "markdown": "text.md", "json": "data.json", "xml": "data.xml",
         "csv": "table.csv", "tsv": "table.tsv", "xlsx": "table.xlsx", "base64": ""}


def _called(name: Any, what: str) -> str:
    """The name of a file that a step makes: with the ending of what it is, when it was given none."""
    usual = NAMES[what]
    name = str(name or "").strip() or usual
    return name if not usual or kind_of_name(name) else name + usual[usual.rindex("."):]


def _here(at: "At") -> ToolCtx:
    if getattr(at.ctx, "tools", None) is None:
        raise RowsError("files are read and made only in a run")
    return ToolCtx(at.ctx.tools.root, at.ctx)


def _file(row: Any, name: Any, what: str = "read") -> dict[str, Any]:
    """The card a step is to work on: the name of a field, or the card itself (``{{= $binary.invoice }}``)."""
    if is_card(name):
        return name
    name = re.sub(r"^\$(?:binary|json)\.", "", str(name or "").strip())
    found = file_in(row, name) or (get(row, name) if name and is_card(get(row, name)) else None)
    if found is None:
        there = ", ".join(k.removesuffix(SECOND) for k, v in row.items() if is_card(v)) if isinstance(row, dict) else ""
        raise RowsError(f"the row has no file {name!r}" + (f": it has {there}" if there else " and no other") if name else
                        f"the row carries no file to {what}")
    return found


def _kept(row: Any, keep_: Any, without: dict[str, Any] | None = None) -> dict[str, Any]:
    """The fields of the old row that the new one has too: ``all``, ``none`` or their names."""
    if keep_ in (None, "", "none"):
        return {}
    made = copied(as_row(row))
    if without is not None and keep_ != "all":
        made = {k: v for k, v in made.items() if v != without}
    return made if keep_ in ("all", "others") else {n: get(row, n) for n in listed(keep_)}


# -- reading ------------------------------------------------------------------------------------------------------------
def read_file(a: dict[str, Any], at: "At") -> Any:
    """What is in the file that a row carries (``file``: its field; else the first there is). ``as``: ``table``, ``json``,
    ``text`` or ``base64``; without it, what the file is. The rows of a table and the records of a JSON file are rows of
    their own (``into``: they go into that field as a list); a text goes into the field ``into`` ("text"). ``keep``: the
    fields of the old row that stay, ``all``, ``none`` or their names: all for a text, none for rows unless said."""
    came, where = at.rows(a.get("rows"))
    out: list[Any] = []
    origin: list[list["Place"]] = []
    for i, r in enumerate(came):
        def said(name: str, default: Any = None) -> Any:
            found = at.fill(a.get(name), i, r, came)
            return default if found in (None, "") else found
        card = _file(r, said("file"))
        what, into = str(said("as", "") or _what(card)), str(said("into", "") or "")
        many = what in ("table", "json") and not into
        value = _read(path_of_card(_here(at).root, card), card, what, said)
        old = _kept(r, a.get("keep") or ("none" if many else "all"), card)
        made = [as_row(v) for v in rows(value)] if many else [
            value if not into and isinstance(value, dict) else {into or ("data" if what == "base64" else "text"): value}]
        for row in made:
            new = dict(old)
            for name, v in row.items():
                new = {**new, name: v} if into != name or not is_card(new.get(name)) else {**new, name + SECOND: new[name], name: v}
            out.append(new)
            origin.append([where[i]] if where else [])
    return Rows(out, origin if where else None)


def _what(card: dict[str, Any]) -> str:
    """How a file is read when the step does not say: by its type and its name."""
    kind, name = str(card.get("type") or ""), str(card.get("name") or "").lower()
    if kind in ("text/csv", "text/tab-separated-values") or "spreadsheet" in kind or name.endswith((".csv", ".tsv", ".xlsx", ".xlsm")):
        return "table"
    return "json" if kind.endswith("json") or name.endswith(".json") else "text"


def _read(path: Any, card: dict[str, Any], what: str, said: Callable[..., Any]) -> Any:
    name = str(card.get("name") or path.name)
    with path.open("rb") as fh:
        head = fh.read(4096)
    if what == "base64":
        return base64.b64encode(path.read_bytes()).decode("ascii")
    if what == "table":
        lines = _sheet(path, str(said("sheet", ""))) if head.startswith(b"PK\x03\x04") else \
            _lines(decode_text(path.read_bytes(), str(said("encoding", ""))), str(said("delimiter", "")))
        return _records(lines, said("header", True) not in (False, "false"), int(said("skip", 0)))
    if what not in ("text", "json"):
        raise RowsError(f"a file is read as table, json, text or base64, not {what!r}")
    if head.startswith((b"%PDF", b"PK\x03\x04")):
        if head.startswith(b"%PDF"):
            pages = pdf_pages(path)
            if not any(p.strip() for p in pages):
                raise RowsError(f"{name} has no text that can be read: it may be a scan, which a model that sees pictures reads")
            return "\n\n".join(p.strip() for p in pages)
        text = read_document(path)
        if text is None:
            raise RowsError(f"{name} is {kind_of(head)}, and has no text to read")
        return text
    if is_binary(head):
        raise RowsError(f"{name} is {kind_of(head)}, and has no text to read")
    text = decode_text(path.read_bytes(), str(said("encoding", "")))
    if what == "text":
        return text
    try:
        return json.loads(text)
    except ValueError as exc:
        raise RowsError(f"{name} is not JSON: {exc}") from None


def _sheet(path: Any, name: str) -> list[list[Any]]:
    found = sheets(path, name)
    return next(iter(found.values()), [])


def _lines(text: str, delimiter: str) -> list[list[Any]]:
    if not delimiter:
        first = next((line for line in text.splitlines() if line.strip()), "")
        bare = re.sub(r'"[^"]*"', "", first)
        delimiter = max(",;\t|", key=lambda d: bare.count(d))
    csv.field_size_limit(MOST)
    return [r for r in csv.reader(io.StringIO(text, newline=""), delimiter={"\\t": "\t", "tab": "\t"}.get(delimiter, delimiter)[:1])
            if any(v.strip() for v in r)]


def _records(lines: list[list[Any]], header: bool, skip: int) -> list[dict[str, Any]]:
    """The lines of a table as records: their fields are named by the first line, or column1, column2…"""
    lines = lines[skip:]
    if not lines:
        return []
    wide = max(map(len, lines))
    names: list[str] = []
    for i in range(wide):
        name = as_text(lines[0][i]).strip() if header and i < len(lines[0]) else ""
        name = name or f"column{i + 1}"
        names.append(name if name not in names else next(f"{name}_{n}" for n in range(1, wide + 1) if f"{name}_{n}" not in names))
    return [{n: "" if i >= len(line) or line[i] is None else line[i] for i, n in enumerate(names)}
            for line in (lines[1:] if header else lines)]


# -- making -------------------------------------------------------------------------------------------------------------
def make_file(a: dict[str, Any], at: "At") -> Any:
    """A file. ``as``: ``csv``, ``tsv``, ``xlsx`` (a table of all the rows, or of the fields named in ``fields``), ``json``
    (all the rows; ``each``: one file for each), or one for each row: ``text``, ``html``, ``markdown``, ``xml`` (of
    ``text``, filled in for the row, or of the field ``from``), ``base64`` (the bytes are in that text). ``name``: what it is
    called; ``into``: the field it goes into ("file"); ``keep``: the fields of the row that stay beside it (all, where each
    row has a file of its own); ``bom``: a CSV begins with the mark by which Excel knows letters that are not Latin."""
    came, where = at.rows(a.get("rows"))
    what = str(a.get("as") or "text").lower()
    if what not in NAMES:
        raise RowsError(f"a file is made as {', '.join(NAMES)}, not {what!r}")
    into = str(a.get("into") or "file")
    if what in TABLES or what == "json" and not a.get("each"):
        if not came:
            return Rows([])
        first = lambda n, d=None: d if (v := at.fill(a.get(n), 0, came[0], came)) in (None, "") else v  # noqa: E731
        table = [{k: v for k, v in as_row(r).items() if not is_card(v)} for r in came]
        names = listed(first("fields"))
        if what == "json":
            data = json.dumps([{n: get(r, n) for n in names} if names else r for r in table], ensure_ascii=False, indent=2).encode()
        else:
            data = _table(what, table, names, a.get("header", True) not in (False, "false"), str(first("delimiter", "")),
                          str(first("sheet", "Sheet1")))
            if a.get("bom") in (True, "true") and what != "xlsx":
                data = codecs.BOM_UTF8 + data
        card = keep(_here(at), data, _called(first("name"), what), str(first("type", "")))
        old = _kept(came[0], a.get("keep"))
        return Rows([with_file(old, into, card)], [list(where)] if where else None)
    out = []
    for i, r in enumerate(came):
        def said(name: str, default: Any = None) -> Any:
            found = at.fill(a.get(name), i, r, came)
            return default if found in (None, "") else found
        field = str(said("from", "data" if what == "base64" else "text"))
        value = said("text", "") if "text" in a else get(as_row(r), field)
        kind, name = str(said("type", "")), _called(said("name"), what)
        if value is None and what != "json":
            raise RowsError(f"row {i + 1}: there is nothing in the field {field!r} to make a file of")
        if what == "base64":
            value = as_text(value)
            m = re.match(r"data:([\w/+.-]+);base64,", value)
            data, kind = bytes_of(value[m.end():] if m else value, "base64"), kind or (m.group(1) if m else "")
            kind = kind or kind_of_name(name) or _by_look(data)
            name = name or f"file{ending_of(kind)}"
        elif what == "json":
            data = json.dumps({k: v for k, v in as_row(r).items() if not is_card(v)}, ensure_ascii=False, indent=2).encode()
        else:
            data = as_text(value).encode("utf-8", "replace")
        card = keep(_here(at), data, name, kind)
        out.append(with_file(_kept(r, a.get("keep") or "all"), into, card))
    return Rows(out, [[p] for p in where] if where else None)


def _by_look(data: bytes) -> str:
    """The type of a file by its first bytes; "" when they do not say."""
    looks = ((b"%PDF", "application/pdf"), (b"\x89PNG", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF8", "image/gif"),
             (b"PK\x03\x04", "application/zip"), (b"ID3", "audio/mpeg"), (b"\xff\xfb", "audio/mpeg"), (b"OggS", "audio/ogg"))
    if data[:4] == b"RIFF":
        return {b"WEBP": "image/webp", b"WAVE": "audio/wav"}.get(data[8:12], "")
    return "video/mp4" if data[4:8] == b"ftyp" else next((kind for look, kind in looks if data.startswith(look)), "")


def _table(what: str, table: list[dict[str, Any]], names: list[str], header: bool, delimiter: str, sheet: str) -> bytes:
    names = names or list(dict.fromkeys(k for r in table for k in r))
    if what == "xlsx":
        return workbook([names, *([get(r, n) for n in names] for r in table)] if header else [[get(r, n) for n in names] for r in table],
                        sheet, header)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, delimiter={"\\t": "\t", "tab": "\t"}.get(delimiter, delimiter)[:1] or ("\t" if what == "tsv" else ","),
                        lineterminator="\r\n")
    writer.writerows([names] if header else [])
    writer.writerows([_cell(get(r, n)) for n in names] for r in table)
    return buf.getvalue().encode("utf-8")


def _cell(value: Any) -> str:
    return "" if value is None else "true" if value is True else "false" if value is False else as_text(value)


def workbook(lines: list[list[Any]], sheet: str = "Sheet1", header: bool = True) -> bytes:
    """A workbook (.xlsx) of one sheet: numbers as numbers, everything else as text, the first line in bold."""
    def column(n: int) -> str:
        made = ""
        n += 1
        while n:
            n, k = divmod(n - 1, 26)
            made = chr(65 + k) + made
        return made

    def cell(ref: str, v: Any, bold: bool) -> str:
        style = ' s="1"' if bold else ""
        if v is None or v == "":
            return ""
        if isinstance(v, bool):
            return f'<c r="{ref}"{style} t="b"><v>{int(v)}</v></c>'
        if isinstance(v, (int, float)) and v == v and abs(v) != float("inf") and (isinstance(v, float) or abs(v) < 10 ** 15):
            return f'<c r="{ref}"{style}><v>{v!r}</v></c>'
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", as_text(v))[:32_767]  # what a cell may hold
        return f'<c r="{ref}"{style} t="inlineStr"><is><t xml:space="preserve">{escape(text)}</t></is></c>'
    body = "".join(f'<row r="{i}">' + "".join(cell(f"{column(k)}{i}", v, header and i == 1) for k, v in enumerate(line)) + "</row>"
                   for i, line in enumerate(lines, 1))
    name = escape(re.sub(r"[\[\]:*?/\\]", " ", sheet).strip()[:31] or "Sheet1", {'"': "&quot;"})
    head, main = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n', "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    office, package = "http://schemas.openxmlformats.org/officeDocument/2006/relationships", "http://schemas.openxmlformats.org/package/2006"
    typed = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    parts = {
        "[Content_Types].xml": f'<Types xmlns="{package}/content-types"><Default Extension="rels" ContentType="application/vnd.'
                               'openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
                               f'<Override PartName="/xl/workbook.xml" ContentType="{typed}.sheet.main+xml"/>'
                               f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{typed}.worksheet+xml"/>'
                               f'<Override PartName="/xl/styles.xml" ContentType="{typed}.styles+xml"/></Types>',
        "_rels/.rels": f'<Relationships xmlns="{package}/relationships"><Relationship Id="rId1" Type="{office}/officeDocument" '
                       'Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml": f'<workbook xmlns="{main}" xmlns:r="{office}"><sheets><sheet name="{name}" sheetId="1" r:id="rId1"/>'
                           "</sheets></workbook>",
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{package}/relationships"><Relationship Id="rId1" Type="{office}/worksheet" '
                                      f'Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="{office}/styles" Target="styles.xml"/>'
                                      "</Relationships>",
        "xl/styles.xml": f'<styleSheet xmlns="{main}"><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz '
                         'val="11"/><name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill>'
                         '<patternFill patternType="gray125"/></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1">'
                         '<xf/></cellStyleXfs><cellXfs count="2"><xf/><xf fontId="1" applyFont="1"/></cellXfs></styleSheet>',
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{main}"><sheetData>{body}</sheetData></worksheet>'}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for part, text in parts.items():
            zf.writestr(zipfile.ZipInfo(part, (2020, 1, 1, 0, 0, 0)), head + text, zipfile.ZIP_DEFLATED)
    return out.getvalue()


# -- texts with marks ---------------------------------------------------------------------------------------------------
def _text(at: "At", a: dict[str, Any], i: int, r: Any, came: list[Any]) -> str:
    """The text a step works on: ``text`` filled in for the row, the field ``from``, or the file it names."""
    if a.get("text") not in (None, ""):
        value = at.fill(a["text"], i, r, came)
    else:
        name = str(at.fill(a.get("from"), i, r, came) or "")
        card = file_in(r, name) if isinstance(r, dict) and (name and not (name in r and not is_card(r[name])) or not name and not any(
            k in r for k in ("data", "html", "text", "markdown", "xml", "body"))) else None
        if card is not None:
            path = path_of_card(_here(at).root, card)
            value = decode_text(path.read_bytes())
        else:
            value = get(as_row(r), name) if name else next((as_row(r)[k] for k in ("data", "html", "text", "markdown", "xml", "body")
                                                            if k in as_row(r)), None)
        if value is None:
            raise RowsError(f"the row has no field {name!r}" if name else "say in from which field of the row the text is")
    text = value if isinstance(value, str) else as_text(value)
    if len(text) > LONGEST:
        raise RowsError(f"the text has {len(text):,} characters, and this step takes {LONGEST:,} at most")
    return text


def pick(a: dict[str, Any], at: "At") -> Any:
    """Takes parts of a page. ``from``: the field the page is in (or a file); ``take``: ``[{"name": "price", "select":
    "span.price", "what": "text"}]``, where ``what`` is ``text``, ``html``, ``value`` (of a field of a form) or the name of
    an attribute (``href``), ``all``: every one that is found as a list and not the first alone, ``without``: selectors of
    what is left out. ``keep``: the fields of the old row that stay (all unless said)."""
    came, where = at.rows(a.get("rows"))
    out = []
    for i, r in enumerate(came):
        top, new = page(_text(at, a, i, r, came)), _kept(r, a.get("keep") or "all")
        for t in a.get("take") or []:
            t = at.fill(t, i, r, came)
            try:
                found = top.select(str(t.get("select") or ""))
                skip = [n for s in listed(t.get("without")) for n in top.select(s)]
            except SelectorError as exc:
                raise RowsError(str(exc)) from None
            what, tidy = str(t.get("what") or "text"), t.get("tidy", True) not in (False, "false")

            def value(node: Any) -> Any:
                if what == "text":
                    said = node.text(skip)
                    return re.sub(r"\s+", " ", said).strip() if tidy else said
                if what == "html":
                    return node.html()
                if what == "value" and "value" not in node.attrs:
                    chosen = [n for n in node.select("option[selected]")] or node.select("option")
                    return chosen[0].attrs.get("value", chosen[0].text()) if chosen else node.raw()
                return node.attrs.get(what)
            values = [v for v in map(value, found) if v is not None]
            put(new, t.get("name") or "data", values if t.get("all") in (True, "true") else values[0] if values else None)
        out.append(new)
    return Rows(out, [[p] for p in where] if where else None)


HOW: dict[str, Callable[[str, dict[str, Any]], Any]] = {
    "html to markdown": lambda t, a: to_markdown(t, listed(a.get("without"))),
    "html to text": lambda t, a: page(t).text(),
    "markdown to html": lambda t, a: to_html(t),
    "xml to records": lambda t, a: from_xml(t, attributes=str(a.get("attributes", "")), lists=a.get("lists") in (True, "true")),
    "json to records": lambda t, a: json.loads(t),
}


def convert(a: dict[str, Any], at: "At") -> Any:
    """Turns a text of the row into another form. ``how``: ``html to markdown``, ``html to text``, ``markdown to html``,
    ``xml to records``, ``json to records``, ``records to xml``, ``records to html`` (a table of all the rows); ``from``:
    the field it is in (or ``text``, filled in); ``into``: the field the new one goes into, the same one unless said (records
    are the row's own fields without it); ``keep``: the fields of the old row that stay (all unless said)."""
    came, where = at.rows(a.get("rows"))
    how = str(a.get("how") or "").strip().lower()
    into = str(a.get("into") or "")
    if how == "records to html":
        table = [{k: v for k, v in as_row(r).items() if not is_card(v)} for r in came]
        made = table_html(table, listed(a.get("fields")) or None, _cell)
        return Rows([{into or "table": made}], [list(where)] if where else None) if came else Rows([])
    if how not in HOW and how != "records to xml":
        raise RowsError(f"there is no way {how!r}: there are {', '.join([*HOW, 'records to xml', 'records to html'])}")
    out, origin = [], []
    for i, r in enumerate(came):
        old = _kept(r, a.get("keep") or "all")
        if how == "records to xml":
            value: Any = get(as_row(r), a["from"]) if a.get("from") else {k: v for k, v in as_row(r).items() if not is_card(v)}
            made = [{**({} if not a.get("from") and "keep" not in a else old), into or "data": to_xml(value, attributes=str(
                a.get("attributes") or "$"))}]
        else:
            text = _text(at, a, i, r, came)
            try:
                value = HOW[how](text, a)
            except ValueError as exc:
                raise RowsError(f"the text could not be turned ({how}): {exc}") from None
            source = path_of(a.get("from")) if a.get("from") else []
            if how.endswith("records") and not into:
                if source and "keep" not in a:
                    drop(old, a["from"])
                made = [{**old, **as_row(v)} for v in rows(value)]
            else:
                put(old, into or a.get("from") or "data", value)
                made = [old]
        out += made
        origin += [[where[i]] if where else [] for _ in made]
    return Rows(out, origin if where else None)


