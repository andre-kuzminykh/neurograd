"""Text out of the files a business keeps: workbooks, documents, slides and PDFs.

``fs_read`` read every file as UTF-8 text, so a workbook or a PDF reached the model as thousands of characters
of zip or PDF bytes: nothing it could use, and a context filled with noise. This module gives ``fs_read`` the
text of such files instead.

* **xlsx / xlsm**: each sheet as CSV rows, values as last calculated (Excel stores them beside the formulas),
  dates shown as dates (the cell's number format says which numbers are dates); hidden sheets are named so.
* **docx**: paragraphs in order, headings marked with ``#``, tables as ``|``-separated rows.
* **pptx**: the text of each slide, in the deck's order.
* **pdf**: text page by page, through ``pdfplumber`` or ``pypdf`` when one is installed; without them the
  error says so and points to the ``python`` tool. PDF text needs a real parser: none is in the standard library.
  A page without a text layer, such as a scan, says so, rather than reading as an empty page.

Office files are zip archives of XML, read here with the standard library only. A part that inflates beyond
``MAX_PART`` is refused rather than inflated, and rendering stops at ``MAX_TEXT`` characters with a marker.
Any other binary file is refused with what it is, so the model turns to a tool that can open it.
"""
from __future__ import annotations

import csv
import io
import posixpath
import re
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator
from xml.etree import ElementTree as ET

from .base import ToolError

MAX_PART = 32 * 1024 * 1024  # bytes of one XML part, inflated
MAX_TEXT = 400_000  # characters rendered from one document; fs_read then shows at most its own limit
MAX_COLUMNS = 1024
MAX_GAP = 50  # empty rows written out before a run of them is shown as one line

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
      "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
M, W, A, P = ("{%s}" % NS[k] for k in ("m", "w", "a", "p"))
RID = "{%s}id" % NS["r"]

# Excel's built-in number formats that show a date or a time (ECMA-376 §18.8.30)
DATE_FORMAT_IDS = set(range(14, 23)) | set(range(27, 37)) | set(range(45, 48)) | set(range(50, 59))
MAGIC = [(b"%PDF", "a PDF"), (b"PK\x03\x04", "a zip archive"), (b"\x89PNG", "a PNG image"),
         (b"\xff\xd8\xff", "a JPEG image"), (b"GIF8", "a GIF image"), (b"\x1f\x8b", "a gzip archive"),
         (b"\xd0\xcf\x11\xe0", "an old-format Office file (xls, doc or ppt)"), (b"7z\xbc\xaf", "a 7-zip archive")]


class _Full(Exception):
    """Rendering reached ``MAX_TEXT``."""


def kind_of(head: bytes) -> str:
    for magic, name in MAGIC:
        if head.startswith(magic):
            return name
    return "a binary file"


def is_binary(head: bytes) -> bool:
    """A NUL byte, or many control bytes, among the first bytes: not text. UTF-16 text starts with a BOM."""
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return False
    if b"\x00" in head:
        return True
    control = sum(1 for b in head if b < 32 and b not in (9, 10, 12, 13, 27))
    return bool(head) and control / len(head) > 0.1


def decode_text(data: bytes, encoding: str = "") -> str:
    """``encoding`` when it is given; else UTF-8 (a BOM is dropped), or UTF-16 with a BOM; else the encoding of Windows, the
    usual one of a CSV exported without UTF-8: 1251 where the letters outside ASCII stand in whole words, as Cyrillic does,
    1252 where they stand alone, as the accents of the West do (a byte that has no character there becomes U+FFFD)."""
    if encoding:
        try:
            return data.decode(encoding, errors="replace")
        except LookupError:
            raise ToolError(f"there is no encoding {encoding!r}") from None
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        high = re.findall(rb"[\x80-\xff]+", data[:1_000_000])
        words = sum(len(run) for run in high if len(run) > 2)
        return data.decode("cp1251" if words * 2 > sum(map(len, high)) else "cp1252", errors="replace")


def read_document(path: Path) -> str | None:
    """The text of a workbook, document, slide deck or PDF; None for a file that is none of these (text, or
    another binary, which the caller handles). Raises ``ToolError`` when such a file cannot be read."""
    with path.open("rb") as fh:
        head = fh.read(8)
    if head.startswith(b"%PDF"):
        return _pdf(path)
    if not head.startswith(b"PK\x03\x04"):
        return None
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            if "xl/workbook.xml" in names:
                return _render(_xlsx(zf, names))
            if "word/document.xml" in names:
                return _render(_docx(zf))
            if "ppt/presentation.xml" in names:
                return _render(_pptx(zf, names))
    except (zipfile.BadZipFile, ET.ParseError, KeyError, ValueError) as exc:
        raise ToolError(f"{path.name}: a damaged Office file ({exc})") from exc
    return None


def _render(parts: Iterator[str]) -> str:
    out: list[str] = []
    size = 0
    try:
        for part in parts:
            out.append(part)
            size += len(part) + 1
            if size > MAX_TEXT:
                raise _Full
    except _Full:
        out.append(f"… [stopped after {MAX_TEXT} characters; open the file with the python tool for the rest]")
    return "\n".join(out).rstrip()


def _xml(zf: zipfile.ZipFile, name: str) -> ET.Element:
    info = zf.getinfo(name)
    if info.file_size > MAX_PART:
        raise ToolError(f"{name} inflates to {info.file_size} bytes, more than {MAX_PART}: open the file with "
                        "the python tool instead")
    return ET.fromstring(zf.read(info))


def _targets(zf: zipfile.ZipFile, rels: str, folder: str) -> dict[str, str]:
    """Relationship ids of a part to the parts they point at, as paths inside the archive."""
    out: dict[str, str] = {}
    for rel in _xml(zf, rels).findall("rel:Relationship", NS):
        target = rel.get("Target") or ""
        out[rel.get("Id") or ""] = target.lstrip("/") if target.startswith("/") else \
            posixpath.normpath(posixpath.join(folder, target))
    return out


# -- workbooks ------------------------------------------------------------------------------------------------
def _xlsx(zf: zipfile.ZipFile, names: set[str]) -> Iterator[str]:
    book = _xml(zf, "xl/workbook.xml")
    pr = book.find(M + "workbookPr")
    date1904 = pr is not None and pr.get("date1904") in ("1", "true")
    targets = _targets(zf, "xl/_rels/workbook.xml.rels", "xl") if "xl/_rels/workbook.xml.rels" in names else {}
    shared = _shared_strings(zf) if "xl/sharedStrings.xml" in names else []
    dates = _date_styles(zf) if "xl/styles.xml" in names else set()
    for i, sheet in enumerate(book.findall(f"{M}sheets/{M}sheet"), 1):
        name = sheet.get("name") or f"Sheet{i}"
        part = targets.get(sheet.get(RID) or "", f"xl/worksheets/sheet{i}.xml")
        if part not in names:
            yield f"## Sheet: {name} (no cells: {part} is not in the file)\n"
            continue
        rows, formulas = _sheet_rows(_xml(zf, part), shared, dates, date1904)
        notes = [f"{len(rows)} rows"]
        if formulas:
            notes.append(f"{formulas} formula cells, shown as their last calculated values")
        if sheet.get("state") in ("hidden", "veryHidden"):
            notes.append("hidden")
        yield f"## Sheet: {name} ({', '.join(notes)})"
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        for row in rows:
            writer.writerow(row)
            if buf.tell() > 65536:
                yield buf.getvalue().rstrip("\n")
                buf.seek(0)
                buf.truncate()
        yield buf.getvalue().rstrip("\n") + "\n"


def _shared_strings(zf: zipfile.ZipFile) -> list[str]:
    out = []
    for si in _xml(zf, "xl/sharedStrings.xml").findall(M + "si"):
        parts = []
        for child in si:  # plain text, or runs of rich text; not the phonetic guide (rPh)
            if child.tag == M + "t":
                parts.append(child.text or "")
            elif child.tag == M + "r":
                parts.extend(t.text or "" for t in child.findall(M + "t"))
        out.append("".join(parts))
    return out


def _date_styles(zf: zipfile.ZipFile) -> set[int]:
    """Indexes of the cell formats (``s`` on a cell) whose number format shows a date or a time."""
    styles = _xml(zf, "xl/styles.xml")
    custom = {int(f.get("numFmtId") or -1): f.get("formatCode") or ""
              for f in styles.findall(f"{M}numFmts/{M}numFmt")}
    out = set()
    for i, xf in enumerate(styles.findall(f"{M}cellXfs/{M}xf")):
        fid = int(xf.get("numFmtId") or 0)
        if fid in DATE_FORMAT_IDS or (fid in custom and is_date_format(custom[fid])):
            out.add(i)
    return out


def is_date_format(code: str) -> bool:
    """A number format that shows a date or a time: after quoted text, escaped characters and bracketed parts
    ([Red], [$-409]) are dropped, it still has a day, month, year, hour or second code."""
    bare = re.sub(r'"[^"]*"|\\.|_.|\*.|\[[^\]]*\]', "", code.split(";")[0])
    return bool(re.search(r"[dmyhsDMYHS]", bare)) and bare.strip().lower() != "general"


def sheets(path: Path, name: str = "") -> dict[str, list[list[Any]]]:
    """The rows of a workbook's sheets, by their names (of one alone, by its name): numbers as numbers, dates as text
    ("2026-12-01"), the values of formulas as they were last counted. Empty rows are left out."""
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            if "xl/workbook.xml" not in names:
                raise ToolError(f"{path.name} is no workbook (.xlsx)")
            book = _xml(zf, "xl/workbook.xml")
            pr = book.find(M + "workbookPr")
            date1904 = pr is not None and pr.get("date1904") in ("1", "true")
            targets = _targets(zf, "xl/_rels/workbook.xml.rels", "xl") if "xl/_rels/workbook.xml.rels" in names else {}
            shared = _shared_strings(zf) if "xl/sharedStrings.xml" in names else []
            dates = _date_styles(zf) if "xl/styles.xml" in names else set()
            there = {s.get("name") or f"Sheet{i}": targets.get(s.get(RID) or "", f"xl/worksheets/sheet{i}.xml")
                     for i, s in enumerate(book.findall(f"{M}sheets/{M}sheet"), 1)}
            if name and name not in there:
                raise ToolError(f"the workbook has no sheet {name!r}: it has {', '.join(there)}")
            return {n: [r for r in _sheet_rows(_xml(zf, part), shared, dates, date1904, _cell_value)[0] if any(
                v not in ("", None) for v in r)] for n, part in there.items() if part in names and name in ("", n)}
    except (zipfile.BadZipFile, ET.ParseError, KeyError, ValueError) as exc:
        raise ToolError(f"{path.name}: a damaged workbook ({exc})") from exc


def _cell_value(c: ET.Element, shared: list[str], dates: set[int], date1904: bool) -> Any:
    text, kind = _cell_text(c, shared, dates, date1904), c.get("t") or "n"
    if kind == "b":
        return text == "TRUE"
    if kind != "n" or int(c.get("s") or 0) in dates:
        return text
    try:
        return int(text) if re.fullmatch(r"-?\d{1,15}", text) else float(text) if text else ""
    except ValueError:
        return text


def _sheet_rows(root: ET.Element, shared: list[str], dates: set[int], date1904: bool,
                value: Callable[..., Any] | None = None) -> tuple[list[list[Any]], int]:
    """``value``: how a cell is read; without it as text, with the empty rows between the others."""
    rows: list[list[Any]] = []
    formulas = 0
    for row in root.iter(M + "row"):
        cells: dict[int, Any] = {}
        for c in row.findall(M + "c"):
            col = _column(c.get("r") or "")
            if col is None:
                col = (max(cells) + 1) if cells else 0
            if col >= MAX_COLUMNS:
                continue
            if c.find(M + "f") is not None:
                formulas += 1
            cells[col] = (value or _cell_text)(c, shared, dates, date1904)
        number = int(row.get("r") or len(rows) + 1)
        gap = number - 1 - len(rows) if value is None else 0
        if gap > MAX_GAP:  # a run of empty rows, as one line rather than thousands
            rows.append([f"… rows {len(rows) + 1}–{number - 1} are empty"])
        else:
            rows.extend([] for _ in range(max(0, gap)))
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    while rows and all(v in ("", None) for v in rows[-1]):
        rows.pop()
    return rows, formulas


def _column(ref: str) -> int | None:
    letters = re.match(r"[A-Za-z]+", ref)
    if not letters:
        return None
    n = 0
    for ch in letters.group(0).upper():
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _cell_text(c: ET.Element, shared: list[str], dates: set[int], date1904: bool) -> str:
    kind = c.get("t") or "n"
    if kind == "inlineStr":
        return "".join(t.text or "" for t in c.iter(M + "t"))
    v = c.find(M + "v")
    raw = (v.text or "") if v is not None else ""
    if kind == "s":
        try:
            return shared[int(raw)]
        except (ValueError, IndexError):
            return raw
    if kind == "b":
        return "TRUE" if raw == "1" else "FALSE"
    if kind in ("str", "e", "d") or not raw:  # formula text, an error such as #DIV/0!, or an ISO date
        return raw
    if int(c.get("s") or 0) in dates:
        try:
            return excel_date(float(raw), date1904)
        except (ValueError, OverflowError):
            return raw
    return excel_number(raw)


def excel_number(raw: str) -> str:
    """A stored number as Excel shows it: to 15 significant digits, Excel's own precision. Regression: a sum
    stored as 85.069999999999993 read as that, where Excel and openpyxl show 85.07 (Business Bench pilot). A
    whole number stays as stored, so a long account number does not turn into an exponent."""
    if not any(ch in raw for ch in ".eE"):
        return raw
    try:
        shown = f"{float(raw):.15g}"
    except (ValueError, OverflowError):
        return raw
    return raw if "e" in shown and "e" not in raw.lower() else shown


def excel_date(serial: float, date1904: bool = False) -> str:
    """An Excel serial date as ISO text: the date alone when it has no time of day, the time alone below one day.
    The 1900 system counts from 1899-12-30, which is right from March 1900 on (Excel keeps Lotus's 29 February
    1900, so its first two months are a day off)."""
    base = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
    seconds = round(serial * 86400)  # a stored 11:34 is 11:33:59.99996 as a fraction of a day
    moment = base + timedelta(seconds=seconds)
    if seconds < 86400 and not date1904:
        return moment.strftime("%H:%M:%S")
    if seconds % 86400 == 0:
        return moment.strftime("%Y-%m-%d")
    return moment.strftime("%Y-%m-%d %H:%M:%S")


# -- documents and slides -------------------------------------------------------------------------------------
def _docx(zf: zipfile.ZipFile) -> Iterator[str]:
    body = _xml(zf, "word/document.xml").find(W + "body")
    if body is None:
        return
    for block in body:
        if block.tag == W + "p":
            text = _paragraph(block)
            style = block.find(f"{W}pPr/{W}pStyle")
            level = re.match(r"heading\s*(\d)", (style.get(W + "val") or "").lower()) if style is not None else None
            if text:
                yield ("#" * int(level.group(1)) + " " + text) if level else text
        elif block.tag == W + "tbl":
            for tr in block.findall(W + "tr"):
                yield " | ".join(" ".join(_paragraph(p) for p in tc.iter(W + "p")).strip()
                                 for tc in tr.findall(W + "tc"))
            yield ""


def _paragraph(p: ET.Element) -> str:
    out = []
    for node in p.iter():
        if node.tag == W + "t":
            out.append(node.text or "")
        elif node.tag == W + "tab":
            out.append("\t")
        elif node.tag in (W + "br", W + "cr"):
            out.append("\n")
    return "".join(out).strip()


def _pptx(zf: zipfile.ZipFile, names: set[str]) -> Iterator[str]:
    """Slides in the order the deck lists them; by their file number when the deck's list cannot be read."""
    order: list[str] = []
    if "ppt/_rels/presentation.xml.rels" in names:
        targets = _targets(zf, "ppt/_rels/presentation.xml.rels", "ppt")
        for sld in _xml(zf, "ppt/presentation.xml").iter(P + "sldId"):
            part = targets.get(sld.get(RID) or "")
            if part in names:
                order.append(part)
    if not order:
        order = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                       key=lambda n: int(re.findall(r"\d+", n)[-1]))
    for i, part in enumerate(order, 1):
        yield f"## Slide {i}"
        for p in _xml(zf, part).iter(A + "p"):
            text = "".join(t.text or "" for t in p.iter(A + "t")).strip()
            if text:
                yield text
        yield ""


# -- PDF ------------------------------------------------------------------------------------------------------
NO_TEXT = "(no text could be read on this page: it may be a scanned image, whose text only OCR can read)"


def _page(number: int, text: str | None) -> str:
    """One page under its heading. Regression: a scanned page came back as its heading alone, which reads as an
    empty page, and the model could not tell that the page held what it was looking for."""
    return f"## Page {number}\n{(text or '').strip() or NO_TEXT}\n"


def _pdf(path: Path) -> str:
    return _render(_page(i, text) for i, text in enumerate(pdf_pages(path), 1))


def pdf_pages(path: Path) -> list[str]:
    """The text of each page of a PDF; "" for one that has none."""
    try:
        import pdfplumber  # type: ignore[import-not-found]
    except ImportError:
        pdfplumber = None
    if pdfplumber is not None:
        try:
            with pdfplumber.open(str(path)) as pdf:
                return [page.extract_text() or "" for page in pdf.pages]
        except Exception as exc:  # the library's own error types; reported as the file's
            raise ToolError(f"{path.name}: the PDF could not be read ({exc})") from exc
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        raise ToolError(f"{path.name} is a PDF: reading its text needs pdfplumber or pypdf (pip install pypdf), "
                        "and neither is installed; the python tool may have another way to open it") from None
    try:
        reader = PdfReader(str(path))
        return [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # pypdf raises many types for a damaged file
        raise ToolError(f"{path.name}: the PDF could not be read ({exc})") from exc
