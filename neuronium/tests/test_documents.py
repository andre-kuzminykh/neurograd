"""Business files as text: workbooks, documents, slides and PDFs reach the model as what they say."""
from __future__ import annotations

import builtins
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from neuronium.tools.base import ToolCtx, ToolError
from neuronium.tools.builtin import fs_grep, fs_read
from neuronium.tools.documents import excel_date, excel_number, is_date_format, read_document

SHEET_NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" ' \
           'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
REL_NS = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'
WORD_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _zip(path: Path, parts: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, text in parts.items():
            zf.writestr(name, text)
    return path


def _workbook(path: Path) -> Path:
    """Two sheets as Excel writes them: shared and rich strings, a date, a date with a time that is stored as a
    fraction just under the minute, a boolean, an inline string, a formula, a gap of rows; the second hidden."""
    return _zip(path, {
        "[Content_Types].xml": "<Types/>",
        "xl/workbook.xml": f'<workbook {SHEET_NS}><sheets>'
                           '<sheet name="Orders" sheetId="1" r:id="rId1"/>'
                           '<sheet name="Lookup" sheetId="2" state="hidden" r:id="rId2"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships {REL_NS}>'
                                      '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                                      '<Relationship Id="rId2" Target="/xl/worksheets/sheet2.xml"/></Relationships>',
        "xl/sharedStrings.xml": f'<sst {SHEET_NS}><si><t>Order</t></si><si><t>Placed</t></si>'
                                '<si><r><t>Acme </t></r><r><t>Corp, Ltd</t></r></si><si><t>Total</t></si></sst>',
        "xl/styles.xml": f'<styleSheet {SHEET_NS}><numFmts count="1">'
                         '<numFmt numFmtId="164" formatCode="dd/mm/yyyy\\ hh:mm"/></numFmts>'
                         '<cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/></cellXfs>'
                         '</styleSheet>',
        "xl/worksheets/sheet1.xml": f'<worksheet {SHEET_NS}><sheetData>'
                                    '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c>'
                                    '<c r="D1" t="s"><v>3</v></c></row>'
                                    '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2" s="1"><v>46023</v></c>'
                                    '<c r="C2" t="b"><v>1</v></c><c r="D2"><f>SUM(E2:F2)</f><v>12.5</v></c></row>'
                                    '<row r="4"><c r="A4" t="inlineStr"><is><t>Beta</t></is></c>'
                                    '<c r="B4" s="2"><v>43569.481944444444</v></c></row>'
                                    '</sheetData></worksheet>',
        "xl/worksheets/sheet2.xml": f'<worksheet {SHEET_NS}><sheetData><row r="1"><c r="A1"><v>7</v></c></row>'
                                    '</sheetData></worksheet>'})


def test_a_workbook_reads_as_csv_with_dates_and_strings_resolved(tmp_path: Path) -> None:
    """Regression: fs_read returned a workbook's zip bytes as text (the benchmark's mailing list came back as
    8,896 characters of noise); now each sheet comes back as CSV with its strings and dates resolved."""
    _workbook(tmp_path / "orders.xlsx")
    text = fs_read({"path": "orders.xlsx"}, ToolCtx(tmp_path))
    assert "PK" not in text and "\x00" not in text
    assert text.splitlines()[:5] == [
        "## Sheet: Orders (4 rows, 1 formula cells, shown as their last calculated values)",
        "Order,Placed,,Total",
        '"Acme Corp, Ltd",2026-01-01,TRUE,12.5',
        "",
        "Beta,2019-04-14 11:34:00"]  # 11:33:59.99996 as stored: a minute, not a second short of it
    assert "## Sheet: Lookup (1 rows, hidden)\n7" in text


def test_a_workbook_number_reads_as_excel_shows_it(tmp_path: Path) -> None:
    """Regression (Business Bench pilot): a sum stored as 85.069999999999993 read as that, where Excel shows 85.07."""
    _zip(tmp_path / "pay.xlsx", {
        "xl/workbook.xml": f'<workbook {SHEET_NS}><sheets><sheet name="Pay" sheetId="1" r:id="rId1"/></sheets>'
                           '</workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships {REL_NS}>'
                                      '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": f'<worksheet {SHEET_NS}><sheetData><row r="1">'
                                    '<c r="A1"><v>85.069999999999993</v></c><c r="B1"><v>85.98999999999999</v></c>'
                                    '<c r="C1"><v>1234567890123456</v></c><c r="D1"><v>0.1</v></c></row>'
                                    '</sheetData></worksheet>'})
    assert fs_read({"path": "pay.xlsx"}, ToolCtx(tmp_path)).splitlines()[1] == "85.07,85.99,1234567890123456,0.1"
    assert excel_number("3.0000000000000004") == "3" and excel_number("1.5E-3") == "0.0015"
    assert excel_number("1234567890123456.5") == "1234567890123456.5" and excel_number("#N/A") == "#N/A"


def test_a_document_and_a_deck_read_in_their_own_order(tmp_path: Path) -> None:
    _zip(tmp_path / "memo.docx", {
        "word/document.xml": f'<w:document {WORD_NS}><w:body>'
                             '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Refund policy</w:t></w:r></w:p>'
                             '<w:p><w:r><w:t xml:space="preserve">Refunds within </w:t></w:r><w:r><w:t>30 days.</w:t>'
                             '</w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Tier</w:t></w:r></w:p></w:tc>'
                             '<w:tc><w:p><w:r><w:t>Days</w:t></w:r></w:p></w:tc></w:tr>'
                             '<w:tr><w:tc><w:p><w:r><w:t>Gold</w:t></w:r></w:p></w:tc>'
                             '<w:tc><w:p><w:r><w:t>60</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'})
    assert fs_read({"path": "memo.docx"}, ToolCtx(tmp_path)).splitlines() == [
        "# Refund policy", "Refunds within 30 days.", "Tier | Days", "Gold | 60"]
    a = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    p = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" ' \
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    _zip(tmp_path / "deck.pptx", {  # the deck lists slide2.xml first: its order, not the file numbers', counts
        "ppt/presentation.xml": f'<p:presentation {p}><p:sldIdLst><p:sldId id="256" r:id="rId9"/>'
                                '<p:sldId id="257" r:id="rId8"/></p:sldIdLst></p:presentation>',
        "ppt/_rels/presentation.xml.rels": f'<Relationships {REL_NS}><Relationship Id="rId8" '
                                           'Target="slides/slide1.xml"/><Relationship Id="rId9" '
                                           'Target="slides/slide2.xml"/></Relationships>',
        "ppt/slides/slide1.xml": f'<p:sld {a} {p}><a:p><a:r><a:t>Second</a:t></a:r></a:p></p:sld>',
        "ppt/slides/slide2.xml": f'<p:sld {a} {p}><a:p><a:r><a:t>First</a:t></a:r></a:p></p:sld>'})
    assert read_document(tmp_path / "deck.pptx").split("\n") == ["## Slide 1", "First", "", "## Slide 2", "Second"]


def test_a_pdf_without_a_reader_library_says_how_to_read_it(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "invoice.pdf").write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj << >> endobj\n")
    real = builtins.__import__

    def no_pdf_libraries(name, *args, **kw):
        if name.split(".")[0] in ("pdfplumber", "pypdf"):
            raise ImportError(name)
        return real(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", no_pdf_libraries)
    with pytest.raises(ToolError, match="invoice.pdf is a PDF: reading its text needs pdfplumber or pypdf"):
        fs_read({"path": "invoice.pdf"}, ToolCtx(tmp_path))


@pytest.mark.parametrize("library", ["pdfplumber", "pypdf"])
def test_a_scanned_pdf_page_says_it_has_no_text(tmp_path: Path, monkeypatch, library: str) -> None:
    """Regression: a scanned page came back as its heading alone ("## Page 2"), which reads as an empty page;
    a model then had nothing to tell it that the page held a report it needed."""
    pages = [SimpleNamespace(extract_text=lambda: "Report 4: railing loose\n"),
             SimpleNamespace(extract_text=lambda: None)]

    class Opened:  # what pdfplumber.open returns: a context manager with pages
        def __init__(self, path):
            self.pages = pages

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    if library == "pdfplumber":
        monkeypatch.setitem(sys.modules, "pdfplumber", SimpleNamespace(open=Opened))
    else:
        monkeypatch.setitem(sys.modules, "pdfplumber", None)  # import fails, so the pypdf path runs
        monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=Opened))
    (tmp_path / "audit.pdf").write_bytes(b"%PDF-1.4\n")
    assert fs_read({"path": "audit.pdf"}, ToolCtx(tmp_path)).split("\n") == [
        "## Page 1", "Report 4: railing loose", "",
        "## Page 2", "(no text could be read on this page: it may be a scanned image, whose text only OCR can read)"]


def test_other_binary_files_are_refused_and_skipped_by_search(tmp_path: Path) -> None:
    """Regression: an image or archive came back as text noise, and grep matched inside its bytes."""
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR refund")
    (tmp_path / "notes.txt").write_text("refund approved\n", encoding="utf-8")
    with pytest.raises(ToolError, match=r"logo.png is a PNG image \(\d+ bytes\), not text"):
        fs_read({"path": "logo.png"}, ToolCtx(tmp_path))
    assert fs_grep({"pattern": "refund"}, ToolCtx(tmp_path)) == "notes.txt:1: refund approved"


def test_a_csv_exported_in_windows_1252_reads_with_its_accents(tmp_path: Path) -> None:
    """Regression: a CSV saved as Windows-1252 lost every accented letter to U+FFFD."""
    (tmp_path / "clients.csv").write_bytes("name,city\nRenée,Montréal\n".encode("cp1252"))
    assert fs_read({"path": "clients.csv"}, ToolCtx(tmp_path)) == "name,city\nRenée,Montréal"


def test_date_formats_and_serials() -> None:
    assert [is_date_format(c) for c in ("dd/mm/yyyy", "[$-409]mmm d, yyyy", "h:mm AM/PM", "[h]:mm:ss")] == [True] * 4
    assert [is_date_format(c) for c in ("0.00", "#,##0", '#,##0" days"', "General", "0%", "[Red]0.00")] == [False] * 6
    assert excel_date(45658) == "2025-01-01" and excel_date(0.5) == "12:00:00"
    assert excel_date(0, date1904=True) == "1904-01-01"
