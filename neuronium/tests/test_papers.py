"""Files that pass between the steps of a process, and the steps that read them, make them and take pages apart (NG-1703)."""
from __future__ import annotations

import base64
import json
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeCtx
from test_by_hand import NO_EXPLORE, by_hand
from test_rows import START, code, execute

from neuronium.attached import CARD, MOST, cards, forget_files, keep, kind_of_name, open_card, sweep_files
from neuronium.markup import SelectorError, from_xml, page, to_html, to_markdown, to_xml
from neuronium.skills.ir import SkillGraph
from neuronium.skills.ops import CodeOps
from neuronium.skills.papers import workbook
from neuronium.skills.runtime import Runtime
from neuronium.tools.base import FILES_DIR, ToolCtx, ToolError, ToolRegistry
from neuronium.tools.documents import decode_text, sheets
from neuronium.tools.policy import Policy

OPS = CodeOps()
SALES = [{"n": 1, "city": "Paris", "sum": 10.5, "paid": True, "note": None}, {"n": 2, "city": "Рим", "sum": 3, "paid": False, "note": 'a,"b"\nc'}]


@pytest.fixture
def go(tmp_path: Path) -> Any:
    """``go(steps…, rows=…)``: what the last step gives, of steps run one after another in a folder of the test's own."""
    ctx = FakeCtx()
    ctx.tools = ToolRegistry(Policy("auto"), root=tmp_path)

    def run(*steps: dict[str, Any], rows: Any, error: bool = False) -> Any:
        g = SkillGraph.from_plan({"steps": [START, *steps], "output": steps[-1]["id"]})
        assert not g.validate(code=OPS.names())
        out = Runtime(execute).run(g, ctx, inputs={"rows": rows})
        if error:
            assert out.status == "failed"
            return out.error
        assert out.status == "ok", out.error
        return out.output
    run.t = ToolCtx(tmp_path, ctx)
    return run


# == a file in a row ===================================================================================================
def test_a_row_carries_a_card_and_the_bytes_lie_in_the_folder_of_the_run(go, tmp_path) -> None:
    (row,) = go(code("f", "file.make", **{"as": "text", "text": "Dear {{= $json.city }}", "name": "{{= $json.city }}"}), rows=SALES[:1])
    card = row["file"]
    assert {k: v for k, v in card.items() if k != "$file"} == {"name": "Paris.txt", "type": "text/plain", "size": 10}
    assert card["$file"].startswith(f"{FILES_DIR}/run_fake/") and (tmp_path / card["$file"]).read_text() == "Dear Paris"
    assert row["city"] == "Paris" and list(cards(row)) == ["file"] and cards("x") == {}


def test_formulas_and_programs_read_the_files_of_a_row_and_make_new_ones(go) -> None:
    made = go(code("f", "file.make", **{"as": "text", "text": "id;{{= $json.n }}", "name": "{{= $json.n }}.csv", "into": "bill"}),
              code("s", "rows.set", "f", fields={"told": "{{= $binary.bill.fileName }}, {{= $binary.bill.mimeType }}, {{= $binary.bill.fileSize }}",
                                                 "ending": "{{= $binary.bill.fileExtension }}", "which": "{{= Object.keys($binary) }}",
                                                 "bytes": "{{= $binary.bill.data }}", "fields": "{{= Object.keys($json).length }}"}),
              rows=SALES)
    assert made[0]["told"] == "1.csv, text/csv, 4 B" and made[0]["ending"] == "csv" and made[0]["which"] == ["bill"]
    assert base64.b64decode(made[1]["bytes"]) == b"id;2" and made[0]["fields"] == 5  # a file is no field of $json
    program = """
        const bytes = await this.helpers.getBinaryDataBuffer(0, 'bill');
        const again = await this.helpers.prepareBinaryData(Buffer.from(bytes.toString().toUpperCase()), 'up.txt', 'text/plain');
        return [{json: {n: bytes.length}, binary: {up: again, bill: $input.first().binary.bill,
                                                   raw: {data: Buffer.from('hey').toString('base64'), fileName: 'h.txt', mimeType: 'text/plain'}}}];"""
    (row,) = go(code("f", "file.make", **{"as": "text", "text": "id;{{= $json.n }}", "name": "a.csv", "into": "bill"}),
                code("p", "script", "f", program=program), rows=SALES[:1])
    assert row["n"] == 4 and set(cards(row)) == {"up", "bill", "raw"}
    assert [open_card(go.t, row[k]) for k in ("up", "bill", "raw")] == [b"ID;1", b"id;1", b"hey"]
    assert [row[k]["name"] for k in ("up", "bill", "raw")] == ["up.txt", "a.csv", "h.txt"]


def test_a_field_and_a_file_of_one_name_both_stay(go) -> None:
    (row,) = go(code("f", "file.make", **{"as": "text", "text": "x", "into": "n"}), rows=SALES[:1])
    assert row["n"] == 1 and list(cards(row)) == ["n (file)"]
    (row,) = go(code("f", "file.make", **{"as": "text", "text": "x", "into": "n"}),
                code("s", "rows.set", "f", keep="none", fields={"n": "{{= $json.n }}", "file": "{{= $binary.n.fileName }}"}), rows=SALES[:1])
    assert row == {"n": 1, "file": "text.txt"}


def test_a_text_that_looks_like_a_card_opens_nothing_of_the_projects(go, tmp_path) -> None:
    """A page, a service or a model may write a card: it reaches no file that a step of a process did not give."""
    (tmp_path / "secrets.env").write_text("KEY=1")
    (tmp_path / FILES_DIR).mkdir(parents=True)
    (tmp_path / FILES_DIR / "loose.txt").write_text("x")
    for path in ("secrets.env", f"{FILES_DIR}/r/../../../secrets.env", "/etc/hostname", f"{FILES_DIR}/loose.txt", f"{FILES_DIR}/r/a/b.txt"):
        made_up = {CARD: path, "name": "a.txt", "type": "text/plain", "size": 1}
        said = go(code("r", "file.read"), rows=[{"f": made_up}], error=True)
        assert "a.txt is not a file that a step of a process gave" in said
        with pytest.raises(ToolError, match="is not a file"):
            open_card(go.t, made_up)
    with pytest.raises(ToolError, match="is no longer kept"):
        open_card(go.t, {"$file": f"{FILES_DIR}/r/0001-abc-a.txt", "name": "a.txt", "type": "", "size": 1})


def test_files_go_with_their_run_and_old_ones_after_a_time(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    by_hand(e, "letters", [START, code("f", "file.make", **{"as": "text", "text": "Dear {{= $json.city }}"})])
    out = e.processes.run("letters", "x", {"rows": SALES})["result"]
    paths = [e.tools.root / r["file"]["$file"] for r in out["output"]]
    assert out["ok"] and all(p.is_file() for p in paths)  # they outlive the run: a person opens what it made
    e.forget(out["run_id"])
    assert not paths[0].parent.exists()
    root = e.tools.root
    card = keep(ToolCtx(root), b"x", "a.txt")
    old = (root / card["$file"]).parent
    os.utime(old, (time.time() - 40 * 86400,) * 2)
    assert sweep_files(root, 0) == 0 and sweep_files(root, 30, (old.name,)) == 0 and sweep_files(root, 30) == 1 and not old.exists()
    forget_files(root, "never was")


def test_an_employee_opens_no_other_runs_files(make_company) -> None:
    c, _, _ = make_company({})
    e = c.engine
    mine, theirs = (e.open_run("x") for _ in range(2))
    card = keep(ToolCtx(e.tools.root, theirs), b"salaries", "a.txt")
    mine.harness["_person"] = "ann"
    with pytest.raises(ToolError, match="is no longer kept"):
        open_card(ToolCtx(e.tools.root, mine), card)
    assert open_card(ToolCtx(e.tools.root, theirs), card) == b"salaries"


def test_a_file_has_a_size_and_a_type(tmp_path) -> None:
    t = ToolCtx(tmp_path)
    assert keep(t, b"x", "../../a/report.PDF")["name"] == "report.PDF" and keep(t, b"x", "report.PDF")["type"] == "application/pdf"
    assert keep(t, b"x", "", "image/png; q=1")["name"] == "file.png" and keep(t, b"x")["type"] == "application/octet-stream"
    assert kind_of_name("a.xlsx").endswith("spreadsheetml.sheet") and kind_of_name("a") == ""

    class Long(bytes):
        def __len__(self) -> int:
            return MOST + 1
    with pytest.raises(ToolError, match="a step takes 100,000,000 at most"):
        keep(t, Long(), "film.mp4")


# == reading and making ================================================================================================
@pytest.mark.parametrize("what", ["csv", "tsv", "xlsx", "json"])
def test_a_table_goes_into_a_file_and_comes_back(go, what) -> None:
    rows = go(code("f", "file.make", **{"as": what, "name": "sales"}), code("r", "file.read", "f"), rows=SALES)
    typed = [{**r, "note": r["note"] or ("" if what == "xlsx" else None)} for r in SALES]
    said = [{k: "" if v is None else str(v).lower() if isinstance(v, bool) else str(v) for k, v in r.items()} for r in SALES]
    assert rows == (typed if what in ("xlsx", "json") else said)
    (row,) = go(code("f", "file.make", **{"as": what, "name": "sales", "fields": "city, n"}), code("r", "file.read", "f", into="lines"), rows=SALES)
    assert [list(r) for r in row["lines"]] == [["city", "n"]] * 2 and list(cards(row)) == ["file"]


def test_a_table_is_read_as_it_was_written(go) -> None:
    def table(text: str | bytes, name: str = "a.csv", **how: Any) -> Any:
        card = keep(go.t, text.encode() if isinstance(text, str) else text, name)
        return go(code("r", "file.read", **how), rows=[{"id": 7, "t": card}])
    assert table("a;b\n1;x, y\n\n2;z\n") == [{"a": "1", "b": "x, y"}, {"a": "2", "b": "z"}]
    assert table("a|a|\n1|2|3|4\n5") == [{"a": "1", "a_1": "2", "column3": "3", "column4": "4"}, {"a": "5", "a_1": "", "column3": "", "column4": ""}]
    assert table("report\nof May\na,b\n1,2", skip=2) == [{"a": "1", "b": "2"}]
    assert table("1,2\n3,4", header=False, keep="id") == [{"id": 7, "column1": "1", "column2": "2"}, {"id": 7, "column1": "3", "column2": "4"}]
    assert table("a#b\n1#2", delimiter="#") == [{"a": "1", "b": "2"}] and table("") == []
    assert table("город;сумма\nМосква;10".encode("cp1251")) == [{"город": "Москва", "сумма": "10"}]
    assert table('{"a": [1]}', "a.json") == [{"a": [1]}] and table("[1, 2]", "a.json") == [{"data": 1}, {"data": 2}]
    assert table("Привет", "a.txt")[0]["text"] == "Привет" and table(b"\x01\x02", "a.bin", **{"as": "base64"})[0]["data"] == "AQI="
    for text, name, why in (("{a", "a.json", "a.json is not JSON"), (b"\x89PNG\r\n\x1a\n\x00\x00", "a.png", "has no text to read")):
        assert why in go(code("r", "file.read"), rows=[{"f": keep(go.t, text.encode() if isinstance(text, str) else text, name)}], error=True)
    assert "the row carries no file to read" in go(code("r", "file.read"), rows=[{"a": 1}], error=True)
    assert "the row has no file 'bill': it has t" in go(code("r", "file.read", file="bill"), rows=[{"t": keep(go.t, b"x", "a.txt")}], error=True)


def test_a_workbook_has_cells_of_their_kinds(go, tmp_path) -> None:
    (row,) = go(code("f", "file.make", **{"as": "xlsx", "sheet": "May: totals/1"}), rows=[{"n": 1, "x": 0.1, "ok": True, "t": "007 <b>&\x01"}, {"n": 0}])
    book = tmp_path / row["file"]["$file"]
    assert zipfile.ZipFile(book).testzip() is None
    assert sheets(book) == {"May  totals 1": [["n", "x", "ok", "t"], [1, 0.1, True, "007 <b>&"], [0]]}
    with pytest.raises(ToolError, match="the workbook has no sheet 'nope': it has May  totals 1"):
        sheets(book, "nope")


def test_a_letter_a_picture_and_a_page_become_files(go) -> None:
    png = base64.b64encode(b"\x89PNG....").decode()
    rows = go(code("f", "file.make", **{"as": "base64", "from": "pic", "into": "pic", "keep": "none"}),
              rows=[{"pic": f"data:image/png;base64,{png}"}, {"pic": png}, {"pic": base64.b64encode(b"%PDF-1.7").decode()}])
    assert [(r["pic"]["name"], r["pic"]["type"]) for r in rows] == [("file.png", "image/png")] * 2 + [("file.pdf", "application/pdf")]
    (row,) = go(code("f", "file.make", **{"as": "json", "each": True, "name": "one"}), rows=[{"a": 1}])
    assert json.loads(open_card(go.t, row["file"])) == {"a": 1} and row["file"]["name"] == "one.json"
    assert "there is nothing in the field 'text'" in go(code("f", "file.make", **{"as": "text"}), rows=[{"a": 1}], error=True)
    assert "a file is made as text" in go(code("f", "file.make", **{"as": "docx"}), rows=[{"a": 1}], error=True)
    assert go(code("f", "file.make", **{"as": "csv"}), rows=[]) == []
    (row,) = go(code("f", "file.make", **{"as": "csv", "bom": True}), rows=[{"город": "Рим"}])
    assert open_card(go.t, row["file"]).startswith(b"\xef\xbb\xbf")


def test_letters_of_an_old_russian_file_are_read_as_letters() -> None:
    assert decode_text("Договор № 5 от «Рога»".encode("cp1251")) == "Договор № 5 от «Рога»"
    assert decode_text("café – déjà".encode("cp1252")) == "café – déjà"
    assert decode_text("Привет".encode("utf-16")) == "Привет" and decode_text("Привет".encode("utf-8-sig")) == "Привет"
    assert decode_text("ёж".encode("koi8-r"), "koi8-r") == "ёж"


# == pages and marks ===================================================================================================
SHOP = """<html><head><title>Shop</title><style>p{color:red}</style></head><body><div id=top class="a b">
  <ul class=goods><li data-id=1><a href="/tea">Tea</a> <span class="price">3 €</span><li data-id=2><a href='/jam'>Jam</a>
  <span class="price old">5 €</span></ul><p>All <b>fresh</b>,<br>all good.<script>alert(1)</script></p>
  <form><input name=q value="x"><select name=s><option value=1>a<option value=2 selected>b</select></form></div></body></html>"""


def test_parts_of_a_page_are_taken_by_selectors(go) -> None:
    (row,) = go(code("p", "html.pick", **{"from": "html", "keep": "none", "take": [
        {"name": "names", "select": "ul.goods > li a", "all": True}, {"name": "links", "select": "li a", "what": "href", "all": True},
        {"name": "price", "select": ".price:not(.old)"}, {"name": "text", "select": "p", "without": "b"}, {"name": "none", "select": "h1"},
        {"name": "box", "select": "p", "what": "html"}, {"name": "q", "select": "input[name=q]", "what": "value"},
        {"name": "s", "select": "select", "what": "value"}]}), rows=[{"html": SHOP}])
    assert row == {"names": ["Tea", "Jam"], "links": ["/tea", "/jam"], "price": "3 €", "text": "All , all good.", "none": None,
                   "box": "All <b>fresh</b>,<br>all good.<script>alert(1)</script>", "q": "x", "s": "2"}
    top = page(SHOP)
    for selector, n in (("li", 2), ("li:first-child", 1), ("li:nth-child(2) a", 1), ("li + li", 1), ("a ~ span", 2), ("[data-id='2'] a", 1),
                        ("a[href^='/t']", 1), ("a[href$=am]", 1), ("#top.a.b", 1), ("li:has(.old)", 1), ("li:contains(Tea)", 1), ("title, p", 2), ("*:is(p, b)", 2)):
        assert len(top.select(selector)) == n, selector
    with pytest.raises(SelectorError):
        top.select("li >> a[")
    assert "li:" in go(code("p", "html.pick", take=[{"name": "x", "select": "li:nonsense(1)"}]), rows=[{"html": SHOP}], error=True)


def test_a_page_becomes_markdown_and_markdown_a_page(go) -> None:
    said = to_markdown("<h1>A</h1><p>One <b>two</b> <i>three</i> <a href='/x'>link</a></p><ul><li>a<li>b<ol><li>c</ol></ul><pre>x = 1\n  y</pre>"
                       "<table><tr><th>k<th>v<tr><td>1<td>2</table><img src=p.png alt=pic><blockquote>so</blockquote><script>bad()</script>")
    assert "# A" in said and "One **two** _three_ [link](/x)" in said and "- a\n- b" in said and "1. c" in said
    assert "```\nx = 1\n  y\n```" in said and "| k | v |" in said and "![pic](p.png)" in said and "> so" in said and "bad()" not in said
    back = to_html("# A\n\nOne **two** *three* `x<y` [l](https://x.example)\n\n- a\n- b\n\n1. c\n\n| k | v |\n|---|---|\n| 1 | 2 |\n\n```\na<b\n```\n\n> so")
    for part in ("<h1>A</h1>", "<strong>two</strong>", "<em>three</em>", "<code>x&lt;y</code>", '<a href="https://x.example">l</a>', "<li>a</li>",
                 "<ol>", "<td>1</td>", "a&lt;b", "<blockquote>"):
        assert part in back, part
    assert "<script>" not in to_html("<script>alert(1)</script>") and "javascript:" not in to_html("[x](javascript:alert(1))")
    (row,) = go(code("c", "convert", how="html to markdown", into="md", **{"from": "h"}), rows=[{"h": "<h2>A</h2>", "k": 1}])
    assert row == {"h": "<h2>A</h2>", "k": 1, "md": "## A"}


def test_xml_becomes_records_and_records_xml(go) -> None:
    text = '<order id="7"><client>Ann</client><line sku="a">2</line><line sku="b">3</line><empty/></order>'
    assert from_xml(text) == {"order": {"$": {"id": "7"}, "client": "Ann", "line": [{"$": {"sku": "a"}, "_": "2"}, {"$": {"sku": "b"}, "_": "3"}], "empty": ""}}
    assert from_xml(to_xml(from_xml(text))) == from_xml(text)
    assert go(code("c", "convert", how="xml to records", **{"from": "x"}), rows=[{"x": "<a><b>1</b></a>", "k": 1}]) == [{"k": 1, "a": {"b": "1"}}]
    assert "<name>A&amp;B</name>" in go(code("c", "convert", how="records to xml", into="x"), rows=[{"name": "A&B"}])[0]["x"]
    bomb = '<!DOCTYPE x [<!ENTITY a "aaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]><x>&b;</x>'
    assert "could not be turned" in go(code("c", "convert", how="xml to records", **{"from": "x"}), rows=[{"x": bomb}], error=True)
    (row,) = go(code("c", "convert", how="records to html"), rows=[{"a": "<b>"}, {"b": 2}])
    assert "<td>&lt;b&gt;</td>" in row["table"] and row["table"].count("<tr>") == 3
    assert go(code("c", "convert", how="json to records", **{"from": "j"}), rows=[{"j": '[{"a": 1}, {"a": 2}]', "k": 3}]) == [{"k": 3, "a": 1}, {"k": 3, "a": 2}]


# == the project's folder ==============================================================================================
def test_the_example_of_the_document_runs(make_engine) -> None:
    text = (Path(__file__).parents[1] / "docs" / "BY-HAND.md").read_text(encoding="utf-8")
    plan = next(p for p in map(json.loads, re.findall(r"```json\n(.+?)```", text, re.S)) if "fs_open" in str(p))
    e, _ = make_engine({}, NO_EXPLORE)
    (e.tools.root / "sales").mkdir()
    for n, lines in enumerate(([["city", "total"], ["Paris", 3], ["Rome", 1.5]], [["city", "total"], ["Paris", 4]])):
        (e.tools.root / f"sales/{n}.xlsx").write_bytes(workbook(lines))
    e.approver = lambda request: True
    e.processes.lay_out("totals", plan)
    out = e.processes.run("totals", "")["result"]
    assert out["ok"] and out["output"][0]["path"] == "reports/by city.xlsx", out
    assert sheets(e.tools.root / "reports/by city.xlsx") == {"Sheet1": [["city", "total"], ["Paris", 7], ["Rome", 1.5]]}


def test_files_of_the_project_come_into_the_rows_and_go_back(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    root = e.tools.root
    for name in ("in/b.csv", "in/a.csv", "in/.git/x.csv", "in/deep/c.csv", "n.txt"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"n\n{name}")
    e.approver = lambda request: True
    by_hand(e, "copy", [
        {"id": "take", "kind": "tool", "tool": "fs_open", "args": {"path": "in/*.csv"}, "gives": "rows"},
        {"id": "put", "kind": "tool", "tool": "fs_save", "after": "take", "foreach": "$input", "gives": "rows",
         "args": {"file": "{{= $binary.file }}", "path": "out/{{= $binary.file.fileName }}"}}])
    out = e.processes.run("copy", "x")["result"]
    assert out["ok"] and out["output"] == [{"path": "out/a.csv", "size": 10}, {"path": "out/b.csv", "size": 10}], out
    assert (root / "out/b.csv").read_text() == "n\nin/b.csv" and not list((root / "out").glob(".*"))
    t = ToolCtx(root)
    opened, saved = (e.tools.get(n).fn for n in ("fs_open", "fs_save"))
    assert [r["path"] for r in opened({"path": "in/**/*.csv"}, t)] == ["in/a.csv", "in/b.csv", "in/deep/c.csv"] and opened({"path": "none*"}, t) == []
    assert saved({"path": "log.txt", "text": "a\n"}, t) and saved({"path": "log.txt", "text": "b\n", "append": True}, t)["size"] == 4
    assert saved({"path": "got/", "file": opened({"path": "n.txt"}, t)[0]["file"]}, t)["path"] == "got/n.txt"
    for args, why in (({"path": "../x.txt", "text": "a"}, "outside"), ({"path": "in", "text": "a"}, "what the file is to be called"),
                      ({"path": "a.txt", "file": "n.txt"}, "is to be a file that the row carries")):
        with pytest.raises(ToolError, match=why):
            saved(args, t)
    with pytest.raises(ToolError, match="no such file"):
        opened({"path": "gone.txt"}, t)
    with pytest.raises(ToolError):
        opened({"path": "../*"}, t)


def test_a_file_that_cannot_be_read_is_no_failure_of_the_others(make_engine) -> None:
    """Regression: one broken file out of many failed the step though it was told to let such rows pass."""
    e, _ = make_engine({}, NO_EXPLORE)
    e.approver = lambda request: True
    for name, text in (("a", '[{"n": 1}]'), ("b", "{broken"), ("c", '{"n": 3}')):
        (e.tools.root / f"{name}.json").write_text(text)
    by_hand(e, "read", [{"id": "take", "kind": "tool", "tool": "fs_open", "args": {"path": "*.json"}, "gives": "rows"},
                        {**code("rows", "file.read", "take", keep=["path"]), "on_error": "pass"},
                        {**code("made", "file.make", "rows", **{"as": "text", "text": "{{= $json.n.toFixed(1) }}", "keep": ["path"]}), "on_error": "pass"}])
    out = e.processes.run("read", "x")["result"]
    assert out["ok"], out["error"]
    states = e.runs.graph(out["run_id"])["states"]
    assert [(r["path"], r.get("n"), "error" in r) for r in json.loads(states["rows"]["output"])] == [("a.json", 1, False), ("b.json", None, True), ("c.json", 3, False)]
    assert [(r["path"], "file" in r and "error" not in r) for r in out["output"]] == [("a.json", True), ("b.json", False), ("c.json", True)]
    assert states["made"]["note"].startswith("1 of 3 rows failed: ")
