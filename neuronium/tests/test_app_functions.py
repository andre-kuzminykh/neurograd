"""What the apps do beyond one request (NG-1608): the rows of a table by the names of its columns, letters, files, databases.
Each works with a small double of the service here, written from the service's own documents: none was asked for real."""
from __future__ import annotations

import base64
import json
import re
from email import message_from_bytes, policy
from typing import Any

import pytest
from service import Sent, Service
from test_apps import service, use  # noqa: F401 - fixtures
from test_pictures import png

from neuronium.apps.google import _TABS, column
from neuronium.attached import keep, open_card
from neuronium.tools.base import ToolCtx, ToolError


def card(use: Any, data: bytes, name: str, kind: str = "") -> dict[str, Any]:  # noqa: F811
    return keep(ToolCtx(use.engine.tools.root), data, name, kind)


def content(use: Any, file: Any) -> bytes:  # noqa: F811
    return open_card(ToolCtx(use.engine.tools.root), file)


# -- tables of Google -------------------------------------------------------------------------------------------------------------------
class Sheets:
    """A document with sheets, as far as the steps ask it: cells by their addresses, rows added after the last one."""

    def __init__(self, service: Service, **sheets: list[list[Any]]) -> None:
        _TABS.clear()
        self.sheets, self.size = sheets, {name: [100, 26] for name in sheets}
        self.wrote: list[str] = []
        service.on("(GET|POST) /v4/spreadsheets/.*", self.answer)

    def at(self, where: str) -> tuple[str, int, int, int, int]:
        """``'Orders'!A2:C`` → the sheet, the first row and column, the last ones (from 0; -1: to the end)."""
        name, _, cells = where.rpartition("!") if "!" in where else (where, "", "")
        name = name.strip("'").replace("''", "'")
        m = re.fullmatch(r"([A-Z]*)(\d*)(?::([A-Z]*)(\d*))?", cells)
        assert m and name in self.sheets, where

        def col(s: str | None) -> int:
            return -1 if not s else sum((ord(c) - 64) * 26 ** i for i, c in enumerate(reversed(s))) - 1
        one = ":" not in cells
        r, c = int(m.group(2) or 1) - 1, max(0, col(m.group(1)))
        return name, r, c, (r if one and cells else int(m.group(4) or 0) - 1), (c if one and cells else col(m.group(3)))

    def put(self, where: str, values: list[list[Any]]) -> None:
        name, r, c, _, _ = self.at(where)
        self.wrote.append(where)
        grid, (high, wide) = self.sheets[name], self.size[name]
        for i, row in enumerate(values, r):
            if i >= high or c + len(row) > wide:
                raise ValueError(f"Range ({where}) exceeds grid limits. Max rows: {high}, max columns: {wide}")
            while len(grid) <= i:
                grid.append([])
            grid[i] += [""] * (c + len(row) - len(grid[i]))
            grid[i][c:c + len(row)] = row

    def answer(self, sent: Sent) -> Any:
        rest = sent.path.split("/v4/spreadsheets/", 1)[1]
        _, _, what = rest.partition("/values")
        if sent.method == "GET" and "/values/" not in rest:
            return {"sheets": [{"properties": {"title": n, "sheetId": 7 * i, "gridProperties": {"rowCount": self.size[n][0], "columnCount": self.size[n][1]}}}
                               for i, n in enumerate(self.sheets)]}
        if sent.method == "GET":
            name, r, c, r2, c2 = self.at(what[1:])
            rows = [row[c:None if c2 < 0 else c2 + 1] for row in self.sheets[name][r:None if r2 < 0 else r2 + 1]]
            while rows and not any(v != "" for v in rows[-1]):
                rows.pop()
            return {"range": what[1:], **({"values": rows} if rows else {})}
        if what == ":batchUpdate":
            try:
                for one in sent.json["data"]:
                    self.put(one["range"], one["values"])
            except ValueError as exc:
                return 400, {"error": {"code": 400, "message": str(exc)}}
            return {"totalUpdatedCells": 1}
        if what.endswith(":append"):
            name = self.at(what[1:-7])[0]
            grid = self.sheets[name]
            begin = next((i for i, v in enumerate(grid[-1]) if v != ""), 0) if grid else 0  # the service looks where a table stands
            self.size[name][0] += len(sent.json["values"])
            first, wide = len(grid) + 1, max(map(len, sent.json["values"]))
            self.put(f"'{name}'!{column(begin)}{first}", sent.json["values"])
            return {"updates": {"updatedRange": f"'{name}'!{column(begin)}{first}:{column(begin + wide - 1)}{len(grid)}"}}
        if what.endswith(":clear"):
            name, r, c, r2, c2 = self.at(what[1:-6])
            for row in self.sheets[name][r:None if r2 < 0 else r2 + 1]:
                row[c:None if c2 < 0 else c2 + 1] = [""] * len(row[c:None if c2 < 0 else c2 + 1])
            return {"clearedRange": what[1:-6]}
        for one in sent.json["requests"]:
            (do, said), = one.items()
            names = list(self.sheets)
            if do == "appendDimension":
                self.size[names[said["sheetId"] // 7]][0 if said["dimension"] == "ROWS" else 1] += said["length"]
            elif do == "deleteDimension":
                at = said["range"]
                grid = self.sheets[names[at["sheetId"] // 7]]
                for part in [grid] if at["dimension"] == "ROWS" else grid:
                    del part[at["startIndex"]:at["endIndex"]]
            elif do == "deleteSheet":
                self.sheets.pop(names[said["sheetId"] // 7])
        return {"replies": [{}]}


DOC = "https://docs.google.com/spreadsheets/d/T-1_x/edit#gid=0"


def test_rows_of_a_table_are_read_by_the_names_of_its_columns(use, service) -> None:  # noqa: F811
    Sheets(service, Orders=[["Name", "City", "", "Total"], ["Ann", "Oslo", "", 5], [], ["Bob", "Rome", "x", 7.5], ["Eve", "Oslo", "", 5, "aside"]], Other=[["a"], [1]])
    assert use("google_sheets", "read", document=DOC) == [
        {"row_number": 2, "Name": "Ann", "City": "Oslo", "Total": 5}, {"row_number": 4, "Name": "Bob", "City": "Rome", "column_C": "x", "Total": 7.5},
        {"row_number": 5, "Name": "Eve", "City": "Oslo", "Total": 5, "column_E": "aside"}]
    assert service.seen[-1].query == {"valueRenderOption": "UNFORMATTED_VALUE", "dateTimeRenderOption": "FORMATTED_STRING"}
    assert [r["Name"] for r in use("google_sheets", "read", document=DOC, where={"City": "Oslo", "Total": "5"})] == ["Ann", "Eve"]
    assert [r["Name"] for r in use("google_sheets", "read", document=DOC, where=[{"column": "City", "value": "Rome"}, {"column": "Name", "value": "Eve"}], any=True)] == ["Bob", "Eve"]
    assert [r["Name"] for r in use("google_sheets", "read", document=DOC, all=False, limit=2)] == ["Ann", "Bob"]
    assert use("google_sheets", "read", document=DOC, sheet="Other") == [{"row_number": 2, "a": 1}]
    assert use("google_sheets", "read", document=DOC, sheet="https://docs.google.com/spreadsheets/d/T-1_x/edit#gid=7") == [{"row_number": 2, "a": 1}]
    assert use("google_sheets", "read", document=DOC, range="A4:B5", header=1) == [{"row_number": 2, "Bob": "Eve", "Rome": "Oslo"}]
    with pytest.raises(ToolError, match="there is no column 'Town': there are 'Name', 'City', 'Total'"):
        use("google_sheets", "read", document=DOC, where={"Town": "Oslo"})
    with pytest.raises(ToolError, match="there is no sheet 'Bills' in the document: there are 'Orders', 'Other'"):
        use("google_sheets", "remove_sheet", document=DOC, sheet="Bills")


def test_rows_are_added_under_the_names_of_their_columns(use, service) -> None:  # noqa: F811
    doc = Sheets(service, Orders=[["Name", "City"], ["Ann", "Oslo"]], New=[])
    given = [{"City": "Rome", "Name": "Bob"}, {"Name": "Eve", "Total": 5, "Lines": [1, 2]}]
    assert use("google_sheets", "append", document=DOC, rows=given) == given
    assert doc.sheets["Orders"] == [["Name", "City", "Total", "Lines"], ["Ann", "Oslo"], ["Bob", "Rome", "", ""], ["Eve", "", 5, "[1, 2]"]]
    use("google_sheets", "append", document=DOC, sheet="New", rows={"a": 1, "b": None})
    assert doc.sheets["New"] == [["a", "b"], [1, ""]]
    use("google_sheets", "append", document=DOC, sheet="New", rows={"b": 2, "c": 3}, extra="skip")
    assert doc.sheets["New"][-1] == ["", 2] and doc.sheets["New"][0] == ["a", "b"]
    with pytest.raises(ToolError, match="there is no column 'c'"):
        use("google_sheets", "append", document=DOC, sheet="New", rows={"c": 3}, extra="refuse")
    assert use("google_sheets", "append", document=DOC, rows=[]) == []
    assert [s.query["valueInputOption"] for s in service.seen if s.path.endswith(":append")] == ["USER_ENTERED"] * 3


def test_a_row_below_one_that_begins_with_nothing_still_begins_in_the_first_column(use, service) -> None:  # noqa: F811
    """The service adds rows where it sees a table begin: below a last row with an empty first cell, that is one column on."""
    doc = Sheets(service, Orders=[["Name", "City"], ["", "Oslo"]])
    use("google_sheets", "append", document=DOC, rows={"Name": "Bob", "City": "Rome"})
    assert doc.sheets["Orders"][-1] == ["Bob", "Rome", ""]


def test_rows_are_changed_where_a_column_says_which_they_are(use, service) -> None:  # noqa: F811
    doc = Sheets(service, Orders=[["Id", "Name", "City", "Paid"], [1, "Ann", "Oslo", False], [2, "Bob", "Rome", False], [2, "Bob again", "Rome", False]])
    out = use("google_sheets", "update", document=DOC, by=["Id"], rows=[{"Id": "2", "Name": "Rob", "Paid": True}, {"Id": 9, "Name": "nobody"}])
    assert [r["row_number"] for r in out] == [3, None]
    assert doc.sheets["Orders"][2:] == [[2, "Rob", "Rome", True], [2, "Bob again", "Rome", False]]
    assert doc.wrote == ["'Orders'!B3", "'Orders'!D3"]  # and nothing that the row does not bring
    out = use("google_sheets", "upsert", document=DOC, by="Id", rows=[{"Id": 1, "City": "Bergen"}, {"Id": 9, "Name": "Eve", "Total": 3}])
    assert doc.sheets["Orders"][1] == [1, "Ann", "Bergen", False] and doc.sheets["Orders"][-1] == [9, "Eve", "", "", 3] and doc.sheets["Orders"][0][-1] == "Total"
    use("google_sheets", "update", document=DOC, rows={"row_number": 4, "Name": "Robert"})
    assert doc.sheets["Orders"][3][1] == "Robert"
    with pytest.raises(ToolError, match="a row does not say which one it changes: it has nothing in Id"):
        use("google_sheets", "update", document=DOC, by=["Id"], rows={"Name": "Eve"})
    with pytest.raises(ToolError, match="there is no column 'Code' to find the row by"):
        use("google_sheets", "update", document=DOC, by=["Code"], rows={"Code": 1})


def test_a_sheet_that_is_too_small_gets_more_columns_and_rows(use, service) -> None:  # noqa: F811
    doc = Sheets(service, Orders=[["a", "b"], [1, 2]])
    doc.size["Orders"] = [2, 2]
    use("google_sheets", "append", document=DOC, rows={"a": 3, "c": 4, "d": 5})
    assert doc.sheets["Orders"] == [["a", "b", "c", "d"], [1, 2], [3, "", 4, 5]] and doc.size["Orders"] == [3, 4]


def test_cells_are_emptied_and_rows_and_sheets_taken_out(use, service) -> None:  # noqa: F811
    doc = Sheets(service, Orders=[["a", "b", "c"], [1, 2, 3], [4, 5, 6], [7, 8, 9]], Old=[["x"]])
    use("google_sheets", "delete", document=DOC, start=3)
    assert doc.sheets["Orders"] == [["a", "b", "c"], [1, 2, 3], [7, 8, 9]]
    use("google_sheets", "delete", document=DOC, what="columns", start="B")
    assert doc.sheets["Orders"] == [["a", "c"], [1, 3], [7, 9]]
    use("google_sheets", "clear", document=DOC, keep_header=True)
    assert doc.sheets["Orders"] == [["a", "c"], ["", ""], ["", ""]]
    assert use("google_sheets", "remove_sheet", document=DOC, sheet="Old") == {"deleted": "Old"} and list(doc.sheets) == ["Orders"]
    assert [column(i) for i in (0, 25, 26, 51, 52, 701, 702)] == ["A", "Z", "AA", "AZ", "BA", "ZZ", "AAA"]


# -- letters of Google --------------------------------------------------------------------------------------------------------------------
def _letter(sent: Sent, *way: str) -> Any:
    said: Any = sent.json
    for k in way or ("raw",):
        said = said[k]
    return message_from_bytes(base64.urlsafe_b64decode(said), policy=policy.default)


def test_a_letter_goes_out_with_its_files_and_answers_the_one_it_is_an_answer_to(use, service) -> None:  # noqa: F811
    service.on("POST /gmail/v1/users/me/messages/send", {"id": "m2", "threadId": "t1", "labelIds": ["SENT"]}).on("GET /gmail/v1/users/me/profile", {"emailAddress": "shop@shop.example"})
    bill = card(use, b"%PDF-1", "счёт.pdf")
    use("gmail", "send", to="Ann <ann@post.example>, bob@post.example", subject="Счёт №7", text="Добрый день", html="<b>Добрый день</b>", files=bill, sender="Магазин")
    said = _letter(service.seen[-1])
    assert (said["To"], said["Subject"], said["From"]) == ("Ann <ann@post.example>, bob@post.example", "Счёт №7", "Магазин <shop@shop.example>")
    assert said.get_body(("plain",)).get_content().strip() == "Добрый день" and "<b>" in said.get_body(("html",)).get_content()
    (file,) = said.iter_attachments()
    assert (file.get_filename(), file.get_content_type(), file.get_content()) == ("счёт.pdf", "application/pdf", b"%PDF-1")

    def was(*headers: tuple[str, str]) -> dict[str, Any]:
        return {"id": "m1", "threadId": "t1", "payload": {"headers": [{"name": n, "value": v} for n, v in headers]}}
    service.on("GET /gmail/v1/users/me/messages/m1", was(("Message-ID", "<1@post>"), ("Subject", "Order"), ("From", "Ann <ann@post.example>"),
                                                         ("To", "shop@shop.example, bob@post.example"), ("Cc", "eve@post.example")))
    use("gmail", "reply", message="m1", text="Yes")
    said = _letter(service.seen[-1])
    assert (said["To"], said["Cc"], said["Subject"], said["In-Reply-To"], said["References"]) == ("Ann <ann@post.example>", None, "Re: Order", "<1@post>", "<1@post>")
    assert service.seen[-1].json["threadId"] == "t1"
    use("gmail", "reply", message="m1", text="Yes", everyone=True)
    said = _letter(service.seen[-1])
    assert "shop@shop.example" not in f"{said['To']} {said['Cc']}" and {"bob@post.example", "eve@post.example"} <= set(re.findall(r"[\w.]+@[\w.]+", f"{said['To']} {said['Cc']}"))
    service.on("GET /gmail/v1/users/me/threads/t1", {"id": "t1", "messages": [{"id": "m0"}, {"id": "m1"}]})
    use("gmail", "draft", thread="t1", text="Later")
    said = _letter(service.seen[-1], "message", "raw")
    assert service.seen[-1].line == "POST /gmail/v1/users/me/drafts" and (said["To"], said["Subject"]) == ("Ann <ann@post.example>", "Re: Order")
    with pytest.raises(ToolError, match="to is missing"):
        use("gmail", "send", text="Hi")


def test_letters_are_found_and_taken_in_short_or_whole(use, service) -> None:  # noqa: F811
    raw = (b"From: Ann <ann@post.example>\r\nTo: shop@shop.example\r\nSubject: =?utf-8?B?0KHRh9GR0YI=?=\r\nDate: Mon, 28 Dec 2026 10:00:00 +0300\r\n"
           b"Message-ID: <1@post>\r\nMIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=x\r\n\r\n--x\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n"
           b"See the bill\r\n--x\r\nContent-Type: application/pdf; name=bill.pdf\r\nContent-Disposition: attachment; filename=bill.pdf\r\n"
           b"Content-Transfer-Encoding: base64\r\n\r\nJVBERg==\r\n--x--\r\n")

    def letter(sent: Sent) -> Any:
        whole = {"id": sent.path.rpartition("/")[2], "threadId": "t1", "labelIds": ["INBOX", "Label_3"], "snippet": "See the bill", "sizeEstimate": 900}
        return {**whole, "raw": base64.urlsafe_b64encode(raw).decode().rstrip("=")} if sent.query["format"] == "raw" else \
            {**whole, "payload": {"mimeType": "multipart/mixed", "headers": [{"name": "Subject", "value": "Счёт"}, {"name": "From", "value": "Ann <ann@post.example>"}]}}
    service.on("GET /gmail/v1/users/me/messages/.*", letter).on("GET /gmail/v1/users/me/labels", {"labels": [{"id": "INBOX", "name": "INBOX"}, {"id": "Label_3", "name": "Bills"}]})
    service.on("GET /gmail/v1/users/me/messages", {"messages": [{"id": "m1"}, {"id": "m2"}], "nextPageToken": "p2"}, {"messages": [{"id": "m3"}]})
    got = use("gmail", "list", "Europe/Moscow", query="has:attachment", sender="ann@post.example", after="2026-12-28T00:00", unread=True, labels="INBOX", limit=3)
    asked = [s.query for s in service.seen if s.path.endswith("/messages")]
    assert asked[0] == {"q": "has:attachment from:(ann@post.example) after:1798405200 is:unread", "labelIds": "INBOX", "maxResults": "3"}
    assert asked[1]["pageToken"] == "p2" and asked[1]["maxResults"] == "1"
    assert [m["id"] for m in got] == ["m1", "m2", "m3"] and got[0]["Subject"] == "Счёт" and got[0]["labels"] == [{"id": "INBOX", "name": "INBOX"}, {"id": "Label_3", "name": "Bills"}]
    got = use("gmail", "get", message="m1", files="attachment_")
    assert (got["subject"], got["text"].strip(), got["threadId"], got["labelIds"]) == ("Счёт", "See the bill", "t1", ["INBOX", "Label_3"])
    assert got["from"]["value"][0]["address"] == "ann@post.example" and content(use, got["attachment_0"]) == b"%PDF" and got["attachment_0"]["name"] == "bill.pdf"
    assert "attachment_0" not in use("gmail", "get", message="m1")
    use("gmail", "label", message="m1", labels=["Label_3"])
    assert service.seen[-1].line == "POST /gmail/v1/users/me/messages/m1/modify" and service.seen[-1].json == {"addLabelIds": ["Label_3"]}


# -- files and documents of Google ------------------------------------------------------------------------------------------------------------
def test_a_file_goes_to_a_folder_of_the_drive_in_one_request_or_in_two(use, service, monkeypatch) -> None:  # noqa: F811
    service.on("POST /upload/drive/v3/files", {"id": "f1", "name": "bill.pdf"})
    bill = card(use, b"%PDF-1", "bill.pdf")
    assert use("google_drive", "upload", file=bill, folder="https://drive.google.com/drive/folders/F-9?usp=sharing")["id"] == "f1"
    sent = service.seen[-1]
    parts = message_from_bytes(b"Content-Type: " + sent.headers["content-type"].encode() + b"\r\n\r\n" + sent.body).get_payload()
    assert json.loads(parts[0].get_payload()) == {"name": "bill.pdf", "parents": ["F-9"]} and parts[1].get_payload(decode=True) == b"%PDF-1"
    assert sent.query["uploadType"] == "multipart" and parts[1].get_content_type() == "application/pdf"
    use("google_drive", "upload", text="a,b\n1,2", type="text/csv", name="Orders", convert=True)
    assert b'"mimeType": "application/vnd.google-apps.spreadsheet"' in service.seen[-1].body
    monkeypatch.setattr("neuronium.apps.google.SIZE_AT_ONCE", 3)
    service.on("PATCH /upload/drive/v3/files/f1", (200, None, {"Location": f"{service.url}/session/5"})).on("PUT /session/5", {"id": "f1"})
    assert use("google_drive", "upload", file=bill, target="https://drive.google.com/file/d/f1/view") == {"id": "f1"}
    begun, went = service.seen[-2:]
    assert (begun.query["uploadType"], begun.headers["x-upload-content-length"], begun.json) == ("resumable", "6", None if not begun.body else {})
    assert (went.body, went.headers["content-type"]) == (b"%PDF-1", "application/pdf")
    with pytest.raises(ToolError, match="there is no file to put there"):
        use("google_drive", "upload", name="x")


def test_a_file_of_the_drive_is_taken_and_a_document_is_saved_as_an_office_file(use, service) -> None:  # noqa: F811
    service.on("GET /drive/v3/files/f1", lambda s: b"%PDF-1" if s.query.get("alt") == "media" else {"id": "f1", "name": "bill.pdf", "mimeType": "application/pdf", "size": "6"})
    got = use("google_drive", "download", file="https://drive.google.com/open?id=f1")
    assert got["mimeType"] == "application/pdf" and got["data"]["name"] == "bill.pdf" and content(use, got["data"]) == b"%PDF-1"
    service.on("GET /drive/v3/files/d1", {"id": "d1", "name": "Contract", "mimeType": "application/vnd.google-apps.document"}).on("GET /drive/v3/files/d1/export", b"PK")
    assert use("google_drive", "download", file="d1", into="doc")["doc"]["name"] == "Contract.docx"
    assert use("google_drive", "download", file="d1", **{"as": "application/pdf"})["data"]["name"] == "Contract.pdf" and service.seen[-1].query == {"mimeType": "application/pdf"}
    service.on("GET /drive/v3/files/x", {"id": "x", "name": "Bills", "mimeType": "application/vnd.google-apps.folder"})
    with pytest.raises(ToolError, match="'Bills' is a folder"):
        use("google_drive", "download", file="x")


def test_files_of_the_drive_are_found_moved_and_shared(use, service) -> None:  # noqa: F811
    service.on("GET /drive/v3/files", {"files": [{"id": "f1"}]})
    use("google_drive", "list", query="Ann's \\ bill", folder="F9", what="files", asked="modifiedTime > '2026-01-01T00:00:00'")
    assert service.seen[-1].query["q"] == ("name contains 'Ann\\'s \\\\ bill' and 'F9' in parents and mimeType != 'application/vnd.google-apps.folder' and trashed = false"
                                           " and (modifiedTime > '2026-01-01T00:00:00')")
    service.on("GET /drive/v3/files/f1", {"parents": ["A", "B"]})
    use("google_drive", "move", file="f1", folder="C")
    assert service.seen[-1].line == "PATCH /drive/v3/files/f1" and {k: service.seen[-1].query[k] for k in ("addParents", "removeParents")} == {"addParents": "C", "removeParents": "A,B"}
    use("google_drive", "share", file="f1")
    assert service.seen[-1].json == {"role": "reader", "type": "anyone"} and "sendNotificationEmail" not in service.seen[-1].query
    use("google_drive", "share", file="f1", to="user", person="ann@post.example", role="writer")
    assert service.seen[-1].json == {"role": "writer", "type": "user", "emailAddress": "ann@post.example"} and service.seen[-1].query["sendNotificationEmail"] == "false"


def test_a_document_is_made_of_a_text_read_and_filled_in(use, service) -> None:  # noqa: F811
    service.on("POST /upload/drive/v3/files", {"id": "d1", "name": "Offer", "webViewLink": "https://docs.google.com/document/d/d1"}).on("POST /drive/v3/files", {"id": "d2", "name": "Empty"})
    got = use("google_docs", "make", title="Offer", text="# Offer\n\n- one", folder="F9")
    assert (got["documentId"], got["title"]) == ("d1", "Offer") and b"text/markdown; charset=UTF-8" in service.seen[-1].body and b"# Offer" in service.seen[-1].body
    assert use("google_docs", "make", title="Empty")["documentId"] == "d2"
    body = {"content": [{"paragraph": {"elements": [{"textRun": {"content": "Dear {{name}},\n"}}]}},
                        {"table": {"tableRows": [{"tableCells": [{"content": [{"paragraph": {"elements": [{"textRun": {"content": t}}]}}]} for t in ("a\n", "b\n")]}]}}]}
    service.on("GET /v1/documents/d1", {"documentId": "d1", "title": "Offer", "body": body})
    assert use("google_docs", "read", document="https://docs.google.com/document/d/d1/edit") == {"documentId": "d1", "title": "Offer", "content": "Dear {{name}},\na\tb\n"}
    use("google_docs", "fill", document="d1", values={"{{name}}": "Ann", "{{sum}}": 5})
    asked = service.seen[-1].json["requests"]
    assert [(r["replaceAllText"]["containsText"]["text"], r["replaceAllText"]["replaceText"]) for r in asked] == [("{{name}}", "Ann"), ("{{sum}}", "5")]
    use("google_docs", "append", document="d1", text="The end")
    assert service.seen[-1].json == {"requests": [{"insertText": {"endOfSegmentLocation": {}, "text": "The end"}}]}


def test_events_of_a_calendar(use, service) -> None:  # noqa: F811
    use("google_calendar", "make", start="2026-12-30", title="Holiday", people="ann@post.example, bob@post.example", tell="all", meet=True)
    sent = service.seen[-1]
    assert sent.query == {"sendUpdates": "all", "conferenceDataVersion": "1"} and sent.json["start"] == {"date": "2026-12-30"} and sent.json["end"] == {"date": "2026-12-31"}
    assert sent.json["attendees"] == [{"email": "ann@post.example"}, {"email": "bob@post.example"}] and "createRequest" in sent.json["conferenceData"]
    use("google_calendar", "change", event="e1", end="2026-12-30T12:00:00+03:00")
    assert service.seen[-1].line == "PATCH /calendars/primary/events/e1" and service.seen[-1].json == {"end": {"dateTime": "2026-12-30T12:00:00.000+03:00"}}
    service.on("POST /freeBusy", {"calendars": {"primary": {"busy": [{"start": "a", "end": "b"}]}}})
    assert use("google_calendar", "free", **{"from": "2026-12-30T10:00Z", "to": "2026-12-30T11:00Z"}) == {"calendar": "primary", "available": False, "busy": [{"start": "a", "end": "b"}]}
    assert use("google_calendar", "remove", event="e1") == {"id": "e1", "deleted": True}
    assert png(2, 2)  # (the picture's helper is used by the tests below)


# -- Notion --------------------------------------------------------------------------------------------------------------------------------
T1, P1 = "1f0a6b2c4d5e4f60a1b2c3d4e5f60718", "2a0a6b2c4d5e4f60a1b2c3d4e5f60718"
COLUMNS = {"Name": "title", "Status": "status", "Tags": "multi_select", "Sum": "number", "When": "date", "Done": "checkbox", "Site": "url", "About": "rich_text", "Made": "created_time",
           "Orders": "relation", "Total": "formula"}


def _page(**values: Any) -> dict[str, Any]:
    return {"object": "page", "id": P1, "url": f"https://www.notion.so/Ann-{P1}", "properties": {n: {"type": COLUMNS[n], COLUMNS[n]: v} for n, v in values.items()}}


def test_a_row_of_notion_is_written_and_read_by_the_names_of_its_columns(use, service) -> None:  # noqa: F811
    service.on(f"GET /databases/{T1}", {"properties": {n: {"type": k} for n, k in COLUMNS.items()}})
    service.on("POST /pages", _page(Name=[{"plain_text": "Ann"}], Status={"name": "New"}, Tags=[{"name": "a"}, {"name": "b"}], Sum=5, When={"start": "2026-12-28", "end": None}, Done=True,
                                    About=[{"plain_text": "one "}, {"plain_text": "two"}], Orders=[{"id": "o1"}], Total={"type": "number", "number": 7}))
    got = use("notion", "add", table=f"https://www.notion.so/shop/Orders-{T1}?v=99999999999999999999999999999999", icon="🧾", text="# Order\nTwo **loaves**",
              row={"Name": "Ann", "status": "New", "Tags": "a, b", "Sum": "5,5", "When": "2026-12-28/2026-12-30", "Done": "true", "Site": "", "Orders": [f"https://notion.so/{P1}"]})
    sent = service.seen[-1].json
    assert sent["parent"] == {"database_id": T1} and sent["icon"] == {"type": "emoji", "emoji": "🧾"} and service.seen[-1].headers["notion-version"]
    assert sent["properties"] == {"Name": {"title": [{"type": "text", "text": {"content": "Ann"}}]}, "Status": {"status": {"name": "New"}}, "Tags": {"multi_select": [{"name": "a"}, {"name": "b"}]},
                                  "Sum": {"number": 5.5}, "When": {"date": {"start": "2026-12-28", "end": "2026-12-30"}}, "Done": {"checkbox": True}, "Site": {"url": None},
                                  "Orders": {"relation": [{"id": P1}]}}
    assert [b["type"] for b in sent["children"]] == ["heading_1", "paragraph"] and sent["children"][1]["paragraph"]["rich_text"][1]["annotations"] == {"bold": True}
    assert got == {"id": P1, "name": "Ann", "url": f"https://www.notion.so/Ann-{P1}", "Name": "Ann", "Status": "New", "Tags": ["a", "b"], "Sum": 5, "When": "2026-12-28", "Done": True,
                   "About": "one two", "Orders": ["o1"], "Total": 7}
    with pytest.raises(ToolError, match="there is no column 'City': there are 'Name', 'Status'"):
        use("notion", "add", table=T1, row={"City": "Oslo"})
    with pytest.raises(ToolError, match=r"Total is counted by Notion itself \(formula\)"):
        use("notion", "add", table=T1, row={"Total": 5})
    with pytest.raises(ToolError, match="is no page and no table of Notion: copy its address"):
        use("notion", "add", table="Orders", row={})


def test_rows_of_notion_are_found_page_after_page(use, service) -> None:  # noqa: F811
    service.on(f"GET /databases/{T1}", {"properties": {n: {"type": k} for n, k in COLUMNS.items()}})
    service.on(f"POST /databases/{T1}/query", {"results": [_page(Name=[], Sum=1)], "has_more": True, "next_cursor": "c2"}, {"results": [_page(Name=[], Sum=2)], "has_more": False})
    where = [{"column": "Status", "value": "New"}, {"column": "Sum", "is": ">", "value": "3"}, {"column": "When", "is": ">=", "value": "2026-12-01"}, {"column": "Done", "is": "isTrue"},
             {"column": "Tags", "value": "a"}, {"column": "Site", "is": "filled"}]
    assert [r["Sum"] for r in use("notion", "find", table=T1, where=where, order="created_time", down=True, all=True)] == [1, 2]
    first, second = [s.json for s in service.seen[-2:]]
    assert first["filter"] == {"and": [{"property": "Status", "status": {"equals": "New"}}, {"property": "Sum", "number": {"greater_than": 3}}, {"property": "When", "date": {"on_or_after": "2026-12-01"}},
                                       {"property": "Done", "checkbox": {"equals": True}}, {"property": "Tags", "multi_select": {"contains": "a"}}, {"property": "Site", "url": {"is_not_empty": True}}]}
    assert first["sorts"] == [{"timestamp": "created_time", "direction": "descending"}] and second["start_cursor"] == "c2"
    service.on(f"POST /databases/{T1}/query", {"results": [_page(Name=[{"plain_text": "Ann"}], Status=None)], "has_more": False})
    assert use("notion", "find", table=T1, style="property")[0] == {"id": P1, "name": "Ann", "url": f"https://www.notion.so/Ann-{P1}", "property_name": "Ann", "property_status": None}
    service.on(f"GET /pages/{P1}", _page(Name=[], Status=None)).on(f"PATCH /pages/{P1}", _page(Status={"name": "Paid"}))
    assert use("notion", "change", page=P1, row={"Status": "Paid"})["Status"] == "Paid" and service.seen[-1].json == {"properties": {"Status": {"status": {"name": "Paid"}}}}


def test_the_text_of_a_page_goes_there_and_back_as_markdown(use, service) -> None:  # noqa: F811
    text = "# Head\n\nPlain **bold** and *slanted*, `code`, [a link](https://a.example/x)\n\n- one\n- two\n1. first\n2. second\n- [x] done\n- [ ] not yet\n> said\n\n```python\nx = 1\n```\n\n---"
    service.on(f"PATCH /blocks/{P1}/children", {}).on(f"GET /pages/{P1}", _page(Name=[{"plain_text": "Ann"}]))
    assert use("notion", "write", page=P1, text=text)["blocks"] == 11
    made = service.seen[-1].json["children"]
    for b in made:  # as the service gives them back
        for p in b[b["type"]].get("rich_text") or []:
            p["plain_text"] = p["text"]["content"]
    service.on(f"GET /blocks/{P1}/children", {"results": made, "has_more": False})
    assert use("notion", "page", page=P1)["text"] == text
    inner = [{"type": "paragraph", "id": "b1", "has_children": True, "paragraph": {"rich_text": [{"plain_text": "over"}]}}]
    service.on(f"GET /blocks/{P1}/children", {"results": inner}).on("GET /blocks/b1/children", {"results": [{"type": "paragraph", "id": "b2", "paragraph": {"rich_text": [{"plain_text": "under"}]}}]})
    assert "over" in use("notion", "page", page=P1)["text"] and "under" in use("notion", "page", page=P1)["text"]
    use("notion", "write", page=P1, text="\n".join(["line"] * 150))
    assert [len(s.json["children"]) for s in service.seen[-2:]] == [100, 50]


# -- messages --------------------------------------------------------------------------------------------------------------------------------
def test_a_message_of_telegram_of_any_length_with_buttons(use, service) -> None:  # noqa: F811
    service.on("POST /sendMessage", {"ok": True, "result": {"message_id": 5}})
    use("telegram", "send", chat=-100500, text="**Order** <7>", buttons=[["Yes", "No"], [{"text": "Open", "url": "https://a.example"}]], topic=3, silent=True, no_preview=True, answers="12")
    said = service.seen[-1].json
    assert said["text"] == "<b>Order</b> &lt;7&gt;" and (said["chat_id"], said["parse_mode"], said["message_thread_id"], said["disable_notification"]) == ("-100500", "HTML", "3", True)
    assert said["reply_markup"] == {"inline_keyboard": [[{"text": "Yes", "callback_data": "Yes"}, {"text": "No", "callback_data": "No"}], [{"text": "Open", "url": "https://a.example"}]]}
    assert said["reply_parameters"] == {"message_id": 12} and said["link_preview_options"] == {"is_disabled": True}
    service.seen.clear()
    use("telegram", "send", chat=1, text="word " * 2000, look="plain", buttons=["Ok"])
    sent = [s.json for s in service.seen]
    assert len(sent) == 3 and all(len(s["text"]) <= 4096 and "parse_mode" not in s for s in sent) and ["reply_markup" in s for s in sent] == [False, False, True]
    service.on("POST /sendMessage", (400, {"ok": False, "description": "Bad Request: can't parse entities: Unclosed"}), {"ok": True, "result": {"message_id": 6}})
    assert use("telegram", "send", chat=1, text="<b>half", look="telegram_html")["result"]["message_id"] == 6 and "parse_mode" not in service.seen[-1].json
    service.on("POST /sendMessage", (403, {"ok": False, "description": "Forbidden: bot was blocked by the user"}))
    with pytest.raises(ToolError, match="bot was blocked by the user"):
        use("telegram", "send", chat=1, text="Hi")


def test_files_go_to_telegram_and_come_from_it(use, service) -> None:  # noqa: F811
    service.on("POST /send.*", {"ok": True, "result": {}}).on("POST /getFile", {"ok": True, "result": {"file_id": "F1", "file_path": "photos/file 1.jpg"}})
    use("telegram", "file", chat=1, file=card(use, png(4, 4), "pic.png"), text="*look*", buttons=["Ok"])
    sent = service.seen[-1]
    assert sent.path == "/sendPhoto" and sent.parts["photo"][:2] == ("pic.png", "image/png") and sent.parts["chat_id"] == "1" and sent.parts["caption"] == "<i>look</i>"
    assert json.loads(sent.parts["reply_markup"])["inline_keyboard"] == [[{"text": "Ok", "callback_data": "Ok"}]]
    use("telegram", "file", chat=1, file=card(use, b"%PDF", "bill.pdf"), name="Счёт.pdf")
    assert service.seen[-1].path == "/sendDocument" and service.seen[-1].parts["document"][0] == "Счёт.pdf"
    use("telegram", "file", chat=1, file="AgACAgI", kind="voice")
    assert service.seen[-1].line == "POST /sendVoice" and service.seen[-1].json == {"chat_id": "1", "voice": "AgACAgI"}
    with pytest.raises(ToolError, match="is to be a file that the row carries, an address, or the number"):
        use("telegram", "file", chat=1, file={"id": 5})


def test_a_file_that_was_sent_to_a_bot_is_taken_from_its_other_address(use, service) -> None:  # noqa: F811
    use.connections["telegram"] = {**use.signed("telegram"), "base": f"{service.url}/bot77:secret-token"}
    service.on("POST /bot77:secret-token/getFile", {"ok": True, "result": {"file_id": "F1", "file_path": "photos/file 1.jpg"}}).on("GET /file/bot77:secret-token/photos/file 1.jpg", b"JPG")
    got = use("telegram", "get", file="F1", name="order.jpg")
    assert got["data"]["name"] == "order.jpg" and content(use, got["data"]) == b"JPG" and got["result"]["file_id"] == "F1"
    assert "data" not in use("telegram", "get", file="F1", only_about=True)
    service.on("POST /bot77:secret-token/getFile", {"ok": True, "result": {"file_id": "F1"}})
    with pytest.raises(ToolError, match="files of 20 MB at most"):
        use("telegram", "get", file="F1")


def test_a_file_goes_to_a_channel_of_slack_in_three_requests(use, service) -> None:  # noqa: F811
    service.on("POST /files.getUploadURLExternal", {"ok": True, "upload_url": f"{service.url}/upload/1", "file_id": "F1"}).on("POST /upload/1", b"OK")
    service.on("POST /files.completeUploadExternal", {"ok": True, "files": [{"id": "F1"}]})
    use("slack", "upload", file=card(use, b"%PDF", "bill.pdf"), channel="C1", comment="The bill", thread="1.2")
    place, went, told = service.seen[-3:]
    assert place.form == {"filename": "bill.pdf", "length": "4"} and went.body == b"%PDF"
    assert told.json == {"files": [{"id": "F1", "title": "bill.pdf"}], "channel_id": "C1", "initial_comment": "The bill", "thread_ts": "1.2"}
    with pytest.raises(ToolError, match="there is no file to send"):
        use("slack", "upload", channel="C1")


def test_a_message_of_discord_with_files_and_in_pieces(use, service) -> None:  # noqa: F811
    service.on("POST /channels/7/messages", {"id": "m1"})
    use("discord", "send", channel="7", text="a\n" * 1500, files=[card(use, b"1", "a.txt"), card(use, b"2", "b.txt")], embeds=[{"title": "Order"}])
    first, second = service.seen[-2:]
    assert len(first.json["content"]) <= 2000 and "embeds" not in first.json and json.loads(second.parts["payload_json"])["embeds"] == [{"title": "Order"}]
    assert second.parts["files[0]"] == ("a.txt", "text/plain", b"1") and second.parts["files[1]"][0] == "b.txt"
    use.connections["hook"] = {"app": "discord_webhook", "base": f"{service.url}/api/webhooks/1/abcdef", "values": {f: "x" for f in use.engine.connections.apps["discord_webhook"].values}}
    service.on("POST /api/webhooks/1/abcdef", {"id": "m2"})
    use("discord_webhook", "send", text="Hi")
    assert (service.seen[-1].path, service.seen[-1].query, service.seen[-1].json) == ("/api/webhooks/1/abcdef", {"wait": "true"}, {"content": "Hi"})
    with pytest.raises(ToolError, match="the message is empty"):
        use("discord", "send", channel="7", text=" ")


def test_whatsapp_sends_a_text_a_template_and_a_file(use, service) -> None:  # noqa: F811
    use("whatsapp", "send", **{"from": "555", "to": "+7 (900) 123-45-67", "text": "Hi"})
    assert service.seen[-1].path == "/555/messages" and service.seen[-1].json["to"] == "79001234567" and service.seen[-1].json["text"]["body"] == "Hi"
    service.on("POST /555/media", {"id": "M1"})
    use("whatsapp", "file", **{"from": "555", "to": "79001234567", "file": card(use, b"%PDF", "bill.pdf"), "text": "The bill"})
    up, sent = service.seen[-2:]
    assert up.parts["messaging_product"] == "whatsapp" and up.parts["file"] == ("bill.pdf", "application/pdf", b"%PDF")
    assert sent.json["document"] == {"id": "M1", "caption": "The bill", "filename": "bill.pdf"}
    use("whatsapp", "file", **{"from": "555", "to": "79001234567", "file": "https://a.example/x.png", "kind": "image"})
    assert service.seen[-1].json["image"] == {"link": "https://a.example/x.png"}
    service.on("GET /M9", {"id": "M9", "url": f"{service.url}/media/9", "mime_type": "audio/ogg"}).on("GET /media/9", b"OGG")
    assert content(use, use("whatsapp", "get", file="M9")["data"]) == b"OGG"


def test_a_post_of_linkedin_has_its_picture(use, service) -> None:  # noqa: F811
    service.on("POST /images", {"value": {"uploadUrl": f"{service.url}/put/1", "image": "urn:li:image:I1"}}).on("PUT /put/1", (201, None)).on("POST /posts", (201, None, {"x-restli-id": "urn:li:share:9"}))
    got = use("linkedin", "post", text="We (really) sell #bread", person="abc", picture=card(use, png(4, 4), "p.png"), title="Bread")
    begun, went, sent = service.seen[-3:]
    assert begun.query == {"action": "initializeUpload"} and begun.json == {"initializeUploadRequest": {"owner": "urn:li:person:abc"}} and went.body == png(4, 4)
    assert sent.json["commentary"] == "We \\(really\\) sell #bread" and sent.json["content"] == {"media": {"id": "urn:li:image:I1", "title": "Bread"}} and sent.json["author"] == "urn:li:person:abc"
    assert got["urn"] == "urn:li:share:9" and got["url"].endswith("urn:li:share:9/")
    use("linkedin", "post", text="Read", company="42", link="https://a.example/x", about="An article")
    assert service.seen[-1].json["author"] == "urn:li:organization:42" and service.seen[-1].json["content"] == {"article": {"source": "https://a.example/x", "title": "https://a.example/x", "description": "An article"}}


# -- files of other services ------------------------------------------------------------------------------------------------------------------
def test_a_file_of_a_repository_is_read_written_and_removed(use, service) -> None:  # noqa: F811
    there = "/repos/me/shop/contents/docs/a b.md"
    service.on(f"GET {there}", {"name": "a b.md", "path": "docs/a b.md", "sha": "S1", "size": 6, "content": base64.b64encode("Привет".encode()).decode()})
    got = use("github", "read", repository="https://github.com/me/shop", path="docs/a b.md")
    assert got["text"] == "Привет" and got["sha"] == "S1"
    assert content(use, use("github", "read", repository="me/shop", path="/docs/a b.md", as_text=False)["data"]) == "Привет".encode()
    use("github", "write", repository="me/shop", path="docs/a b.md", text="New", message="Say it anew", branch="next")
    assert service.seen[-1].line == f"PUT {there}" and service.seen[-1].json == {"message": "Say it anew", "content": base64.b64encode(b"New").decode(), "branch": "next", "sha": "S1"}
    with pytest.raises(ToolError, match="docs/a b.md is there already"):
        use("github", "write", repository="me/shop", path="docs/a b.md", text="New", only_new=True)
    use("github", "remove", repository="me/shop", path="docs/a b.md")
    assert service.seen[-1].line == f"DELETE {there}" and service.seen[-1].json["sha"] == "S1"
    service.on("GET /repos/me/shop/contents/new.md", (404, {"message": "Not Found"}))
    use("github", "write", repository="me/shop", path="new.md", file=card(use, b"\x00\x01", "x.bin"))
    assert service.seen[-1].json == {"message": "Write new.md", "content": "AAE="}
    service.on("GET /repos/me/shop/contents/docs", [{"name": "a.md"}])
    with pytest.raises(ToolError, match="docs is a folder with a.md: name one file"):
        use("github", "read", repository="me/shop", path="docs")


def test_a_program_of_apify_is_started_waited_for_and_gives_what_it_found(use, service) -> None:  # noqa: F811
    service.on("POST /v2/acts/apify~web-scraper/runs", (201, {"data": {"id": "R1", "status": "RUNNING", "defaultDatasetId": "D1"}}))
    service.on("GET /v2/actor-runs/R1", {"data": {"id": "R1", "status": "RUNNING"}}, {"data": {"id": "R1", "status": "SUCCEEDED", "defaultDatasetId": "D1"}}).on("GET /v2/datasets/D1/items", [{"url": "a"}])
    assert use("apify", "run", actor="apify/web-scraper", input={"startUrls": [{"url": "https://a.example"}]}, memory=1024, all=True) == [{"url": "a"}]
    begun = next(s for s in service.seen if s.method == "POST" and s.path.startswith("/v2"))
    assert begun.query == {"memory": "1024", "waitForFinish": "50"} and begun.json == {"startUrls": [{"url": "https://a.example"}]} and service.seen[-1].query == {"clean": "true"}
    service.on("GET /v2/actor-runs/R1", {"data": {"id": "R1", "status": "FAILED", "statusMessage": "no memory"}})
    with pytest.raises(ToolError, match="the program ended with FAILED: no memory"):
        use("apify", "run", actor="apify/web-scraper")
    assert use("apify", "run", actor="apify/web-scraper", go_on=True)["id"] == "R1"


def test_letters_and_files_of_microsoft(use, service) -> None:  # noqa: F811
    service.on("POST /me/sendMail", (202, None)).on("POST /me/messages", {"id": "d1"})
    got = use("outlook", "send", to="Ann <ann@post.example>, bob@post.example", subject="Bill", text="See it", files=card(use, b"%PDF", "bill.pdf"))
    said = service.seen[-1].json["message"]
    assert [r["emailAddress"]["address"] for r in said["toRecipients"]] == ["Ann <ann@post.example>", "bob@post.example"] or \
        [r["emailAddress"]["address"] for r in said["toRecipients"]] == ["ann@post.example", "bob@post.example"]
    assert said["body"] == {"contentType": "Text", "content": "See it"} and said["attachments"][0]["contentBytes"] == base64.b64encode(b"%PDF").decode() and got["sent"] is True
    assert use("outlook", "draft", to="ann@post.example", html="<b>x</b>") == {"id": "d1"}
    service.on("GET /me/messages/m1/attachments", {"value": [{"name": "a.txt", "contentType": "text/plain", "contentBytes": base64.b64encode(b"1").decode()}, {"name": "a letter"}]})
    got = use("outlook", "files", message="m1")
    assert got["count"] == 1 and content(use, got["attachment_0"]) == b"1"


def test_news_of_a_feed_whatever_its_form() -> None:
    from neuronium.apps.others import entries
    rss = b"""<?xml version="1.0"?><rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/" xmlns:dc="http://purl.org/dc/elements/1.1/"><channel><title>News</title>
      <item><title>Bread &amp; salt</title><link>https://a.example/1</link><pubDate>Mon, 28 Dec 2026 10:00:00 GMT</pubDate><dc:creator>Ann</dc:creator><guid>g1</guid><category>food</category><category>city</category>
      <description>&lt;p&gt;Short &lt;b&gt;words&lt;/b&gt;&lt;/p&gt;</description><content:encoded><![CDATA[<p>Whole</p>]]></content:encoded></item></channel></rss>"""
    (one,) = entries(rss)
    assert (one["title"], one["link"], one["isoDate"], one["creator"], one["guid"], one["categories"]) == ("Bread & salt", "https://a.example/1", "2026-12-28T10:00:00.000Z", "Ann", "g1", ["food", "city"])
    assert one["content"] == "<p>Short <b>words</b></p>" and one["contentSnippet"] == "Short words" and (one["content:encoded"], one["content:encodedSnippet"]) == ("<p>Whole</p>", "Whole")
    atom = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>One</title><link rel="self" href="https://a.example/x"/><link href="https://a.example/2"/><id>i1</id><updated>2026-12-28T10:00:00Z</updated>
      <author><name>Bob</name></author><summary>Words</summary></entry></feed>"""
    (one,) = entries(atom)
    assert (one["title"], one["link"], one["id"]) == ("One", "https://a.example/2", "i1") and one["isoDate"].startswith("2026-12-28T10:00:00")
    for raw, why in ((b"<html><body>no feed</body></html>", "it is a page"), (b"<!doctype html><html><p>no feed<br></html>", "it is a page"), (b"<list/>", "it begins with <list>"),
                     (b'<!DOCTYPE x [<!ENTITY a "a">]><rss/>', "declares entities of its own")):
        with pytest.raises(ToolError, match=why):
            entries(raw)
    rdf = b"""<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns="http://purl.org/rss/1.0/"><item><title>Old</title><link>https://a.example/3</link></item></rdf:RDF>"""
    assert entries(rdf) == [{"title": "Old", "link": "https://a.example/3"}]
