"""A mailbox of any provider: a letter goes by SMTP, a folder is read by IMAP (NG-1608). Both servers are doubles of the test."""
from __future__ import annotations

import base64
import re
import socketserver
import threading
from email import message_from_bytes, policy
from typing import Any, Iterator

import pytest
from test_app_functions import card, content
from test_apps import service, use  # noqa: F401 - fixtures

from neuronium.tools.base import ToolError, Unsure

LETTER = """From: =?utf-8?b?0JDQvdC90LA=?= <ann@post.example>
To: Shop <shop@post.example>
Subject: =?utf-8?b?0JfQsNC60LDQtw==?= 7
Message-ID: <m7@post.example>
Date: Mon, 28 Dec 2026 13:00:00 +0300
MIME-Version: 1.0
Content-Type: multipart/mixed; boundary=b1

--b1
Content-Type: text/plain; charset=utf-8

Two loaves

--b1
Content-Type: application/pdf; name="bill.pdf"
Content-Disposition: attachment; filename="bill.pdf"
Content-Transfer-Encoding: base64

JVBERg==
--b1--
""".replace("\n", "\r\n").encode()


class _Post(socketserver.StreamRequestHandler):
    """Takes letters: ``refuses`` is whom it does not know, ``silent`` a server that dies in the middle of one."""

    def say(self, line: str) -> None:
        self.wfile.write(line.encode() + b"\r\n")

    def handle(self) -> None:
        box = self.server.box  # type: ignore[attr-defined]
        self.say("220 here")
        while line := self.rfile.readline().decode().strip():
            word = line.split(" ")[0].upper()
            box.said.append(line)
            if word == "EHLO":
                self.say("250-here" if box.takes else "250 here")
                if box.takes:
                    self.say("250 AUTH PLAIN")
            elif word == "AUTH":
                self.say("235 ok" if base64.b64decode(line.split(" ")[2]) == b"\0shop@post.example\0pw-secret" else "535 5.7.8 wrong password")
            elif word == "RCPT" and any(who in line for who in box.refuses):
                self.say("550 no such person")
            elif word == "DATA":
                self.say("354 go on")
                raw = b""
                while (part := self.rfile.readline()) not in (b".\r\n", b""):
                    raw += part[1:] if part.startswith(b".") else part
                if box.silent:
                    return
                box.letters.append(raw)
                self.say("250 taken")
            elif word == "QUIT":
                return self.say("221 bye")
            else:
                self.say("250 ok")


class _Kept(socketserver.StreamRequestHandler):
    """A mailbox to read: what the steps ask, answered as a server writes it."""

    def say(self, *lines: Any) -> None:
        for line in lines:
            self.wfile.write((line if isinstance(line, bytes) else line.encode()) + b"\r\n")

    def handle(self) -> None:
        box = self.server.box  # type: ignore[attr-defined]
        self.say("* OK here")
        while line := self.rfile.readline().strip():
            mark, _, rest = line.decode().partition(" ")
            word, _, more = rest.partition(" ")
            if word == "UID":
                word, _, more = more.partition(" ")
            if word != "CAPABILITY":
                box.asked.append(rest)
            if word == "CAPABILITY":
                self.say(f"* CAPABILITY IMAP4rev1{' MOVE' if box.moves else ''}")
            elif word == "LOGIN" and "pw-secret" not in more:
                self.say(f"{mark} NO wrong password")
                continue
            elif word in ("SELECT", "EXAMINE"):
                self.say(f"* {len(box.kept)} EXISTS")
            elif word == "SEARCH":
                self.say("* SEARCH " + " ".join(str(u) for u, k in sorted(box.kept.items()) if ("UNSEEN" not in more or not k["seen"])))
            elif word == "FETCH":
                uid = int(more.split(" ")[0])
                raw = box.kept[uid]["raw"]
                flags = "\\Seen" if box.kept[uid]["seen"] else ""
                self.say(f"* 1 FETCH (UID {uid} FLAGS ({flags}) BODY[] {{{len(raw)}}}")
                self.wfile.write(raw)
                self.say(")")
            elif word == "STORE" and "\\Seen" in more:
                box.kept[int(more.split(" ")[0])]["seen"] = "+FLAGS" in more
            elif word == "LIST":
                self.say('* LIST (\\HasNoChildren) "/" "INBOX"', '* LIST (\\HasNoChildren) "/" "&BBcEMAQ6BDAENwRL-/A &- B"')
            self.say(f"{mark} OK done")
            if word == "LOGOUT":
                return


class Box:
    def __init__(self) -> None:
        self.letters: list[bytes] = []
        self.said: list[str] = []
        self.refuses: set[str] = set()
        self.silent, self.takes, self.moves = False, True, True
        self.asked: list[str] = []
        self.kept: dict[int, dict[str, Any]] = {5: {"raw": LETTER, "seen": True}, 7: {"raw": LETTER.replace(b" 7\r\n", b" 8\r\n"), "seen": False}}
        self.servers = []
        for handler in (_Post, _Kept):
            s = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
            s.daemon_threads, s.box = True, self  # type: ignore[attr-defined]
            threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
            self.servers.append(s)

    @property
    def last(self) -> Any:
        return message_from_bytes(self.letters[-1], policy=policy.default)


@pytest.fixture
def box(use) -> Iterator[Box]:  # noqa: F811
    made = Box()
    send, read = (str(s.server_address[1]) for s in made.servers)
    use.connections["mail"] = {"app": "mail", "values": {"user": "shop@post.example", "password": "pw-secret", "host": "127.0.0.1", "port": send, "imap": "127.0.0.1", "imap_port": read,
                                                         "security": "none"}}
    yield made
    for s in made.servers:
        s.shutdown()
        s.server_close()


def test_a_letter_with_files_goes_to_everyone_it_names(use, box) -> None:  # noqa: F811
    got = use("mail", "send", to=["Анна <ann@post.example>", "bob@post.example"], cc="c@post.example", bcc="boss@post.example", subject="Счёт 7", text="Вот счёт", html="<b>Вот</b>", sender="Лавка",
              files=card(use, b"%PDF", "счёт.pdf"), reply_to="answers@post.example")
    letter = box.last
    assert letter["Subject"] == "Счёт 7" and letter["From"] == "Лавка <shop@post.example>" and letter["To"] == "Анна <ann@post.example>, bob@post.example" and letter["Reply-To"] == "answers@post.example"
    assert letter["Bcc"] is None and got["accepted"] == ["ann@post.example", "bob@post.example", "c@post.example", "boss@post.example"] and got["messageId"] == letter["Message-ID"]
    assert sum(line.startswith("rcpt") for line in map(str.lower, box.said)) == 4  # the hidden one too
    assert letter.get_body(("plain",)).get_content().strip() == "Вот счёт" and letter.get_body(("html",)).get_content().strip() == "<b>Вот</b>"
    (file,) = letter.iter_attachments()
    assert file.get_filename() == "счёт.pdf" and file.get_content() == b"%PDF"


def test_what_becomes_of_a_letter_is_told(use, box) -> None:  # noqa: F811
    box.refuses = {"gone@"}
    assert use("mail", "send", to="ann@post.example, gone@post.example", text="Hi")["rejected"] == ["gone@post.example"]
    with pytest.raises(ToolError, match="did not take the letter: gone@post.example: 550 no such person"):
        use("mail", "send", to="gone@post.example", text="Hi")
    with pytest.raises(ToolError, match="the letter does not say to whom it goes"):
        use("mail", "send", to=" , ", text="Hi")
    box.silent = True  # the letter went, the answer did not come
    with pytest.raises(Unsure, match="Whether it was sent is not known"):
        use("mail", "send", to="ann@post.example", text="Hi")
    use.connections["mail"]["values"]["password"] = "another"
    with pytest.raises(ToolError, match="does not take the password") as told:
        use("mail", "send", to="ann@post.example", text="Hi")
    assert "another" not in str(told.value)
    use.connections["mail"]["values"]["security"] = "starttls"  # and nothing goes over an open line that nobody allowed
    with pytest.raises(ToolError, match="offers no protected line"):
        use("mail", "send", to="ann@post.example", text="Hi")


def test_letters_are_read_marked_and_moved(use, box) -> None:  # noqa: F811
    new, old = use("mail", "list", files="attachment_")
    assert (new["uid"], new["subject"], new["seen"], old["uid"], old["seen"]) == (7, "Заказ 8", False, 5, True)
    assert new["from"] == {"value": [{"address": "ann@post.example", "name": "Анна"}], "text": '"Анна" <ann@post.example>', "html": "<span>Анна &lt;ann@post.example&gt;</span>"}
    assert new["text"].strip() == "Two loaves" and new["date"] == "2026-12-28T10:00:00.000Z" and new["messageId"] == "<m7@post.example>"
    assert content(use, new["attachment_0"]) == b"%PDF" and new["attachments"] == [{"filename": "bill.pdf", "contentType": "application/pdf", "size": 4}]
    assert any(a.startswith("EXAMINE") for a in box.asked)  # to look changes nothing
    use("mail", "list", folder="Заказы/A & B", unread=True, **{"from": "ann@", "subject": 'о "деле"', "after": "2026-12-01", "above": 5, "limit": 1, "mark": True})
    assert 'SELECT "&BBcEMAQ6BDAENwRL-/A &- B"' in box.asked
    assert next(a for a in box.asked if a.startswith("UID SEARCH CHARSET")) == 'UID SEARCH CHARSET UTF-8 UNSEEN FROM "ann@" SUBJECT "о \\"деле\\"" SINCE 01-Dec-2026 UID 6:*'
    assert box.kept[7]["seen"] is True and use("mail", "list", unread=True) == []
    use("mail", "mark", letter=7, **{"as": "unread"})
    assert box.kept[7]["seen"] is False
    use("mail", "move", letter=[5, 7], into_folder="Архив")
    assert box.asked[-2] == 'UID MOVE 5,7 "&BBAEQARFBDgEMg-"'
    box.moves = False
    use("mail", "move", letter="5", into_folder="Old")
    assert [re.sub(r"\s+", " ", a) for a in box.asked[-4:-1]] == ['UID COPY 5 "Old"', "UID STORE 5 +FLAGS (\\Deleted)", "EXPUNGE"]
    assert use("mail", "folders") == [{"name": "INBOX"}, {"name": "Заказы/A & B"}]
    with pytest.raises(ToolError, match="a letter is named by its uid"):
        use("mail", "mark", letter="the last one")
