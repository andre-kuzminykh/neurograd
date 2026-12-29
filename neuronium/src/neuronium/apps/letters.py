"""Letters: how one is put together and taken apart, and a mailbox of any provider (SMTP and IMAP)."""
from __future__ import annotations

import email
import email.policy
import email.utils
import html as html_
import imaplib
import re
import smtplib
import socket
import ssl
from base64 import b64decode, b64encode
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Iterable, Mapping

from ..attached import is_card, keep, open_card
from ..script.dates import moment
from ..tools.base import ToolCtx, ToolError, Unsure
from ..util import as_text
from . import LIMIT, Api, does

SECONDS = 60.0
# where the boxes of the providers that many people have are, by what stands after the @
HOSTS = {"gmail.com": ("smtp.gmail.com", "imap.gmail.com"), "googlemail.com": ("smtp.gmail.com", "imap.gmail.com"),
         "yandex.ru": ("smtp.yandex.ru", "imap.yandex.ru"), "ya.ru": ("smtp.yandex.ru", "imap.yandex.ru"),
         "yandex.com": ("smtp.yandex.com", "imap.yandex.com"), "mail.ru": ("smtp.mail.ru", "imap.mail.ru"), "bk.ru": ("smtp.mail.ru", "imap.mail.ru"),
         "inbox.ru": ("smtp.mail.ru", "imap.mail.ru"), "list.ru": ("smtp.mail.ru", "imap.mail.ru"), "rambler.ru": ("smtp.rambler.ru", "imap.rambler.ru"),
         "outlook.com": ("smtp-mail.outlook.com", "outlook.office365.com"), "hotmail.com": ("smtp-mail.outlook.com", "outlook.office365.com"),
         "yahoo.com": ("smtp.mail.yahoo.com", "imap.mail.yahoo.com"), "icloud.com": ("smtp.mail.me.com", "imap.mail.me.com"),
         "zoho.com": ("smtp.zoho.com", "imap.zoho.com"), "fastmail.com": ("smtp.fastmail.com", "imap.fastmail.com")}


# -- a letter to send ------------------------------------------------------------------------------------------------------------
def addresses(value: Any) -> str:
    """Addresses as a letter has them: a list, or a text with commas (or semicolons) between them."""
    found = value if isinstance(value, list) else re.split(r"[;\n]", as_text(value)) if value else []
    return ", ".join(t for one in found if (t := _line(one).strip(" ,")))


def _line(value: Any) -> str:
    """A text for a header: one line, whatever it was."""
    return re.sub(r"\s*[\r\n]+\s*", " ", as_text(value)).strip()


def compose(a: Mapping[str, Any], t: ToolCtx, sender: str = "", *, needed: bool = True) -> EmailMessage:
    """A letter: to whom, what about, a text or HTML (or both), files."""
    letter = EmailMessage(policy=email.policy.SMTP)
    if needed and not any(addresses(a.get(k)) for k in ("to", "cc", "bcc")):
        raise ToolError("the letter does not say to whom it goes")
    for name, value in (("From", _line(sender)), ("To", addresses(a.get("to"))), ("Cc", addresses(a.get("cc"))), ("Bcc", addresses(a.get("bcc"))),
                        ("Reply-To", addresses(a.get("reply_to"))), ("Subject", _line(a.get("subject") or "")),
                        ("In-Reply-To", _line(a.get("answers") or "")), ("References", _line(a.get("references") or ""))):
        if value:
            try:
                letter[name] = value
            except (ValueError, IndexError) as exc:
                raise ToolError(f"{name} cannot be read: {value[:80]!r} ({exc})") from None
    text, page = a.get("text"), a.get("html")
    if page is None:
        letter.set_content(as_text(text) if text is not None else "")
    elif text is None:
        letter.set_content(as_text(page), subtype="html")
    else:
        letter.set_content(as_text(text))
        letter.add_alternative(as_text(page), subtype="html")
    for card in files_of(a.get("files")):
        kind, _, sub = str(card.get("type") or "application/octet-stream").partition("/")
        if kind == "message" or not sub:
            kind, sub = "application", "octet-stream"
        letter.add_attachment(open_card(t, card), maintype=kind, subtype=sub, filename=str(card.get("name") or "file"))
    return letter


def files_of(value: Any) -> list[dict[str, Any]]:
    """The files that a step was given: one, a list of them, or a record that has them in its fields."""
    if value in (None, "", [], {}):
        return []
    found = [value] if is_card(value) else list(value.values()) if isinstance(value, dict) else value if isinstance(value, list) else [value]
    if any(not is_card(v) for v in found if v is not None):
        raise ToolError("what is to go with the letter is no file that the row carries: {{= $binary.invoice }}")
    return [v for v in found if v is not None]


def answer_to(was: Mapping[str, Any], own: str, everyone: bool) -> dict[str, Any]:
    """Whom an answer to a letter goes to, and what ties the two together. ``was``: its headers, by their names in small."""
    said = {k: str(v or "") for k, v in was.items()}
    own_ = own.lower()
    back = [a for a in email.utils.getaddresses([said.get("reply-to") or said.get("from", "")]) if a[1]]
    if back and back[0][1].lower() == own_ and said.get("to"):  # one's own letter: the answer goes on to whom it went
        back = [a for a in email.utils.getaddresses([said["to"]]) if a[1]]
    rest = [a for a in email.utils.getaddresses([said.get("to", ""), said.get("cc", "")]) if a[1] and a[1].lower() not in
            {own_, *(b[1].lower() for b in back)}] if everyone else []
    subject = said.get("subject", "")
    return {"to": [email.utils.formataddr(a) for a in back], **({"cc": [email.utils.formataddr(a) for a in rest]} if rest else {}),
            "subject": subject if re.match(r"\s*re\s*:", subject, re.I) else f"Re: {subject}".strip(), "answers": said.get("message-id", ""),
            "references": " ".join(v for v in (said.get("references", ""), said.get("message-id", "")) if v)}


# -- a letter that came --------------------------------------------------------------------------------------------------------------
def short_letter(got: Mapping[str, Any], labels: Mapping[str, str]) -> dict[str, Any]:
    """A letter of Gmail in short: its headers as fields, its labels by their names."""
    out = {k: v for k, v in got.items() if k not in ("labelIds", "payload")}
    payload = dict(got.get("payload") or {})
    headers = {str(h.get("name")): h.get("value") for h in payload.pop("headers", None) or []}
    payload.pop("parts", None)
    payload.pop("body", None)
    return {**out, "payload": payload, "labels": [{"id": i, "name": labels.get(i, i)} for i in got.get("labelIds") or []], **headers}


def parsed(raw: bytes, t: ToolCtx, files: str = "") -> dict[str, Any]:
    """A whole letter: who, to whom, when, what about, its text and its HTML. ``files``: how the fields begin that its files
    go into (``attachment_`` → ``attachment_0``); without it, they are only named."""
    letter = email.message_from_bytes(raw, policy=email.policy.default)
    headers: dict[str, Any] = {}
    for name, value in letter.items():
        headers.setdefault(name.lower(), f"{name}: {_line(value)}")
    out: dict[str, Any] = {"headers": headers, "subject": _header(letter, "subject"), "messageId": _header(letter, "message-id")}
    for name in ("from", "to", "cc", "bcc", "reply-to"):
        people = [p for p in email.utils.getaddresses([str(v) for v in letter.get_all(name) or []]) if p[1]]
        if people:
            out["replyTo" if name == "reply-to" else name] = {
                "value": [{"address": a, "name": n} for n, a in people], "text": ", ".join(f'"{n}" <{a}>' if n else a for n, a in people),
                "html": ", ".join(f"<span>{html_.escape(n)} &lt;{html_.escape(a)}&gt;</span>" if n else html_.escape(a) for n, a in people)}
    if letter["in-reply-to"]:
        out["inReplyTo"] = _header(letter, "in-reply-to")
    try:
        when = email.utils.parsedate_to_datetime(_header(letter, "date"))
        when = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
        out["date"] = when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    except (TypeError, ValueError, IndexError):
        pass
    plain, page = letter.get_body(("plain",)), letter.get_body(("html",))
    if plain is not None:
        out["text"] = _content(plain)
        out["textAsHtml"] = "".join(f"<p>{html_.escape(p).replace(chr(10), '<br/>')}</p>" for p in re.split(r"\n{2,}", out["text"].strip()))
    if page is not None:
        out["html"] = _content(page)
        out.setdefault("text", re.sub(r"\s*\n\s*", "\n", html_.unescape(re.sub(r"<(style|script)\b.*?</\1>|<[^>]+>", " ", out["html"],
                                                                                flags=re.S | re.I))).strip())
    others = []
    for i, part in enumerate(letter.iter_attachments()):
        body = part.get_payload(decode=True)
        if not isinstance(body, bytes):  # a letter within the letter
            inner = part.get_payload()
            body = inner[0].as_bytes() if isinstance(inner, list) and inner else b""
        name = part.get_filename() or f"part-{i + 1}"
        if files:
            out[f"{files}{i}"] = keep(t, body, name, part.get_content_type())
        others.append({"filename": name, "contentType": part.get_content_type(), "size": len(body)})
    if others:
        out["attachments"] = others
    return out


def _header(letter: Any, name: str) -> str:
    return _line(letter[name]) if letter[name] is not None else ""


def _content(part: Any) -> str:
    try:
        said = part.get_content()
    except (LookupError, UnicodeError, KeyError):
        said = part.get_payload(decode=True)
    return said.decode("utf-8", "replace") if isinstance(said, bytes) else str(said)


# -- a mailbox -----------------------------------------------------------------------------------------------------------------------------
def _place(api: Api, i: int) -> tuple[str, int]:
    """Where the box is: as its connection says, else where the provider of the address has it (0: to send, 1: to read)."""
    v = api.signed.values
    known = HOSTS.get(v.get("user", "").rpartition("@")[2].lower(), ("", ""))
    host = v.get(("host", "imap")[i]) or known[i]
    if not host:
        raise ToolError(f"the connection {api.name!r} does not say the {('server that sends (host)', 'server that is read (imap)')[i]}")
    port = v.get(("port", "imap_port")[i]) or (465, 993)[i]
    return host, int(port)


def _why(exc: BaseException) -> str:
    if isinstance(exc, smtplib.SMTPResponseException):
        said = exc.smtp_error
        return f"{exc.smtp_code} {said.decode('utf-8', 'replace') if isinstance(said, bytes) else said}"
    if isinstance(exc, smtplib.SMTPRecipientsRefused):
        return "; ".join(f"{who}: {code} {said.decode('utf-8', 'replace') if isinstance(said, bytes) else said}"
                         for who, (code, said) in exc.recipients.items())
    return "it took too long" if isinstance(exc, (TimeoutError, socket.timeout)) else str(exc) or type(exc).__name__


def _post(api: Api) -> smtplib.SMTP:
    """A line to the server that sends, signed in to."""
    v = api.signed.values
    (host, port), user, plain = _place(api, 0), v.get("user", ""), v.get("security") == "none"
    try:
        box = smtplib.SMTP_SSL(host, port, timeout=SECONDS, context=ssl.create_default_context()) if port == 465 and not plain else \
            smtplib.SMTP(host, port, timeout=SECONDS)
        box.ehlo()
        if port != 465 and not plain:
            if not box.has_extn("starttls"):
                _left(box)
                raise ToolError(f"{host}:{port} offers no protected line (STARTTLS): nothing was sent. For a server that has none, set the "
                                "connection's \"security\" to \"none\"")
            box.starttls(context=ssl.create_default_context())
            box.ehlo()
        if user and v.get("password"):
            box.login(user, v["password"])
        return box
    except smtplib.SMTPAuthenticationError as exc:
        raise ToolError(f"{host} does not take the password: {_why(exc)} (many providers want a password of their own for programs: "
                        f"neuronium connect {api.name})") from None
    except (OSError, smtplib.SMTPException) as exc:
        raise ToolError(f"{host}:{port} cannot be reached: {_why(exc)}") from None


def _left(box: smtplib.SMTP) -> None:
    try:
        box.quit()
    except (OSError, smtplib.SMTPException):  # what was to be done is done, or its failure is told
        box.close()


@does("mail.send")
def send(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    v = api.signed.values
    own = str(a.get("from") or v.get("from") or v.get("user", ""))
    letter = compose(a, api.t, sender=f"{a['sender']} <{email.utils.parseaddr(own)[1]}>" if a.get("sender") else own)
    letter["Message-ID"] = email.utils.make_msgid(domain=(own.rpartition("@")[2].strip("> ") or "localhost"))
    letter["Date"] = email.utils.format_datetime(datetime.now(timezone.utc))
    box, host = _post(api), _place(api, 0)[0]
    try:
        refused = box.send_message(letter)
    except (smtplib.SMTPRecipientsRefused, smtplib.SMTPSenderRefused, smtplib.SMTPDataError, smtplib.SMTPNotSupportedError) as exc:
        raise ToolError(f"{host} did not take the letter: {_why(exc)}") from None
    except (OSError, smtplib.SMTPException) as exc:
        raise Unsure(f"{host} gave no answer to the letter: {_why(exc)}. Whether it was sent is not known: look before sending it again") from None
    finally:
        _left(box)
    everyone = [x for _, x in email.utils.getaddresses([addresses(a.get(k)) for k in ("to", "cc", "bcc")]) if x]
    return {"accepted": [x for x in everyone if x not in refused], "rejected": list(refused), "messageId": letter["Message-ID"]}


class _Box:
    """A mailbox that is read, open for one step."""

    def __init__(self, api: Api, folder: str, change: bool) -> None:
        host, port = _place(api, 1)
        v = api.signed.values
        try:
            self.box = imaplib.IMAP4_SSL(host, port, ssl_context=ssl.create_default_context(), timeout=SECONDS) if v.get("security") != "none" or \
                port == 993 else imaplib.IMAP4(host, port, timeout=SECONDS)
        except (OSError, imaplib.IMAP4.error) as exc:
            raise ToolError(f"{host}:{port} cannot be reached: {_why(exc)}") from None
        self.host = host
        self.ask("login", v.get("user", ""), v.get("password", ""))
        self.ask("select", _folder(folder), not change)

    def ask(self, what: str, *args: Any) -> list[Any]:
        try:
            how, said = getattr(self.box, what)(*args)
        except (OSError, imaplib.IMAP4.error) as exc:
            raise ToolError(f"{self.host} did not do it ({what}): {_why(exc)}") from None
        if how != "OK":
            raise ToolError(f"{self.host} did not do it ({what}): {(said or [b''])[0]!r}")
        return said

    def __enter__(self) -> "_Box":
        return self

    def __exit__(self, *_: Any) -> None:
        try:
            self.box.logout()
        except (OSError, imaplib.IMAP4.error):
            pass


def _folder(name: str) -> str:
    """The name of a folder as a server has it: letters that are not ASCII in a writing of their own (RFC 3501, 5.1.3)."""
    out = re.sub(r"[^\x20-\x7e]+", lambda m: "&" + b64encode(m.group().encode("utf-16-be")).rstrip(b"=").decode().replace("/", ",") + "-",
                 name.replace("&", "&-"))
    return '"' + out.replace("\\", "\\\\").replace('"', '\\"') + '"'


def folder_name(said: str) -> str:
    def read(m: re.Match[str]) -> str:
        inner = m.group(1).replace(",", "/")
        return b64decode(inner + "=" * (-len(inner) % 4)).decode("utf-16-be") if inner else "&"
    return re.sub(r"&([^-]*)-", read, said)


@does("mail.list")
def read(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    """The letters of a folder, the latest first."""
    asked: list[Any] = ["UNSEEN"] if a.get("unread") else []
    for key, word in (("from", "FROM"), ("to", "TO"), ("subject", "SUBJECT"), ("query", "TEXT")):
        if a.get(key):
            asked += [word, _quoted(a[key])]
    for key, word in (("after", "SINCE"), ("before", "BEFORE")):
        if a.get(key) and (when := moment(a[key], api.zone)) is not None and when.valid:
            asked += [word, when.at().strftime("%d-") + _MONTHS[when.at().month - 1] + when.at().strftime("-%Y")]
    if a.get("above"):
        asked += ["UID", f"{int(a['above']) + 1}:*"]
    with _Box(api, str(a.get("folder") or "INBOX"), bool(a.get("mark"))) as box:
        words = [str(w) for w in asked or ["ALL"]]
        utf = [] if all(w.isascii() for w in words) else ["CHARSET", "UTF-8"]
        found = (box.ask("uid", "SEARCH", *utf, *(w.encode("utf-8") for w in words))[0] or b"").split()
        found = [u for u in found if not a.get("above") or int(u) > int(a["above"])][::-1]
        out = []
        for uid in found if a.get("all") else found[:int(a.get("limit") or LIMIT)]:
            got = box.ask("uid", "FETCH", uid, "(FLAGS BODY.PEEK[])")
            raw = next((p[1] for p in got if isinstance(p, tuple)), None)
            if raw is None:  # it went meanwhile
                continue
            flags = re.search(rb"FLAGS \(([^)]*)\)", b" ".join(p if isinstance(p, bytes) else p[0] for p in got if p))
            out.append({"uid": int(uid), "seen": b"\\Seen" in (flags.group(1) if flags else b""), **parsed(raw, api.t, files=str(a.get("files") or ""))})
            if a.get("mark"):
                box.ask("uid", "STORE", uid, "+FLAGS", "(\\Seen)")
        return out


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _quoted(value: Any) -> str:
    return '"' + _line(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _uids(value: Any) -> str:
    found: Iterable[Any] = value if isinstance(value, list) else as_text(value).split(",")
    made = [str(v).strip() for v in found if str(v).strip()]
    if not made or any(not m.isdigit() for m in made):
        raise ToolError("a letter is named by its uid, a number")
    return ",".join(made)


@does("mail.mark")
def mark(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    how = {"read": ("+FLAGS", "(\\Seen)"), "unread": ("-FLAGS", "(\\Seen)"), "star": ("+FLAGS", "(\\Flagged)"), "unstar": ("-FLAGS", "(\\Flagged)")}
    with _Box(api, str(a.get("folder") or "INBOX"), True) as box:
        box.ask("uid", "STORE", _uids(a["letter"]), *how[a.get("as") or "read"])
    return {"uid": a["letter"], "marked": a.get("as") or "read"}


@does("mail.move")
def move(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    with _Box(api, str(a.get("folder") or "INBOX"), True) as box:
        uids, to = _uids(a["letter"]), _folder(str(a["into_folder"]))
        if "MOVE" in box.box.capabilities:
            box.ask("uid", "MOVE", uids, to)
        else:
            box.ask("uid", "COPY", uids, to)
            box.ask("uid", "STORE", uids, "+FLAGS", "(\\Deleted)")
            box.ask("expunge")
    return {"uid": a["letter"], "folder": a["into_folder"]}


@does("mail.folders")
def folders(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    with _Box(api, "INBOX", False) as box:
        out = []
        for line in box.ask("list"):
            m = re.match(r'\((?P<flags>[^)]*)\) (?:"(?:[^"\\]|\\.)*"|NIL) (?P<name>.+)', line.decode("ascii", "replace") if isinstance(line, bytes) else "")
            if m:
                name = m.group("name").strip()
                out.append({"name": folder_name(name[1:-1].replace('\\"', '"').replace("\\\\", "\\") if name[:1] == '"' else name)})
        return out


@does("mail.check")
def check(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """Whether the box takes its password: to send, and to read."""
    _left(_post(api))
    with _Box(api, "INBOX", False):
        return {"who": api.signed.values.get("user")}
