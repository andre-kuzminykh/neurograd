"""What the other apps need beyond one request: a long message in pieces, a file in three requests, a feed, a run that is waited for."""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from base64 import b64decode, b64encode
from typing import Any, Mapping

from ..attached import is_card, keep, open_card
from ..channels.common import split
from ..channels.telegram import to_html
from ..markup import page
from ..script.dates import moment
from ..tools.base import ToolError, Unsure
from ..util import as_text, clip
from . import Api, does
from .letters import addresses, files_of

PIECE = 3900  # letters of one message of Telegram, a little under what it takes
RUN_LASTS = 3600  # seconds that a run of somebody else's program is waited for, unless the step says otherwise


def _part(said: Any) -> str:
    return urllib.parse.quote(as_text(said), safe="")


def _path(said: Any) -> str:
    return urllib.parse.quote(as_text(said).strip("/"), safe="/")


# -- Telegram -------------------------------------------------------------------------------------------------------------------------
LOOKS = {"telegram_html": "HTML", "telegram_markdown": "Markdown", "telegram_markdown_v2": "MarkdownV2"}
SENT_AS = {"photo": "sendPhoto", "video": "sendVideo", "audio": "sendAudio", "voice": "sendVoice", "animation": "sendAnimation",
           "sticker": "sendSticker", "document": "sendDocument"}


def _talk(a: Mapping[str, Any]) -> dict[str, Any]:
    """What every message to a chat may have."""
    said = {"chat_id": a["chat"], "message_thread_id": a.get("topic"), "disable_notification": a.get("silent"),
            "reply_parameters": {"message_id": int(a["answers"])} if a.get("answers") else None}
    return {k: v for k, v in said.items() if v is not None}


def _buttons(value: Any) -> dict[str, Any] | None:
    """The buttons under a message: ``[["Yes", "No"], [{"text": "Open", "url": "https://…"}]]``, or as Telegram has them."""
    if not value:
        return None
    if isinstance(value, dict):
        return value
    rows = value if all(isinstance(r, list) for r in value) else [value]
    made = [[b if isinstance(b, dict) else {"text": as_text(b), "callback_data": clip(as_text(b), 60)} for b in row] for row in rows]
    return {"inline_keyboard": [r for r in made if r]}


@does("telegram.send")
def telegram_send(api: Api, a: dict[str, Any]) -> Any:
    """A message of any length: one that is longer than Telegram takes goes in pieces, the buttons under the last one. A text
    whose marks Telegram cannot read goes as it stands."""
    text, look = as_text(a["text"]), str(a.get("look") or "markdown")
    if not text.strip():
        raise ToolError("the message is empty")
    pieces = [text] if len(text) <= PIECE else split(text, PIECE)
    got: Any = None
    for i, piece in enumerate(pieces):
        said = {**_talk(a), "link_preview_options": {"is_disabled": True} if a.get("no_preview") else None,
                "reply_markup": _buttons(a.get("buttons")) if i == len(pieces) - 1 else None}
        said = {k: v for k, v in said.items() if v is not None}
        marked = {"text": to_html(piece), "parse_mode": "HTML"} if look == "markdown" else {"text": piece, **({"parse_mode": LOOKS[look]} if look in LOOKS else {})}
        try:
            got = api.send("POST /sendMessage", json={**said, **marked})
        except Unsure:
            raise
        except ToolError as exc:
            if "parse entities" not in str(exc) or look == "plain":
                raise
            got = api.send("POST /sendMessage", json={**said, "text": piece})
    return got


@does("telegram.file")
def telegram_file(api: Api, a: dict[str, Any]) -> Any:
    """Sends a file: one that the row carries, an address on the internet, or the number of a file that Telegram has."""
    file = a["file"]
    kind = str(a.get("kind") or "")
    if not kind:
        of = str(file.get("type") or "") if is_card(file) else ""
        kind = "photo" if of in ("image/jpeg", "image/png", "image/webp") else "animation" if of == "image/gif" else \
            {"video": "video", "audio": "audio"}.get(of.partition("/")[0], "document")
    if not is_card(file) and not isinstance(file, str):
        raise ToolError("\"file\" is to be a file that the row carries, an address, or the number of a file of Telegram")
    said = {**_talk(a), "caption": None, "reply_markup": _buttons(a.get("buttons"))}
    if a.get("text"):
        look = str(a.get("look") or "markdown")
        said.update({"caption": to_html(as_text(a["text"])), "parse_mode": "HTML"} if look == "markdown" else
                    {"caption": as_text(a["text"]), "parse_mode": LOOKS.get(look)})
    said = {k: v for k, v in said.items() if v is not None}
    line = f"POST /{SENT_AS[kind]}"
    if not is_card(file):
        return api.send(line, json={**said, kind: file})
    if a.get("name"):
        file = {**file, "name": str(a["name"])}
    return api.send(line, parts={**{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in said.items()}, kind: file})


@does("telegram.get")
def telegram_get(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """A file that somebody sent to the bot. Its bytes stand at another address of the same service."""
    about = api.send("POST /getFile", json={"file_id": a["file"]}, repeat=True)
    into, found = str(a.get("into") or "data"), about.get("result") or {}
    if a.get("only_about"):
        return about
    path = str(found.get("file_path") or "")
    if not path:
        raise ToolError("Telegram does not give the file: it gives a bot files of 20 MB at most")
    house, _, bot = api.base.rpartition("/bot")
    got = api.send(f"GET {house}/file/bot{bot}/{_path(path)}", answer="file", into=into)
    card = got.get(into)
    if is_card(card) and a.get("name"):
        card = {**card, "name": str(a["name"])}
    return {**about, into: card}


# -- Slack ----------------------------------------------------------------------------------------------------------------------------
@does("slack.upload")
def slack_upload(api: Api, a: dict[str, Any]) -> Any:
    """Puts a file into a channel: a place is asked for, the bytes go there, and the channel is told of it."""
    file = a.get("file")
    body = open_card(api.t, file) if is_card(file) else as_text(a.get("text") or "").encode("utf-8")
    if not body:
        raise ToolError("there is no file to send")
    name = str(a.get("name") or (file or {}).get("name") or "file.txt")
    place = api.send("POST /files.getUploadURLExternal", form={"filename": name, "length": len(body)}, repeat=True)
    api.send(f"POST {place['upload_url']}", raw=body, type="application/octet-stream", answer="none", repeat=True)
    said = {"files": [{"id": place["file_id"], "title": str(a.get("title") or name)}], "channel_id": a.get("channel"),
            "initial_comment": a.get("comment"), "thread_ts": a.get("thread")}
    return api.send("POST /files.completeUploadExternal", json={k: v for k, v in said.items() if v})


# -- Discord --------------------------------------------------------------------------------------------------------------------------
@does("discord.send")
def discord_send(api: Api, a: dict[str, Any]) -> Any:
    """A message, with files where there are some, in pieces where it is longer than Discord takes."""
    files, pieces = files_of(a.get("files")), split(as_text(a.get("text") or ""), 1900) or [""]
    if not pieces[0] and not files and not a.get("embeds"):
        raise ToolError("the message is empty")
    where = f"POST /channels/{_part(a['channel'])}/messages" if a.get("channel") else "POST ?wait=true"
    got: Any = None
    for i, piece in enumerate(pieces):
        last = i == len(pieces) - 1
        said = {"content": piece, "embeds": a.get("embeds") if last else None, "tts": a.get("aloud"), "username": a.get("name"),
                "avatar_url": a.get("picture"), "message_reference": {"message_id": as_text(a["answers"])} if a.get("answers") and i == 0 else None}
        said = {k: v for k, v in said.items() if v not in (None, "", [])}
        got = api.send(where, parts={"payload_json": json.dumps(said), **{f"files[{n}]": f for n, f in enumerate(files)}}) if files and last else \
            api.send(where, json=said)
    return got


# -- WhatsApp -------------------------------------------------------------------------------------------------------------------------
@does("whatsapp.file")
def whatsapp_file(api: Api, a: dict[str, Any]) -> Any:
    """Sends a file: one that the row carries goes up first, one on the internet is named by its address."""
    file, kind = a["file"], str(a.get("kind") or "")
    of = str(file.get("type") or "").partition("/")[0] if is_card(file) else ""
    kind = kind or (of if of in ("image", "video", "audio") else "document")
    if is_card(file):
        got = api.send(f"POST /{_part(a['from'])}/media", parts={"messaging_product": "whatsapp", "type": file.get("type"), "file": file})
        what: dict[str, Any] = {"id": got.get("id")}
    else:
        what = {"link": as_text(file)}
    if a.get("text") and kind != "audio":
        what["caption"] = as_text(a["text"])
    if kind == "document":
        what["filename"] = str(a.get("name") or (file.get("name") if is_card(file) else "") or "file")
    return api.send(f"POST /{_part(a['from'])}/messages", json={"messaging_product": "whatsapp", "recipient_type": "individual",
                                                               "to": digits(a["to"]), "type": kind, kind: what})


@does("whatsapp.get")
def whatsapp_get(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    about = api.send(f"GET /{_part(a['file'])}")
    into = str(a.get("into") or "data")
    if a.get("only_about"):
        return about
    return {**about, **api.send(f"GET {about['url']}", answer="file", into=into)}


def digits(value: Any) -> str:
    """A telephone number as services take it: its digits."""
    return re.sub(r"\D", "", as_text(value))


# -- LinkedIn -------------------------------------------------------------------------------------------------------------------------
@does("linkedin.post")
def linkedin_post(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """A post of a person or of a company, with a picture or a link to an article."""
    if a.get("company"):
        author = _urn("organization", a["company"])
    else:
        author = _urn("person", a.get("person") or api.send("GET https://api.linkedin.com/v2/userinfo").get("sub"))
    text = re.sub(r"([\\(*)\[\]{}<>@|~_])", r"\\\1", as_text(a["text"]))  # (what the service would take for its own marks)
    said: dict[str, Any] = {"author": author, "commentary": text, "visibility": str(a.get("visible") or "PUBLIC"), "lifecycleState": "PUBLISHED",
                            "distribution": {"feedDistribution": "MAIN_FEED", "targetEntities": [], "thirdPartyDistributionChannels": []}}
    picture = _picture(api, author, a["picture"]) if is_card(a.get("picture")) else None
    if a.get("link"):
        said["content"] = {"article": {k: v for k, v in (("source", a["link"]), ("title", as_text(a.get("title") or a["link"])),
                                                         ("description", a.get("about")), ("thumbnail", picture)) if v}}
    elif picture:
        said["content"] = {"media": {"id": picture, "title": as_text(a.get("title") or "")}}
    got = api.send("POST /posts", json=said)
    made = (api.last.headers.get("x-restli-id") if api.last else "") or ""
    return {**(got if isinstance(got, dict) else {}), "urn": made, "url": f"https://www.linkedin.com/feed/update/{made}/" if made else None}


def _urn(kind: str, said: Any) -> str:
    text = as_text(said or "").strip()
    return text if text.startswith("urn:") else f"urn:li:{kind}:{text}"


def _picture(api: Api, owner: str, file: Mapping[str, Any]) -> str:
    place = api.send("POST /images", query={"action": "initializeUpload"}, json={"initializeUploadRequest": {"owner": owner}}, repeat=True)["value"]
    api.send(f"PUT {place['uploadUrl']}", raw=open_card(api.t, file), type=str(file.get("type") or "application/octet-stream"), answer="none", repeat=True)
    return str(place["image"])


# -- GitHub ---------------------------------------------------------------------------------------------------------------------------
def _there(a: Mapping[str, Any]) -> str:
    return f"/repos/{_path(a['repository'])}/contents/{_path(a['path'])}"


@does("github.read")
def github_read(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """A file of a repository: as a file, or as text."""
    got = api.send(f"GET {_there(a)}", query={"ref": a.get("branch")})
    if isinstance(got, list):
        raise ToolError(f"{a['path']} is a folder with {', '.join(clip(str(f.get('name')), 40) for f in got[:20])}: name one file")
    about = {k: got.get(k) for k in ("name", "path", "sha", "size", "html_url")}
    raw = b64decode(got["content"]) if got.get("content") else b""
    if not raw and got.get("size"):  # a larger one comes by another request
        api.send(f"GET {_there(a)}", query={"ref": a.get("branch")}, headers={"Accept": "application/vnd.github.raw+json"}, answer="none")
        raw = api.last.body if api.last is not None else b""
    into = str(a.get("into") or "data")
    return {**about, "text": raw.decode("utf-8", errors="replace")} if a.get("as_text") else {**about, into: keep(api.t, raw, str(got.get("name") or "file"))}


@does("github.write")
def github_write(api: Api, a: dict[str, Any]) -> Any:
    """Writes a file down in a repository: a new one, or in the place of the one that is there."""
    body = open_card(api.t, a["file"]) if is_card(a.get("file")) else as_text(a.get("text") if a.get("text") is not None else "").encode("utf-8")
    was = None
    try:
        was = api.send(f"GET {_there(a)}", query={"ref": a.get("branch")})
    except ToolError as exc:
        if "HTTP 404" not in str(exc):
            raise
    if isinstance(was, dict) and was.get("sha") and a.get("only_new"):
        raise ToolError(f"{a['path']} is there already")
    said = {"message": as_text(a.get("message") or f"Write {a['path']}"), "content": b64encode(body).decode(), "branch": a.get("branch"),
            "sha": was.get("sha") if isinstance(was, dict) else None}
    return api.send(f"PUT {_there(a)}", json={k: v for k, v in said.items() if v is not None})


@does("github.remove")
def github_remove(api: Api, a: dict[str, Any]) -> Any:
    was = api.send(f"GET {_there(a)}", query={"ref": a.get("branch")})
    said = {"message": as_text(a.get("message") or f"Remove {a['path']}"), "sha": was.get("sha"), "branch": a.get("branch")}
    return api.send(f"DELETE {_there(a)}", json={k: v for k, v in said.items() if v is not None})


# -- Apify ----------------------------------------------------------------------------------------------------------------------------
@does("apify.run")
def apify_run(api: Api, a: dict[str, Any]) -> Any:
    """Starts a program of the shop, waits until it has ended, and gives what it found."""
    query = {"memory": a.get("memory"), "timeout": a.get("seconds"), "build": a.get("build"), "maxTotalChargeUsd": a.get("dollars"), "waitForFinish": 50}
    started = time.monotonic()
    said = a.get("input")
    run = api.send(f"POST /v2/{'actor-tasks' if a.get('task') else 'acts'}/{_part(as_text(a['actor']).replace('/', '~'))}/runs",
                   query={k: v for k, v in query.items() if v is not None}, json=said if said is not None else {})["data"]
    lasts = float(a.get("wait") or RUN_LASTS)
    while run.get("status") in ("READY", "RUNNING", "TIMING-OUT", "ABORTING"):
        if a.get("go_on"):
            return run
        if time.monotonic() - started > lasts:
            raise ToolError(f"the program works longer than {lasts:g} seconds: its run {run.get('id')} goes on there")
        run = api.send(f"GET /v2/actor-runs/{_part(run['id'])}", query={"waitForFinish": 50})["data"]
    if run.get("status") != "SUCCEEDED":
        raise ToolError(f"the program ended with {run.get('status')}: {clip(as_text(run.get('statusMessage') or 'no word of why'), 300)}")
    if a.get("only_run"):
        return run
    limit = None if a.get("all") else int(a.get("limit") or 0) or None
    return api.send(f"GET /v2/datasets/{_part(run['defaultDatasetId'])}/items", query={k: v for k, v in (("limit", limit), ("clean", True)) if v})


# -- Microsoft ------------------------------------------------------------------------------------------------------------------------
@does("outlook.send")
def outlook_send(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """A letter from a mailbox of Microsoft: sent, or kept as a draft."""
    def people(value: Any) -> list[dict[str, Any]]:
        return [{"emailAddress": {"address": one.strip()}} for one in addresses(value).split(",") if one.strip()]
    letter = {"subject": as_text(a.get("subject") or ""), "body": {"contentType": "HTML" if a.get("html") else "Text",
                                                                   "content": as_text(a.get("html") or a.get("text") or "")},
              "toRecipients": people(a.get("to")), "ccRecipients": people(a.get("cc")), "bccRecipients": people(a.get("bcc")),
              "replyTo": people(a.get("reply_to")), **({"from": people(a["sender"])[0]} if a.get("sender") else {}),
              "attachments": [{"@odata.type": "#microsoft.graph.fileAttachment", "name": f.get("name"), "contentType": f.get("type"),
                               "contentBytes": b64encode(open_card(api.t, f)).decode()} for f in files_of(a.get("files"))]}
    letter = {k: v for k, v in letter.items() if v != []}
    if a.get("draft"):
        return api.send("POST /me/messages", json=letter)
    if not letter.get("toRecipients") and not letter.get("ccRecipients") and not letter.get("bccRecipients"):
        raise ToolError("the letter does not say to whom it goes")
    api.send("POST /me/sendMail", json={"message": letter, "saveToSentItems": True}, answer="none")
    return {"sent": True, "to": addresses(a.get("to")), "subject": letter["subject"]}


@does("outlook.files")
def outlook_files(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """The files of a letter, each in a field of its own."""
    found = api.send(f"GET /me/messages/{_part(a['message'])}/attachments").get("value") or []
    into = str(a.get("files") or "attachment_")
    kept = [f for f in found if f.get("contentBytes")]
    return {"messageId": a["message"], "count": len(kept),
            **{f"{into}{i}": keep(api.t, b64decode(f["contentBytes"]), str(f.get("name") or "file"), str(f.get("contentType") or "")) for i, f in enumerate(kept)}}


@does("onedrive.upload")
def onedrive_upload(api: Api, a: dict[str, Any]) -> Any:
    file = a.get("file")
    body = open_card(api.t, file) if is_card(file) else as_text(a.get("text") or "").encode("utf-8")
    name = str(a.get("name") or (file or {}).get("name") or "file.txt")
    folder = f"items/{_part(a['folder'])}:/" if a.get("folder") else "root:/"
    kind = str((file or {}).get("type") or "text/plain")
    if len(body) <= 4_000_000:
        return api.send(f"PUT /me/drive/{folder}{_part(name)}:/content", raw=body, type=kind)
    place = api.send(f"POST /me/drive/{folder}{_part(name)}:/createUploadSession", json={"item": {"@microsoft.graph.conflictBehavior": "replace"}})
    got: Any = {}
    for at in range(0, len(body), size := 327_680 * 30):
        part = body[at:at + size]
        got = api.send(f"PUT {place['uploadUrl']}", raw=part, type="application/octet-stream", repeat=True,
                       headers={"Content-Range": f"bytes {at}-{at + len(part) - 1}/{len(body)}"})
    return got


# -- feeds ----------------------------------------------------------------------------------------------------------------------------
_SPACES = {"content": "http://purl.org/rss/1.0/modules/content/", "dc": "http://purl.org/dc/elements/1.1/", "atom": "http://www.w3.org/2005/Atom",
           "media": "http://search.yahoo.com/mrss/", "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}


@does("rss.read")
def feed(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    """The news of a feed (RSS or Atom), the newest as the feed has them."""
    url = str(a["url"]).strip()
    api.send(f"GET {url if '://' in url else 'https://' + url}", answer="none", headers={
        "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*"})
    assert api.last is not None
    rows = entries(api.last.body, [str(f) for f in a.get("more") or []])
    return rows if a.get("all") or not a.get("limit") else rows[:int(a["limit"])]


def entries(raw: bytes, more: list[str] | None = None) -> list[dict[str, Any]]:
    """The entries of a feed as records. ``more``: tags that are wanted besides, as the feed writes them (``media:content``)."""
    if re.search(rb"<!ENTITY", raw, re.I):  # a few lines can unfold to gigabytes
        raise ToolError("the feed declares entities of its own, which are not read")
    try:
        root = ET.fromstring(raw.lstrip())
    except ET.ParseError as exc:
        what = "it is a page" if re.search(rb"<html", raw[:2000], re.I) else str(exc)
        raise ToolError(f"there is no feed at that address: {what}") from None
    names = {v: k for k, v in _SPACES.items() if k != "atom"}

    def called(tag: Any) -> str:
        space, _, name = str(tag)[1:].partition("}") if str(tag)[:1] == "{" else ("", "", str(tag))
        return f"{names[space]}:{name}" if space in names else name
    if called(root.tag).lower() not in ("rss", "feed", "rdf"):
        raise ToolError(f"there is no feed at that address: {'it is a page' if called(root.tag).lower() == 'html' else f'it begins with <{called(root.tag)}>'}")
    out = []
    for node in root.iter():
        if called(node.tag) not in ("item", "entry"):
            continue
        said: dict[str, list[ET.Element]] = {}
        for child in node:
            said.setdefault(called(child.tag), []).append(child)
        out.append(_entry(said, more or []))
    return out


def _entry(said: Mapping[str, list[ET.Element]], more: list[str]) -> dict[str, Any]:
    def text(*names: str) -> str | None:
        for name in names:
            for e in said.get(name) or ():
                inner = "".join(ET.tostring(c, encoding="unicode") for c in e) if len(e) and e.get("type") == "xhtml" else "".join(e.itertext())
                if inner.strip():
                    return inner.strip()
        return None
    links = said.get("link") or []
    link = next((e.get("href") for e in links if e.get("href") and e.get("rel") in (None, "alternate")), None) or text("link") or \
        next((e.get("href") for e in links if e.get("href")), None)
    who = next((e for e in said.get("author") or () if len(e)), None)
    author = next((c.text for c in who if str(c.tag).endswith("name")), None) if who is not None else text("author", "itunes:author")
    whole, words = text("content:encoded"), text("description", "content", "content:encoded", "summary")
    when = text("pubDate", "published", "dc:date", "updated", "date")
    day = moment(when) if when else None
    row = {"title": text("title"), "link": link, "pubDate": when, "isoDate": day.iso({}) if day is not None and day.valid else None,
           "creator": text("dc:creator"), "author": author, "content": words, "contentSnippet": page(words or "").text() or None,
           "content:encoded": whole, "content:encodedSnippet": page(whole).text() or None if whole else None,
           "summary": text("summary"), "guid": text("guid"), "id": text("id"),
           "categories": [v for e in said.get("category") or () if (v := (e.text or e.get("term") or "").strip())] or None,
           "enclosure": next(({k: v for k, v in e.attrib.items()} for e in said.get("enclosure") or ()), None)}
    for name in more:
        found = [e.text.strip() if e.text and e.text.strip() else dict(e.attrib) for e in said.get(name) or ()]
        row[name] = found[0] if len(found) == 1 else found or None
    return {k: v for k, v in row.items() if v is not None}


# -- YouTube --------------------------------------------------------------------------------------------------------------------------
@does("youtube.captions")
def captions(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """The words that were said in a video of one's own channel."""
    found = api.send("GET /youtube/v3/captions", query={"part": "snippet", "videoId": a["video"]}).get("items") or []
    if not found:
        raise ToolError("the video has no captions")
    wanted = str(a.get("language") or "")
    one = next((c for c in found if (c.get("snippet") or {}).get("language", "").startswith(wanted)), found[0])
    got = api.send(f"GET /youtube/v3/captions/{_part(one['id'])}", query={"tfmt": "srt"}, answer="text", into="srt")
    text = re.sub(r"(?m)^\d+\s*$|^\d\d:\d\d:\d\d[,.]\d+ --> .*$", "", got["srt"])
    return {"language": (one.get("snippet") or {}).get("language"), "text": re.sub(r"\s*\n\s*", " ", text).strip(), "srt": got["srt"]}
