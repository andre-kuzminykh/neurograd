"""The company in Telegram (NG-1335; docs/COMPANY.md): one bot for the owner's own agent and the company's AI employees,
and a bot of its own for an employee that has a token.

``CompanyBot`` is the bot ``neuronium telegram run`` has always served (``telegram.TelegramBot``) with the company beside
it. Whoever ``channels.telegram.allow_users`` names, or may use the workspace itself, writes to the workspace's own agent
as before, and reaches an employee by its name or from /employees. Everybody else the company knows reaches the
employees alone (``office.Office``). With no employees, people or invitations it is the same bot as before, which also
knows how its people like answers.

``TelegramLine`` is what the office needs of Telegram; ``OfficeBot`` serves an employee's own bot.
"""
from __future__ import annotations

import contextlib
import html
import re
import shutil
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator

from ..company import words
from ..company.access import Employee, Person
from ..company.desk import OWN
from ..company.directory import INVITE
from ..tools.builtin import without
from .line import Incoming, Line, LineError, Press, Rows
from .office import HIRE, At, Office, by_name
from .office import command as office_word
from .telegram import (COMMANDS, FILES, FORWARDED, GET_LIMIT, KEYS, LIMIT, SEND_LIMIT, Store, TelegramApi, TelegramBot,
                       TelegramError, addressed, command, escape, media_of, to_html, unmention)

if TYPE_CHECKING:  # pragma: no cover
    from ..company import Company

MENU = ("employees", "new", "stop", "status", "preferences", "forget_me", "help")
MANAGE = ("hire", "invite")
BOTH = ("start", "help", "new", "stop", "status")  # words the own agent's chat and the office both have
GONE = ("chat not found", "peer_id_invalid", "group chat was upgraded", "user not found", "user is deactivated")
NAMES = 5000  # people whose names are remembered at once
KEPT = ("files", "use", "fix", "summary")  # what the own agent's bot remembers of a chat's talk (``telegram.Store``)


class TelegramLine(Line):
    """One bot of Telegram. A place is a chat's id; a person is their user id, which Telegram itself vouches for."""

    channel, title = "telegram", "Telegram"
    takes, gives = GET_LIMIT, SEND_LIMIT

    def __init__(self, api: TelegramApi) -> None:
        self.api = api
        # for the live status: one that Telegram does not take now is left out, the next says more
        self.quick = TelegramApi(api.token, api.transport, sleep=api.sleep, retries=0, base=api.base)
        self.name = f"telegram:{api.token.partition(':')[0]}"  # (a token begins with its bot's id)
        self.username = ""
        self.names: dict[str, str] = {}  # what the people who wrote are called
        self.albums: deque[str] = deque(maxlen=50)  # those said to the bot: in a group only the first part names it

    def private(self, place: str) -> bool:
        return not place.startswith("-")

    def home(self, user: str) -> str:
        return user

    def pace(self, place: str) -> tuple[float, float]:
        return (3.0, 3.0) if self.private(place) else (5.0, 15.0)  # a group takes twenty messages a minute from a bot

    @contextlib.contextmanager
    def _asking(self) -> Iterator[None]:
        try:
            yield
        except TelegramError as exc:
            raise LineError(str(exc), wait=exc.wait, gone=exc.code == 403 or _gone(exc)) from None

    @staticmethod
    def _keys(buttons: Rows | None) -> list[list[dict[str, str]]]:
        return [[{"text": label, "callback_data": data} for label, data in row] for row in buttons or []]

    @staticmethod
    def _say(text: str, ready: bool, put: Callable[[str, bool], Any]) -> Any:
        """``put(text, html)`` with Telegram's markup, or as plain text when it does not take that."""
        marked = text if ready else to_html(text)
        if len(marked) <= LIMIT:
            try:
                return put(marked, True)
            except TelegramError as exc:
                if exc.code != 400 or _gone(exc) or "not modified" in str(exc):
                    raise
        return put((html.unescape(re.sub(r"</?[a-z][^>]*>", "", text)) if ready else text)[:LIMIT], False)

    def send(self, place: str, text: str, buttons: Rows | None = None, *, ready: bool = False) -> str:
        with self._asking():
            sent = self._say(text, ready, lambda t, marked: self.api.send_message(
                int(place), t, html=marked, buttons=self._keys(buttons) or None))
        return str((sent or {}).get("message_id") or "")

    def edit(self, place: str, mid: str, text: str, buttons: Rows | None = None, *, ready: bool = False) -> None:
        api = self.quick if ready else self.api
        with self._asking():
            try:
                self._say(text, ready, lambda t, marked: api.edit_message(int(place), int(mid), t, html=marked,
                                                                          buttons=self._keys(buttons)))
            except TelegramError as exc:
                if "not modified" not in str(exc):  # (it says that already)
                    raise

    def delete(self, place: str, mid: str) -> None:
        with self._asking():
            self.api.delete_message(int(place), int(mid))

    def whisper(self, place: str, user: str, text: str, buttons: Rows | None = None) -> bool:
        """In a group nothing can be shown to one person: it goes to their own chat, when they have one with the bot."""
        try:
            return bool(self.send(self.home(user), text, buttons))
        except LineError as exc:
            if exc.gone:
                return False
            raise

    def unbutton(self, press: Press) -> None:
        with self._asking():
            self.api.edit_buttons(int(press.place), int(press.mid), [])

    def send_file(self, place: str, name: str, data: bytes, caption: str = "", buttons: Rows | None = None) -> str:
        with self._asking():
            sent = self.api.send_document(int(place), name, data, caption, self._keys(buttons) or None)
        return str((sent or {}).get("message_id") or "")

    def fetch(self, file: dict[str, Any]) -> bytes:
        with self._asking():
            path = str(self.api.get_file(str(file["id"])).get("file_path") or "")
            return self.api.download(path, self.takes)

    def busy(self, place: str) -> None:
        with self._asking():
            self.quick.typing(int(place))

    def name_of(self, user: str) -> str:
        return self.names.get(user, "")

    def way_in(self, code: str) -> str:
        return f"https://t.me/{self.username}?start={code}" if self.username else ""

    def mark(self) -> tuple[Callable[[str], str], Callable[[str], str], Callable[[str], str]]:
        return (lambda s: f"<b>{s}</b>"), (lambda s: f"<i>{s}</i>"), escape

    def mask(self, text: str) -> str:
        return without(text, [self.api.token])

    # -- what comes ----------------------------------------------------------------------------------------------------
    def incoming(self, update: dict[str, Any]) -> Incoming | None:
        """A message as the office takes it; None for one that is not for the bot: another bot's, or one in a group that
        does not name it."""
        msg = update.get("message") or {}
        sender, chat = msg.get("from") or {}, msg.get("chat") or {}
        user, place = str(sender.get("id") or ""), str(chat.get("id") or "")
        text, group = str(msg.get("text") or msg.get("caption") or ""), str(msg.get("media_group_id") or "")
        pressed = KEYS.get(text.strip(), "")  # a button of the keyboard at the bottom
        if not user or not place or sender.get("is_bot") or not (
                self.private(place) or pressed or addressed(msg, text, self.username) or group in self.albums):
            return None
        if group and group not in self.albums:
            self.albums.append(group)
        if len(self.names) > NAMES:
            self.names.clear()
        self.names[user] = " ".join(str(sender.get(k) or "") for k in ("first_name", "last_name")).strip()
        name, rest = (pressed, "") if pressed else command(text, self.username)
        media, reply = media_of(msg), msg.get("reply_to_message") or {}
        author = reply.get("from") or {}
        return Incoming(
            key=f"{place}:{msg.get('message_id')}", place=place, user=user, name=self.names[user],
            text=f"/{name} {rest}".strip() if name else unmention(text, self.username),
            files=[{"id": media["file_id"], "name": media["name"], "size": media["size"], "kind": media["kind"]}]
            if media else [],
            quoted=str(reply.get("text") or reply.get("caption") or "").strip(),
            quoted_mine=bool(author.get("is_bot")
                             and str(author.get("username") or "").lower() == self.username.lower()),
            forwarded=any(msg.get(k) for k in FORWARDED),
            group=group, lang=str(sender.get("language_code") or ""))


def _gone(exc: TelegramError) -> bool:
    return any(x in str(exc).lower() for x in GONE)


def press(office: Office, line: TelegramLine, cq: dict[str, Any]) -> None:
    """A press of one of the office's buttons, in a thread of its own: an answer Telegram is slow to take in one chat
    keeps nobody else waiting."""
    msg = cq.get("message") or {}
    user, place = (cq.get("from") or {}).get("id"), (msg.get("chat") or {}).get("id")

    def work() -> None:
        said = ""
        try:
            if user and place:
                said = office.press(Press(str(user), str(place), str(msg.get("message_id") or 0),
                                          str(cq.get("data") or ""), str(msg.get("text") or msg.get("caption") or "")))
        finally:
            with contextlib.suppress(TelegramError):
                line.api.answer_callback(str(cq.get("id") or ""), office.mask(said)[:200])
    office.job(work)


def menu(names: Iterable[str], language: str) -> dict[str, str]:
    return {name: words.say(language, f"menu.{name}") for name in names}


def put_menu(api: TelegramApi, make: Callable[[str], dict[str, str]], language: str, chat: int = 0) -> None:
    """Telegram's list of the bot's words, in the config's language, or in the one each person has Telegram in."""
    api.set_commands(make(language), chat)
    if language not in words.LANGUAGES:
        api.set_commands(make("ru"), chat, "ru")


class Beside(Office):
    """The office in the bot of the workspace's own agent. Whoever may write to that agent finds it among the employees,
    and reaches it when nobody else was chosen; what is for it goes to the bot it always had."""

    def __init__(self, company: "Company", line: TelegramLine, bot: "CompanyBot") -> None:
        self.bot = bot
        super().__init__(company, line)

    def open_to(self, who: Person) -> list[Employee]:
        return [*super().open_to(who), *([self.company.own_agent()] if self.bot.insider(who) else [])]

    def current(self, place: str, here: Iterable[Employee]) -> Employee | None:
        here = list(here)
        return super().current(place, here) or next((e for e in here if e.id == OWN), None)

    def give(self, n: int, at: At, e: Employee, p: dict[str, Any]) -> None:
        if e.id != OWN:
            super().give(n, at, e, p)
        elif self.talks.move(n, "done"):
            self.bot.enqueue(int(at.place), int(at.user), str(p.get("text") or ""))


class CompanyBot(TelegramBot):
    """The workspace's bot, with the company beside its own agent."""

    def __init__(self, company: "Company", api: TelegramApi, *, store: Store | None = None) -> None:
        super().__init__(company.engine, api, store=store, clock=company.clock)
        self.company = company
        self.line = TelegramLine(api)
        self.office = Beside(company, self.line, self)
        self.asked_at: dict[int, float] = {}  # a chat → when the own agent asked something its next message answers
        self.album = ("", False)  # the last album, and whether it went to the own agent: its parts stay together
        self.manned = False  # whether there is a company, as the menu shows it
        company.on_forget.append(self.forget)

    # -- who may write to the workspace's own agent ---------------------------------------------------------------------
    def insider(self, who: Person | None) -> bool:
        """By a right of theirs, or by the config's list. A person who is switched off may not, whatever it says."""
        if who is None or not who.active:
            return False
        return self.company.may(who, "workspace") or any(
            p is not None and p.id == who.id for p in (self.office.known(str(i)) for i in self.ids("allow_users")))

    def allowed(self, user: int) -> bool:
        return self.insider(self.office.known(str(user)))

    def admin(self, user: int) -> bool:
        who, admins = self.office.known(str(user)), self.ids("admins")
        return self.insider(who) and (self.company.may(who, "workspace") or not admins or user in admins)

    # -- life -----------------------------------------------------------------------------------------------------------
    def start(self) -> None:
        super().start()
        self.line.username = self.username
        with _as_telegram():
            self.office.start()

    def stop(self) -> None:
        self.stopping.set()
        if self.forget in self.company.on_forget:
            self.company.on_forget.remove(self.forget)
        self.office.stop()
        super().stop()

    def poll_once(self, timeout: int = 50) -> int:
        if self.company.in_use() != self.manned:  # the first employee, person or invitation, or the last of them gone
            with contextlib.suppress(TelegramError):
                self.put_commands()
        return super().poll_once(timeout)

    def wait_idle(self, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:  # (each hands work to the other)
            if super().wait_idle(0.05) and self.office.wait_idle(0.05) and super().wait_idle(0.01):
                return True
        return False

    def put_commands(self) -> None:
        """The own agent's words for whoever may write to it, the office's for everybody else."""
        self.manned, language = self.company.in_use(), str(self.cfg.get("language") or "")

        def whole(lang: str) -> dict[str, str]:
            return {**COMMANDS, **menu(("employees", *MANAGE, "preferences", "forget_me"), lang)}
        if not self.manned:
            put_menu(self.api, whole, language)
            return
        put_menu(self.api, lambda lang: menu(MENU, lang), language)
        for who in self.company.everyone():
            user = self.company.handle(who.id, self.line.channel)
            manages = who.active and (self.company.may(who, "employees") or self.company.may(who, "people"))
            if user and (self.insider(who) or manages):
                with contextlib.suppress(TelegramError):  # somebody who has not opened a chat with the bot yet
                    put_menu(self.api, whole if self.insider(who) else lambda lang: menu((*MENU, *MANAGE), lang),
                             language, int(user))

    def t(self, key: str, **kw: Any) -> str:
        said = super().t(key, **kw)
        return f"{said}\n\n{words.say(str(self.cfg.get('language')), 'chat.help.company')}" if key == "help" else said

    # -- whose a message is ---------------------------------------------------------------------------------------------
    def receive(self, update: dict[str, Any]) -> None:
        after = str(int(update.get("update_id") or 0) + 1)
        cq = update.get("callback_query")
        if cq:
            if not str(cq.get("data") or "").startswith("co:"):
                super().receive(update)
                return
            self.store.put("offset", after)
            press(self.office, self.line, cq)
            return
        m = self.line.incoming(update)
        if m is None:
            self.store.put("offset", after)
            return
        if m.group and m.group == self.album[0]:
            own = m.text if self.album[1] else None
        else:
            own = self.for_own(m, self.office.known(m.user))
        if m.group:
            self.album = (m.group, own is not None)
        if own is None:
            self.office.take(m)  # it is kept before the offset moves on, and known by its id when it comes again
            self.store.put("offset", after)
            return
        if own != m.text:  # "My own agent: …" is told without the name
            msg = dict(update["message"])
            msg["caption" if "caption" in msg else "text"] = own if self.line.private(m.place) else \
                f"@{self.username} {own}"
            update = {**update, "message": msg}
        super().receive(update)

    def for_own(self, m: Incoming, who: Person | None) -> str | None:
        """What a message says to the workspace's own agent, or None when it is the company's."""
        chat, (name, rest) = int(m.place), ("", "") if m.forwarded else command(m.text)
        if not self.insider(who):
            if who is not None and not who.active:
                return None
            pairs = name == "start" and rest and not INVITE.search(rest.upper()) and self.store.get("pair")
            alone = who is None and not self.company.in_use() and not INVITE.search(m.text.upper())
            return m.text if pairs or alone else None
        assert who is not None
        if name in COMMANDS and name not in BOTH:
            return m.text
        word, more = office_word(m.text) if not m.files and not m.forwarded else ("", "")
        if word in ("employees", "preferences", "forget") or (word in MANAGE and (name or not more)):
            return None
        here = self.office.open_to(who)
        chosen = self.office.current(m.place, here)
        own = chosen is None or chosen.id == OWN
        if name:
            going = m.place in self.office.going
            if name == "stop" and going != (chat in self.running):  # what runs is what is stopped
                own = not going
            return m.text if own else None
        asked, there = self.office.awaits(m.place, who.id), self.own_awaits(chat)
        if (asked or there) and m.text.strip() and not m.files:  # the last question is what is answered
            return None if asked >= there else m.text
        if not m.forwarded:
            lang = self.office.language(m.place)
            named, said = by_name(m.text, [(e, self.office.title(e, lang)) for e in here])
            if named is not None and (named.id != OWN or not said):
                return None
            if named is not None:
                self.office.choose(m.place, OWN)
                return said
            if self.company.may(who, "employees") and self.office.other(m.text, here, lang) is not None:
                return None  # one that is closed to them: they are told why, and it is no task for the own agent
            if HIRE.search(m.text) and not m.files and self.line.private(m.place) \
                    and self.company.may(who, "employees"):
                return None
        return m.text if own else None

    def own_awaits(self, chat: int) -> float:
        """When the own agent asked something in a chat that its next message answers; 0 when it did not."""
        return self.asked_at.get(chat, 1.0) if chat in self.questions or self.store.get(f"fix.{chat}") else 0.0

    def ask(self, chat: int, question: str, question_id: str = "", options: list[str] | None = None) -> str | None:
        self.asked_at[chat] = self.clock()
        return super().ask(chat, question, question_id, options)

    def on_reply(self, cq: dict[str, Any], user: int, data: str) -> None:
        self.asked_at[int(((cq.get("message") or {}).get("chat") or {}).get("id") or 0)] = self.clock()
        super().on_reply(cq, user, data)

    # -- how a person likes answers, from the own agent too ---------------------------------------------------------------
    def _at(self, chat: int, user: int) -> At | None:
        who = self.office.known(str(user))
        return At(str(chat), who, str(user), self.office.language(str(chat))) if who is not None else None

    def personal(self, user: int) -> dict[str, Any]:
        who = self.office.known(str(user))
        wishes = self.company.wishes(who) if who is not None else []
        return {"_preferences": wishes} if wishes else {}

    def wished(self, chat: int, user: int, text: str) -> bool:
        at = self._at(chat, user)
        return at is not None and self.office.wish(at, self.engine, text)

    def remarked(self, chat: int, user: int, run_id: str, text: str) -> None:
        at = self._at(chat, user)
        if at is None:
            return
        found = self.company.corrected(self.engine, at.who, text, employee=OWN, run_id=run_id, language=at.lang)
        if found:
            self.office.propose(at, found)

    def forget(self, who: Person) -> dict[str, Any]:
        """"Forget me" (NG-1345), for what this bot itself keeps of a person's private chat with the own agent: what was
        said there and the files they sent go; the runs are named, and the company forgets them."""
        runs, files = [], 0
        idents = {h["ident"] for h in self.company.handles(who.id) if h["channel"] == self.line.channel}
        for ident in {*idents, self.company.handle(who.id, self.line.channel)}:
            if not ident.isdigit():
                continue
            chat, sent = int(ident), self.engine.workspace.project_root / FILES / ident
            runs += [str(row["run_id"]) for row in self.store.q("SELECT run_id FROM history WHERE chat_id=?", (chat,))
                     if row["run_id"]]
            files += sum(1 for p in sent.rglob("*") if p.is_file()) if sent.is_dir() else 0
            shutil.rmtree(sent, ignore_errors=True)
            self.store.tx([("DELETE FROM history WHERE chat_id=?", (chat,)),
                           ("DELETE FROM updates WHERE chat_id=? AND status NOT IN ('pending', 'steered')", (chat,)),
                           ("DELETE FROM outbox WHERE chat_id=? AND status='sent'", (chat,)),
                           *[("DELETE FROM state WHERE key=?", (f"{k}.{chat}",)) for k in KEPT]])
        return {"runs": runs, "files": files}


@contextlib.contextmanager
def _as_telegram() -> Iterator[None]:
    try:
        yield
    except LineError as exc:
        raise TelegramError(str(exc)) from None


class OfficeBot:
    """The bot of one employee (``telegram_token_env``): whoever may talk to it writes to it there, and to nobody else."""

    def __init__(self, company: "Company", api: TelegramApi, employee: str) -> None:
        self.api = api
        self.line = TelegramLine(api)
        self.office = Office(company, self.line, employee=employee)
        self.stopping = threading.Event()

    def start(self) -> None:
        self.line.username = str(self.api.get_me().get("username") or "")
        with contextlib.suppress(TelegramError):
            put_menu(self.api, lambda lang: menu(MENU[1:], lang), str(self.office.cfg.get("language") or ""))
        with _as_telegram():
            self.office.start()

    def receive(self, update: dict[str, Any]) -> None:
        cq, m = update.get("callback_query"), self.line.incoming(update)
        if cq:
            press(self.office, self.line, cq)
        elif m is not None:
            self.office.take(m)
        self.office.talks.put("", "offset", str(int(update.get("update_id") or 0) + 1))

    def poll_once(self, timeout: int = 50) -> int:
        updates = self.api.get_updates(int(self.office.talks.get("", "offset") or 0), timeout)
        for update in updates:
            self.receive(update)
        return len(updates)

    def serve_forever(self, timeout: int = 50) -> None:
        self.start()
        while not self.stopping.is_set():
            try:
                self.poll_once(timeout)
            except TelegramError as exc:
                if exc.code in (401, 404, 409):
                    raise
                self.office.failed(exc)
                self.stopping.wait(5)

    def stop(self) -> None:
        self.stopping.set()
        self.office.stop()
