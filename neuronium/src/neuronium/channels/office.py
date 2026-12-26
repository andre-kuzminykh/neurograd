"""The company's AI employees in a messenger (NG-1323…1329, NG-1335, NG-1341…1345; docs/COMPANY.md).

``Office`` is the conversation, the same one in Telegram and in Slack: who writes (nobody unknown gets past the door), which
employee answers, what a button means, who is asked for a yes, how a person likes answers. It knows no messenger: a ``Line``
brings what was written and pressed, and sends. It decides nothing about rights: the company does (``company.Company``), for
every press anew, so a button gives nobody a right they do not have. What was said, and what has still to be answered or
sent, is in the company's file (``company.talks``), so a restart loses nothing and answers nothing twice.

Each place (a private chat, a thread, a group) has two queues. The first takes each message as it comes: a word of the
bot's own, the answer to a question, an addition to the task that runs, else a task for an employee. The second does the
tasks, one after another.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

from .. import prompts
from ..company import words
from ..company.access import Action, Decision, Employee, Person, decide, limits_of, offered
from ..company.db import private_folder
from ..company.desk import OWN, Answered, Yes
from ..company.directory import INVITE, INVITE_DAYS, Refused, _age
from ..company.prefs import a_wish
from ..company.staff import DRAFT_KITS, KITS, kits_of, shape, unpack
from ..company.talks import KEEP_DAYS, TOKENS, TURNS, Talks
from ..models.speech import SpeechError, transcribe
from ..store import loads
from ..tools.base import Tool, ToolCtx, ToolError, schema
from ..tools.builtin import PEOPLE_DIR, _safe, hide_secrets, reach
from ..util import clip, human, new_id, now, short_hash
from .common import MAX_INPUT, MAX_PARTS, MAX_SUMMARY, alive, moves, plain_error, safe_name, split
from .line import Incoming, Lanes, Line, LineError, Live, Press, Rows

if TYPE_CHECKING:  # pragma: no cover
    from ..company import Company
    from ..engine import Engine

ASIDE = 900.0  # seconds a question of the bot's own ("what was wrong?") waits; later a message is a task again
POLL = 2.0  # seconds between looks at what other processes of the company ask and answer
GRACE = 3.0  # seconds a yes asked elsewhere (a terminal) waits there alone before it is asked in the messenger too
LEASE = 90.0  # seconds a process that stopped without a word still counts as the one that serves a bot
RETRY, TRY_FOR = 30.0, 86400.0  # seconds before an answer that did not go is sent again, and for how long
ALBUM_WAIT = 1.5  # seconds to wait for the rest of an album
SHOWN = 24  # employees listed at once
TRIES = 2  # how often a task that ends with the whole process is begun
LANGUAGE = {"en": "English", "ru": "Russian"}
ACT = re.compile(r"co:([a-z]):([\w.-]{0,40})(?::([\w-]{0,40}))?")

# the bot's own words, as a whole message, with or without "/"
COMMANDS: dict[str, tuple[str, ...]] = {
    "help": ("help", "start", "помощь", "справка"),
    "employees": ("employees", "сотрудники"),
    "new": ("new", "new chat", "новый", "новый разговор", "новый диалог", "заново"),
    "stop": ("stop", "стоп", "остановись", "останови"),
    "status": ("status", "статус"),
    "preferences": ("preferences", "предпочтения"),
    "forget": ("forget me", "forget_me", "забудь меня"),
    "hire": ("hire", "нанять", "найми"),
    "invite": ("invite", "пригласить", "пригласи"),
}
# what a manager writes when they want somebody new, without the word for it: offered by a button, never done by itself
HIRE = re.compile(
    r"(?:\b(?:i|we) |^\W*)need (?:someone|somebody|an? (?:new )?(?:ai )?(?:employee|assistant|agent)) (?:who|to|that|for)\b"
    r"|\bhire (?:me |us )?(?:someone|somebody|an? (?:new )?(?:ai )?(?:employee|assistant))\b"
    r"|(?:\b(?:мне|нам) |^\W*)нуж(?:ен|на|но|ны)\s+(?:новый |новая )?(?:ии[- ])?(?:сотрудни\w+|помощни\w+|кто-то|тот)\b"
    r"|\bсозда(?:й|йте|ть) (?:нового )?(?:ии[- ])?сотрудника\b", re.I)


@dataclass(frozen=True)
class At:
    """Who says something, where, by which id of the messenger, and in which language they are answered."""

    place: str
    who: Person
    user: str
    lang: str


@dataclass
class Going:
    """The task that runs in a place now."""

    run_id: str
    person: str
    employee: str
    engine: "Engine"
    live: Live
    started: float
    added: list[tuple[int, int, str]] = field(default_factory=list)  # (message, its number in the run, what was added)
    heard: set[int] = field(default_factory=set)  # the additions some part of the run read
    told: list[tuple[str, str]] = field(default_factory=list)  # what it asked its person, and the answers
    stopped: bool = False


class Say(Exception):
    """Something to tell the person in place of doing the task."""


class Office:
    """One bot of the company. ``employee``: whose own bot it is ("" for the one where everybody can be reached); ``own``:
    whether whoever may use the workspace itself reaches its own agent here too."""

    def __init__(self, company: "Company", line: Line, *, employee: str = "", own: bool = False) -> None:
        self.company, self.line, self.employee, self.own = company, line, employee, own
        self.talks, self.asks = Talks(company, line.name), Talks(company, "asks")
        self.stopping = threading.Event()
        self.lock = threading.RLock()
        self.errors: list[str] = []
        self.front, self.work = Lanes("desk", self.stopping, self.failed), Lanes("task", self.stopping, self.failed)
        self.going: dict[str, Going] = {}
        self.notes: dict[int, str] = {}  # a message → what was said of it ("I do this next"), gone when it is done
        self.unsent: dict[int, float] = {}  # an answer the messenger did not take → when to try again
        self.parts: dict[int, list[str]] = {}  # its parts that went
        self.later: dict[tuple[str, str], float] = {}  # (an approval, a place that did not take it) → when to try again
        self.jobs: set[threading.Thread] = set()
        self.speech_transport: Any = None  # the tests' stand-in for a speech model
        self.album_wait = ALBUM_WAIT
        self.undo: list[Callable[[], Any]] = []
        company.surfaces.append(self)
        company.equip(self._equip)
        if own:
            engine = company.engine
            engine.approver = Yes(company, engine)
            engine.tools.gate = lambda tool, args, ctx: company.gate(engine, tool, args, ctx)
            self._equip(company.own_agent(), engine)

    # == settings and words ===========================================================================================
    @property
    def clock(self) -> Callable[[], float]:
        return self.company.clock

    @property
    def cfg(self) -> dict[str, Any]:
        return (self.company.engine.workspace.config.get("channels") or {}).get(self.line.channel) or {}

    def language(self, place: str, text: str = "", theirs: str = "") -> str:
        """The language of the bot's own words: the config's, else the one written in here last (a command and a code are
        in none), else ``theirs``: the one the person has the messenger in."""
        fixed = str(self.cfg.get("language") or "auto").lower()
        if fixed in words.LANGUAGES:
            return fixed
        had = self.talks.get(place, "lang")
        said = "" if text.startswith("/") else INVITE.sub("", text.upper())
        heard = "ru" if re.search("[А-ЯЁ]", said) else "en" if re.search("[A-Z]{3}", said) else had or (
            words.lang(theirs) if theirs else "")
        if heard and heard != had:
            self.talks.put(place, "lang", heard)
        return heard or "en"

    @staticmethod
    def say(lang: str, key: str, **kw: Any) -> str:
        return words.say(lang, f"chat.{key}", **kw)

    def title(self, e: Employee, lang: str) -> str:
        return _plain(e.name) or (words.say(lang, "own_agent") if e.id == OWN else e.id)

    def mask(self, text: str) -> str:
        return self.line.mask(hide_secrets(text, self.company.engine.workspace.env))

    def failed(self, exc: BaseException) -> None:
        self.errors.append(self.mask(f"{type(exc).__name__}: {exc}"))
        del self.errors[:-200]

    # == life ============================================================================================================
    def start(self) -> None:
        """Takes the bot (one process serves it), ends what died with an earlier process, and goes on with what that one
        left: answers not sent, messages not answered."""
        held = loads(self.talks.get("", "lease"), {}) or {}
        if held.get("until", 0) > self.clock() and held.get("pid") != os.getpid() and alive(held.get("pid")):
            raise LineError(f"another process ({held.get('pid')}) serves this bot already")
        self._renew()
        self.company.settle()
        days = self.company.settings.get("keep_days")
        self.talks.forget_old(KEEP_DAYS if days is None else float(days))
        self._forget_files(KEEP_DAYS if days is None else float(days))
        for fact in self.talks.facts("told."):
            if float(fact["value"] or 0) < self.clock() - 86400:
                self.talks.put(fact["chat"], fact["key"], "")
        for fact in self.talks.facts("status"):
            self._drop(fact["chat"], fact["value"])  # what a crash left on the screen
            self.talks.put(fact["chat"], fact["key"], "")
        for row in self.talks.to_send():
            self.flush(int(row["id"]))
        for row in self.talks.messages("steered"):  # the task it was added to is gone
            self.talks.move(row["id"], "waiting", was="steered")
        for row in self.talks.messages("waiting"):
            self.work.put(row["chat"], lambda n=row["id"]: self.handle(n))
        for row in self.talks.messages("new"):
            self.front.put(row["chat"], lambda n=row["id"]: self.hear(n))
        threading.Thread(target=self._watch, daemon=True, name=f"office-{self.line.name}").start()

    def stop(self) -> None:
        """Stops the tasks that run; each goes on from where it was when the bot starts again."""
        self.stopping.set()
        for going in list(self.going.values()):
            going.engine.cancel(going.run_id, "the bot is stopping")
        for undo in self.undo:
            undo()
        for held, mine in ((self.company.surfaces, self), (self.company.on_engine, self._equip)):
            if mine in held:
                held.remove(mine)  # type: ignore[attr-defined]
        end = time.monotonic() + 10
        while time.monotonic() < end and (self.going or any(j.is_alive() for j in list(self.jobs))):
            time.sleep(0.02)
        self.talks.put("", "lease", "")

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """True when nothing waits and nothing runs (for tests)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.front.idle() and self.work.idle() and not self.jobs:
                return True
            time.sleep(0.005)
        return False

    def _renew(self) -> None:
        self.talks.put("", "lease", json.dumps({"pid": os.getpid(), "until": self.clock() + LEASE}))

    def _watch(self) -> None:
        while not self.stopping.wait(POLL):
            try:
                self._renew()
                self.look()
            except Exception as exc:  # noqa: BLE001 - the next look may do better
                self.failed(exc)

    def look(self) -> None:
        """What other processes of the company ask for (a task given over the API, in another messenger), and what became
        of what is shown here; and an answer that did not go."""
        waiting = {row["id"]: row for row in self.company.approvals()}
        for row in waiting.values():  # (whoever sits where it was asked may be about to answer it)
            if row["run_id"] in self.company.live or _age(row["created"], now()) >= GRACE:
                self.opened(row)
        shown = {fact["key"].partition(":")[2] for prefix in ("ask:", "wait:") for fact in self.talks.facts(prefix)}
        for aid in shown - set(waiting):
            self.closed(self.company.approval(aid) or {"id": aid, "status": "withdrawn"})
        self.later = {key: at for key, at in self.later.items() if key[0] in waiting}
        for oid, at in list(self.unsent.items()):
            if at <= self.clock():
                self.flush(oid)

    def _forget_files(self, days: float) -> None:
        """Deletes the files people sent that are past their time, with the folders they leave empty."""
        if days <= 0:
            return
        cut = self.clock() - days * 86400
        folders = [self.company.folder_of(e) / PEOPLE_DIR for e in self.company.employees()]
        for folder in folders + ([self._sent_to_own()] if self.own else []):
            for path in sorted(folder.rglob("*"), reverse=True) if folder.is_dir() else ():
                try:
                    if path == folder / ".gitignore":  # (``private_folder``)
                        continue
                    if path.is_file() and not path.is_symlink() and path.stat().st_mtime < cut:
                        path.unlink()
                    elif path.is_dir() and not path.is_symlink() and not any(path.iterdir()):
                        path.rmdir()
                except OSError:
                    continue

    def job(self, work: Callable[[], Any]) -> None:
        """Work a word or a press starts that may take a while (a draft, learning from a verdict)."""
        def run() -> None:
            try:
                work()
            except Exception as exc:  # noqa: BLE001 - the chat goes on
                self.failed(exc)
            finally:
                with self.lock:
                    self.jobs.discard(thread)

        thread = threading.Thread(target=run, daemon=True, name="office-job")
        with self.lock:
            self.jobs.add(thread)
        thread.start()

    # == what is sent =====================================================================================================
    def tell(self, place: str, text: str, buttons: Rows | None = None) -> str:
        """One message; its id, "" when it did not go."""
        try:
            return self.line.send(place, self.mask(text), buttons)
        except LineError as exc:
            self.failed(exc)
            return ""

    def quietly(self, at: At, text: str, buttons: Rows | None = None, *, otherwise: str = "private") -> bool:
        """Something for this person alone: in a private chat as it is, elsewhere so that nobody else there sees it.
        Where that cannot be done, the line ``otherwise`` says so, without what it is about."""
        if self.line.private(at.place):
            return bool(self.tell(at.place, text, buttons))
        try:
            done = self.line.whisper(at.place, at.user, self.mask(text), buttons)
        except LineError as exc:
            self.failed(exc)
            done = False
        if not done and otherwise:
            self.tell(at.place, self.say(at.lang, otherwise))
        return done

    def edit(self, place: str, mid: str, text: str, buttons: Rows | None = None) -> None:
        try:
            if mid:
                self.line.edit(place, mid, self.mask(text), buttons)
        except LineError as exc:
            self.failed(exc)

    def settle(self, press: Press, text: str, buttons: Rows | None = None) -> None:
        try:
            self.line.settle(press, self.mask(text), buttons)
        except LineError as exc:
            self.failed(exc)

    def unbutton(self, press: Press) -> None:
        try:
            self.line.unbutton(press)
        except LineError as exc:
            self.failed(exc)

    def _drop(self, place: str, mid: str) -> None:
        try:
            if mid:
                self.line.delete(place, mid)
        except LineError:
            pass

    def answer(self, place: str, text: str, n: int = 0, *, rows: Rows | None = None, head: str = "",
               turn: dict[str, Any] | None = None) -> None:
        """An answer, kept with its message marked as answered in one write and then sent: a crash between the two sends
        it after a restart, and never does the task again. ``head``: who answers, where several can."""
        self.flush(self.talks.answer(place, self.mask(text), number=n, extra={"rows": rows, "head": head}, turn=turn))

    def flush(self, oid: int) -> None:
        """Sends an answer that waits: in parts when it is long, as a file when it is very long."""
        row = self.talks.one_to_send(oid)
        if row is None:
            self.unsent.pop(oid, None)
            return
        place, rows, head = row["chat"], row["extra"].get("rows"), row["extra"].get("head")
        rows = [[(str(label), str(data)) for label, data in line] for line in rows] if rows else None
        parts = split(f"*{head}*\n\n{row['text']}" if head else row["text"])
        sent = self.parts.setdefault(oid, [])
        try:
            if len(parts) > MAX_PARTS:
                sent.append(self.line.send_file(place, "answer.md", row["text"].encode("utf-8"), clip(parts[0], 900), rows))
            else:
                for i in range(len(sent), len(parts)):
                    sent.append(self.line.send(place, parts[i], rows if i == len(parts) - 1 else None))
        except LineError as exc:
            self.failed(exc)
            if not exc.gone and self.clock() - float(row["created"]) < TRY_FOR:
                self.unsent[oid] = self.clock() + max(RETRY, exc.wait)
                return
        self.unsent.pop(oid, None)
        self.talks.was_sent(oid, self.parts.pop(oid, []))

    # == the door ==========================================================================================================
    def known(self, user: str) -> Person | None:
        try:
            return self.company.by_handle(self.line.channel, user)
        except ValueError:  # an id no person can have
            return None

    def shut(self, who: Person | None) -> Decision | None:
        """Why somebody is not let in at all, or None."""
        d = decide(who, None, Action("talk"), roles=self.company.roles())
        return d if d.reason in ("unknown", "inactive", "no_role") else None

    def take(self, m: Incoming) -> None:
        """A message, as it comes. A known person's is kept here and now, so the messenger can be told that it came; the
        rest is done in the place's own queue. Nothing of anybody else's is kept."""
        who = self.known(m.user)
        if who is None or self.shut(who) is not None:
            self.front.put(m.place, lambda: self.at_the_door(m, who))
            return
        n = self.talks.receive(m.key, m.place, who.id, {**m.kept(), "user": m.user}, "new")
        if n:  # 0: the messenger sent it again
            self.front.put(m.place, lambda: self.hear(n))

    def at_the_door(self, m: Incoming, who: Person | None) -> None:
        """Somebody unknown, or switched off: a polite line with their own id, once a day. An invitation's code lets them
        in (only from a private chat: in a group others would read it)."""
        lang = self.language(m.place, m.text, m.lang)
        code = INVITE.search(m.text.upper()) if who is None and self.line.private(m.place) else None
        if code:
            person = self.company.use_invite(code.group(1), self.line.channel, m.user, surface=self.line.name,
                                             name=m.name or self.line.name_of(m.user))
            if person is None:
                self.tell(m.place, self.say(lang, "bad_code"))
                return
            at = At(m.place, person, m.user, lang)
            self.tell(m.place, self.say(lang, "welcome", role=person.role) + "\n\n" + self._help(at))
            return
        d = self.shut(who)
        if d is None:  # let in a moment ago, while this waited its turn
            return
        self.company.record(who, "talk", surface=self.line.name, verdict="deny", reason=d.reason,
                            data={"channel": self.line.channel, "ident": m.user} if who is None else None)
        key = f"told.{short_hash(m.user)}"
        if not self.cfg.get("deny_reply", True) or float(self.talks.get("", key) or 0) > self.clock() - 86400:
            return
        self.talks.put("", key, str(self.clock()))
        text = words.reason(lang, Decision("deny", d.reason, detail=m.user))
        if not self.line.private(m.place):
            try:
                if self.line.whisper(m.place, m.user, text):
                    return
            except LineError:
                pass
        self.tell(m.place, text)

    # == a message of somebody the company knows =============================================================================
    def hear(self, n: int) -> None:
        row = self.talks.message(n)
        if row is None or row["status"] != "new":
            return
        place, p, who = row["chat"], row["payload"], self.company.resolve(row["person"])
        text = str(p.get("text") or "").strip()
        if who is None:
            self.talks.move(n, "done")
            return
        at = At(place, who, str(p.get("user") or ""), self.language(place, text, str(p.get("lang") or "")))
        said, theirs = bool(text) and not p.get("files"), bool(p.get("forwarded"))  # somebody else's words are content
        name, rest = command(text, self.company.roles()) if said and not p.get("plain") and not theirs else ("", "")
        if name:
            self.talks.move(n, "done")
            try:
                getattr(self, f"cmd_{name}")(rest, at)
            except Refused as exc:
                self.tell(place, exc.text(at.lang))
            return
        here = self.open_to(who)
        named, rest = by_name(text, [(e, self.title(e, at.lang)) for e in here]) if not self.employee and not theirs \
            else (None, text)
        answer = prompts.forwarded(text) if theirs else rest or text  # ("Suppliers, May" answers "Which month?")
        if said and not p.get("plain") and self.expected(at, answer):
            self.talks.move(n, "done")
            return
        if named is not None:
            if not rest and not p.get("files"):  # the name alone: who answers from now on, and what waits for a choice
                self.talks.move(n, "done")
                self.choose(place, named.id, wide=True)
                self.tell(place, self.say(at.lang, "now", name=self.title(named, at.lang)))
                for m in self.talks.messages("choosing", place):
                    if m["person"] == who.id:
                        self.give(m["id"], at, named, m["payload"])
                return
            self.choose(place, named.id)
            p = {**p, "text": rest}
        elif not theirs and self.named_closed(at, text, here):
            self.talks.move(n, "done")
            return
        elif said and not theirs and not p.get("plain") and not self.employee and HIRE.search(text) \
                and self.line.private(place) and self.company.may(who, "employees"):
            self.talks.move(n, "offered", payload={**p, "plain": True})
            self.tell(place, self.say(at.lang, "hire.offer"), [[(words.say(at.lang, "b.yes"), f"co:n:{n}:y"),
                                                                (words.say(at.lang, "b.answer"), f"co:n:{n}:n")]])
            return
        e = named or self.current(place, here) or (here[0] if len(here) == 1 else None)
        if e is not None:
            self.give(n, at, e, p)
        elif here:
            if said and not theirs and a_wish(text) and self.company.would(who, here[0].id).ok:
                self.job(lambda: self.before_a_choice(n, at, here, p))
            else:
                self.ask_who(n, at, here, p)
        else:
            self.talks.move(n, "done")
            self.tell(place, self.nobody(at))

    def named_closed(self, at: At, text: str, here: list[Employee]) -> bool:
        """Whether a message names an employee that is closed to whoever wrote it, and that is all there is to say. Who
        manages employees is told why; anybody else reads nothing of it, and their message goes on as if the name meant
        nothing here."""
        e = self.other(text, here, at.lang)
        why = self.not_for(at, e) if e is not None else None
        if why is None or not self.company.may(at.who, "employees"):
            return False
        self.tell(at.place, words.reason(at.lang, why))
        return True

    def other(self, text: str, here: Iterable[Employee], lang: str) -> Employee | None:
        """The employee a message names that is not among those ``here``."""
        there = {e.id for e in here}
        return None if self.employee else by_name(
            text, [(e, self.title(e, lang)) for e in self.company.employees() if e.id not in there])[0]

    def not_for(self, at: At, e: Employee) -> Decision | None:
        """Why somebody may not talk to an employee they named or pressed a button for: a line of the record. None: they
        may."""
        d = decide(at.who, e, Action("talk"), roles=self.company.roles())
        if d.ok:
            return None
        self.company.record(at.who, "talk", e.id, surface=self.line.name, verdict="deny", reason=d.reason)
        return d

    def pressed(self, at: At, eid: str) -> Employee | None:
        """The employee of a button, if it is open to whoever pressed it."""
        e = next((x for x in self.open_to(at.who) if x.id == eid), None)
        if e is None and (shut := self.company.employee(eid)) is not None:
            self.not_for(at, shut)
        return e

    def before_a_choice(self, n: int, at: At, here: list[Employee], p: dict[str, Any]) -> None:
        """How somebody likes answers is said to every employee at once: it is kept though none was chosen, and only what
        else they ask waits for the choice."""
        alone = False
        try:
            alone = self.wish(at, self.company.engine, str(p["text"]))
        finally:
            if alone:
                self.talks.move(n, "done")
            else:
                self.ask_who(n, at, here, {**p, "wished": True})

    def open_to(self, who: Person) -> list[Employee]:
        """The employees this person can reach here. One that is not open to them is never named."""
        roles = self.company.roles()
        if self.employee:
            e = self.company.employee(self.employee)
            return [e] if e is not None and decide(who, e, Action("talk"), roles=roles).ok else []
        mine = [self.company.own_agent()] if self.own else []
        return [*self.company.open_to(who), *(e for e in mine if decide(who, e, Action("talk"), roles=roles).ok)]

    def nobody(self, at: At) -> str:
        if self.employee:
            e = self.company.employee(self.employee)
            return words.reason(at.lang, decide(at.who, e, Action("talk"), roles=self.company.roles()))
        return self.say(at.lang, "nobody.manage" if self.company.may(at.who, "employees") and not self.company.employees()
                        else "nobody")

    def current(self, place: str, here: Iterable[Employee]) -> Employee | None:
        """Who was chosen to answer in a place; a thread follows its channel until somebody is chosen in it."""
        for spot in dict.fromkeys((place, self.line.base(place))):
            eid = self.talks.get(spot, "employee")
            found = next((e for e in here if e.id == eid), None)
            if found is not None:
                return found
        return None

    def choose(self, place: str, eid: str, *, wide: bool = False) -> None:
        """``wide``: for the whole channel, when it is said there and not within a task."""
        self.talks.put(place, "employee", eid)
        base = self.line.base(place)
        if base != place and (wide or not self.talks.get(base, "employee")):
            self.talks.put(base, "employee", eid)

    def ask_who(self, n: int, at: At, here: list[Employee], p: dict[str, Any]) -> None:
        asked = any(m["person"] == at.who.id and self.clock() - m["created"] <= ASIDE  # an old question is asked again
                    for m in self.talks.messages("choosing", at.place))
        self.talks.move(n, "choosing", payload=p)
        if asked:  # the buttons are there; this message goes to whoever is chosen, after the one before it
            return
        rows = [[(self.title(e, at.lang), f"co:c:{n}:{e.id}")] for e in here[:SHOWN]]
        text = self.say(at.lang, "who") if self.line.private(at.place) else \
            self.say(at.lang, "who.about", text=clip(_plain(str(p.get("text") or "")), 120))
        self.quietly(at, text, rows, otherwise="who.name")

    def give(self, n: int, at: At, e: Employee, p: dict[str, Any]) -> None:
        """A message goes to an employee: into the task of the same person that runs, else after what waits there."""
        with self.lock:
            going = self.going.get(at.place)
        p = {**p, "employee": e.id}
        if going is not None and going.person == at.who.id and going.employee == e.id and not p.get("group") \
                and not p.get("again") and self.cfg.get("steer", True):
            if self.talks.move(n, "steered", payload=p):
                self.steer(n, at, e, p, going)
            return
        if self.talks.move(n, "waiting", payload=p):
            self.queue(n, at, quiet=bool(p.get("group")))

    def queue(self, n: int, at: At, *, quiet: bool = False) -> None:
        if self.work.put(at.place, lambda: self.handle(n)) and not quiet:
            mid = self.tell(at.place, self.say(at.lang, "queued"))
            with self.lock:
                self.notes[n] = mid

    # -- the bot's own words ---------------------------------------------------------------------------------------------
    def _help(self, at: At) -> str:
        e = self.company.employee(self.employee) if self.employee else None
        if e is not None:
            return self.say(at.lang, "help.one", name=self.title(e, at.lang), does=e.does)
        manage = self.company.may(at.who, "employees") or self.company.may(at.who, "people")
        return self.say(at.lang, "help") + ("\n\n" + self.say(at.lang, "help.manage")
                                            if manage and self.line.private(at.place) else "")

    def cmd_help(self, _rest: str, at: At) -> None:
        self.tell(at.place, self._help(at))

    def cmd_new(self, _rest: str, at: At) -> None:
        for e in self.open_to(at.who):
            self.talks.start_anew(at.place, e.id)
        for key in ("files", "expect"):
            self.talks.put(at.place, f"{key}.{at.who.id}", "")
        self.tell(at.place, self.say(at.lang, "new"))

    def cmd_stop(self, _rest: str, at: At) -> None:
        with self.lock:
            going = self.going.get(at.place)
        self.tell(at.place, self.halt(at, going.run_id) if going else self.say(at.lang, "idle"))

    def halt(self, at: At, run_id: str) -> str:
        """Stops a task, for its own person or whoever sees everybody's work."""
        with self.lock:
            going = next((g for g in self.going.values() if g.run_id == run_id), None)
        if going is None or not self.company.cancel(at.who, run_id, surface=self.line.name):  # raises Refused
            return self.say(at.lang, "idle")
        going.stopped = True
        return self.say(at.lang, "stopping")

    def cmd_status(self, _rest: str, at: At) -> None:
        here = self.open_to(at.who)
        e = self.current(at.place, here) or (here[0] if len(here) == 1 else None)
        with self.lock:
            going = self.going.get(at.place)
        limit = limits_of(at.who, self.company.roles().get(at.who.role)).get("runs_per_day", 0)
        n = self.company.used_today(at.who.id)["runs"]
        self.tell(at.place, self.say(
            at.lang, "status", name=self.title(e, at.lang) if e else "—",
            now=self.say(at.lang, "status.runs", minutes=max(1, int((time.monotonic() - going.started) // 60)))
            if going else self.say(at.lang, "idle"), waiting=max(0, self.work.waiting(at.place) - bool(going)),
            runs=self.say(at.lang, "status.of", n=n, limit=limit) if limit else n))

    def cmd_employees(self, _rest: str, at: At) -> None:
        here = self.open_to(at.who)
        manage = not self.employee and self.company.may(at.who, "employees") and self.line.private(at.place)
        others = [e for e in self.company.employees() if e.id not in {h.id for h in here}] if manage else []
        if not here and not others:
            self.tell(at.place, self.nobody(at))
            return
        now_ = self.current(at.place, here) or (here[0] if len(here) == 1 else None)
        lines, rows = [self.say(at.lang, "list"), ""], []
        for e in [*here, *others][:SHOWN]:
            name = self.title(e, at.lang)
            does = words.say(at.lang, "own_agent.does") if e.id == OWN else _plain(e.does)
            state = "" if e in here else " " + words.say(at.lang, "card.off" if not e.on else "not_open")
            lines.append(self.say(at.lang, "list.now" if now_ is not None and e.id == now_.id else "list.one", name=name,
                                  does=(does + state).strip() or "—"))
            row = [(clip(name, 40), f"co:e:{e.id}")] if e in here and not self.employee else []
            row += [(words.say(at.lang, "b.manage", name=clip(name, 30)), f"co:m:{e.id}")] if manage and e.id != OWN else []
            rows += [row] if row else []
        self.quietly(at, "\n".join(lines), rows or None)

    # -- how a person likes answers ----------------------------------------------------------------------------------------
    def cmd_preferences(self, _rest: str, at: At) -> None:
        text, rows = self._prefs(at)
        self.quietly(at, text, rows)
        for proposal in self.company.proposals(at.who):
            self.propose(at, proposal)

    def _prefs(self, at: At) -> tuple[str, Rows | None]:
        kept = self.company.preferences(at.who)
        if not kept:
            return self.say(at.lang, "prefs.none"), None
        lines = [self.say(at.lang, "prefs"), "", *(f"{i}. {_plain(p['text'])}" for i, p in enumerate(kept, 1)), "",
                 self.say(at.lang, "prefs.more")]
        return "\n".join(lines), [[(f"✖️ {i}. {clip(p['text'], 40)}", f"co:x:{p['id']}")] for i, p in enumerate(kept, 1)]

    def _on_x(self, at: At, ref: str, _more: str, press: Press) -> str:
        self.company.drop_preference(at.who, ref, surface=self.line.name)
        self.settle(press, *self._prefs(at))
        return ""

    def wish(self, at: At, engine: "Engine", text: str) -> bool:
        """A standing wish in what a person writes ("always give me prices with VAT") is kept, with a line that says so and
        a way back (NG-1341). True when the message asked for nothing else."""
        found = self.company.wish_in(engine, at.who, text)
        if found is None:
            return False
        for i, w in enumerate(found.wishes):
            try:
                row = self.company.keep_preference(at.who, w["text"], kind=w["kind"], origin="said", said=text,
                                                   surface=self.line.name, drop=found.drop if i == 0 else ())
            except ValueError as exc:  # thirty of them already
                self.quietly(at, self.say(at.lang, "failed", why=exc))
                continue
            self.quietly(at, self.say(at.lang, "kept", text=_plain(row["text"])),
                         [[(words.say(at.lang, "b.undo"), f"co:w:{row['id']}")]], otherwise="kept.quiet")
        for ref in found.drop if not found.wishes else ():
            row = self.company.undo_preference(at.who, ref, surface=self.line.name)
            self.quietly(at, self.say(at.lang, "taken_back", text=_plain(row["text"])), otherwise="kept.quiet")
        return found.only

    def _on_w(self, at: At, ref: str, _more: str, press: Press) -> str:
        row = self.company.undo_preference(at.who, ref, surface=self.line.name)
        self.settle(press, self.say(at.lang, "taken_back", text=_plain(row["text"])))
        return ""

    def propose(self, at: At, proposal: Mapping[str, Any]) -> None:
        """What a person's own corrections point to, for them to accept or not (NG-1343)."""
        said = ", ".join(f"“{clip(_plain(e['text']), 80)}”" for e in proposal["evidence"][:3])
        self.quietly(at, self.say(at.lang, "propose", said=said, text=_plain(proposal["text"])),
                     [[(words.say(at.lang, "b.yes"), f"co:y:{proposal['id']}:y"),
                       (words.say(at.lang, "b.no"), f"co:y:{proposal['id']}:n")]], otherwise="")

    def _on_y(self, at: At, ref: str, more: str, press: Press) -> str:
        row = self.company.answer_proposal(at.who, ref, more == "y", surface=self.line.name)
        if row is None:
            self.settle(press, self.say(at.lang, "propose.no"))
        else:
            self.settle(press, self.say(at.lang, "kept", text=_plain(row["text"])),
                        [[(words.say(at.lang, "b.undo"), f"co:w:{row['id']}")]])
        return ""

    def cmd_forget(self, _rest: str, at: At) -> None:
        self.quietly(at, self.say(at.lang, "forget"), [[(words.say(at.lang, "b.yes"), f"co:j:{at.who.id}:y"),
                                                        (words.say(at.lang, "b.no"), f"co:j:{at.who.id}:n")]])

    def _on_j(self, at: At, ref: str, more: str, press: Press) -> str:
        if ref != at.who.id:  # somebody else's button: it would delete what is kept of whoever pressed it
            return self.say(at.lang, "not_yours")
        if more != "y":
            self.settle(press, self.say(at.lang, "forget.no"))
            return ""

        def work() -> None:
            out = self.company.forget(at.who, surface=self.line.name)
            self.settle(press, self.say(at.lang, "forget.done", **out))
        self.job(work)
        return ""

    # -- employees, for whoever manages them ---------------------------------------------------------------------------------
    def cmd_hire(self, rest: str, at: At) -> None:
        if not self._manages(at, "employees"):
            return
        if rest:
            self.job(lambda: self.draft(at, rest))
        else:
            self.expect(at.place, at.who.id, "hire", "-")
            self.tell(at.place, self.say(at.lang, "hire.how"))

    def cmd_invite(self, rest: str, at: At) -> None:
        if not self._manages(at, "people"):
            return
        roles = self.company.roles()
        mine = roles[at.who.role].rights if at.who.role in roles else frozenset()
        if rest:
            self.tell(at.place, self._invited(at, rest.split()[0].lower()))
            return
        self.tell(at.place, self.say(at.lang, "invite"), [[(r.name, f"co:i:{r.name}")] for r in roles.values()
                                                          if r.rights <= mine][:SHOWN])

    def _invited(self, at: At, role: str) -> str:
        try:
            row, code = self.company.invite(at.who, role=role, surface=self.line.name)
        except Refused as exc:
            return exc.text(at.lang)
        except ValueError as exc:
            return self.say(at.lang, "failed", why=exc)
        link = self.line.way_in(code)
        return self.say(at.lang, "invited", code=code, days=INVITE_DAYS, role=row["role"]) + (
            "\n\n" + self.say(at.lang, "invited.link", link=link) if link else "")

    def _on_i(self, at: At, ref: str, _more: str, press: Press) -> str:
        if not self.line.private(at.place):
            return self.say(at.lang, "private")
        self.settle(press, self._invited(at, ref))
        return ""

    def _manages(self, at: At, right: str) -> bool:
        """Whether this can be done here by this person; says why not. Codes and drafts are for a private chat."""
        d = decide(at.who, None, Action(right), roles=self.company.roles())
        if not d.ok:
            self.company.record(at.who, right, surface=self.line.name, verdict="deny", reason=d.reason)
            self.tell(at.place, words.reason(at.lang, d))
        elif self.employee or not self.line.private(at.place):
            self.tell(at.place, self.say(at.lang, "private") if not self.employee else self._help(at))
        else:
            return True
        return False

    def _on_n(self, at: At, ref: str, more: str, press: Press) -> str:
        """After "Shall I draft a new employee for this?"."""
        row = self.talks.message(int(ref)) if ref.isdigit() else None
        if row is None or row["person"] != at.who.id or not self.talks.move(row["id"], "done" if more == "y" else "new",
                                                                            was="offered"):
            return self.say(at.lang, "gone")
        self.unbutton(press)
        if more == "y":
            self.job(lambda: self.draft(at, str(row["payload"].get("text") or "")))
        else:
            self.front.put(at.place, lambda: self.hear(row["id"]))
        return ""

    def draft(self, at: At, said: str, *, previous: dict[str, Any] | None = None, edit: str = "") -> None:
        """An employee from a manager's words, shown for a yes (NG-1303); ``edit``: the one it changes."""
        mid = self.tell(at.place, self.say(at.lang, "drafting"))
        try:
            made = self.company.draft_employee(at.who, said, previous=previous, surface=self.line.name,
                                               language=LANGUAGE[at.lang] if previous is None else "")
            old = self.company.find_employee(edit) if edit else None
            e = shape(self._changes(old, made), old) if old is not None else shape(made)
        except Refused as exc:
            self.edit(at.place, mid, exc.text(at.lang))
            return
        except Exception as exc:  # noqa: BLE001 - said in a line; nothing was made
            self.failed(exc)
            self.edit(at.place, mid, self.say(at.lang, "failed", why=clip(str(exc), 300)))
            return
        token = new_id("d")[2:]
        self.talks.put(at.place, f"draft.{at.who.id}", json.dumps({"token": token, "draft": made, "edit": edit},
                                                                  ensure_ascii=False))
        head = self.say(at.lang, "draft.change", name=self.title(e, at.lang)) if edit else self.say(at.lang, "draft")
        self.edit(at.place, mid, "\n".join([head, "", *self._card(e, at.lang), "", self.say(at.lang, "draft.how"),
                                            clip(_plain(e.instructions), 1500)]),
                  [[(words.say(at.lang, "b.save" if edit else "b.create"), f"co:h:{token}:y")],
                   [(words.say(at.lang, "b.change"), f"co:h:{token}:c"), (words.say(at.lang, "b.no"), f"co:h:{token}:n")]])

    def _card(self, e: Employee, lang: str) -> list[str]:
        return [f"**{self.title(e, lang)}** ({e.id})", *(_plain(line) for line in self.company.card(e, lang, full=True))]

    @staticmethod
    def _changes(e: Employee, made: Mapping[str, Any]) -> dict[str, Any]:
        """What a draft changes of an employee there is: its words, and among the harmless tools. What a manager gave it
        by hand (commands, another system, acting without asking) stays."""
        out: dict[str, Any] = {k: made[k] for k in ("name", "does", "instructions") if made.get(k) not in (None, "",
                                                                                                           getattr(e, k))}
        if sorted(made.get("tools") or ()) != sorted(k for k in kits_of(e.tools)[0] if k in DRAFT_KITS):
            harmless = unpack(DRAFT_KITS)
            out["tools"] = [*unpack(made.get("tools") or ()), *(t for t in e.tools if t not in harmless)]
        if sorted(made.get("reads") or ()) != sorted(e.reads):
            out["reads"] = list(made.get("reads") or ())
        if e.mode != "auto" and made.get("mode") in ("ask", "read-only"):
            out["mode"] = made["mode"]
        return out

    def _on_h(self, at: At, ref: str, more: str, press: Press) -> str:
        """Under a draft: y makes it, c says what to change, n lets it go."""
        key = f"draft.{at.who.id}"
        held = loads(self.talks.get(at.place, key), {}) or {}
        if not ref or held.get("token") != ref:
            self.unbutton(press)
            return self.say(at.lang, "draft.gone")
        if more == "c":
            self.expect(at.place, at.who.id, "draft", ref)
            self.tell(at.place, self.say(at.lang, "draft.what"))
            return ""
        if more != "y":
            self.talks.put(at.place, key, "")
            self.settle(press, self.say(at.lang, "draft.no"))
            return ""
        if held.get("edit"):
            old = self.company.find_employee(str(held["edit"]))
            e = self.company.change_employee(at.who, old.id, self._changes(old, held["draft"]), surface=self.line.name)
            said, rows = self.say(at.lang, "changed"), None
        else:
            e = self.company.add_employee(at.who, held["draft"], surface=self.line.name)
            said = self.say(at.lang, "hired", name=self.title(e, at.lang), folder=e.folder, id=e.id)
            rows = [[(words.say(at.lang, "b.talk", name=clip(self.title(e, at.lang), 40)), f"co:e:{e.id}")]]
        self.talks.put(at.place, key, "")
        self.settle(press, "\n".join([*self._card(e, at.lang), "", said]), rows)
        return ""

    def _on_m(self, at: At, ref: str, _more: str, press: Press) -> str:
        """An employee's card, with what a manager can do with it."""
        self.company.check(at.who, Action("employees"), surface=self.line.name, target=ref)
        self.tell(at.place, *self._managed(at, self.company.find_employee(ref)))
        return ""

    def _managed(self, at: At, e: Employee) -> tuple[str, Rows]:
        """The card and its buttons: only those that do something for this person, and why the others are missing."""
        steers = self.company.steers(at.who, e)
        first = [(words.say(at.lang, "b.off"), f"co:o:{e.id}:n")] if e.on else \
            [(words.say(at.lang, "b.on"), f"co:o:{e.id}:y")] if steers.ok else []
        if steers.ok:
            first.append((words.say(at.lang, "b.change"), f"co:g:{e.id}"))
        return "\n".join([*self._card(e, at.lang), *([] if steers.ok else ["", words.reason(at.lang, steers)])]), [
            *([first] if first else []), [(words.say(at.lang, "b.remove"), f"co:z:{e.id}")]]

    def _on_o(self, at: At, ref: str, more: str, press: Press) -> str:
        e = self.company.change_employee(at.who, ref, {"on": more == "y"}, surface=self.line.name)
        self.settle(press, *self._managed(at, e))
        return ""

    def _on_g(self, at: At, ref: str, _more: str, press: Press) -> str:
        self.company.check(at.who, Action("employees"), surface=self.line.name, target=ref)
        e = self.company.find_employee(ref)
        self.company.check(at.who, Action("employees", alone=self.company.alone(e)), surface=self.line.name, target=e.id)
        self.expect(at.place, at.who.id, "change", e.id)
        self.tell(at.place, self.say(at.lang, "draft.what"))
        return ""

    def _on_z(self, at: At, ref: str, more: str, press: Press) -> str:
        """Removing asks once more."""
        self.company.check(at.who, Action("employees"), surface=self.line.name, target=ref)
        e = self.company.find_employee(ref)
        if more == "y":
            self.company.remove_employee(at.who, e.id, surface=self.line.name)
            self.settle(press, self.say(at.lang, "removed", name=self.title(e, at.lang)))
        elif more == "n":
            self.settle(press, *self._managed(at, e))
        else:
            self.settle(press, self.say(at.lang, "remove", name=self.title(e, at.lang)),
                        [[(words.say(at.lang, "b.yes"), f"co:z:{e.id}:y"), (words.say(at.lang, "b.no"), f"co:z:{e.id}:n")]])
        return ""

    # -- who answers -----------------------------------------------------------------------------------------------------------
    def _on_c(self, at: At, ref: str, more: str, press: Press) -> str:
        """An employee chosen for the messages that wait for one."""
        row = self.talks.message(int(ref)) if ref.isdigit() else None
        if row is None or row["person"] != at.who.id:
            return self.say(at.lang, "not_yours" if row else "gone")
        place = row["chat"]
        e = self.pressed(at, more)
        waiting = [m for m in self.talks.messages("choosing", place) if m["person"] == at.who.id]
        if e is None or not waiting:
            self.unbutton(press)
            return self.say(at.lang, "gone")
        self.choose(place, e.id)
        self.settle(press, self.say(at.lang, "now", name=self.title(e, at.lang)))
        there = dataclasses.replace(at, place=place)
        self.front.put(place, lambda: [self.give(m["id"], there, e, m["payload"]) for m in waiting])
        return ""

    def _on_e(self, at: At, ref: str, _more: str, press: Press) -> str:
        e = self.pressed(at, ref)
        if e is None or self.employee:
            return self.say(at.lang, "gone")
        self.choose(at.place, e.id, wide=True)
        self.tell(at.place, self.say(at.lang, "now", name=self.title(e, at.lang)))
        return ""

    # -- what the bot itself asked --------------------------------------------------------------------------------------------
    def expect(self, place: str, pid: str, what: str, ref: str) -> None:
        self.talks.put(place, f"expect.{pid}", json.dumps({"what": what, "id": ref, "at": self.clock()}))

    def awaits(self, place: str, pid: str) -> float:
        """When the bot asked this person something here that their next message answers; 0 when it did not."""
        want = loads(self.talks.get(place, f"expect.{pid}"), {}) or {}
        at = float(want.get("at") or 0)
        return at if want.get("what") == "answer" or self.clock() - at <= ASIDE else 0.0

    def expected(self, at: At, text: str) -> bool:
        """Whether a message answers something the bot asked this person here: a question of a run, why an answer was not
        right or what the right one is, what a draft should be like. It is taken once; an old question is forgotten, and
        the message is a task."""
        want = loads(self.talks.take(at.place, f"expect.{at.who.id}"), {}) or {}
        what, ref = want.get("what"), str(want.get("id") or "")
        if not what or (what != "answer" and self.clock() - float(want.get("at") or 0) > ASIDE):
            return False
        if what == "answer":
            try:
                self.company.answer(at.who, ref, text=text, surface=self.line.name)
            except (KeyError, Refused, Answered):  # nobody waits for it any more
                return False
            return True
        if what == "why":
            self.talks.put(at.place, f"why.{ref}", clip(text, 4000))
            self.rate(at, ref, "-", comment=text)
            self.tell(at.place, self.say(at.lang, "fix.thanks"), [[(words.say(at.lang, "b.redo"), f"co:f:{ref}")]])
            return True
        if what == "right":
            self.talks.put(at.place, f"why.{ref}", clip(text, 4000))
            self.rate(at, ref, "-", correction=text)
            self.tell(at.place, self.say(at.lang, "fix.right"))
            return True
        if not self.company.may(at.who, "employees"):  # taken away since
            return False
        if what == "hire":
            self.job(lambda: self.draft(at, text))
        elif what == "draft":
            held = loads(self.talks.get(at.place, f"draft.{at.who.id}"), {}) or {}
            if held.get("token") != ref:
                self.tell(at.place, self.say(at.lang, "draft.gone"))
            else:
                self.job(lambda: self.draft(at, text, previous=held["draft"], edit=str(held.get("edit") or "")))
        elif what == "change":
            e = self.company.employee(ref)
            if e is None:
                return False
            before = {"id": e.id, "name": e.name, "does": e.does, "instructions": e.instructions, "mode": e.mode,
                      "tools": [k for k in kits_of(e.tools)[0] if k in DRAFT_KITS], "reads": list(e.reads)}
            self.job(lambda: self.draft(at, text, previous=before, edit=e.id))
        return True

    # == a task ===============================================================================================================
    def handle(self, n: int) -> None:
        row = self.talks.message(n)
        if row is None or row["status"] != "waiting":
            return
        p, who = row["payload"], self.company.resolve(row["person"])
        with self.lock:
            note = self.notes.pop(n, "")
        self._drop(row["chat"], note)
        if who is None:
            self.talks.move(n, "done")
            return
        at = At(row["chat"], who, str(p.get("user") or ""), self.language(row["chat"], str(p.get("text") or "")))
        try:
            self._do(n, at, p)
        except Refused as exc:
            self.answer(at.place, exc.text(at.lang), n)
        except Say as exc:
            self.answer(at.place, str(exc), n)
        except Exception as exc:  # noqa: BLE001 - an employee that is gone, a model that is not in the config, a full disk
            self.failed(exc)
            why = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else exc
            self.answer(at.place, self.say(at.lang, "failed", why=plain_error(why)), n)

    def scope(self, at: At) -> str:
        """Whose memory and files a task works with: the person's when they write alone, the place's own where others read
        along, so nothing told in private is said there. Opaque either way."""
        return at.who.id if self.line.private(at.place) else f"place:{short_hash(f'{self.line.name} {at.place}', 12)}"

    def _do(self, n: int, at: At, p: dict[str, Any]) -> None:
        c, eid = self.company, str(p.get("employee") or "")
        if int(p.get("tries") or 0) >= TRIES:
            raise Say(self.say(at.lang, "gave_up"))
        if not c.would(at.who, eid).ok:  # before anything is fetched or a model asked; this says why, and leaves a line
            c.begin(at.who, eid, surface=self.line.name, chat=at.place)
        engine, e, scope = c.engine_of(eid), c.staffed(eid), self.scope(at)
        p, heard = self.take_in(n, at, e, p)
        text, files = str(p.get("text") or ""), list(p.get("kept") or [])
        if files and not text.strip():  # a file alone waits for the word on what to do with it
            self._wait_files(at, eid, files)
            raise Say(self.say(at.lang, "file", names=", ".join(f["name"] for f in files)))
        if not text.strip():
            raise Say(self.say(at.lang, "no_text"))
        if len(text.encode()) > MAX_INPUT:
            raise Say(self.say(at.lang, "too_long"))
        # (not in what the bot sets itself, or has looked at; and somebody else's words are nobody's wish here)
        if not any(p.get(k) for k in ("again", "tries", "wished", "forwarded")) and self.wish(at, engine, text):
            self.talks.move(n, "done")
            return
        files = [*self._waiting_files(at, e), *files]
        router = engine.router
        sees = bool(router.vision(router.role_for("loop"), None))
        seeing = sees and any(f["kind"] == "photo" for f in files)
        task = (prompts.forwarded(text) if p.get("forwarded") else text) + (
            "\n\n" + prompts.files_sent(files, seeing) if files else "")
        before = str(p.get("run") or "")  # a task that ended with the process goes on from where it was, if it can
        resume = str(p.get("resume") or "") or (before if before and engine.resumable(before) else "")
        run_id = resume or new_id("run")
        history, room = self.cfg.get("history"), int(self.cfg.get("context_tokens") or TOKENS)
        cap = TURNS if history is None else int(history)
        earlier = [str(t["question"] or "") for t in self.talks.turns(at.place, eid)[:max(0, cap)]
                   if t["person"] == at.who.id][:3][::-1]
        shared = not self.line.private(at.place)
        work = c.begin(at.who, eid, surface=self.line.name, chat=at.place, scope=scope, run_id=run_id)
        every = self.cfg.get("status_every")
        live = Live(self.line, at.place, at.lang, self.mask, every=None if every is None else float(every),
                    stopping=self.stopping, buttons=[[(words.say(at.lang, "b.stop"), f"co:s:{run_id}")]])
        if heard:
            live.done.append(("st_heard", f"🎤 {self.mask(clip(heard, 200))}"))
        going = Going(run_id, at.who.id, eid, engine, live, time.monotonic())
        with self.lock:
            self.going[at.place] = going
        self.talks.move(n, "waiting", payload={**p, "kept": files, "run": run_id, "tries": int(p.get("tries") or 0) + 1})
        self.talks.put(at.place, "status", live.begin())

        def prepare() -> dict[str, Any]:
            parts, _ = self.talks.earlier(at.place, eid, engine, at.who, cap=cap, tokens=room,
                                          summing=lambda: live.note("st_compact", {}))
            return {"context": "\n\n".join([
                prompts.chat_room(self.line.title, sends=offered(e, "send_file"), sees=sees, shared=shared),
                prompts.chat_style(self.line.title), prompts.person_language(text, earlier), *parts,
                *([prompts.replied(str(p["quoted"]), bool(p.get("quoted_mine")))] if p.get("quoted") else [])])}

        mode = str(self.cfg.get("engine") or "auto")
        harness: dict[str, Any] = {"_request": text, "_earlier": earlier}
        if eid == OWN:
            harness["_permission_mode"] = e.mode
        result, buttons = None, []
        try:
            result = c.carry_out(work, task, harness=harness, resume=bool(resume), added=p.get("added") or (),
                                 prepare=prepare, mode="loop" if seeing else mode if mode in ("plan", "loop") else None)
            answer = self.outcome(at, result)
            buttons = [[("👍", f"co:u:{run_id}"), ("👎", f"co:d:{run_id}")]] if result.ok and result.output is not None \
                else [[(words.say(at.lang, "b.again"), f"co:r:{run_id}")]]
        except Refused as exc:
            answer = exc.text(at.lang)
        except Exception as exc:  # noqa: BLE001 - said in a short line; the run's events keep the rest
            self.failed(exc)
            answer = self.say(at.lang, "failed", why=plain_error(exc))
            buttons = [[(words.say(at.lang, "b.again"), f"co:r:{run_id}")]]
        finally:
            live.end()
            with self.lock:
                self.going.pop(at.place, None)
        try:
            finished = result is not None and result.ok and result.output is not None
            if self.stopping.is_set() and not finished:  # the bot goes down: after a restart the task goes on from here
                self.talks.move(n, "waiting", payload={**p, "kept": files, "run": run_id})
                return
            took = self._rest_of_the_additions(at, e, going, keep=going.stopped and not finished)
            if going.stopped and not finished:
                done = live.summary()
                shown = (["…"] if len(done) > MAX_SUMMARY else []) + done[-MAX_SUMMARY:]
                answer = self.say(at.lang, "stopped", done="\n".join(shown)) if done else self.say(at.lang, "stopped.nothing")
                buttons = [[*([(words.say(at.lang, "b.continue"), f"co:p:{run_id}")] if engine.resumable(run_id) else []),
                            (words.say(at.lang, "b.again"), f"co:r:{run_id}")]]
            several = shared or len(self.open_to(at.who)) > 1
            self.answer(at.place, answer, n, rows=buttons, head=self.title(e, at.lang) if several and not self.employee
                        else "", turn={"employee": eid, "person": at.who.id, "run_id": run_id, "answer": answer,
                                       "question": prompts.with_talk(text, going.told, took), "instead": resume,
                                       "files": [f["path"] for f in files]})
        finally:
            live.remove()  # the answer is there: what led to it goes
            self.talks.put(at.place, "status", "")

    def outcome(self, at: At, result: Any) -> str:
        if not result.ok or result.output is None:
            return self.say(at.lang, "failed", why=plain_error(result.error or result.status))
        answer = result.text().strip() or self.say(at.lang, "empty")
        if not result.passed:  # said, never sent as if it were checked
            why = "; ".join(result.issues[:2]) or f"score {result.score:.2f}"
            answer += "\n\n" + self.say(at.lang, "not_passed", why=clip(why, 300))
        return answer

    # -- what comes with a message --------------------------------------------------------------------------------------------
    def take_in(self, n: int, at: At, e: Employee, p: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """A message with its files fetched and kept (an album's other parts among them) and its voice heard: (what it is
        now, what was heard). It is written back, so a restart does not fetch or hear it again."""
        files = list(p.get("files") or [])
        text = str(p.get("text") or "")
        if p.get("group"):
            self.stopping.wait(self.album_wait)
            for other in self.talks.messages("waiting", at.place):
                q = other["payload"]
                if other["id"] != n and q.get("group") == p["group"] and self.talks.move(other["id"], "done", was="waiting"):
                    files += q.get("files") or []
                    text = text or str(q.get("text") or "")
        if not files:
            return {**p, "text": text}, ""
        heard, kept = "", list(p.get("kept") or [])
        for f in files:
            if int(f.get("size") or 0) > self.line.takes:
                raise Say(self.say(at.lang, "file.big", name=f.get("name"), size=human(self.line.takes)))
            try:
                data = self.line.fetch(f)
            except LineError as exc:
                raise Say(self.say(at.lang, "file.failed", why=clip(str(exc), 200))) from None
            if f.get("kind") == "voice" or (f.get("kind") == "audio" and not text.strip()):
                ws = self.company.engine.workspace
                try:
                    heard = transcribe(ws.config.get("speech") or {}, ws.secret, data, str(f.get("name") or "voice.ogg"),
                                       transport=self.speech_transport)
                except SpeechError as exc:
                    raise Say(self.say(at.lang, "voice.failed", why=str(exc))) from None
                text = f"{text}\n\n{heard}".strip()
            else:
                kept.append(self.keep_file(at, e, f, data))
        out = {**{k: v for k, v in p.items() if k != "files"}, "text": text, "kept": kept}
        self.talks.move(n, "steered" if (self.talks.message(n) or {}).get("status") == "steered" else "waiting", payload=out)
        return out, heard

    def _sent_to_own(self) -> Path:
        return Path(self.company.engine.workspace.project_root) / f"{self.line.channel}-files"

    def keep_file(self, at: At, e: Employee, f: Mapping[str, Any], data: bytes) -> dict[str, Any]:
        """A file a person sent, in the part of the employee's folder that is theirs: ``people/<whose>/<day>/``. The runs
        of others do not find it there (NG-1307)."""
        root = Path(self.company.engine_of(e.id).workspace.project_root)
        mine = self._sent_to_own() / _safe(at.place) if e.id == OWN else self.company.folder_of(e) / PEOPLE_DIR / _safe(
            self.scope(at))
        folder = mine / time.strftime("%Y-%m-%d", time.localtime(self.clock()))
        private_folder(self._sent_to_own() if e.id == OWN else self.company.folder_of(e) / PEOPLE_DIR, ignored=True)
        folder.mkdir(parents=True, exist_ok=True)
        name = safe_name(str(f.get("name") or "file"))
        path, n = folder / name, 1
        while path.exists():
            stem, dot, ext = name.rpartition(".")
            path = folder / (f"{stem}-{n}.{ext}" if dot else f"{name}-{n}")
            n += 1
        path.write_bytes(data)
        return {"path": path.relative_to(root).as_posix(), "name": path.name, "size": len(data),
                "kind": str(f.get("kind") or "document")}

    def _wait_files(self, at: At, eid: str, files: list[dict[str, Any]]) -> None:
        held = loads(self.talks.get(at.place, f"files.{at.who.id}"), {}) or {}
        have = held.get("files") or [] if held.get("employee") == eid else []
        self.talks.put(at.place, f"files.{at.who.id}", json.dumps({"employee": eid, "files": have + files},
                                                                  ensure_ascii=False))

    def _waiting_files(self, at: At, e: Employee) -> list[dict[str, Any]]:
        """The files that came without a word before this message. When another employee was chosen since, they go to it:
        nobody else has them."""
        held = loads(self.talks.take(at.place, f"files.{at.who.id}"), {}) or {}
        files, eid = [dict(f) for f in held.get("files") or []], str(held.get("employee") or "")
        if not files or eid == e.id:
            return files
        try:
            root = Path(self.company.engine_of(eid).workspace.project_root)
        except KeyError:
            return []
        out = []
        for f in files:
            old = root / str(f["path"])
            if old.is_file():
                out.append(self.keep_file(at, e, f, old.read_bytes()))
                old.unlink()
        return out

    # -- said while a task runs ------------------------------------------------------------------------------------------------
    def steer(self, n: int, at: At, e: Employee, p: dict[str, Any], going: Going) -> None:
        """What the person writes while their task runs is added to it (``Engine.steer``), and can be taken apart again."""
        try:
            p, _ = self.take_in(n, at, e, p)
        except Say as exc:
            self.answer(at.place, str(exc), n)
            return
        files = p.get("kept") or []
        said = "\n\n".join(part for part in (str(p.get("text") or "").strip(),
                                             prompts.files_sent(files, False) if files else "") if part)
        with self.lock:  # the task's end takes these under the same lock: none is lost between the two
            on = self.going.get(at.place) is going and not going.stopped
            number = going.engine.steer(going.run_id, said) if on and said else None
            if number is not None:
                going.added.append((n, number, said))
        if number is None:
            self.on_its_own(n, at, "steer.late" if said else "")
            return
        self.talks.move(n, "steered", was="steered", payload={**p, "wished": True})
        if not p.get("forwarded"):  # "always with VAT": for this answer, and for all
            self.job(lambda: self.wish(at, going.engine, str(p.get("text") or "")))
        mid = self.tell(at.place, self.say(at.lang, "steer"), [[(words.say(at.lang, "b.apart"), f"co:v:{n}")]])
        with self.lock:
            open_ = any(entry[0] == n for g in self.going.values() for entry in g.added)
            if open_:
                self.notes[n] = mid
        if not open_:
            self.edit(at.place, mid, self.say(at.lang, "steer"))

    def on_its_own(self, n: int, at: At, why: str) -> None:
        """An addition the task did not take becomes a task of its own."""
        with self.lock:
            mid = self.notes.pop(n, "")
        if why and mid:
            self.edit(at.place, mid, self.say(at.lang, why))
        elif why:
            self.tell(at.place, self.say(at.lang, why))
        if self.talks.move(n, "waiting", was="steered"):
            self.work.put(at.place, lambda: self.handle(n))

    def _on_v(self, at: At, ref: str, _more: str, press: Press) -> str:
        n = int(ref) if ref.isdigit() else 0
        with self.lock:
            going = next((g for g in self.going.values() if any(entry[0] == n for entry in g.added)), None)
            if going is not None and going.person == at.who.id:
                entry = next(x for x in going.added if x[0] == n)
                going.added.remove(entry)  # out of the task's list first: its end does not count it
                self.notes.pop(n, None)
        if going is None:
            self.unbutton(press)
            return self.say(at.lang, "steer.over")
        if going.person != at.who.id:
            return self.say(at.lang, "not_yours")
        going.engine.unsay(going.run_id, entry[1])
        self.settle(press, self.say(at.lang, "steer.apart"))
        self.on_its_own(n, at, "")
        return ""

    def _rest_of_the_additions(self, at: At, e: Employee, going: Going, *, keep: bool) -> list[str]:
        """What was added while the task ran: the part it read is in its answer; the rest is a task of its own, unless the
        person stopped the task, which then keeps it for "Continue"."""
        with self.lock:
            added, heard = list(going.added), set(going.heard)
        for n, number, _said in added:
            if number in heard or keep:
                self.talks.move(n, "done", was="steered")
                with self.lock:
                    mid = self.notes.pop(n, "")
                self.edit(at.place, mid, self.say(at.lang, "steer"))
            else:
                self.on_its_own(n, at, "steer.late")
        if keep:
            unread = [said for _n, number, said in added if number not in heard]
            self.talks.put(at.place, f"added.{going.run_id}", json.dumps(unread, ensure_ascii=False) if unread else "")
        return [said for _n, number, said in added if number in heard or keep]

    def on_event(self, engine: "Engine", event: dict[str, Any]) -> None:
        """An event of a run a person here started moves its status on."""
        if not self.going or not moves(event):
            return
        rid = str(event.get("run_id") or "")
        root = self.company.root_of(engine, rid)
        with self.lock:
            going = next((g for g in self.going.values() if g.run_id == root), None)
            if going is not None and event.get("type") == "person.heard":
                going.heard.update(int(x) for x in (event.get("data") or {}).get("n") or [])
        if going is not None:
            going.live.take(event, rid == root)

    # == under an answer =======================================================================================================
    def turn(self, at: At, run_id: str) -> dict[str, Any] | None:
        """The turn of an answer, for the person who asked."""
        turn = self.talks.turn_of(run_id)
        return turn if turn is not None and turn["person"] == at.who.id else None

    def _of_another(self, at: At, run_id: str) -> str:
        return self.say(at.lang, "not_yours" if self.talks.turn_of(run_id) else "old")

    def rate(self, at: At, run_id: str, rating: str, *, comment: str = "", correction: str = "") -> None:
        def work() -> None:
            out = self.company.rate(at.who, run_id, rating, comment=comment, correction=correction,
                                    surface=self.line.name, language=at.lang)
            if out.get("proposal"):
                self.propose(at, out["proposal"])
        self.job(work)

    def _on_s(self, at: At, ref: str, _more: str, _press: Press) -> str:
        return self.halt(at, ref)

    def _on_u(self, at: At, ref: str, _more: str, press: Press) -> str:
        if self.turn(at, ref) is None:
            return self._of_another(at, ref)
        self.unbutton(press)
        self.rate(at, ref, "+")
        return self.say(at.lang, "rated")

    def _on_d(self, at: At, ref: str, _more: str, press: Press) -> str:
        if self.turn(at, ref) is None:
            return self._of_another(at, ref)
        self.unbutton(press)
        self.expect(at.place, at.who.id, "why", ref)
        self.tell(at.place, self.say(at.lang, "fix") + self._by_name(at), [[
            (words.say(at.lang, "b.right"), f"co:b:{ref}"), (words.say(at.lang, "b.skip"), f"co:k:{ref}")]])
        return ""

    def _on_b(self, at: At, ref: str, _more: str, press: Press) -> str:
        """Not what was wrong but the answer itself: an employee is shown it when a like task comes, and a model of its own
        is trained on it (NG-1350)."""
        if self.turn(at, ref) is None:
            return self._of_another(at, ref)
        self.expect(at.place, at.who.id, "right", ref)
        self.settle(press, self.say(at.lang, "fix.whole") + self._by_name(at))
        return ""

    def _by_name(self, at: At) -> str:
        """Where the bot sees only what is said to it by name, a question of its own says so."""
        return "" if self.line.private(at.place) else " " + self.say(at.lang, "by_name")

    def _on_k(self, at: At, ref: str, _more: str, press: Press) -> str:
        if self.turn(at, ref) is None:
            return self._of_another(at, ref)
        want = loads(self.talks.get(at.place, f"expect.{at.who.id}"), {}) or {}
        if want.get("id") == ref:
            self.talks.put(at.place, f"expect.{at.who.id}", "")
        if self.talks.get(at.place, f"why.{ref}"):  # they had said what was wrong: a bare 👎 would take its place
            self.unbutton(press)
            return ""
        self.settle(press, self.say(at.lang, "fix.skipped"))
        self.rate(at, ref, "-")
        return ""

    def _on_f(self, at: At, ref: str, _more: str, press: Press) -> str:
        """Again, with what was wrong in mind."""
        turn, why = self.turn(at, ref), self.talks.get(at.place, f"why.{ref}")
        if turn is None:
            return self._of_another(at, ref)
        self.unbutton(press)
        self.again(at, turn, self.say(at.lang, "redo", question=turn["question"], comment=why) if why else "")
        return ""

    def _on_r(self, at: At, ref: str, _more: str, press: Press) -> str:
        turn = self.turn(at, ref)
        if turn is None:
            return self._of_another(at, ref)
        self.unbutton(press)
        self.again(at, turn)
        return ""

    def _on_p(self, at: At, ref: str, _more: str, press: Press) -> str:
        """Goes on with a stopped task from where it was, with what was added and not yet read."""
        turn = self.turn(at, ref)
        if turn is None:
            return self._of_another(at, ref)
        self.unbutton(press)
        if not self.company.engine_of(turn["employee"]).resumable(ref):
            return self.say(at.lang, "cannot_continue")
        self.again(at, turn, resume=ref, added=loads(self.talks.take(at.place, f"added.{ref}"), []) or [])
        return ""

    def again(self, at: At, turn: Mapping[str, Any], text: str = "", **more: Any) -> None:
        """The task of an earlier turn as a new message of the same person, with the files it had."""
        root = Path(self.company.engine_of(turn["employee"]).workspace.project_root)
        kept = [{"path": f, "name": Path(f).name, "size": (root / f).stat().st_size,
                 "kind": "photo" if Path(f).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else "document"}
                for f in loads(turn["files"], []) or [] if (root / f).is_file()]
        payload = {"text": text or str(turn["question"]), "employee": turn["employee"], "user": at.user, "kept": kept,
                   "again": True, **{k: v for k, v in more.items() if v}}
        n = self.talks.receive(new_id("again"), at.place, at.who.id, payload, "waiting")
        self.queue(n, at)

    # == a person's yes ========================================================================================================
    def opened(self, row: Mapping[str, Any]) -> None:
        """An action that needs a yes, or a question of a run: ``Desk.ask_people`` brings it, and the watch those of other
        processes and what could not be shown at first. It is asked where the task was given when its own person may
        allow it, else of each who may, in private; the person who waits is told whom it waits for."""
        aid, chat = str(row["id"]), str(row["chat"]) if row["surface"] == self.line.name else ""
        asker = self.company.resolve(str(row["asker"]))
        if asker is not None and self.company.may_answer(asker, row):  # (a question is its asker's alone)
            if chat:
                self._show(chat, row, asker)
            elif row["kind"] != "question":
                self._ask_in_private(asker, row, asker)
            return
        if row["kind"] == "question":
            return
        people = [p for p in self.company.who_may_allow() if self.company.may_answer(p, row)]
        if chat and self.talks.claim(chat, f"wait:{aid}", "-"):
            lang, reach = self.language(chat), [p for p in people if self._home(p)]
            self.talks.put(chat, f"wait:{aid}", self.tell(chat, self.say(
                lang, "ask.waits", name=self._name_of_employee(row, lang), what=self._what(row, lang),
                people=", ".join(dict.fromkeys(self.name_of(p) for p in reach or people)))) or "-")
        for p in people:
            self._ask_in_private(p, row, asker)

    def _ask_in_private(self, person: Person, row: Mapping[str, Any], asker: Person | None) -> None:
        """One bot of a messenger asks a person, once, however many of the company's there are; when they cannot be
        reached by it, another may."""
        aid, place = str(row["id"]), self._home(person)
        key = f"{self.line.channel}:{person.id}"
        if not place or (self.employee and row["employee"] != self.employee) or \
                self.later.get((aid, place), 0) > self.clock() or not self.asks.claim(aid, key, self.line.name):
            return
        if not self._show(place, row, asker):
            self.asks.put(aid, key, "")

    def _home(self, person: Person) -> str:
        user = self.company.handle(person.id, self.line.channel)
        try:
            return self.line.home(user) if user else ""
        except LineError:
            return ""

    def _show(self, place: str, row: Mapping[str, Any], asker: Person | None) -> bool:
        aid, lang = str(row["id"]), self.language(place)
        if self.later.get((aid, place), 0) > self.clock():
            return False
        if not self.talks.claim(place, f"ask:{aid}", "-"):
            return True  # it is there already
        if row["kind"] == "question":
            rows = [[(clip(str(o), 60), f"co:q:{aid}:{i}")] for i, o in enumerate(row["options"][:20])]
            text = self.say(lang, "question", question=str(row["prompt"]))
            if asker is not None:
                self.expect(place, asker.id, "answer", aid)
                text += self._by_name(At(place, asker, "", lang))
        else:
            text = self._ask_text(row, lang, asker, here=place == row["chat"])
            rows = [[(words.say(lang, "b.allow"), f"co:a:{aid}:y"), (words.say(lang, "b.deny"), f"co:a:{aid}:n")]]
            if any(self._may_always(p, row) for p in self._readers(place, asker)):
                rows.append([(words.say(lang, "b.always"), f"co:a:{aid}:a")])
        try:
            mid = self.line.send(place, self.mask(text), rows or None)
        except LineError as exc:
            self.failed(exc)
            self.talks.put(place, f"ask:{aid}", "")
            self.later[aid, place] = float("inf") if exc.gone else self.clock() + max(RETRY, exc.wait)
            return False
        self.talks.put(place, f"ask:{aid}", mid)
        if row["run_id"] in self.company.live:
            with self.lock:
                going = next((g for g in self.going.values() if g.run_id == row["run_id"]), None)
            if going is not None:
                going.live.note("st_wait", {})
        return True

    def _readers(self, place: str, asker: Person | None) -> list[Person]:
        """Whose rights decide which buttons are shown (a press is judged by whoever presses)."""
        there = [p for p in self.company.who_may_allow() if self._home(p) == place] if self.line.private(place) else []
        return there or ([asker] if asker is not None else [])

    def _may_always(self, person: Person, row: Mapping[str, Any]) -> bool:
        return self.company.may(person, "workspace" if row["employee"] == OWN else "employees")

    def _name_of_employee(self, row: Mapping[str, Any], lang: str) -> str:
        e = self.company.own_agent() if row["employee"] == OWN else self.company.employee(str(row["employee"]))
        return self.title(e, lang) if e is not None else str(row["employee"])

    def _what(self, row: Mapping[str, Any], lang: str) -> str:
        """An action as a person would say it, by the group its tool is in, and the tool's own name."""
        kit = next((k for k, tools in KITS.items() if row["tool"] in tools), "")
        tool = f"`{str(row['tool']).replace('`', '')}`"
        return f"{words.say(lang, f'tools.{kit}')} ({tool})" if kit else tool

    def _ask_text(self, row: Mapping[str, Any], lang: str, asker: Person | None, *, here: bool) -> str:
        """What a person is asked to allow, with the arguments as they are. What a model wrote stays in a block of its own,
        so no line of it can pass for the bot's."""
        lines = [self.say(lang, "ask", name=self._name_of_employee(row, lang), what=self._what(row, lang))]
        if not here and asker is not None:
            lines.append(self.say(lang, "ask.by", name=self.name_of(asker)))
        shown = "\n".join(f"{k}: {v}" for k, v in dict(row["args"] or {}).items()).replace("```", "'''")
        if len(shown) > 2600:
            shown = f"{shown[:1700]}\n[… {len(shown) - 2500} …]\n{shown[-800:]}"
        return "\n".join(lines) + (f"\n```\n{shown}\n```" if shown else "")

    def name_of(self, person: Person | None) -> str:
        if person is None:
            return "—"
        user = self.company.handle(person.id, self.line.channel)
        return _plain(person.name or (self.line.name_of(user) if user else "") or person.role)

    def closed(self, row: Mapping[str, Any]) -> None:
        """What was asked is answered, or no longer waits: the messages that asked say how it ended."""
        aid = str(row["id"])
        for fact in [f for prefix in ("ask:", "wait:") for f in self.talks.facts(prefix + aid)]:
            place, mid = fact["chat"], str(fact["value"] or "")
            if not self.talks.take(place, fact["key"]):
                continue
            lang = self.language(place)
            if row.get("kind") == "question":
                want = loads(self.talks.get(place, f"expect.{row['asker']}"), {}) or {}
                if want.get("id") == aid:
                    self.talks.put(place, f"expect.{row['asker']}", "")
            text = self.say(lang, "question", question=str(row.get("prompt"))) if row.get("kind") == "question" else \
                self._ask_text(row, lang, self.company.resolve(str(row["asker"])), here=place == row["chat"]) \
                if row.get("tool") else ""
            self.edit(place, mid if mid != "-" else "", f"{text}\n\n{self._verdict(row, lang)}".strip())
        if row.get("kind") == "question" and row.get("status") == "answered":
            with self.lock:
                going = next((g for g in self.going.values() if g.run_id == row["run_id"]), None)
                if going is not None:
                    going.told.append((str(row["prompt"]), str(row["answer"] or "")))

    def _verdict(self, row: Mapping[str, Any], lang: str) -> str:
        status = str(row.get("status") or "")
        if status == "answered":
            return f"→ {_plain(str(row.get('answer') or ''))}"
        if status in ("allowed", "denied"):
            return self.say(lang, status, name=self.name_of(self.company.resolve(str(row.get("answered_by") or ""))))
        return self.say(lang, "withdrawn" if status == "withdrawn" else "expired")

    def _on_a(self, at: At, ref: str, more: str, _press: Press) -> str:
        """Yes, no, or yes from now on. Who presses is judged by the company, whatever button they were shown."""
        row = self.company.approval(ref)
        if row is None or row["kind"] != "tool":
            return self.say(at.lang, "gone")
        if more == "a" and not self._may_always(at.who, row):
            more = "y"
        try:
            row = self.company.answer(at.who, ref, yes=more != "n", surface=self.line.name)
        except Answered as exc:
            self.closed(exc.row)
            return self.say(at.lang, "answered")
        self.closed(row)
        if more == "a":
            self._always(at.who, row)
        return ""

    def _always(self, who: Person, row: Mapping[str, Any]) -> None:
        tool = str(row["tool"])
        if row["employee"] == OWN:
            ws = self.company.engine.workspace
            allow = [str(x) for x in (ws.config.get("permissions") or {}).get("allow") or []]
            if tool not in allow:
                ws.set("permissions.allow", [*allow, tool])
            return
        e = self.company.employee(str(row["employee"]))
        if e is not None and tool not in e.no_ask:
            self.company.change_employee(who, e.id, {"no_ask": [*e.no_ask, tool]}, surface=self.line.name)

    def _on_q(self, at: At, ref: str, more: str, _press: Press) -> str:
        """One of the choices a run's question offers."""
        row = self.company.approval(ref)
        if row is None or row["kind"] != "question" or not more.isdigit() or int(more) >= len(row["options"]):
            return self.say(at.lang, "gone")
        try:
            self.closed(self.company.answer(at.who, ref, text=str(row["options"][int(more)]), surface=self.line.name))
        except Answered as exc:
            self.closed(exc.row)
            return self.say(at.lang, "answered")
        return ""

    # == a press ===============================================================================================================
    def press(self, p: Press) -> str:
        """A button. Returns a short line for the one who pressed ("" when what happened is seen). A button carries what it
        is about, never a right: each press is judged by who presses."""
        who, lang = self.known(p.user), self.language(p.place)
        shut = self.shut(who)
        if who is None or shut is not None:
            return words.reason(lang, Decision("deny", shut.reason if shut else "unknown", detail=p.user))
        m = ACT.fullmatch(p.data)
        act = getattr(self, f"_on_{m.group(1)}", None) if m else None
        if m is None or act is None:
            return ""
        try:
            return str(act(At(p.place, who, p.user, lang), m.group(2), m.group(3) or "", p) or "")
        except Refused as exc:
            return exc.text(lang)
        except LookupError:
            return self.say(lang, "gone")
        except (ValueError, RuntimeError) as exc:
            return self.say(lang, "failed", why=clip(str(exc), 200))

    # == the employees' side ==================================================================================================
    def _equip(self, _e: Employee, engine: "Engine") -> None:
        engine.tools.add(send_file(self.company))
        self.undo.append(engine.events.subscribe(lambda event: self.on_event(engine, event)))


def send_file(company: "Company") -> Tool:
    """The tool that sends a file to the chat a task came from, whichever bot of the company that was."""
    def run(args: dict[str, Any], t: ToolCtx) -> str:
        work = company.live.get(company.root_of(t.ctx.engine, t.ctx.run_id)) if t.ctx is not None else None
        office = next((s for s in company.surfaces if isinstance(s, Office) and work is not None
                       and s.line.name == work.surface), None)
        if office is None or work is None:
            raise ToolError("send_file: this task did not come from a chat")
        path = reach(t, str(args["path"]))
        if not path.is_file():
            raise ToolError(f"no such file: {args['path']}")
        size = path.stat().st_size
        if size > office.line.gives:
            raise ToolError(f"{path.name} is {human(size)}: {office.line.title} takes at most "
                            f"{human(office.line.gives)} from a bot")
        try:
            office.line.send_file(work.chat, path.name, path.read_bytes(), office.mask(str(args.get("caption") or "")))
        except LineError as exc:
            raise ToolError(f"send_file: {exc}") from None
        return f"sent {path.name} ({human(size)}) to the chat"
    return Tool("send_file", "Send a file of the project to the person in this chat (a report, a table, an image you made), "
                             "with an optional caption.",
                schema({"path": "string", "caption": "string"}, ["path"]), run, "internal", source="chat")


# == words in a message ======================================================================================================

def command(text: str, roles: Iterable[str] = ()) -> tuple[str, str]:
    """A message that is a word of the bot's own, and what follows it; ("", "") for a task. A word counts only as the whole
    message, but for "hire …" and "invite <role>": "invite Anna to the meeting" is work for an employee."""
    said = text.strip()
    slash = said.startswith("/")
    bare = " ".join(said.lstrip("/").rstrip(".!").split()).casefold()
    for name, forms in COMMANDS.items():
        if bare in forms:
            return name, ""
    head, _, rest = said.lstrip("/").partition(" ")
    if slash and head.casefold() == "start":  # the link of an invitation, opened by somebody who is in already
        return "help", ""
    for name in ("hire", "invite"):
        if head.casefold() in COMMANDS[name] and rest.strip() and (
                slash or name == "hire" or rest.split()[0].casefold() in {r.casefold() for r in roles}):
            return name, rest.strip()
    return ("help", "") if re.fullmatch(r"/[A-Za-z_]{1,32}", said) else ("", "")


def by_name(text: str, employees: Iterable[tuple[Employee, str]]) -> tuple[Employee | None, str]:
    """The employee a message begins with ("Suppliers: …", "Suppliers, …", "@Suppliers …", or the name alone), and the rest
    of it. "Suppliers are late" names nobody."""
    said = text.strip()
    at, body = said.startswith("@"), said.lstrip("@")
    names = [(name, e) for e, title in employees for name in {title, e.name, e.id} if name]
    for name, e in sorted(names, key=lambda x: -len(x[0])):
        if body[:len(name)].casefold() != name.casefold():
            continue
        rest = body[len(name):]
        if not rest.strip(" .!?"):
            return e, ""
        m = re.match(r"\s*[:,—–]\s*|\s+-\s+", rest)
        if m:
            return e, rest[m.end():].strip()
        if at and rest[:1].isspace():
            return e, rest.strip()
    return None, text


def _plain(text: str) -> str:
    """Words of a person, or of a model, inside a line of the bot's own: without what a messenger would read as markup or a
    link."""
    return re.sub(r"[*_`\[\]<>|~]", "", str(text or "")).strip()
