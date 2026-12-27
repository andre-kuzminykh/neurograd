"""What a messenger is to the company's employees (``office.Office``; NG-1323): a ``Line`` brings messages and presses, and
sends, edits and fetches. Telegram's is ``telegram_office.TelegramLine``, Slack's ``slack.SlackLine``. Texts go to a line as
Markdown; it knows its own markup, limits and ids, and nothing of employees, rights or runs.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .common import STATUS, Progress

Rows = list[list[tuple[str, str]]]  # buttons under a message: rows of (label, data)


class LineError(Exception):
    """The messenger did not take it, or cannot be reached. ``wait``: seconds it asked to be left alone; ``gone``: it
    never will (the chat is closed to the bot, the person blocked it)."""

    def __init__(self, message: str, *, wait: float = 0.0, gone: bool = False) -> None:
        super().__init__(message)
        self.wait, self.gone = wait, gone


@dataclass
class Incoming:
    """A message somebody wrote to the bot (in a shared place: by its name, or in answer to it). ``key``: its own id, by
    which the same one sent twice is told; ``place``: where the conversation goes on (a private chat, a group, a thread);
    ``user``: who wrote, as the company has people's ids in this channel; ``group``: what messages of one album share."""

    key: str
    place: str
    user: str
    text: str = ""
    name: str = ""
    files: list[dict[str, Any]] = field(default_factory=list)  # {id, name, size, kind: voice|audio|photo|video|document}
    quoted: str = ""
    quoted_mine: bool = False  # what it answers was said by the bot
    forwarded: bool = False
    group: str = ""
    lang: str = ""  # the language the messenger is in for them, when it says

    def kept(self) -> dict[str, Any]:
        """What is kept of it until it is answered."""
        return {k: v for k, v in asdict(self).items() if k not in ("key", "place", "user", "name") and v}


@dataclass
class Press:
    """A press of a button. ``message``: the messenger's own form of the message it is under."""

    user: str
    place: str
    mid: str
    data: str
    text: str = ""
    message: Any = None


class Line:
    """One bot in a messenger."""

    channel = ""  # whose ids people have here: telegram, slack
    name = ""  # this bot among all of the company's: telegram:111, slack:T01:B02
    title = ""  # the messenger, as a person calls it
    edit_every = 3.0  # seconds between edits of a live status, at least
    clock_every = 3.0  # seconds after which it is edited though only its clock moved on
    takes = gives = 20 * 1024 * 1024  # bytes of a file it brings, and sends

    def private(self, place: str) -> bool:
        """Whether one person alone reads there."""
        raise NotImplementedError

    def base(self, place: str) -> str:
        """The channel a thread is in; the place itself where there are no threads."""
        return place

    def home(self, user: str) -> str:
        """A person's private place ("" when the bot cannot write to them first)."""
        raise NotImplementedError

    def send(self, place: str, text: str, buttons: Rows | None = None, *, ready: bool = False) -> str:
        """One message; its id. ``ready``: ``text`` is in the messenger's own markup already."""
        raise NotImplementedError

    def edit(self, place: str, mid: str, text: str, buttons: Rows | None = None, *, ready: bool = False) -> None:
        raise NotImplementedError

    def delete(self, place: str, mid: str) -> None:
        raise NotImplementedError

    def whisper(self, place: str, user: str, text: str, buttons: Rows | None = None) -> bool:
        """Something for one person, where others read: seen by nobody else. False when it could not be said so."""
        raise NotImplementedError

    def unbutton(self, press: Press) -> None:
        """Takes the buttons from under the message that was pressed; its text stays."""
        raise NotImplementedError

    def settle(self, press: Press, text: str, buttons: Rows | None = None) -> None:
        """Other words in place of the message that was pressed."""
        self.edit(press.place, press.mid, text, buttons)

    def send_file(self, place: str, name: str, data: bytes, caption: str = "", buttons: Rows | None = None) -> str:
        raise NotImplementedError

    def fetch(self, file: dict[str, Any]) -> bytes:
        raise NotImplementedError

    def busy(self, place: str) -> None:
        """"typing…", where a messenger has it."""

    def pace(self, place: str) -> tuple[float, float]:
        """``edit_every`` and ``clock_every`` in one place."""
        return self.edit_every, self.clock_every

    def name_of(self, user: str) -> str:
        """How the messenger calls a person ("" when it does not say)."""
        return ""

    def way_in(self, code: str) -> str:
        """An address that brings a person to this bot with a code written already ("" where there is none)."""
        return ""

    def mark(self) -> tuple[Callable[[str], str], Callable[[str], str], Callable[[str], str]]:
        """Bold, italic, and a text with nothing in it read as markup, in the messenger's own."""
        raise NotImplementedError

    def mask(self, text: str) -> str:
        """``text`` without this bot's own tokens."""
        return text


class Lanes:
    """A queue for each place: what is put into one is done in order, the places at once. A place's thread ends when it has
    had nothing to do for a second."""

    def __init__(self, name: str, stopping: threading.Event, failed: Callable[[BaseException], Any]) -> None:
        self.name, self.stopping, self.failed = name, stopping, failed
        self.lock = threading.Lock()
        self.queues: dict[str, "queue.Queue[Callable[[], Any]]"] = {}
        self.workers: dict[str, threading.Thread] = {}
        self.count: dict[str, int] = {}

    def put(self, place: str, job: Callable[[], Any]) -> int:
        """Adds a job; how many were before it, the one that runs among them."""
        with self.lock:
            before = self.count.get(place, 0)
            self.count[place] = before + 1
            self.queues.setdefault(place, queue.Queue()).put(job)
            worker = self.workers.get(place)
            if worker is None or not worker.is_alive():
                worker = threading.Thread(target=self._work, args=(place,), daemon=True, name=f"{self.name}-{place}")
                self.workers[place] = worker
                worker.start()
        return before

    def waiting(self, place: str) -> int:
        with self.lock:
            return self.count.get(place, 0)

    def idle(self) -> bool:
        with self.lock:
            return not any(self.count.values())

    def _work(self, place: str) -> None:
        jobs = self.queues[place]
        while not self.stopping.is_set():
            try:
                job = jobs.get(timeout=1)
            except queue.Empty:
                with self.lock:
                    if jobs.empty():
                        for held in (self.workers, self.queues, self.count):
                            held.pop(place, None)
                        return
                continue
            try:
                job()
            except Exception as exc:  # noqa: BLE001 - the place goes on; what was not answered is kept for a retry
                self.failed(exc)
            finally:
                with self.lock:
                    self.count[place] = max(0, self.count.get(place, 1) - 1)


class Live(Progress):
    """The one message that says what a task is doing, edited in place while it runs and gone once the answer is there. It
    is edited when what it says changed, and now and then for its clock, never more often than the line allows; an edit
    the messenger refuses is left out, not repeated."""

    def __init__(self, line: Line, place: str, language: str, hide: Callable[[str], str], *, every: float | None = None,
                 buttons: Rows | None = None, stopping: threading.Event | None = None) -> None:
        """``every``: seconds between edits, never fewer than the line allows; 0: no message, "typing…" alone."""
        super().__init__(lambda key, values: STATUS[language][key].format(**values), hide, lang=language, whys=False)
        self.bot, self.place, self.buttons = line, place, buttons
        least, self.clock_every = line.pace(place)
        self.every, self.quiet = max(every or 0.0, least), every == 0
        self.mid = ""
        self.over = stopping or threading.Event()
        self.stopped = threading.Event()
        self.thread: threading.Thread | None = None

    def text(self) -> str:
        return self.render(*self.bot.mark())

    def begin(self) -> str:
        """Sends the first one; its id ("" when it could not be sent: the task goes on without one)."""
        try:
            self.bot.busy(self.place)
            self.mid = "" if self.quiet else self.bot.send(self.place, self.text(), self.buttons, ready=True)
        except LineError:
            self.mid = ""
        self.thread = threading.Thread(target=self._tick, daemon=True, name=f"status-{self.place}")
        self.thread.start()
        return self.mid

    def _tick(self) -> None:
        said, at = self.text().partition("\n")[2], time.monotonic()
        while not self.stopped.wait(self.every) and not self.over.is_set():
            self.frame += 1
            text = self.text()
            body = text.partition("\n")[2]  # the first line is the clock
            try:
                self.bot.busy(self.place)
                if self.mid and (body != said or time.monotonic() - at >= self.clock_every):
                    said, at = body, time.monotonic()
                    self.bot.edit(self.place, self.mid, text, self.buttons, ready=True)
            except LineError:
                continue

    def end(self) -> None:
        self.stopped.set()
        if self.thread is not None:
            self.thread.join(5)

    def remove(self) -> None:
        if self.mid:
            try:
                self.bot.delete(self.place, self.mid)
            except LineError:
                pass
