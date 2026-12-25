"""A company for tests: an engine with a scripted model, and people and employees over it."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

from neuronium.channels.line import Incoming, Line, Press
from neuronium.channels.office import Office
from neuronium.company import Company
from neuronium.company.access import Person

CONFIG = {"harness": {"engine": "loop", "fast_path": False}, "learn": {"explore": False},
          "model": {"provider": "openai", "name": "main-model"},
          "models": {"small": {"provider": "openai-compatible", "name": "qwen", "base_url": "http://127.0.0.1:1/v1"},
                     "tuned": {"provider": "openai-compatible", "name": "qwen-tuned", "base_url": "http://127.0.0.1:1/v1"}}}
GOOD = {"pass": True, "score": 0.9, "issues": []}


class Clock:
    """A clock a test moves."""

    def __init__(self, at: float = 1_800_000_000.0) -> None:
        self.at = at

    def __call__(self) -> float:
        return self.at

    def add(self, seconds: float) -> None:
        self.at += seconds


def merged(base: dict[str, Any], more: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(base)
    for k, v in (more or {}).items():
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build(make_engine: Callable[..., Any], handlers: dict[str, Any] | None = None,
          config: dict[str, Any] | None = None, **kw: Any) -> tuple[Company, Any, Clock]:
    """(the company, its scripted model, its clock)."""
    engine, model = make_engine({"loop": "Hello.", "verify": GOOD, **(handlers or {})}, merged(CONFIG, config), **kw)
    clock = Clock()
    return Company(engine, clock=clock), model, clock


def person(c: Company, name: str = "Anna", role: str = "member", **kw: Any) -> Person:
    return c.add_person(c.me, name=name, role=role, **kw)


def employee(c: Company, name: str = "Suppliers", **kw: Any) -> Any:
    return c.add_employee(c.me, {"name": name, "does": f"works on {name}", **kw})


def last(c: Company) -> dict[str, Any]:
    """The newest line of the record of access."""
    return c.audit(limit=1)[0]


class FakeLine(Line):
    """A messenger that keeps what it was given. A place is a person's private chat ("p111"), a channel ("C1") or a
    thread of one ("C1:7")."""

    channel, name, title = "telegram", "telegram:1", "Telegram"
    edit_every, clock_every = 0.01, 3600.0

    def __init__(self, name: str = "", *, whispers: bool = True) -> None:
        self.name = name or self.name
        self.whispers = whispers  # whether something can be shown to one person in a channel
        self.log: list[dict[str, Any]] = []  # everything that was sent, in order
        self.now: dict[str, dict[str, Any]] = {}  # what stands in the chats, by id
        self.data: dict[str, bytes] = {}  # files a person sent, by id
        self.names: dict[str, str] = {}
        self.fails: Callable[[str, str], None] = lambda what, place: None  # a test's trouble: it raises
        self.lock = threading.Lock()

    def private(self, place: str) -> bool:
        return place.startswith("p")

    def base(self, place: str) -> str:
        return place.partition(":")[0]

    def home(self, user: str) -> str:
        return f"p{user}"

    def _put(self, what: str, place: str, text: str, buttons: Any, **more: Any) -> str:
        self.fails(what, place)
        with self.lock:
            entry = {"mid": f"m{len(self.log) + 1}", "what": what, "place": place, "text": text,
                     "buttons": buttons or [], **more}
            self.log.append(entry)
            self.now[entry["mid"]] = dict(entry)
        return entry["mid"]

    def send(self, place: str, text: str, buttons: Any = None, *, ready: bool = False) -> str:
        return self._put("status" if ready else "send", place, text, buttons)

    def edit(self, place: str, mid: str, text: str, buttons: Any = None, *, ready: bool = False) -> None:
        self.fails("edit", place)
        with self.lock:
            self.now[mid].update(text=text, buttons=buttons or [])

    def delete(self, place: str, mid: str) -> None:
        self.fails("delete", place)
        with self.lock:
            self.now.pop(mid, None)

    def whisper(self, place: str, user: str, text: str, buttons: Any = None) -> bool:
        if self.whispers:
            self._put("whisper", place, text, buttons, user=user)
        return self.whispers

    def unbutton(self, press: Press) -> None:
        with self.lock:
            self.now[press.mid].update(buttons=[])

    def send_file(self, place: str, name: str, data: bytes, caption: str = "", buttons: Any = None) -> str:
        return self._put("file", place, caption, buttons, name=name, data=data)

    def fetch(self, file: dict[str, Any]) -> bytes:
        self.fails("fetch", "")
        return self.data[file["id"]]

    def name_of(self, user: str) -> str:
        return self.names.get(user, "")

    def mark(self) -> tuple[Callable[[str], str], Callable[[str], str], Callable[[str], str]]:
        return (lambda s: f"*{s}*"), (lambda s: f"_{s}_"), (lambda s: s)


class Chat:
    """An office on a ``FakeLine``, and hands to write to it and press its buttons."""

    def __init__(self, company: Company, line: FakeLine | None = None, **kw: Any) -> None:
        self.company, self.line = company, line or FakeLine()
        self.office = Office(company, self.line, **kw)
        self.office.album_wait = 0.05
        self.n = 0

    def say(self, user: str, text: str = "", place: str = "", *, wait: bool = True, **more: Any) -> list[str]:
        """Somebody writes; the texts that were sent since (not the status of a task)."""
        self.n += 1
        before = len(self.line.log)
        self.office.take(Incoming(more.pop("key", f"k{self.n}"), place or f"p{user}", user, text, **more))
        if wait:
            assert self.office.wait_idle(20), "the office did not get done"
        return self.texts(before)

    def texts(self, after: int = 0) -> list[str]:
        return [x["text"] for x in self.line.log[after:] if x["what"] != "status"]

    def standing(self) -> list[str]:
        """What stands in the chats now, in the order it came."""
        return [m["text"] for m in self.line.now.values()]

    @property
    def last(self) -> dict[str, Any]:
        """The newest message, as it stands in the chat now."""
        entry = [x for x in self.line.log if x["what"] != "status"][-1]
        return self.line.now.get(entry["mid"], entry)

    def button(self, label: str, place: str = "") -> tuple[str, dict[str, Any]]:
        """The newest button whose label holds ``label``: (its data, the message it is under)."""
        for entry in reversed(self.line.log):
            now = self.line.now.get(entry["mid"])
            if now is not None and (not place or now["place"] == place):
                for row in now["buttons"]:
                    for text, data in row:
                        if label in text:
                            return data, now
        raise AssertionError(f"no button {label!r}")

    def press(self, user: str, label: str, place: str = "", *, wait: bool = True) -> str:
        """Somebody presses a button; the short line only they see."""
        data, message = self.button(label, place)
        out = self.push(user, data, message["place"], message["mid"])
        if wait:
            assert self.office.wait_idle(20), "the office did not get done"
        return out

    def push(self, user: str, data: str, place: str, mid: str = "") -> str:
        return self.office.press(Press(user, place, mid, data))


def until(what: Callable[[], Any], timeout: float = 20.0) -> Any:
    """Waits for something another thread does."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        found = what()
        if found:
            return found
        time.sleep(0.01)
    raise AssertionError("it did not happen in time")
