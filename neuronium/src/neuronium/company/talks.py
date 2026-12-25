"""Conversations with the employees (NG-1305, NG-1307): what was said, what still waits for an answer, what has still to be
sent.

A line is one way in: a bot in a messenger (``telegram:111``, ``slack:T01``) or a person's calls of the HTTP API. A chat
is a place on a line where one conversation goes on: a private chat, a thread, a group. Each employee has a conversation
of its own in a chat, so choosing another one does not hand over what was said to the first.

A message is kept before it is confirmed to the messenger, and an answer before it is sent, so a crash loses neither: what
was not answered is answered after a restart, once.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Callable, Iterable

from ..channels.common import window
from ..store import loads
from ..util import clip
from .access import Person

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine
    from . import Company

TURNS, TOKENS = 20, 6000  # how much of a conversation goes along with a task: turns word for word, tokens in all
SUMMARY = "Earlier in this conversation (a summary):"
KEEP_DAYS = 30


class Talks:
    """What is kept of one line, in ``company.db``."""

    def __init__(self, company: "Company", line: str) -> None:
        self.company, self.db, self.line = company, company.db, line

    # -- small facts about a chat (which employee answers there, a draft that waits for a yes, what comes next) --------
    def get(self, chat: str, key: str, default: str = "") -> str:
        row = self.db.one("SELECT value FROM talks WHERE line=? AND chat=? AND key=?", [self.line, chat, key])
        return str(row["value"]) if row and row["value"] else default

    def put(self, chat: str, key: str, value: str) -> None:
        if value:
            self.db.insert("talks", {"line": self.line, "chat": chat, "key": key, "value": value}, replace=True)
        else:
            self.db.execute("DELETE FROM talks WHERE line=? AND chat=? AND key=?", [self.line, chat, key])

    def claim(self, chat: str, key: str, value: str = "") -> bool:
        """Writes a fact that is not there yet: True for the one that wrote it, whatever processes try at once."""
        return self.db.execute("INSERT OR IGNORE INTO talks (line, chat, key, value) VALUES (?,?,?,?)",
                               [self.line, chat, key, value]).rowcount == 1

    def take(self, chat: str, key: str) -> str:
        """A fact, and with it the right to act on it: it is gone for everybody else."""
        value = self.get(chat, key)
        gone = self.db.execute("DELETE FROM talks WHERE line=? AND chat=? AND key=? AND value=?",
                               [self.line, chat, key, value]).rowcount == 1
        return value if gone else ""

    def facts(self, prefix: str) -> list[dict[str, Any]]:
        """Every (chat, key, value) of the line whose key begins with ``prefix``."""
        return self.db.query("SELECT chat, key, value FROM talks WHERE line=? AND substr(key, 1, ?)=? ORDER BY rowid",
                             [self.line, len(prefix), prefix])

    # -- messages that came ----------------------------------------------------------------------------------------
    def receive(self, key: str, chat: str, person: str, payload: dict[str, Any] | None, status: str = "waiting") -> int:
        """Keeps a message under its own id: its number, or 0 when it came before (a messenger sends again what was not
        confirmed in time)."""
        done = self.db.execute(
            "INSERT OR IGNORE INTO inbox (line, key, chat, person, payload, status, created) VALUES (?,?,?,?,?,?,?)",
            [self.line, key, chat, person, _json(payload or {}), status, self.company.clock()])
        return int(done.lastrowid or 0) if done.rowcount == 1 else 0

    def message(self, number: int) -> dict[str, Any] | None:
        row = self.db.one("SELECT * FROM inbox WHERE id=? AND line=?", [int(number), self.line])
        return {**row, "payload": loads(row["payload"], {}) or {}} if row else None

    def move(self, number: int, status: str, *, was: str = "", payload: dict[str, Any] | None = None) -> bool:
        """A message goes from one state (``was``) to another: waiting, choosing (an employee), offered (a draft of a new
        one), steered (into the task that runs), done. True for whoever moved it."""
        sets, params = ["status=?"], [status]
        if payload is not None:
            sets.append("payload=?")
            params.append(_json(payload))
        return self.db.execute(f"UPDATE inbox SET {', '.join(sets)} WHERE id=? AND line=?" + (" AND status=?" if was else ""),
                               [*params, int(number), self.line, *([was] if was else [])]).rowcount == 1

    def messages(self, status: str, chat: str = "") -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM inbox WHERE line=? AND status=?" + (" AND chat=?" if chat else "") + " ORDER BY id",
                             [self.line, status, *([chat] if chat else [])])
        return [{**r, "payload": loads(r["payload"], {}) or {}} for r in rows]

    # -- answers that go -------------------------------------------------------------------------------------------
    def answer(self, chat: str, text: str, *, number: int = 0, extra: dict[str, Any] | None = None,
               turn: dict[str, Any] | None = None) -> int:
        """Keeps an answer, marks the message it is for as done and adds the turn to the conversation, all as one; the
        answer's number, to send it by."""
        at = self.company.clock()
        with self.db.transaction():
            oid = int(self.db.execute("INSERT INTO outbox (line, chat, inbox, text, extra, status, created) VALUES "
                                      "(?,?,?,?,?,'waiting',?)",
                                      [self.line, chat, number, text, _json(extra or {}), at]).lastrowid or 0)
            if number:
                self.db.execute("UPDATE inbox SET status='done' WHERE id=? AND line=?", [number, self.line])
            if turn is not None:
                self.keep_turn(chat, **turn)
        return oid

    def to_send(self) -> list[dict[str, Any]]:
        return [{**r, "extra": loads(r["extra"], {}) or {}} for r in self.db.query(
            "SELECT * FROM outbox WHERE line=? AND status='waiting' ORDER BY id", [self.line])]

    def one_to_send(self, oid: int) -> dict[str, Any] | None:
        row = self.db.one("SELECT * FROM outbox WHERE id=? AND line=? AND status='waiting'", [oid, self.line])
        return {**row, "extra": loads(row["extra"], {}) or {}} if row else None

    def was_sent(self, oid: int, ids: Iterable[str]) -> None:
        self.db.execute("UPDATE outbox SET status='sent', sent=? WHERE id=?", [_json(list(ids)), oid])

    # -- the conversation --------------------------------------------------------------------------------------------
    def keep_turn(self, chat: str, *, employee: str, person: str, question: str, answer: str, run_id: str = "",
                  files: Iterable[str] = (), instead: str = "") -> None:
        """A task and its answer; ``instead``: the run whose turn this one takes the place of (a stopped one that went
        on)."""
        if instead:
            self.db.execute("DELETE FROM turns WHERE line=? AND chat=? AND run_id=?", [self.line, chat, instead])
        self.db.insert("turns", {"line": self.line, "chat": chat, "employee": employee, "person": person,
                                 "question": question, "answer": answer, "run_id": run_id, "files": list(files),
                                 "created": self.company.clock()})

    def turn_of(self, run_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM turns WHERE line=? AND run_id=?", [self.line, str(run_id or "")])

    def turns(self, chat: str, employee: str, *, after: int = 0) -> list[dict[str, Any]]:
        """The turns with one employee in a chat, the newest first."""
        return self.db.query("SELECT * FROM turns WHERE line=? AND chat=? AND employee=? AND id > ? ORDER BY id DESC",
                             [self.line, chat, employee, int(after)])

    def start_anew(self, chat: str, employee: str) -> None:
        """Forgets a conversation with an employee."""
        with self.db.transaction():
            self.db.execute("DELETE FROM turns WHERE line=? AND chat=? AND employee=?", [self.line, chat, employee])
            self.put(chat, f"summary.{employee}", "")

    def earlier(self, chat: str, employee: str, engine: "Engine", who: Person, *, cap: int = TURNS, tokens: int = TOKENS,
                summing: Callable[[], Any] = lambda: None) -> tuple[list[str], list[str]]:
        """What was said before, for the next task: (the parts of its context, the latest things ``who`` asked, for their
        language). Older turns go into a summary, each once (``summing`` is called before the call to the model)."""
        if cap <= 0:
            return [], []
        held = loads(self.get(chat, f"summary.{employee}"), {}) or {}
        rows = self.turns(chat, employee, after=int(held.get("upto") or 0))

        def told(row: dict[str, Any]) -> str:
            files = loads(row["files"], []) or []
            # in a shared chat another person's words are told apart, and without their name
            speaker = "Person" if row["person"] == who.id else "Another person"
            return (f"{speaker}: {row['question']}" + (f"\n(files given: {', '.join(files)})" if files else "")
                    + f"\nAssistant: {clip(row['answer'] or '', 4000)}")

        past, older = window(rows, lambda row: len(told(row)), cap, tokens)
        text = str(held.get("text") or "")
        if older:
            summing()
            text = engine.summarize_chat(text, "\n\n".join(told(r) for r in older))
            self.put(chat, f"summary.{employee}", _json({"text": text, "upto": int(older[-1]["id"])}))
        return ([f"{SUMMARY}\n{text}"] if text else []) + [told(r) for r in past], \
            [str(r["question"] or "") for r in past if r["person"] == who.id][-3:]

    def forget_old(self, days: float = KEEP_DAYS) -> None:
        """Deletes what is past its time: messages, answers and turns older than ``days`` (0: nothing is)."""
        if days <= 0:
            return
        cut = self.company.clock() - days * 86400
        self.db.execute("DELETE FROM inbox WHERE line=? AND created < ? AND status IN ('done', 'choosing', 'offered')",
                        [self.line, cut])
        self.db.execute("DELETE FROM outbox WHERE line=? AND created < ? AND status='sent'", [self.line, cut])
        self.db.execute("DELETE FROM turns WHERE line=? AND created < ?", [self.line, cut])


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
