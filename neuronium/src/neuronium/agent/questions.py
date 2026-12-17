"""A question to a person, with a wait and a late answer (NG-803).

The tool loop's ``ask_person`` and a plan's ``human`` operation ask the same way, through the engine's approver, with
``{"kind": "question", "prompt", "options", "question_id", "run_id", "node"}``:

- An approver that can take a question back has a ``withdraw(question_id)`` method: the serving API's approval queue
  and the Telegram channel have one. It is asked in the background, and the asker waits up to its wait: the call's
  ``wait_seconds``, else ``harness.ask_wait`` (120 seconds), and never into the last ``TIME_RESERVE`` seconds of the
  run's time. An answer within the wait is the result at once. Without one, the loop's model is told to go on with an
  assumption and to name it. An answer that comes later, while the question is still open on the approver's side
  (``approval_timeout``), reaches the loop as a person's message before its next request. A question still open when
  the loop ends, or when a plan's step stops waiting, is withdrawn, so the person is not left answering a run that no
  longer listens.
- An approver without ``withdraw`` (the terminal's prompt, a plain function) is asked and waited for, as before.
- A shadow run (and an injection probe) asks nobody: ``human.dry_run`` records what it would have asked.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from .. import prompts
from ..events import BudgetExceeded
from ..util import as_text, clip, new_id

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

ASK_WAIT = 120.0  # seconds a question is waited for when neither the call nor harness.ask_wait says
TIME_RESERVE = 30.0  # seconds of the run's time a wait leaves for the work after it
MAX_OPTIONS = 12


@dataclass
class Question:
    id: str
    text: str
    approver: Callable[[dict[str, Any]], Any] = field(repr=False)
    options: list[str] = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    asked: float = field(default_factory=time.monotonic)
    answer: str | None = None
    late: bool = False  # the asker went on before an answer came
    delivered: bool = False  # a late answer was given to the loop's model
    closed: bool = False  # withdrawn: an answer to it is no longer taken


@dataclass
class Asked:
    """What asking came to. ``answered``: ``answer`` is the person's. ``waiting``: no answer within the wait, and the
    question stays open for a later one. ``unanswered``: no answer, and none will come. ``nobody``: no one can be
    asked here. ``shadow``: a shadow run, and ``answer`` says that nobody was asked."""
    state: str
    id: str = ""
    answer: str | None = None
    waited: float = 0.0


class Questions:
    """The questions one run of the tool loop has open; their late answers wait here for its next turn."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.items: dict[str, Question] = {}

    def keep(self, q: Question) -> None:
        with self.lock:
            self.items[q.id] = q

    def has_due(self) -> bool:
        with self.lock:
            return any(_due(q) for q in self.items.values())

    def due(self) -> list[Question]:
        """The answers that came after their asker went on and have not yet been given to the model, oldest first;
        they are marked as given."""
        with self.lock:
            out = sorted((q for q in self.items.values() if _due(q)), key=lambda q: q.asked)
            for q in out:
                q.delivered = True
        return out

    def close(self, ctx: "Ctx", why: str = "the run ended") -> None:
        """Withdraws every question still open (the loop's end, however it ends)."""
        with self.lock:
            still = [q for q in self.items.values() if not q.done.is_set() and not q.closed]
        for q in still:
            withdraw(ctx, q, why)


def _due(q: Question) -> bool:
    return q.done.is_set() and bool(q.answer) and q.late and not q.delivered and not q.closed


def ask(ctx: "Ctx", question: str, *, options: list[str] | None = None, wait: float | None = None,
        keep: Questions | None = None) -> Asked:
    """Asks the person ``question`` (with ``options`` to choose from, if any) and waits up to ``wait`` seconds.
    ``keep``: the loop's open questions, where one with no answer within the wait stays for a later answer; without
    it (a plan's step), such a question is withdrawn."""
    e = ctx.engine
    if ctx.harness.get("_shadow"):  # a shadow run (and an injection probe) never asks a person
        ctx.emit("human.dry_run", question=clip(question, 2000))
        return Asked("shadow", answer=f"(shadow run: no person was asked: {clip(question, 300)})")
    approver = e.approver
    if approver is None:
        return Asked("nobody")
    options = [clip(str(o).strip(), 200) for o in (options or []) if str(o).strip()][:MAX_OPTIONS]
    q = Question(new_id("q"), question, approver, options)
    request = {"kind": "question", "prompt": prompts.person_question(question, options), "options": options,
               "question_id": q.id, "run_id": ctx.run_id, "node": ctx.node}
    if not callable(getattr(approver, "withdraw", None)):  # asked and waited for, as before
        ctx.emit("question.asked", id=q.id, question=clip(question, 2000), options=options, wait=None)
        answer = _answer(approver(request))
        waited = time.monotonic() - q.asked
        ctx.emit("question.answered" if answer else "question.unanswered", id=q.id, late=False,
                 seconds=round(waited, 1), **({"answer": clip(answer, 2000)} if answer else {}))
        return Asked("answered" if answer else "unanswered", q.id, answer, waited)
    wait = wait_for(ctx, wait)
    ctx.emit("question.asked", id=q.id, question=clip(question, 2000), options=options, wait=round(wait, 1))
    threading.Thread(target=_listen, args=(ctx, q, request), daemon=True, name=f"question-{q.id}").start()
    try:
        _await(q, wait, ctx)
    except BudgetExceeded:
        withdraw(ctx, q, "the run was stopped")
        raise
    with q.lock:  # an answer that came just as the wait ended still counts as on time
        answered = q.done.is_set()
        q.late = not answered
    waited = time.monotonic() - q.asked
    if answered:
        ctx.emit("question.answered" if q.answer else "question.unanswered", id=q.id, late=False,
                 seconds=round(waited, 1), **({"answer": clip(q.answer, 2000)} if q.answer else {}))
        return Asked("answered" if q.answer else "unanswered", q.id, q.answer, waited)
    if keep is None:
        withdraw(ctx, q, "the step stopped waiting")
        return Asked("unanswered", q.id, waited=waited)
    keep.keep(q)
    ctx.emit("question.waiting", id=q.id, seconds=round(waited, 1))
    return Asked("waiting", q.id, waited=waited)


def wait_for(ctx: "Ctx", wait: float | None) -> float:
    """The seconds a question is waited for: ``wait`` when given, else ``harness.ask_wait``; never negative and
    never into the last ``TIME_RESERVE`` seconds of the run's time."""
    raw = ctx.h("ask_wait", ASK_WAIT) if wait is None else wait
    try:
        seconds = max(0.0, float(raw))
    except (TypeError, ValueError):
        seconds = ASK_WAIT
    return max(0.0, min(seconds, ctx.budget.left()["seconds"] - TIME_RESERVE))


def withdraw(ctx: "Ctx", q: Question, why: str) -> None:
    """Takes back a question with no answer yet: its approver is told, and an answer to it is no longer taken."""
    with q.lock:
        if q.done.is_set() or q.closed:
            return
        q.closed = True
    try:
        q.approver.withdraw(q.id)  # type: ignore[attr-defined]
    except Exception as exc:  # the question stays closed here; the approver's own timeout ends it there
        _emit(ctx, "question.error", id=q.id, error=clip(f"{type(exc).__name__}: {exc}", 300))
    _emit(ctx, "question.withdrawn", id=q.id, reason=why)


def _answer(value: Any) -> str | None:
    if value is None or value is False:
        return None
    return as_text(value).strip() or None


def _listen(ctx: "Ctx", q: Question, request: dict[str, Any]) -> None:
    """The approver's side of an open question, on its own thread: its answer, or none, ends it."""
    try:
        answer = _answer(q.approver(request))
    except Exception as exc:
        answer = None
        _emit(ctx, "question.error", id=q.id, error=clip(f"{type(exc).__name__}: {exc}", 300))
    with q.lock:
        q.answer = None if q.closed else answer
        q.done.set()
        late, closed = q.late, q.closed
    if late and not closed:
        _emit(ctx, "question.answered" if answer else "question.unanswered", id=q.id, late=True,
              seconds=round(time.monotonic() - q.asked, 1), **({"answer": clip(answer, 2000)} if answer else {}))


def _await(q: Question, wait: float, ctx: "Ctx") -> None:
    """Waits for the answer up to ``wait`` seconds; a cancelled run stops the wait at once."""
    end = time.monotonic() + wait
    while not q.done.is_set():
        left = end - time.monotonic()
        if left <= 0:
            return
        if q.done.wait(min(left, 0.25)):
            return
        if ctx.budget.stopped.is_set():
            raise BudgetExceeded(ctx.budget.cancelled or "cancelled")


def _emit(ctx: "Ctx", type: str, **data: Any) -> None:
    """An event from a question's own thread, which may outlive its run (and the engine's store): never raises."""
    try:
        ctx.emit(type, **data)
    except Exception:
        pass
