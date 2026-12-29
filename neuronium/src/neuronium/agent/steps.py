"""The steps a run of the tool loop works by (NG-704): what it has done, what it does now, what is still ahead.

A plan shows what is ahead of it. The tool loop decides one turn at a time, so only what it had done could be seen, and
in a long task its model lost parts of it. With the ``steps`` tool the model keeps a list: every step with its state, the
whole list in each call. It is the model's own plan of the work, not the checklist its answer is judged by
(``checklist.py``), and nothing runs from it. The engine keeps it (``Steps``), shows it (``loop.steps``: the live graph,
the status in a messenger, ``GET /v1/runs/{id}``), gives it back after the conversation was shortened, and reads it back
when a run that stopped goes on.

A list is read as it was meant (``read``), so a small model is not sent back for its form: JSON written as text, steps as
plain lines, other names for the keys and the states. And code keeps it whole: a step that was done stays done when a
later call leaves it out, one that was not is dropped by that, and the first step that waits is the one worked on when
the model names none. Two steps worked on at once are refused: which of them it is, only the model knows.

The tool is offered where a list can help (``offered``): from the first request when the task's own words show several
parts, else once the run has turned out long. A small model writes a list whether the task needs one or not, in a turn of
its own, and a short task then costs one more call: measured, on a quarter of the short tasks; code decides it, since what
the tool's description says does not keep such a model from it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from .. import prompts
from ..models.base import ToolSpec
from ..util import as_text, clip, extract_json, token_set

STEPS = ToolSpec(
    "steps",
    "Keep the list of steps you work by; the person sees in it what is done and what is ahead. Only for a task that "
    "takes three steps or more; for a question or a short task do not call it. Send the whole list each time: first "
    "as soon as you know the steps, then each time a step is done, and when what you found changes the list. Always "
    "send it in the same turn as the tool calls of the step you begin, never in a turn of its own. The last step "
    "needs no call: your final answer ends it.",
    {"type": "object", "properties": {
        "steps": {"type": "array", "description": "every step, in order, those already done too",
                  "items": {"type": "object", "properties": {
                      "what": {"type": "string", "description": "what the step does, in a few words, in the language "
                                                                "of the task"},
                      "state": {"type": "string", "enum": ["next", "now", "done", "dropped"],
                                "description": "now: the one step you work on; dropped: not needed any more"}},
                      "required": ["what", "state"]}},
        "why": {"type": "string", "description": "when steps were added or dropped: what you found that changed the "
                                                 "list, in one sentence, in the language of the task"}},
     "required": ["steps"]})

LONG_TASK = 160  # characters: a task in more shows several parts, whatever they are
LONG_RUN = 3  # the request from which on a run is long, however short its task was
MAX_STEPS = 40  # steps of a list that are kept: a longer one is no plan
MAX_WHAT = 200  # characters of a step's words
CLOSE = 0.6  # of two steps' words that must be the same for one to be the other, reworded

STATES = {
    "next": "next pending todo to_do open waiting planned queued upcoming later not_started новый далее потом "
            "следующий ожидает впереди запланировано",
    "now": "now in_progress progress doing current active started running working ongoing сейчас в_работе текущий "
           "выполняется",
    "done": "done completed complete finished closed ok success готово сделано выполнено завершено закончено",
    "dropped": "dropped cancelled canceled skipped skip removed obsolete not_needed отменено снято пропущено убрано "
               "не_нужно",
}
_STATE = {word: state for state, words in STATES.items() for word in words.split()}
_WHAT = ("what", "text", "step", "content", "title", "name", "task", "description", "action", "activeForm")
_HOW = ("state", "status")
_LISTS = ("steps", "items", "todos", "todo", "list", "plan", "tasks")
# "1. ", "2) ", "- ", "Step 3: ", and a box before the words: [x], [ ], [>]
_HEAD = re.compile(r"^(?:[-*•]\s+)?(?:(?:step|шаг)\s*\d{1,2}\s*[.):–—-]?\s+|\d{1,2}[.)]\s+)?"
                   r"(?:\[(?P<box>[ xхv✓✔>~-]?)\]\s*)?", re.I)
_BOX = {"x": "done", "х": "done", "v": "done", "✓": "done", "✔": "done", ">": "now", "~": "now", "-": "dropped"}
_PART = re.compile(r"^\s*(?:[-*•–]|\d{1,2}[.)])\s+\S", re.M)  # a line of a list
_SENTENCE = re.compile(r"[.!?…]+(?=\s|$)")
_TAIL = re.compile(r"\s*[(\[]\s*(?P<state>[\w \-]{2,20})\s*[)\]]\s*$")


def offered(task: str, turn: int) -> bool:
    """Whether the list is offered with the request ``turn`` (from 1) of a run on ``task``."""
    return (turn >= LONG_RUN or len(task) > LONG_TASK or len(_PART.findall(task)) >= 3
            or len(_SENTENCE.findall(task)) >= 3)


@dataclass(eq=False)
class Step:
    id: str
    what: str
    state: str = "next"


def read(args: Any) -> list[tuple[str, str]]:
    """The steps a call's arguments mean, as (words, state) pairs; ``ValueError``, with what to say to the model, when
    they are no list of steps or two of them are worked on at once."""
    value: Any = args
    if isinstance(value, dict):
        value = value.get("_raw") if set(value) == {"_raw"} else next(
            (value[k] for k in _LISTS if value.get(k) not in (None, "")), None)
    if isinstance(value, str):
        text = value
        try:
            value = extract_json(text)
        except ValueError:
            value = None
        if isinstance(value, dict) and any(k in value for k in _LISTS):
            return read(value)
        if not isinstance(value, (list, dict)):
            value = [line for line in text.splitlines() if line.strip()]
    if isinstance(value, dict):  # {"Read the letters": "done"}, or {"1": {"what": …}}
        if any(k in value for k in _WHAT):
            value = [value]
        elif all(isinstance(v, str) and _state(v) for v in value.values()):
            value = [{"what": k, "state": v} for k, v in value.items()]
        else:
            value = list(value.values())
    given = [s for s in map(_step, value if isinstance(value, list) else []) if s[0]][:MAX_STEPS]
    if not given:
        raise ValueError(prompts.steps_missing())
    busy = [what for what, state in given if state == "now"]
    if len(busy) > 1:
        raise ValueError(prompts.steps_two_now(busy))
    return given


def _state(word: Any) -> str:
    """The state a word names; "" when it names none."""
    return _STATE.get(re.sub(r"[\s\-]+", "_", str(word).strip().strip(".!").lower()), "")


def _step(item: Any) -> tuple[str, str]:
    """One step of a list, however it was written."""
    state = ""
    if isinstance(item, dict):
        what = as_text(next((item[k] for k in _WHAT if item.get(k) not in (None, "")), ""))
        state = next((s for s in (_state(item.get(k) or "") for k in _HOW) if s), "") or (
            "done" if item.get("done") is True or item.get("completed") is True else "")
    else:
        what = as_text(item)
    what = " ".join(what.split())
    head = _HEAD.match(what)
    if head and head.end():
        state = state or _BOX.get((head.group("box") or "").strip().lower(), "")
        what = what[head.end():]
    tail = None if state else _TAIL.search(what)  # "Read the letters (done)"
    if tail and _state(tail.group("state")):
        state, what = _state(tail.group("state")), what[:tail.start()]
    return clip(what.strip(), MAX_WHAT), state or "next"


class Steps:
    """The list one loop works by. ``take`` reads a call and says what it changed; ``data`` is the list as its event has
    it."""

    def __init__(self) -> None:
        self.items: list[Step] = []  # in the list's order, then what was dropped from it
        self._n = 0

    def __bool__(self) -> bool:
        return bool(self.live)

    @property
    def live(self) -> list[Step]:
        return [s for s in self.items if s.state != "dropped"]

    @property
    def now(self) -> Step | None:
        return next((s for s in self.items if s.state == "now"), None)

    def place(self) -> tuple[int, int]:
        """Which step it is at, and of how many: the one worked on, else as many as are done."""
        live, now = self.live, self.now
        return (live.index(now) + 1 if now else sum(s.state == "done" for s in live)), len(live)

    # -- changing it -----------------------------------------------------------------------------------------------
    def take(self, args: Any, why: str = "") -> dict[str, Any] | None:
        """Make the list what a call says; the event's data, or None when that is what it was already. ``why``: a reason
        for a changed list when the call gives none (the model's words beside it). ``ValueError``: ``read``'s."""
        given, was, had, first = read(args), self._shape(), self.live, not self.items
        said = str(args.get("why") or "").strip() if isinstance(args, dict) else ""
        same = _pairs(had, given)
        kept: list[Step] = []
        added: list[Step] = []
        for i, (what, state) in enumerate(given):
            step = same.get(i)
            if step is None:
                if state == "dropped":  # it never was in the list
                    continue
                self._n += 1
                step = Step(f"step{self._n}", what)
                added.append(step)
            step.what, step.state = what, state
            kept.append(step)
        for i, s in enumerate(had):
            if s in kept:
                continue
            if s.state != "done":
                s.state = "dropped"
            else:  # what was done is done, whether the model says so again or not
                before = next((p for p in reversed(had[:i]) if p in kept), None)
                kept.insert(kept.index(before) + 1 if before else 0, s)
        dropped = [s for s in had if s.state == "dropped"]
        self.items = [s for s in kept if s.state != "dropped"] + [*(s for s in self.items if s not in had), *dropped][
            -MAX_STEPS:]
        if self.now is None:  # what waits first is what it goes on with
            for s in self.live:
                if s.state == "next":
                    s.state = "now"
                    break
        if self._shape() == was:
            return None
        why = said or why if (added or dropped) and not first else ""
        return self.data(add=[] if first else added, drop=dropped, why=" ".join(why.split()))

    def answered(self) -> dict[str, Any] | None:
        """The model gave its answer: the step it was at is done. None when it was at none."""
        now = self.now
        if now is None:
            return None
        now.state = "done"
        return self.data()

    def over(self) -> dict[str, Any] | None:
        """The run is over: what it leaves as it stands, when something of the list was not done; None when all was."""
        left = [s for s in self.live if s.state != "done"]
        return self.data(over=True) if left else None

    # -- telling it ------------------------------------------------------------------------------------------------
    def data(self, *, add: Iterable[Step] = (), drop: Iterable[Step] = (), why: str = "", **more: Any) -> dict[str, Any]:
        n, of = self.place()
        add, drop = [s.id for s in add], [s.id for s in drop]
        return {"steps": [{"id": s.id, "what": s.what, "state": s.state} for s in self.items], "n": n, "of": of,
                **({"add": add} if add else {}), **({"drop": drop} if drop else {}),
                **({"why": clip(why, 300)} if why else {}), **more}

    def load(self, data: Any) -> None:
        """The list as an event told it (a run that goes on)."""
        items = data.get("steps") if isinstance(data, dict) else None
        self.items = [Step(str(s["id"]), str(s.get("what") or ""), str(s.get("state") or "next"))
                      for s in items or [] if isinstance(s, dict) and s.get("id")]
        self._n = max([int(m.group()) for s in self.items if (m := re.search(r"\d+$", s.id))], default=0)

    def text(self) -> str:
        """The list as its model reads it."""
        return "\n".join(f"{i}. [{s.state}] {s.what}" for i, s in enumerate(self.live, 1))

    def _shape(self) -> list[tuple[str, str, str]]:
        return [(s.id, s.what, s.state) for s in self.items]


def _pairs(had: list[Step], given: list[tuple[str, str]]) -> dict[int, Step]:
    """Which steps of the list the given ones are, by their place in what was given: the same words first; then, of
    those left, the nearest in words. A step that is done is not opened again under other words: that is another one."""
    free, out = list(had), {}
    for i, (what, _) in enumerate(given):
        step = next((s for s in free if _plain(s.what) == _plain(what)), None)
        if step is not None:
            out[i] = step
            free.remove(step)
    for i, (what, state) in enumerate(given):
        near = [s for s in free if s.state != "done" or state == "done"]
        if i in out or not near:
            continue
        step = max(near, key=lambda s: _alike(s.what, what))
        if _alike(step.what, what) >= CLOSE:
            out[i] = step
            free.remove(step)
    return out


def _plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _alike(a: str, b: str) -> float:
    one, two = token_set(a), token_set(b)
    return len(one & two) / len(one | two) if one and two else 0.0
