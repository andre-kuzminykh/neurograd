"""The list of steps of the tool loop (NG-704): what the model means to do, before it does it.

A plan's steps are known before they run; the tool loop decides turn by turn, so a person saw only what was done, and
the model lost parts of a long task. With the tool ``steps`` the model writes the whole list, and writes it again when
something in it changes: ``[{what, state: next | now | done | dropped}]``. The list is the model's own working plan. It
is no acceptance checklist (``checklist.py``), and nothing is done because it says so.

``StepList`` keeps it for one run. A step is known by its words, so it keeps its number of birth (``id``) while the
list around it changes. Each change is a ``loop.steps`` event with the whole list, from which the graph of operations is
drawn (``opgraph``) and a continued run takes its list back (``StepList.last``).
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from ..models.base import ToolSpec
from ..util import clip

NAME = "steps"
STATES = ("next", "now", "done", "dropped")
MAX_STEPS = 40
MAX_WORDS = 200  # characters of one step
STEPS = ToolSpec(
    NAME,
    "Keep the list of the steps of a long task, which the person watches. Use it when the task needs three or more "
    "separate steps; never for a question or a short task. Give the whole list every time, in order, each step in a few "
    "words, in the person's language. Call it in the same turn as the first call of the work, before that call, never in "
    "a turn of its own. Call it again, together with the next step's first call, when a step is done (only after you have "
    "seen its results) or the list has to change. One step at a time is 'now'.",
    {"type": "object", "properties": {
        "steps": {"type": "array", "items": {"type": "object", "properties": {
            "what": {"type": "string", "description": "the step, in a few words, the same words every time"},
            "state": {"type": "string", "enum": list(STATES)}}, "required": ["what", "state"]}},
        "why": {"type": "string", "description": "when steps were added or dropped: the reason, in one sentence"}},
     "required": ["steps"]})
# the words small models use for the same states
SAID = {"next": "next", "pending": "next", "todo": "next", "to do": "next", "waiting": "next", "planned": "next",
        "not started": "next", "now": "now", "in progress": "now", "doing": "now", "current": "now", "active": "now",
        "running": "now", "done": "done", "completed": "done", "complete": "done", "finished": "done",
        "dropped": "dropped", "cancelled": "dropped", "canceled": "dropped", "skipped": "dropped",
        "removed": "dropped"}


def _same(what: str) -> str:
    """The words two writings of one step share: case, spaces and a full stop do not make another step."""
    return " ".join(what.casefold().split()).rstrip(" .;")


def read(value: Any) -> list[tuple[str, str]]:
    """The steps a call names, as (what, state). A list written as JSON text, a step that is only words and the usual
    other names of a state are read as what they mean; ``ValueError`` says what cannot be."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError("steps must be a list of {what, state}") from None
    if not isinstance(value, list) or not value:
        raise ValueError("steps must be a list of {what, state}, with every step of the task")
    if len(value) > MAX_STEPS:
        raise ValueError(f"at most {MAX_STEPS} steps: put small ones together")
    out = []
    for n, item in enumerate(value, 1):
        item = {"what": item} if isinstance(item, str) else item
        words = next((item[k] for k in ("what", "step", "text", "name", "title", "content")
                      if isinstance(item.get(k), str) and item[k].strip()), "") if isinstance(item, dict) else ""
        if not words:
            raise ValueError(f"step {n} does not say what it is")
        said = str(item.get("state") or item.get("status") or "next")
        state = SAID.get(" ".join(said.lower().replace("_", " ").replace("-", " ").split()))
        if state is None:
            raise ValueError(f"step {n}: state {clip(said, 40)!r} is not one of {', '.join(STATES)}")
        out.append((clip(" ".join(words.split()), MAX_WORDS), state))
    return out


class StepList:
    """The list of one run of the tool loop."""

    def __init__(self, items: Iterable[dict[str, Any]] = ()) -> None:
        self.items = [{"id": int(i["id"]), "what": str(i["what"]), "state": str(i["state"])} for i in items]

    @classmethod
    def last(cls, events: Any, run_id: str) -> "StepList":
        """The list as a run that stopped had it, from its last ``loop.steps`` event."""
        told = events.of_run(run_id, ("loop.steps",))
        return cls(told[-1]["data"].get("steps") or () if told else ())

    def __bool__(self) -> bool:
        return bool(self.items)

    def write(self, value: Any) -> dict[str, Any] | None:
        """Takes the list a call gives, and returns what the ``loop.steps`` event says of it; None when nothing changed.
        What the model got wrong is mended, since asking again costs a turn: of two steps that are ``now`` the first is;
        when none is and some are ``next``, the first of those is; one left out of the list is dropped, unless it was
        done: what was done stays."""
        new, free = [], [dict(i) for i in self.items]
        born = max((i["id"] for i in self.items), default=0)
        for what, state in read(value):
            had = next((i for i in free if _same(i["what"]) == _same(what)), None)
            if had is not None:
                free.remove(had)
                new.append({**had, "state": state})
            else:
                born += 1
                new.append({"id": born, "what": what, "state": state})
        for left in free:  # each where it stood: after the one that was before it
            before = [i["id"] for i in self.items[:next(n for n, i in enumerate(self.items) if i["id"] == left["id"])]]
            at = max((n for n, i in enumerate(new, 1) if i["id"] in before), default=0)
            new.insert(at, {**left, "state": "done" if left["state"] == "done" else "dropped"})
        now = [i for i in new if i["state"] == "now"] or [i for i in new if i["state"] == "next"][:1]
        for i in new:
            if i["state"] == "now":
                i["state"] = "next"
        if now:
            now[0]["state"] = "now"
        if new == self.items:
            return None
        was = {i["id"]: i["state"] for i in self.items}
        first, self.items = not self.items, new
        return {"steps": [dict(i) for i in new], "done": self.count("done"), "of": len(new) - self.count("dropped"),
                "added": [] if first else [i["id"] for i in new if i["id"] not in was and i["state"] != "dropped"],
                "dropped": [i["id"] for i in new if i["state"] == "dropped" and was.get(i["id"], "dropped") != "dropped"]}

    def count(self, state: str) -> int:
        return sum(i["state"] == state for i in self.items)

    def left(self) -> list[str]:
        """The steps never begun, by the list. The one that is ``now`` is not among them: the run's answer ends it, and an
        answer comes with no call that could say so."""
        return [i["what"] for i in self.items if i["state"] == "next"]

    def text(self) -> str:
        """The list as the model reads it."""
        return "\n".join(f"{n}. [{i['state']}] {i['what']}" for n, i in enumerate(self.items, 1))
