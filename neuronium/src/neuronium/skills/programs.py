"""A step that runs a program its person wrote (``script``), and one that waits.

The program is in the everyday part of JavaScript (``neuronium.script``) and runs in a process of its own
(``script.apart``): it is given the rows that came to the step and the ones of the earlier steps it names, and reaches
nothing else. ``each``: it is run once for every row (``$json``, ``item``) and not once for all (``$input.all()``,
``items``). It may read the files its rows carry and make new ones (``binary``): the engine sends it the bytes, and keeps
what it made."""
from __future__ import annotations

import base64
import re
from typing import TYPE_CHECKING, Any

from .. import script
from ..attached import cards, keep, open_card
from ..script import apart
from ..script.library import bytes_of
from ..script.world import CARD, NEW
from ..tools.base import ToolCtx, ToolError
from .expr import StepError
from .flow import SECONDS, Rows, read
from .remembered import who

if TYPE_CHECKING:  # pragma: no cover
    from .rows import At

# a program that names a step by something it counts may mean any of them
_ANY = re.compile(r"\$\(\s*(?!['\"`])|\$items\(\s*(?![)'\"`])|\$node\s*\[\s*(?!['\"`])")
LONGEST = 3600.0  # seconds one step may wait
SENT = 30_000_000  # bytes of all the files that a program is given to read
_READS = re.compile(r"getBinaryData|\bbinary\b[\s\S]*\bdata\b|\$binary\b[\s\S]*\bdata\b")  # it may read what is in one
_NOTES = re.compile(r"\$?\bgetWorkflowStaticData\b")


class ProgramError(StepError):
    """The program of a step failed, or gave nothing; the message says why."""


def script_job(program: str, at: "At", *, each: bool, kind: str = "program", only: int | None = None) -> dict[str, Any]:
    """What a program, or a formula (``kind``), is given (``script.apart``). ``only``: the one row that it needs."""
    flow = at.flow
    names, steps = script.reads(program, kind)
    if _ANY.search(program):
        steps = steps | {o.name or o.id for o in getattr(getattr(flow, "graph", None), "ops", ())}
    came = flow.came()
    if only is not None:  # the rows before it are named by nothing: they are sent empty, so that it keeps its number
        came = [None] * only + came[only:only + 1]
    known = {s: found for s in sorted(steps) if (found := flow.records(s)) is not None}
    given = {n: read(at.env[n]) for n in names if n in at.env}
    return {"program": program, "each": each, "came": came, "given": {**given, "iter": at.env.get("iter") or 0},
            "steps": {s: {"rows": found, "paired": [flow.paired(s, i) if only in (None, i) else None
                                                    for i in range(len(came) or 1)]} for s, found in known.items()},
            "zone": getattr(flow, "zone", ""), "about": flow.about}


def formula(text: str, env: dict[str, Any], *, lenient: bool = False) -> Any:
    """What a formula comes to whose pattern may take for ever on its text: counted in a process of its own, which is
    stopped when its time is over. It is sent the row it works on, and all of them only when it asks for them."""
    from .rows import At

    at = At(env)
    index = env["index"] if isinstance(env.get("index"), int) else 0
    job = script_job(text, at, each=False, kind="formula", only=None if "$i" in text else index)
    return apart.run({**job, "formula": text, "at": index, "lenient": lenient}, seconds=SECONDS)["value"]


def run(a: dict[str, Any], at: "At") -> dict[str, Any]:
    """The whole answer of a program: what it gave and what it said to the console."""
    program = str(a.get("program") or "")
    if not program.strip():
        raise ProgramError("the program is empty")
    try:
        job = {**script_job(program, at, each=bool(a.get("each"))), "lets": bool(at.flow.lets)}
        if _READS.search(program):
            job["files"] = _sent(job["came"], at)
        notes = Notes(at) if _NOTES.search(program) else None
        if notes is not None:
            job["kept"] = notes.had
        answer = apart.run(job, seconds=float(a.get("seconds") or apart.SECONDS))
        if notes is not None:
            notes.write(answer.get("kept"))
        return answer
    except script.ScriptError as exc:
        raise ProgramError(f"the program cannot be read: {exc}") from None
    except apart.Failed as exc:
        said = f" (it said: {' | '.join(exc.logs[-3:])})" if exc.logs else ""
        raise ProgramError(f"{exc}{said}") from None


class Notes:
    """What the programs of a process write down for their next runs: ``global``, which they all share, and ``node``, of
    this step alone (``$getWorkflowStaticData('node')``). In a run that is of no process they begin empty each time."""

    def __init__(self, at: "At") -> None:
        self.of = who(at.ctx)
        self.memory = at.ctx.engine.processes.remembered if self.of is not None else None
        self.names = {"global": "", "node": self.of.step if self.of is not None else ""}
        self.had = {k: self.memory.notes(self.of, name) if self.memory is not None else {} for k, name in self.names.items()}

    def write(self, now_: Any) -> None:
        for k, name in self.names.items():
            value = now_.get(k) if isinstance(now_, dict) else None
            if self.memory is not None and isinstance(value, dict) and value != self.had[k]:
                self.memory.note(self.of, name, value)


def _sent(came: list[Any], at: "At") -> dict[str, str]:
    """What is in the files of the rows that came, as far as there is room (``SENT``); one that is gone is not there."""
    out, room = {}, SENT
    for card in (c for row in came for c in cards(row).values()):
        if card[CARD] not in out and (size := int(card.get("size") or 0)) <= room:
            try:
                out[card[CARD]] = base64.b64encode(open_card(_here(at), card)).decode("ascii")
                room -= size
            except ToolError:
                continue
    return out


def _here(at: "At") -> ToolCtx:
    if getattr(at.ctx, "tools", None) is None:
        raise ProgramError("files are read and made only in a run")
    return ToolCtx(at.ctx.tools.root, at.ctx)


def _kept(value: Any, at: "At") -> Any:
    """What a program gave, with the files it made kept: a card in place of the bytes."""
    if isinstance(value, list):
        return [_kept(v, at) for v in value]
    if isinstance(value, dict) and any(isinstance(v, dict) and NEW in v for v in value.values()):
        return {k: keep(_here(at), bytes_of(v[NEW]["data"], "base64"), v[NEW].get("name") or "", v[NEW].get("type") or "")
                if isinstance(v, dict) and isinstance(v.get(NEW), dict) else v for k, v in value.items()}
    return value


def step(a: dict[str, Any], at: "At") -> Any:
    from .rows import each

    answer, places = run(a, at), at.flow.places(at.flow.op)
    try:
        made = _kept(answer["rows"], at)
    except ToolError as exc:
        raise ProgramError(str(exc)) from None
    if a.get("each"):
        why = {int(i): str(said) for i, said in (answer.get("failed") or {}).items()}

        def of_row(i: int, _row: Any) -> list[Any]:
            if i in why:
                raise ProgramError(why[i])
            return made[i] if isinstance(made[i], list) else [] if made[i] is None else [made[i]]
        return each(at, at.flow.came(), places, of_row)
    if made is None:
        raise ProgramError("the program gave nothing: end it with return and the rows")
    if not isinstance(made, list):
        return made
    of = answer.get("of") or []
    if not places or len(of) != len(made) or not any(of):
        return Rows(made)  # it does not say: by their places, when as many came as went out (``Rows``)
    one = [places[0]] if len(places) == 1 else []
    return Rows(made, [[places[n] for n in numbers if 0 <= n < len(places)] if numbers else one for numbers in of])


def wait(a: dict[str, Any], at: "At") -> Any:
    """The rows as they came, some seconds later."""
    from .rows import RowsError, number, same

    came = at.flow.came()
    try:
        seconds = float(number(at.fill(a.get("seconds") or 0, 0, came[0] if came else None, came)))
    except (ValueError, TypeError):
        raise RowsError("say how many seconds to wait") from None
    if seconds > LONGEST:
        raise RowsError(f"a step waits {LONGEST:g} seconds at most, not {seconds:g}")
    if seconds > 0 and at.ctx is not None:
        at.ctx.budget.pause(seconds)
    return same({}, at)
