"""A step that runs a program its person wrote (``script``), and one that waits.

The program is in the everyday part of JavaScript (``neuronium.script``) and runs in a process of its own
(``script.apart``): it is given the rows that came to the step and the ones of the earlier steps it names, and reaches
nothing else. ``each``: it is run once for every row (``$json``, ``item``) and not once for all (``$input.all()``,
``items``)."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .. import script
from ..script import apart
from .expr import StepError
from .flow import SECONDS, Rows, read

if TYPE_CHECKING:  # pragma: no cover
    from .rows import At

# a program that names a step by something it counts may mean any of them
_ANY = re.compile(r"\$\(\s*(?!['\"`])|\$items\(\s*(?![)'\"`])|\$node\s*\[\s*(?!['\"`])")
LONGEST = 3600.0  # seconds one step may wait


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
    program, each = str(a.get("program") or ""), bool(a.get("each"))
    if not program.strip():
        raise ProgramError("the program is empty")
    try:
        return apart.run(script_job(program, at, each=each), seconds=float(a.get("seconds") or apart.SECONDS))
    except script.ScriptError as exc:
        raise ProgramError(f"the program cannot be read: {exc}") from None
    except apart.Failed as exc:
        said = f" (it said: {' | '.join(exc.logs[-3:])})" if exc.logs else ""
        raise ProgramError(f"{exc}{said}") from None


def step(a: dict[str, Any], at: "At") -> Any:
    answer, places = run(a, at), at.flow.places(at.flow.op)
    made = answer["rows"]
    if a.get("each"):
        out, origin = [], []
        for i, row in enumerate(made):
            for r in row if isinstance(row, list) else [] if row is None else [row]:
                out.append(r)
                origin.append([places[i]] if i < len(places) else [])
        return Rows(out, origin if places else None)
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
        at.ctx.budget.stopped.wait(seconds)
        at.ctx.budget.give_back(seconds)
    return same({}, at)
