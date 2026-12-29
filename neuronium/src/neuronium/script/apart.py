"""A program of a step, run in a process of its own.

A formula is short and runs where the engine does. A program may take seconds and much memory, so it runs apart: a new
Python that has this language and nothing else (no variables of the environment, no files to write, a limit on time and
on memory), reads its job as one JSON text and answers with one. It is stopped when its time is over, whatever it does.

The job: ``program``; ``each``: once for every row and not once for all; ``came``: the rows that came to the step;
``steps``: the rows of the earlier steps that the program may name, and for each of the rows that came which of them it is
from (``paired``); ``files``: what is in the files of the rows that came, for a program that reads them; ``given``: the
engine's own names; ``zone``; ``about``; ``kept``: what the program wrote down in its earlier runs; ``lets``: with
``each``, a row that it fails on does not end it. The answer: ``rows``, of every row it was run for one part when ``each``;
``failed``: the reasons by the numbers of such rows; ``of``: for each of the rows the ones it says it was made of;
``logs``; ``kept``; or ``error``.

A formula comes here only when its pattern may take for ever on its text (``patterns.Risky``): ``formula`` instead of
``program``, for the row number ``at``, ``lenient`` as in ``value``; the answer is ``value``.
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SECONDS, MEGABYTES, STEPS = 30.0, 1024, 20_000_000
LOGS = 200  # lines of the console that are kept
LATE = 5.0  # seconds more, for a program that ends by itself when its time is over
# the language alone, under a name of its own: the engine around it is not loaded
_BOOT = ("import importlib.util as u, sys; s = u.spec_from_file_location('nscript', sys.argv[1] + '/__init__.py', "
         "submodule_search_locations=[sys.argv[1]]); m = u.module_from_spec(s); sys.modules['nscript'] = m; "
         "s.loader.exec_module(m); from nscript import apart; apart.main()")


class Failed(RuntimeError):
    """The program ended with an error, or was stopped; ``logs``: what it had said."""

    def __init__(self, message: str, logs: list[str] | None = None) -> None:
        super().__init__(message)
        self.logs = logs or []


def run(job: dict[str, Any], *, seconds: float = SECONDS, megabytes: int = MEGABYTES) -> dict[str, Any]:
    """The answer to a job; ``Failed`` when the program did not end well."""
    limits = {"seconds": seconds, "megabytes": megabytes}
    asked = json.dumps({**job, "limits": limits}, ensure_ascii=True, default=str)
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0  # type: ignore[attr-defined]
    try:
        done = subprocess.run([sys.executable, "-I", "-c", _BOOT, str(HERE)], input=asked.encode("ascii"), env={},
                              capture_output=True, timeout=seconds + LATE, creationflags=flags, cwd=str(HERE.anchor))
    except subprocess.TimeoutExpired:
        raise Failed(f"the program ran longer than {seconds:g} seconds and was stopped") from None
    try:
        answer = json.loads(done.stdout.decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        said = (done.stderr.decode("utf-8", "replace").strip().splitlines() or [f"it ended with code {done.returncode}"])[-1]
        if done.returncode in (-9, -24):  # the system's limit on its time
            raise Failed(f"the program ran longer than {seconds:g} seconds and was stopped") from None
        raise Failed("the program takes too much memory" if "MemoryError" in said or done.returncode < 0
                     else f"the program could not run: {said}") from None
    if answer.get("error"):
        raise Failed(str(answer["error"]), answer.get("logs"))
    return answer


# -- in the process of its own ---------------------------------------------------------------------------------------
class _Around:
    """What the program can ask of the graph, as the job tells it (``world.Around``)."""

    def __init__(self, job: dict[str, Any]) -> None:
        self.job = job
        self.about = job.get("about") or {}

    def came(self) -> list[Any]:
        return self.job["came"]

    def records(self, step: str) -> list[Any] | None:
        return (self.job.get("steps") or {}).get(step, {}).get("rows")

    def paired(self, step: str, index: int) -> int | None:
        found = (self.job.get("steps") or {}).get(step, {}).get("paired") or []
        return found[index] if 0 <= index < len(found) else None

    def file(self, card: dict[str, Any]) -> bytes:
        from .values import error
        from .world import CARD

        found = (self.job.get("files") or {}).get(card.get(CARD))
        if found is None:
            raise error("Error", f"what is in {card.get('name') or 'the file'} cannot be read by a program: it is too large, "
                                 "or did not come to this step")
        return base64.b64decode(found)


def _limited(seconds: float, megabytes: int) -> None:
    try:
        import resource

        for what, most in ((resource.RLIMIT_AS, megabytes * 1024 * 1024), (resource.RLIMIT_CPU, int(seconds) + 3),
                           (resource.RLIMIT_FSIZE, 0)):
            try:
                resource.setrlimit(what, (most, most))
            except (ValueError, OSError):  # a system that has no such limit: the time is watched from outside
                pass
    except ImportError:
        pass


def work(job: dict[str, Any]) -> dict[str, Any]:
    """The job done here."""
    from . import value
    from .parse import program
    from .run import Program, Run, result
    from .values import Limit, ScriptError, Thrown
    from .world import made_of, names, packed, unwrapped

    limits, logs = job.get("limits") or {}, []
    kept = job.get("kept") if isinstance(job.get("kept"), dict) else {}
    around, seconds = _Around(job), float(limits.get("seconds") or SECONDS)
    room = 4 * 2 ** 20 * int(limits.get("megabytes") or MEGABYTES)  # in all: what it holds at once the system watches

    def running() -> Run:
        run = Run(steps=STEPS, seconds=seconds, zone=str(job.get("zone") or ""), depth=1_000, room=room)
        run.logs = logs
        return run

    def once(ready: Any, index: int, each: bool) -> Any:
        run = running()
        made = names(around, index, run, job.get("given") or {}, each=each, kept=kept)
        return result(packed(ready.run(made, run)), run)

    try:
        if "formula" in job:
            run = running()
            made = names(around, int(job.get("at") or 0), run, job.get("given") or {})
            return {"value": value(str(job["formula"]), made, run, lenient=bool(job.get("lenient")))}
        ready = Program(program(str(job.get("program") or "")))
        if not job.get("each"):
            made = once(ready, 0, False)
            return {"rows": unwrapped(made), "logs": logs[-LOGS:], "of": made_of(made), "kept": result(kept)}
        out: list[Any] = []
        failed: dict[int, str] = {}
        for i in range(len(job["came"])):
            try:
                out.append(unwrapped(once(ready, i, True)))
            except Thrown as exc:  # (one that ran out of its time or its room ends them all)
                if not job.get("lets"):
                    raise
                failed[i] = str(exc) or "the program failed"
                out.append(None)
        return {"rows": out, "logs": logs[-LOGS:], "of": None, "kept": result(kept), "failed": failed}
    except (Thrown, Limit, ScriptError) as exc:
        return {"error": str(exc) or "the program failed", "logs": logs[-LOGS:]}
    except RecursionError:
        return {"error": "the program is nested too deep", "logs": logs[-LOGS:]}


def main() -> None:
    """Reads a job from the standard input and writes the answer."""
    import threading

    from . import patterns

    patterns.MOST = dict.fromkeys(patterns.MOST, float("inf"))  # what takes too long here is stopped from outside
    job = json.loads(sys.stdin.buffer.read().decode("ascii"))
    limits = job.get("limits") or {}
    _limited(float(limits.get("seconds") or SECONDS), int(limits.get("megabytes") or MEGABYTES))
    sys.setrecursionlimit(50_000)
    threading.stack_size(256 * 1024 * 1024)  # calls inside calls need room
    out: list[dict[str, Any]] = []

    def go() -> None:
        try:
            out.append(work(job))
        except MemoryError:
            out.append({"error": "the program takes too much memory"})

    worker = threading.Thread(target=go)
    worker.start()
    worker.join()
    sys.stdout.write(json.dumps(out[0] if out else {"error": "the program could not run"}, ensure_ascii=True))
