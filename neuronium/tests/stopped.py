"""Work whose process dies in the middle, for the tests of going on with it (NG-1501, ``test_progress.py``).

``python tests/stopped.py <folder> <what>`` begins ``what`` in the folder with a scripted model and dies inside its third
step (``os._exit``: no ``finally`` runs, nothing is closed). ``build`` makes the same engine for the test that goes on
with it. What a step does outside is a line in ``did.txt``: what was done twice is there twice. Where the moment of the
death matters more than the process, ``until_dead`` has a run die of ``Died`` in the test's own process."""
from __future__ import annotations

import copy
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, SRC)

from neuronium import Engine, ScriptedModel  # noqa: E402
from neuronium.skills.ir import SkillGraph  # noqa: E402
from neuronium.tools.base import Tool, schema  # noqa: E402

CONFIG = {"model": {"provider": "openai", "name": "test-model"},
          "harness": {"fast_path": False, "parallel": 1, "check_rounds": 0}, "learn": {"explore": False}}
PASS = {"pass": True, "score": 1.0, "issues": []}
TASK = "Stamp the forms and report"


def _tool(i: str, name: str, n: Any, after: str = "", **more: Any) -> dict[str, Any]:
    return {"id": i, "kind": "tool", "tool": name, "args": {"n": n}, **({"after": [after]} if after else {}), **more}


def five(third: str = "look") -> dict[str, Any]:
    """A plan of five steps, one after another; the process dies in the third."""
    return {"steps": [_tool("s1", "stamp", 1), _tool("s2", "stamp", 2, "s1"), _tool("s3", third, 3, "s2"),
                      _tool("s4", "stamp", 4, "s3"),
                      {"id": "s5", "kind": "llm", "prompt": "Report: {{s1.text}} | {{s2.form}} | {{s3}} | {{s4.form}}",
                       "after": ["s4"]}], "output": "s5"}


HELPER = {"steps": [_tool("p1", "stamp", 0), {"id": "p2", "kind": "agent", "task": "Stamp the forms of floor two",
                                              "after": ["p1"]},
                    {"id": "p3", "kind": "llm", "prompt": "Sum up: {{p2}}", "after": ["p2"]}], "output": "p3"}
SKILLED = {"steps": [_tool("p1", "stamp", 0), {"id": "p2", "kind": "skill", "skill": "stamping", "after": ["p1"]},
                     {"id": "p3", "kind": "llm", "prompt": "Sum up: {{p2}}", "after": ["p2"]}], "output": "p3"}
TWENTY = {"steps": [_tool("s1", "look", "{{item}}", foreach=str(list(range(1, 21)))),
                    {"id": "s2", "kind": "llm", "prompt": "Count: {{s1}}", "after": ["s1"]}], "output": "s2"}


def call(name: str, i: int, **args: Any) -> dict[str, Any]:
    return {"tool_calls": [{"id": f"c{i}", "name": name, "arguments": args}]}


DELEGATE = call("delegate", 2, task="Stamp the forms of floor two")
# what is begun, and what the model says until the process dies, by the purpose of its calls
WORK: dict[str, dict[str, Any]] = {
    "plan": {"plan": five()},
    "acting": {"plan": five("press")},
    "skill": {},
    "process": {},
    "helper": {"plan": [HELPER, five()]},
    "skill in a plan": {"plan": SKILLED},
    "plan of a helper of the loop": {"plan": five(), "loop": [call("stamp", 1, n=0), DELEGATE]},
    "loop of a helper of the loop": {"loop": [call("stamp", 1, n=0), DELEGATE, call("stamp", 3, n=1),
                                              call("look", 4, n=3)]},
    "skill of the loop": {"loop": [call("stamp", 1, n=0), call("skill__stamping", 2, task=TASK)]},
    "list": {"plan": TWENTY},
}


def echo(request: Any) -> str:
    """A step's words are what it was asked with: its answer shows what it read."""
    return "ANSWER: " + request.messages[-1].content.split("Think step by step")[0]


def did(root: Path) -> list[str]:
    path = root / "did.txt"
    return path.read_text(encoding="utf-8").split("\n")[:-1] if path.exists() else []


def build(root: Path, what: str, *, die: bool = False, answers: dict[str, Any] | None = None,
          config: dict[str, Any] | None = None) -> tuple[Engine, ScriptedModel]:
    """The engine that does ``what`` in ``root``; ``die``: its third step ends the process. ``answers``: what the model
    says from now on (the plans it made before are not asked for again)."""
    at = 13 if what == "list" else 3
    model = ScriptedModel({"thought": echo, "verify": PASS, **copy.deepcopy(WORK[what] if answers is None else answers)})
    harness = {**CONFIG["harness"], "engine": "loop" if what.startswith("loop") else "plan", **(config or {}).get(
        "harness", {})}
    e = Engine(root, config={**CONFIG, **(config or {}), "harness": harness}, model=model, env={})

    def note(line: str) -> None:
        with (root / "did.txt").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def stamp(args: dict[str, Any], t: Any) -> dict[str, Any]:
        note(f"stamp {args['n']}")
        return {"form": args["n"], "text": f"form {args['n']} stamped{'.' * 400}!"}  # longer than a trace keeps

    def look(args: dict[str, Any], t: Any) -> str:
        if die and str(args["n"]) == str(at):
            os._exit(3)
        note(f"look {args['n']}")
        return f"shelf {args['n']}: 3 jars"

    def press(args: dict[str, Any], t: Any) -> str:
        note(f"press {args['n']}")
        if die:
            os._exit(3)  # it was done, and nobody was told
        return f"pressed {args['n']}"

    numbered = schema({"n": "integer"})
    e.tools.add(Tool("stamp", "Stamp a form.", numbered, stamp, risk="write"))
    e.tools.add(Tool("look", "Look at a shelf.", numbered, look))
    e.tools.add(Tool("press", "Press the button.", numbered, press, risk="write"))
    e.approver = lambda request: True
    return e, model


def begin(e: Engine, what: str) -> Any:
    if "skill" in what or what == "process":
        e.skills.add("stamping", SkillGraph.from_plan(five()), description="stamp the forms and report")
    if what == "skill":
        return e.run(TASK, skill="stamping")
    if what == "process":
        e.processes.create("forms", "stamping")
        return e.processes.run("forms", TASK)
    return e.run(TASK, mode="loop" if what.endswith("of the loop") else "plan")


class Died(BaseException):
    """The process dies here: nothing catches it, and nothing that would follow is written."""


def buried(e: Engine, rid: str) -> None:
    """The run's process is gone, for whoever looks at who owns it."""
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    e.live.clear()
    e.runs.set(rid, owner=f"{socket.gethostname()}:{p.pid}")


def until_dead(e: Engine, *args: Any, **kw: Any) -> str:
    """Runs a task that dies on the way (something in it raises ``Died``); returns the run's id."""
    try:
        e.run(*args, **kw)
    except Died:
        rid = e.runs.list(1)[0]["id"]
        buried(e, rid)
        return rid
    raise AssertionError("the run was to die")


def dies(root: Path, what: str) -> subprocess.CompletedProcess:
    """Begins ``what`` in a process of its own, which dies in the third step."""
    return subprocess.run([sys.executable, __file__, str(root), what], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")})


if __name__ == "__main__":
    begin(build(Path(sys.argv[1]), sys.argv[2], die=True)[0], sys.argv[2])
    print("survived")
