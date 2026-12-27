"""A plan, a skill, a process and their helpers go on after their process died (NG-1501): what is done is not done
again, what was on its way starts again, and of an act nobody saw the end of a person is asked."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from neuronium import Engine, ScriptedModel
from neuronium.oplog import OpLog
from neuronium.skills.ir import SkillGraph
from neuronium.store import SCHEMA_VERSION, Store
from neuronium.tools.base import Tool, schema
from neuronium.transcript import ResumeRefused

from test_opgraph import drawn

HERE = Path(__file__).resolve().parent
PASS = {"pass": True, "score": 1.0, "issues": []}
CONFIG = {"model": {"provider": "openai", "name": "test-model"}, "learn": {"explore": False},
          "harness": {"fast_path": False, "parallel": 1, "check_rounds": 0, "max_foreach": 30}}


def step(n: int, tool: str = "look", **more: Any) -> dict[str, Any]:
    return {"id": f"s{n}", "kind": "tool", "name": f"step {n}", "tool": tool, "args": {"n": n},
            **({"after": [f"s{n - 1}"]} if n > 1 else {}), **more}


FIVE = {"steps": [step(n) for n in (1, 2, 3, 4, 5)], "output": "s5"}
ACTING = {"steps": [step(1), step(2, "press"), step(3)], "output": "s3"}
LIST = {"steps": [{"id": "s1", "kind": "tool", "name": "each", "tool": "look", "args": {"n": "{{item}}"},
                   "foreach": json.dumps(list(range(20)))}], "output": "s1"}


def helped(kind: str) -> dict[str, Any]:
    """A plan whose second step is the work of a helper: a sub-agent or a skill of five steps of its own."""
    way = {"kind": "agent", "task": "look at the five shelves", "mode": "plan"} if kind == "agent" else \
        {"kind": "skill", "skill": "shelves", "inputs": {"task": "look at the five shelves"}}
    return {"steps": [{**step(1), "args": {"n": 11}}, {"id": "s2", "name": "helper", "after": ["s1"], **way},
                      {**step(3), "args": {"n": 13}}], "output": "s3"}


def engine(root: Path, model: dict[str, Any], die: int = -1, before: bool = True, **config: Any) -> Engine:
    """A workspace whose tools write each call they made down in a file, and whose process dies inside the call
    ``die`` (``before``: nothing of it was done)."""
    log = root / "calls.txt"

    def note(args: dict[str, Any], t: Any) -> str:
        n = int(args["n"])
        if n == die and before:
            os._exit(3)
        with log.open("a") as f:
            f.write(f"{n}\n")
        if n == die:
            os._exit(3)
        return f"shelf {n}: {n * 10} jars"

    e = Engine(root, config={**CONFIG, **config}, model=ScriptedModel({"verify": PASS, **model}), env={})
    number = schema({"n": "integer"}, ["n"])
    e.tools.add(Tool("look", "Look at a shelf.", number, note))
    e.tools.add(Tool("press", "Press the button.", number, note, risk="write"))
    e.tools.add(Tool("screen", "Look at the screen.", number, lambda a, t: f"seen\nsecret {note(a, t)}",
                     meta={"sensitive": True}))
    e.approver = lambda request: True
    if e.skills.get("shelves") is None:
        e.skills.add("shelves", SkillGraph.from_plan(FIVE), description="make a round", status="active")
    return e


def calls(root: Path) -> list[int]:
    return [int(x) for x in (root / "calls.txt").read_text().split()] if (root / "calls.txt").exists() else []


def helper_plans(req: Any) -> dict[str, Any]:
    """The planner of a run with a sub-agent: the top task's plan, then the helper's."""
    return FIVE if "five shelves" in req.messages[-1].content else helped("agent")


def turn(*made: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    return {"tool_calls": [{"id": f"c{i}{n}", "name": n, "arguments": a} for i, (n, a) in enumerate(made)]}


SCENES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {  # the model's answers, and how the run is started
    "plan": ({"plan": FIVE}, {"mode": "plan"}),
    "acting": ({"plan": ACTING}, {"mode": "plan"}),
    "list": ({"plan": LIST}, {"mode": "plan"}),
    "skill": ({}, {"skill": "shelves"}),
    "agent": ({"plan": helper_plans}, {"mode": "plan"}),
    "inner": ({"plan": helped("skill")}, {"mode": "plan"}),
    "loop": ({"loop": [turn(("look", {"n": 11})), turn(("delegate", {"task": "look at the five shelves"})),
                       turn(("look", {"n": 13})), "Seen."], "plan": FIVE}, {"mode": "loop"}),
}
CHILD = """
import sys
from pathlib import Path
sys.path[:0] = [sys.argv[1]]
import test_resume_steps as t
root, scene, die, before = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5] == "before"
model, how = t.SCENES[scene if scene != "process" else "skill"]
e = t.engine(root, model, die, before)
if scene == "process":
    e.processes.create("count", "shelves")
    e.processes.run("count", "Count the jars")
else:
    e.run("Count the jars", **how)
print("survived")
"""


def killed(root: Path, scene: str, die: int, when: str = "before") -> str:
    """Runs a scene in a process that dies inside its call ``die``; returns the run it left."""
    env = {**os.environ, "PYTHONPATH": str(HERE.parent / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    p = subprocess.run([sys.executable, "-c", CHILD, str(HERE), str(root), scene, str(die), when], env=env,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 3 and "survived" not in p.stdout, p.stderr
    db = Store(root / ".neuronium" / "neuronium.db") if (root / ".neuronium" / "neuronium.db").exists() else None
    if db is None:
        [path] = root.glob(".neuronium/*.db")
        db = Store(path)
    try:
        return str(db.one("SELECT id FROM runs WHERE parent_id IS NULL ORDER BY rowid DESC")["id"])
    finally:
        db.close()


# == what is done is not done again =====================================================================================

def test_a_plan_of_five_steps_goes_on_from_the_third(tmp_path) -> None:
    rid = killed(tmp_path, "plan", 3)
    assert calls(tmp_path) == [1, 2]
    e = engine(tmp_path, {})  # no answer for the planner: the plan is the one it had
    try:
        assert e.recover()["interrupted"] == [rid] and e.resumable(rid)
        r = e.resume(rid)
        assert r.ok and r.run_id == rid and r.mode == "plan" and r.output == "shelf 5: 50 jars"
        assert calls(tmp_path) == [1, 2, 3, 4, 5]  # each once
        states = e.runs.graph(rid)["states"]
        assert states["s1"]["output"] == "shelf 1: 10 jars" and {s["status"] for s in states.values()} == {"done"}
        g = drawn(e, rid)
        assert [g.nodes[f"r1.s{n}"]["status"] for n in (1, 2, 3, 4, 5)] == ["done"] * 5
        assert not e.store.query("SELECT * FROM op_states") and not e.store.query("SELECT * FROM plans")  # it is over
        with pytest.raises(ResumeRefused, match="finished"):
            e.resume(rid)
    finally:
        e.close()


def test_the_command_goes_on_with_a_plan(tmp_path) -> None:
    killed(tmp_path, "process", 3)
    from neuronium import cli
    here = os.getcwd()
    real = cli.App.open

    def opened(self: Any) -> Engine:
        self.engine = engine(tmp_path, {})
        return self.engine
    cli.App.open = opened  # type: ignore[method-assign]
    try:
        assert cli.main(["-w", str(tmp_path), "resume"]) == 0
    finally:
        cli.App.open = real  # type: ignore[method-assign]
        os.chdir(here)
    assert calls(tmp_path) == [1, 2, 3, 4, 5]


def test_a_skill_goes_on_from_the_step_it_stopped_at(tmp_path) -> None:
    rid = killed(tmp_path, "skill", 3)
    e = engine(tmp_path, {})
    try:
        e.recover()
        r = e.resume(rid)
        assert r.ok and r.mode == "skill" and r.skill == "shelves" and r.output == "shelf 5: 50 jars"
        assert calls(tmp_path) == [1, 2, 3, 4, 5]
        drawn(e, rid)
    finally:
        e.close()


def test_a_process_goes_on_and_is_counted_once(tmp_path) -> None:
    rid = killed(tmp_path, "process", 3)
    e = engine(tmp_path, {})
    try:
        e.recover()
        assert e.store.query("SELECT * FROM process_runs") == []
        assert e.resume(rid).ok and calls(tmp_path) == [1, 2, 3, 4, 5]
        [row] = e.store.query("SELECT * FROM process_runs")
        assert (row["name"], row["version"], row["role"], row["run_id"], row["ok"]) == ("count", 1, "active", rid, 1)
        assert e.runs.get(rid)["kind"] == "process"
    finally:
        e.close()


@pytest.mark.parametrize("scene", ["agent", "inner", "loop"])
def test_a_helper_inside_a_run_goes_on_from_its_own_step(tmp_path, scene) -> None:
    """A sub-agent of a plan, a skill inside a plan, and a sub-agent of the tool loop: the helper's first two steps are
    not made again, nor is the step before the helper."""
    rid = killed(tmp_path, scene, 3)
    assert calls(tmp_path) == [11, 1, 2]
    left = SCENES[scene][0]["loop"][2:] if scene == "loop" else None
    e = engine(tmp_path, {"loop": left} if left else {})
    try:
        e.recover()
        r = e.resume(rid)
        assert r.ok, r.error
        assert calls(tmp_path) == [11, 1, 2, 3, 4, 5, 13]
        [child] = e.runs.children(rid)  # the same helper, not another
        assert child["status"] == "ok" and child["output"] == "shelf 5: 50 jars"
        g = drawn(e, rid)
        assert [run["status"] for run in g.runs.values()] == ["ok", "ok"]
        if scene == "loop":
            [ev] = e.events.of_run(rid, ("loop.resumed",))
            assert ev["data"]["continued"] == 1 and ev["data"]["unknown"] == 0
    finally:
        e.close()


def test_a_list_of_twenty_goes_on_from_the_item_it_stopped_at(tmp_path) -> None:
    rid = killed(tmp_path, "list", 12)
    assert calls(tmp_path) == list(range(12))
    e = engine(tmp_path, {})
    try:
        e.recover()
        r = e.resume(rid)
        assert r.ok and calls(tmp_path) == list(range(20))
        assert r.output == [f"shelf {n}: {n * 10} jars" for n in range(20)]
        node = drawn(e, rid).nodes["r1.s1"]
        assert node["status"] == "done" and node["ticks"] == [1] * 20
    finally:
        e.close()


def test_a_run_that_stopped_before_its_plan_was_made_starts_over(tmp_path) -> None:
    """Nothing was done yet: the task is planned under the same run id."""
    e = engine(tmp_path, {"plan": FIVE})
    try:
        ctx = e.open_run("Count the jars")
        ctx.oplog = OpLog.of(ctx, {"call": "solve", "task": "Count the jars", "inputs": {"task": "Count the jars"},
                                   "skill": None, "mode": "plan"})
        e.live.clear()
        e.runs.set(ctx.run_id, status="interrupted")
        r = e.resume(ctx.run_id)
        assert r.ok and r.run_id == ctx.run_id and calls(tmp_path) == [1, 2, 3, 4, 5]
    finally:
        e.close()


# == an act nobody saw the end of =======================================================================================

@pytest.mark.parametrize("when, said, made", [
    ("after", "Yes, it was done", [1, 2, 3]), ("before", "No, do it now", [1, 2, 3])])
def test_an_act_nobody_saw_the_end_of_is_asked_about(tmp_path, when, said, made) -> None:
    rid = killed(tmp_path, "acting", 2, when)
    e = engine(tmp_path, {})
    asked: list[dict[str, Any]] = []

    def person(request: dict[str, Any]) -> Any:
        asked.append(request)
        return said if request["kind"] == "question" else True
    e.approver = person
    try:
        [row] = [r for r in e.store.query("SELECT * FROM op_states") if r["op"] == "s2"]
        assert (row["status"], row["acts"], json.loads(row["args"])) == ("running", 1, {"n": 2})
        e.recover()
        assert e.resume(rid).ok and calls(tmp_path) == made
        [question] = [a for a in asked if a["kind"] == "question"]
        assert "step 2 (press)" in question["prompt"] and '{"n": 2}' in question["prompt"]
        assert question["options"] == ["Yes, it was done", "No, do it now"] and question["node"] == "s2"
        drawn(e, rid)
    finally:
        e.close()


def test_an_act_nobody_says_about_is_not_made_again(tmp_path) -> None:
    """With nobody to say, the run stops and keeps where it was: continued again, it asks again."""
    rid = killed(tmp_path, "acting", 2, "after")
    e = engine(tmp_path, {"repair": {"action": "retry"}})
    e.approver = None
    try:
        e.recover()
        r = e.resume(rid)
        assert not r.ok and "nobody said whether it was done" in r.error and calls(tmp_path) == [1, 2]
        assert not e.events.of_run(rid, ("budget.exceeded", "run.crash"))
        assert e.resumable(rid)
        e.approver = lambda request: "1" if request["kind"] == "question" else True
        assert e.resume(rid).ok and calls(tmp_path) == [1, 2, 3]
        drawn(e, rid)
    finally:
        e.close()


def test_a_person_who_writes_in_russian_is_asked_in_russian(tmp_path) -> None:
    e = engine(tmp_path, {})
    asked: list[str] = []
    e.approver = lambda request: asked.append(request["prompt"]) or "Нет, выполнить сейчас."
    try:
        ctx = e.open_run("Нажми кнопку")
        op = SkillGraph.from_plan(ACTING).op("s2")
        assert e.agent.unsure(op, 3, '{"n":2}', ctx) is False
        assert "пункт 4" in asked[0] and "оно выполнено?" in asked[0]
        e.approver = lambda request: "maybe"
        assert e.agent.unsure(op, -1, "", ctx) is None
    finally:
        e.close()


def test_an_act_is_written_as_started_after_the_yes_and_before_it_is_made(tmp_path) -> None:
    """A person's leave, the record that it starts, the act, the record of its result (section 3 of the plan)."""
    e = engine(tmp_path, {"plan": ACTING}, permissions={"mode": "ask"})
    seen: list[tuple[str, int, str]] = []

    def look(where: str) -> None:
        [row] = e.store.query("SELECT acts, status FROM op_states WHERE op='s2' AND item=-1")
        seen.append((where, row["acts"], row["status"]))
    e.approver = lambda request: look("asked") or True
    e.tools.add(Tool("press", "Press the button.", schema({"n": "integer"}), lambda a, t: look("made") or "pressed",
                     risk="write"))
    e.tools.add(Tool("look", "Look.", schema({"n": "integer"}), lambda a, t: look("after") if a["n"] == 3 else "a jar"))
    try:
        assert e.run("Press it", mode="plan").ok
        assert seen == [("asked", 0, "running"), ("made", 1, "running"), ("after", 0, "done")]
    finally:
        e.close()


def test_a_read_cut_off_in_the_tool_loop_ends_as_its_step(tmp_path) -> None:
    """Regression: a call of the loop that only reads and was cut off by a crash was made again under no step, so the
    page showed the step as failed though the run was kept with it done."""
    e = engine(tmp_path, {"loop": [turn(("look", {"n": 1}), ("press", {"n": 2})), turn(("look", {"n": 3})), "Seen."]})
    look, dead = e.tools.get("look").fn, [True]

    def dies(a: dict[str, Any], t: Any) -> str:
        if a["n"] == 3 and dead:
            dead.clear()
            raise KeyboardInterrupt
        return look(a, t)
    e.tools.get("look").fn = dies
    try:
        with pytest.raises(KeyboardInterrupt):
            e.run("Look and press", mode="loop")
        [run] = e.runs.list(1)
        e.live.clear()
        e.runs.set(run["id"], status="interrupted")
        e.events.emit(run["id"], "run.interrupted")
        assert e.resume(run["id"]).ok and calls(tmp_path) == [1, 2, 3]
        g = drawn(e, run["id"])
        assert [(n["name"], n["status"]) for n in g.nodes.values() if n.get("op")] == [
            ("look", "done"), ("press", "done"), ("look", "done")]
        starts = [ev["node"] for ev in e.events.of_run(run["id"], ("tool.call",))]
        assert starts == ["t1", "t2", "t3", "t3"]
    finally:
        e.close()


# == what is counted, kept and left out =================================================================================

def test_a_continuation_counts_what_was_spent(tmp_path) -> None:
    rid = killed(tmp_path, "plan", 4)
    e = engine(tmp_path, {})
    try:
        spent = json.loads(e.runs.get(rid)["spent"])
        assert spent["llm_calls"] == 1 and spent["ops"] == 3
        e.runs.set(rid, spent={**spent, "seconds": 300, "tokens": 500})
        e.recover()
        seen: dict[str, Any] = {}
        e.tools.add(Tool("look", "Look.", schema({"n": "integer"}),
                         lambda a, t: seen.update(t.ctx.budget.snapshot()) or "a jar"))
        assert e.resume(rid).ok
        assert seen["ops"] == 5 and seen["tokens"] >= 500 and 300 <= seen["seconds"] < 400
    finally:
        e.close()


def test_a_person_gives_a_run_that_had_used_up_its_budget_another(tmp_path) -> None:
    e = engine(tmp_path, {"plan": FIVE}, harness={**CONFIG["harness"], "max_total_ops": 3})
    try:
        r = e.run("Count the jars", mode="plan")
        assert not r.ok and "budget" in r.error and calls(tmp_path) == [1, 2, 3]
        assert e.resume(r.run_id).ok and calls(tmp_path) == [1, 2, 3, 4, 5]
        drawn(e, r.run_id)
    finally:
        e.close()


def test_a_plan_that_failed_is_tried_again_from_the_step_that_failed(tmp_path) -> None:
    e = engine(tmp_path, {"plan": FIVE}, harness={**CONFIG["harness"], "max_edits": 0})
    broken = [True]
    look = e.tools.get("look").fn
    e.tools.get("look").fn = lambda a, t: 1 / 0 if a["n"] == 3 and broken[0] else look(a, t)
    try:
        r = e.run("Count the jars", mode="plan")
        assert not r.ok and calls(tmp_path) == [1, 2] and e.resumable(r.run_id)
        broken.clear()
        broken.append(False)
        again = e.resume(r.run_id)
        assert again.ok and again.run_id == r.run_id and calls(tmp_path) == [1, 2, 3, 4, 5]
        drawn(e, r.run_id)
    finally:
        e.close()


def test_a_run_that_stopped_in_its_check_is_checked_and_not_done_again(tmp_path) -> None:
    dead = [True]

    def verify(req: Any) -> dict[str, Any]:
        if dead:
            dead.clear()
            raise KeyboardInterrupt
        return PASS
    e = engine(tmp_path, {"plan": FIVE, "verify": verify})
    try:
        with pytest.raises(KeyboardInterrupt):
            e.run("Count the jars", mode="plan")
        [run] = e.runs.list(1)
        e.live.clear()
        e.runs.set(run["id"], status="interrupted")
        r = e.resume(run["id"])
        assert r.ok and r.score == 1.0 and calls(tmp_path) == [1, 2, 3, 4, 5]
    finally:
        e.close()


def test_what_a_person_added_goes_on_with_the_run(tmp_path) -> None:
    """The plan as it stood when the run stopped, rebuilt for what a person added: the rebuilt steps go on, and the task
    the answer is checked against still has the addition."""
    rest = {"steps": [{**step(1), "id": "n1", "args": {"n": 8}}, {**step(1), "id": "n2", "args": {"n": 9}, "after": ["n1"]}],
            "output": "n2"}
    e = engine(tmp_path, {"plan": FIVE, "plan.revise": rest})
    look, dead = e.tools.get("look").fn, [True]

    def adds(a: dict[str, Any], t: Any) -> str:
        if a["n"] == 2:
            e.steer(t.ctx.run_id, "and count the lids")
        if a["n"] == 9 and dead:
            dead.clear()
            raise KeyboardInterrupt
        return look(a, t)
    e.tools.get("look").fn = adds
    try:
        with pytest.raises(KeyboardInterrupt):
            e.run("Count the jars", mode="plan")
        [run] = e.runs.list(1)
        e.live.clear()
        e.runs.set(run["id"], status="interrupted")
        assert e.resume(run["id"]).ok and calls(tmp_path) == [1, 2, 8, 9]
        assert "count the lids" in e.runs.get(run["id"])["task"]
        assert len(e.events.of_run(run["id"], ("person.heard",))) == 1  # heard once, not again
    finally:
        e.close()


def test_a_plan_a_person_stopped_goes_on(tmp_path) -> None:
    e = engine(tmp_path, {"plan": FIVE})
    look = e.tools.get("look").fn
    stop = [True]

    def cancelling(a: dict[str, Any], t: Any) -> str:
        if a["n"] == 2 and stop.pop() if stop else False:
            e.cancel(t.ctx.run_id)
        return look(a, t)
    e.tools.get("look").fn = cancelling
    try:
        r = e.run("Count the jars", mode="plan")
        assert r.status == "cancelled"
        assert e.resume(r.run_id).ok and calls(tmp_path) == [1, 2, 3, 4, 5]
    finally:
        e.close()


def test_what_a_screen_showed_is_not_kept_and_is_read_again(tmp_path) -> None:
    plan = {"steps": [step(1, "screen"), step(2, "screen"), {"id": "s3", "kind": "tool", "tool": "look", "args": {"n": 3},
                      "when": "'20 jars' in s2", "after": ["s2"]}], "output": "s3"}
    e = engine(tmp_path, {"plan": plan})
    look = e.tools.get("look").fn

    def dies(a: dict[str, Any], t: Any) -> str:
        raise KeyboardInterrupt
    e.tools.get("look").fn = dies
    try:
        with pytest.raises(KeyboardInterrupt):
            e.run("Read the screen", mode="plan")
        [run] = e.runs.list(1)
        rows = {r["op"]: r for r in e.store.query("SELECT * FROM op_states")}
        assert "secret" not in json.dumps(rows) and rows["s2"]["hidden"] == 1
        e.live.clear()
        e.runs.set(run["id"], status="interrupted")
        e.tools.get("look").fn = look
        assert e.resume(run["id"]).ok
        assert calls(tmp_path) == [1, 2, 1, 2, 3]  # what is still to be read is read again, in its order
    finally:
        e.close()


def test_the_rounds_of_a_step_go_on_where_they_were(tmp_path) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "tool": "press", "args": {"n": "{{iter}}"}, "until": "'40 jars' in output",
                       "max_iter": 6}], "output": "s1"}
    e = engine(tmp_path, {"plan": plan})
    press, dead = e.tools.get("press").fn, [True]

    def dies(a: dict[str, Any], t: Any) -> str:
        if int(a["n"]) == 2 and dead:
            dead.clear()
            raise KeyboardInterrupt
        return press(a, t)
    e.tools.get("press").fn = dies
    try:
        with pytest.raises(KeyboardInterrupt):
            e.run("Press until it is full", mode="plan")
        [run] = e.runs.list(1)
        e.live.clear()
        e.runs.set(run["id"], status="interrupted")
        e.approver = lambda request: "no" if request["kind"] == "question" else True
        assert e.resume(run["id"]).ok and calls(tmp_path) == [0, 1, 2, 3, 4]
    finally:
        e.close()


def test_a_run_that_keeps_no_records_keeps_no_steps(tmp_path) -> None:
    for harness in ({"transcript": False, "max_edits": 0}, {"_shadow": True, "max_edits": 0}):
        e = engine(tmp_path, {"plan": {"steps": [{"id": "s1", "kind": "code", "code": "no.such", "args": {}}], "output": "s1"}})
        try:
            r = e.run("Count", mode="plan", harness=harness)
            assert not e.store.query("SELECT * FROM plans") and not e.resumable(r.run_id)
        finally:
            e.close()


def test_the_server_goes_on_with_a_plan_by_itself(tmp_path) -> None:
    """``resume.auto``: a continuation that got through a step may be continued by itself again."""
    rid = killed(tmp_path, "plan", 3)
    e = engine(tmp_path, {}, resume={"auto": True})
    try:
        assert e.recover()["resume"] == [rid]
        assert e.resume(rid, auto=True).ok and e.runs.get(rid)["settled"] == 1
    finally:
        e.close()


def test_forgetting_a_run_forgets_its_steps(tmp_path) -> None:
    rid = killed(tmp_path, "plan", 3)
    e = engine(tmp_path, {})
    try:
        e.recover()
        assert e.store.query("SELECT * FROM op_states WHERE run_id=?", [rid])
        e.forget(rid)
        assert not e.store.query("SELECT * FROM op_states") and not e.store.query("SELECT * FROM plans")
    finally:
        e.close()


def test_a_store_of_version_three_opens(tmp_path) -> None:
    path = tmp_path / "v3.db"
    Store(path).close()
    raw = sqlite3.connect(path)
    raw.executescript("DROP TABLE plans; DROP TABLE op_states; ALTER TABLE runs DROP COLUMN spent; "
                      "ALTER TABLE tool_calls DROP COLUMN child; UPDATE meta SET value='3' WHERE key='schema_version'; "
                      "INSERT INTO runs (id, task, status) VALUES ('run_v3', 'kept', 'ok');")
    raw.commit()
    raw.close()
    s = Store(path)
    try:
        assert s.migrated == [4] and s.schema_version() == SCHEMA_VERSION == 4
        assert s.one("SELECT task, spent FROM runs") == {"task": "kept", "spent": None}
        assert s.query("SELECT * FROM op_states") == [] and (tmp_path / "v3.db.v3.bak").exists()
    finally:
        s.close()
