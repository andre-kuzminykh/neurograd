"""A graph of operations that goes on after its process died (NG-1501): what each step made is written as it ends, so a
plan, a skill, a process and the sub-agents inside them go on from the step they stopped at; what was done is not done
again, and a call that acts and never answered is asked about. The processes here really die (``stopped.py``)."""
from __future__ import annotations

import shutil
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from neuronium import prompts
from neuronium.agent.hooks import rewrite
from neuronium.engine import Engine
from neuronium.events import Budget
from neuronium.opgraph import OpGraph
from neuronium.progress import ACTING, Progress, kept_of, made_of
from neuronium.skills.ir import Op, SkillGraph
from neuronium.skills.runtime import NOT_REACHED, SUPERSEDED, OpError, Runtime
from neuronium.store import Store
from neuronium.tools.base import Tool, ToolError, schema
from neuronium.transcript import ResumeRefused
from neuronium.util import SCREEN_MARK

from scripts import NO_EXPLORE
from stopped import PASS, TASK, WORK, Died, _tool, buried, build, call, did, dies, echo, five, until_dead
from test_opgraph import drawn

DOTS = "." * 400


@pytest.fixture(scope="module")
def dead(tmp_path_factory) -> dict[str, Path]:
    """The folder each piece of work left behind: begun in a process of its own, which died in the third step."""
    base = tmp_path_factory.mktemp("dead")

    def one(what: str) -> tuple[str, Path, subprocess.CompletedProcess]:
        root = base / what.replace(" ", "_")
        root.mkdir()
        return what, root, dies(root, what)

    with ThreadPoolExecutor(4) as pool:
        ended = list(pool.map(one, WORK))
    for what, _, p in ended:
        assert p.returncode == 3 and "survived" not in p.stdout, f"{what}: {p.stderr[-2000:]}"
    return {what: root for what, root, _ in ended}


@pytest.fixture
def left(dead: dict[str, Path], tmp_path: Path):
    """``left(what, answers)`` → (a new engine on a copy of what the dead process left, its model, the run, the folder)."""
    engines: list[Engine] = []

    def take(what: str, answers: dict[str, Any] | None = None, **more: Any) -> tuple[Engine, Any, str, Path]:
        root = tmp_path / f"left{len(engines)}"
        shutil.copytree(dead[what], root)
        e, model = build(root, what, answers=answers or {}, **more)
        engines.append(e)
        [run] = e.runs.list(5)
        return e, model, run["id"], root

    yield take
    for e in engines:
        e.close()


def _starts(e: Engine, rid: str) -> list[tuple[str, bool]]:
    return [(ev["node"], bool(ev["data"].get("resumed"))) for ev in e.events.of_run(rid, ("op.start",))]


# == what was done is not done again =====================================================================================
def test_a_plan_whose_process_died_in_its_third_step_goes_on_from_it(left) -> None:
    """The point of NG-1501: five steps, the process killed in the third. The run goes on under its own id with the third;
    the first two are not done again, and the steps after them read their whole results, not the trace's first words."""
    e, model, rid, root = left("plan")
    assert did(root) == ["stamp 1", "stamp 2"] and e.runs.get(rid)["status"] == "running"
    assert e.recover() == {"interrupted": [rid], "resume": [], "skipped": []} and e.resumable(rid)
    shown = e.runs.graph(rid)  # what a person sees of a run that stopped: the graph as it stood
    assert shown["status"] == "failed" and {i: s["status"] for i, s in shown["states"].items()} == {
        "s1": "done", "s2": "done", "s3": "failed", "s4": "pending", "s5": "pending"}

    r = e.resume(rid)
    assert r.ok and r.run_id == rid and r.mode == "plan" and r.score == 1.0
    assert did(root) == ["stamp 1", "stamp 2", "look 3", "stamp 4"]
    assert f"form 1 stamped{DOTS}!" in r.output and "| 2 | shelf 3: 3 jars | 4" in r.output  # a field of a record too
    assert "plan" not in model.purposes()  # nobody planned it again
    assert _starts(e, rid) == [("s1", False), ("s2", False), ("s3", False), ("s3", True), ("s4", False), ("s5", False)]
    [ev] = e.events.of_run(rid, ("graph.resumed",))
    assert (ev["data"]["done"], ev["data"]["begun"]) == (2, ["s3"])
    graph = e.runs.graph(rid)
    assert graph["status"] == "ok" and {s["status"] for s in graph["states"].values()} == {"done"}
    assert [r["status"] for r in e.runs.list(5)] == ["ok"] and not e.resumable(rid)
    with pytest.raises(ResumeRefused, match="finished"):
        e.resume(rid)


INNER = ["stamp 0", "stamp 1", "stamp 2", "look 3", "stamp 4"]


@pytest.mark.parametrize("what, all_of_it, runs", [
    ("skill", INNER[1:], ["agent"]),
    ("process", INNER[1:], ["process"]),
    ("helper", INNER, ["agent", "agent"]),
    ("skill in a plan", INNER, ["agent", "skill"]),
    ("plan of a helper of the loop", INNER, ["agent", "agent"]),
    ("loop of a helper of the loop", ["stamp 0", "stamp 1", "look 3"], ["agent", "agent"]),
    ("skill of the loop", INNER, ["agent", "skill"]),
])
def test_a_skill_a_process_and_the_helpers_inside_go_on_too(left, what: str, all_of_it: list[str], runs: list[str]) -> None:
    """The same for whatever the work was: the sub-agent or the skill that was at work goes on as the run it was, and no
    second one is opened beside it."""
    says = ["Floor two is stamped.", "The forms are stamped."] if what.startswith("loop") else ["The forms are stamped."]
    e, _, rid, root = left(what, {"loop": says})
    r = e.resume(rid)
    assert r.ok, r.error
    assert did(root) == all_of_it
    made = e.store.query("SELECT kind, status FROM runs WHERE root_id=? ORDER BY rowid", [rid])
    assert [m["kind"] for m in made] == runs and {m["status"] for m in made} == {"ok"}
    if what in ("helper", "skill in a plan"):
        assert r.output.startswith("Sum up: Report: form 1 stamped") and f"{DOTS}!" in r.output
    if what == "process":  # its version counts the run once, by how it ended
        [row] = e.processes.runs("forms")
        assert (row["run_id"], row["ok"], row["version"], row["role"]) == (rid, 1, 1, "active")
        assert e.processes.need("forms")["versions"][0]["runs"] == 1


def test_a_list_goes_on_from_the_item_it_stopped_at(left) -> None:
    """Twenty items, the process killed at the thirteenth: twelve are not read again, and the answer has all twenty in
    their order."""
    e, _, rid, root = left("list")
    assert did(root) == [f"look {n}" for n in range(1, 13)]
    r = e.resume(rid)
    assert r.ok and did(root) == [f"look {n}" for n in range(1, 21)]
    assert r.output.index("shelf 12: 3 jars") < r.output.index("shelf 13: 3 jars") < r.output.index("shelf 20: 3 jars")
    first, again = [ev["data"] for ev in e.events.of_run(rid, ("op.items",))]
    assert "done" not in first and again["done"] == list(range(12)) and len(again["items"]) == 20


def test_a_run_that_dies_again_goes_on_once_more(left) -> None:
    """A second death loses nothing either: what the continuation did is kept as what the run did before it."""
    e, _, rid, root = left("plan")

    def dies_too(args: dict[str, Any], t: Any) -> str:
        raise Died()
    look = e.tools.get("look")
    e.tools.add(Tool("look", "Look at a shelf.", schema({"n": "integer"}), dies_too))
    with pytest.raises(Died):
        e.resume(rid)
    buried(e, rid)
    e.tools.add(look)
    assert e.resume(rid).ok and did(root) == ["stamp 1", "stamp 2", "look 3", "stamp 4"]
    assert e.runs.get(rid)["resumes"] == 2


def test_a_server_goes_on_by_itself_while_each_continuation_does_a_step(left) -> None:
    """``resume.auto``: a run of a plan is continued as one of the tool loop is; one whose continuation ended no operation
    is not tried again by itself."""
    e, _, rid, root = left("plan")
    assert e.recover(auto=True)["resume"] == [rid]

    def at(n: int) -> None:
        def look_or_stamp(name: str, risk: str) -> Tool:
            was = e.tools.get(name)

            def fn(args: dict[str, Any], t: Any) -> Any:
                if args["n"] == n:
                    raise Died()
                return was.fn(args, t)
            return Tool(name, was.description, was.parameters, fn, risk=risk)
        e.tools.add(look_or_stamp("look", "read"))
        e.tools.add(look_or_stamp("stamp", "read"))
    at(4)  # the continuation does the third step and dies in the fourth
    with pytest.raises(Died):
        e.resume(rid, auto=True)
    buried(e, rid)
    assert e.recover(auto=True)["resume"] == [rid]  # it got further: once more
    with pytest.raises(Died):
        e.resume(rid, auto=True)  # and dies where it was
    buried(e, rid)
    [skipped] = e.recover(auto=True)["skipped"]
    assert skipped["reason"] == "its last continuation stopped before it finished a turn"
    assert did(root) == ["stamp 1", "stamp 2", "look 3"]


# == a call that acts and never answered =================================================================================
def _asks(e: Engine, *said: Any) -> list[dict[str, Any]]:
    """The questions a person is asked, answered in order with ``said``."""
    asked, answers = [], list(said)

    def approver(request: dict[str, Any]) -> Any:
        if request["kind"] != "question":
            return True
        asked.append(request)
        return answers.pop(0) if answers else None
    e.approver = approver
    return asked


def test_an_action_that_was_done_is_not_done_again_once_a_person_says_so(left) -> None:
    e, _, rid, root = left("acting")
    [row] = e.store.query("SELECT * FROM op_states WHERE run_id=? AND op='s3'", [rid])
    assert (row["status"], row["output"]) == (ACTING, None)  # written before the call was made
    asked = _asks(e, "Yes, it was done")
    r = e.resume(rid)
    assert r.ok and did(root) == ["stamp 1", "stamp 2", "press 3", "stamp 4"]
    [question] = asked
    assert question["options"] == ["Yes, it was done", "No, do it now", "Stop here"]
    assert "press was under way, with {\"n\":\"3\"}" in question["prompt"] and question["node"] == "s3"
    assert "a person confirmed it" in r.output  # what the steps after it read in place of its result


def test_an_action_that_was_not_done_is_done_once_a_person_says_so(left) -> None:
    e, _, rid, root = left("acting")
    _asks(e, "hm?", "no")  # an answer that says neither is asked again, not guessed
    r = e.resume(rid)
    assert r.ok and did(root) == ["stamp 1", "stamp 2", "press 3", "press 3", "stamp 4"] and "pressed 3" in r.output
    assert [ev["data"]["said"] for ev in e.events.of_run(rid, ("op.unfinished",))] == ["answered", "again"]


@pytest.mark.parametrize("answer, status", [(None, "failed"), ("stop", "cancelled")])
def test_an_action_nobody_speaks_for_is_left_alone_and_asked_about_again(left, answer: Any, status: str) -> None:
    """Nobody there, or a person who wants to look first: nothing is done, the run says why it ended, and whoever goes on
    with it is asked the same."""
    e, _, rid, root = left("acting")
    _asks(e, answer)
    r = e.resume(rid)
    assert r.status == status and "press" in r.error and did(root) == ["stamp 1", "stamp 2", "press 3"]
    assert bool(e.events.of_run(rid, ("budget.exceeded",))) == (answer is not None)  # (what a person's stop says)
    assert e.resumable(rid)
    assert e.store.one("SELECT status FROM op_states WHERE run_id=? AND op='s3'", [rid]) == {"status": ACTING}
    asked = _asks(e, "yes")
    assert e.resume(rid).ok and len(asked) == 1
    assert did(root) == ["stamp 1", "stamp 2", "press 3", "stamp 4"]


def test_a_second_death_while_the_person_thinks_does_not_lose_the_question(left) -> None:
    """Regression: going on wrote the step down as running before the person was asked, so a process that died while the
    question waited left a step that looked like any other, and the next continuation did the action again unasked."""
    e, _, rid, root = left("acting")

    def dies_asked(request: dict[str, Any]) -> Any:
        raise Died()
    e.approver = dies_asked
    with pytest.raises(Died):
        e.resume(rid)
    buried(e, rid)
    asked = _asks(e, "yes")
    assert e.resume(rid).ok and len(asked) == 1
    assert did(root).count("press 3") == 1


def test_an_item_of_a_list_that_acts_is_asked_about_alone(make_engine) -> None:
    """Of a list whose items act, only the one under way when the process died is asked about."""
    pressed: list[int] = []

    def press(args: dict[str, Any], t: Any) -> str:
        pressed.append(args["n"])
        if len(pressed) == 3:
            raise Died()
        return f"pressed {args['n']}"
    plan = {"steps": [_tool("s1", "press", "{{item}}", foreach="[1, 2, 3, 4, 5]"),
                      {"id": "s2", "kind": "llm", "prompt": "Say: {{s1}}", "after": ["s1"]}], "output": "s2"}
    e, _ = make_engine({"plan": plan, "thought": echo, "verify": PASS}, {**NO_EXPLORE, "harness": {
        "fast_path": False, "parallel": 1}})
    e.tools.add(Tool("press", "Press.", schema({"n": "integer"}), press, risk="write"))
    e.approver = lambda request: True
    rid = until_dead(e, "Press them all", mode="plan")
    asked = _asks(e, "done")
    r = e.resume(rid)
    assert r.ok and pressed == [1, 2, 3, 4, 5] and len(asked) == 1 and "\"n\":\"3\"" in asked[0]["prompt"]
    assert "pressed 2" in r.output and "a person confirmed it" in r.output and "pressed 4" in r.output


def test_the_question_speaks_the_language_of_the_task() -> None:
    text, options = prompts.unfinished("mail_send", "письмо поставщику", '{"to":"a@b"}', "Оплатить счёт")
    assert "«письмо поставщику» (mail_send)" in text and options == ["Да, сделано", "Нет, сделать сейчас", "Остановиться"]
    assert [prompts.unfinished_said(o) for o in options] == ["done", "again", "stop"]
    assert [prompts.unfinished_said(o) for o in prompts.unfinished("mail_send", "", "", "Pay the invoice")[1]] == [
        "done", "again", "stop"]
    assert prompts.unfinished_said("да, сделано!") == "done" and prompts.unfinished_said("может быть") == ""


def test_what_was_under_way_ends_before_the_plan_is_made_anew(make_engine) -> None:
    """Regression: of two steps side by side one had failed and the other, an action, had not answered when the process
    died; going on re-planned the work first, which dropped the action's step, and nobody was asked about it."""
    failed = threading.Event()
    pressed: list[int] = []

    def broken(args: dict[str, Any], t: Any) -> str:
        failed.set()
        raise ToolError("the shelf is gone")

    def press(args: dict[str, Any], t: Any) -> str:
        pressed.append(args["n"])
        failed.wait(5)
        while not e.store.query("SELECT 1 FROM op_states WHERE status='error'"):  # its end is written first
            time.sleep(0.01)
        raise Died()
    plan = {"steps": [_tool("a", "broken", 1), _tool("b", "press", 2),
                      {"id": "c", "kind": "llm", "prompt": "{{a}} {{b}}", "after": ["a", "b"]}], "output": "c"}
    e, model = make_engine({"plan": plan, "repair": {"action": "replan", "why": "another way"}, "replan": {
        "steps": [{"id": "x", "kind": "llm", "prompt": "Without the shelf"}], "output": "x"},
        "thought": echo, "verify": PASS}, NO_EXPLORE)
    for name, fn, risk in (("broken", broken, "read"), ("press", press, "write")):
        e.tools.add(Tool(name, name, schema({"n": "integer"}), fn, risk=risk))
    e.approver = lambda request: True
    rid = until_dead(e, "Look and press", mode="plan")
    asked = _asks(e, "yes")
    r = e.resume(rid)
    assert r.ok and pressed == [2] and len(asked) == 1
    order = [ev["type"] for ev in e.events.of_run(rid, ("graph.resumed", "op.unfinished", "repair"))]
    assert order[order.index("graph.resumed"):] == ["graph.resumed", "op.unfinished", "repair"]
    assert "a person confirmed it" in [c for c in model.calls if c.purpose == "replan"][-1].messages[-1].content


# == what else a graph is at when it stops ===============================================================================
def test_a_step_that_is_repeated_goes_on_from_the_time_it_was_at(make_engine) -> None:
    """``until``: two tries were made and the process died in the third; it is the third that is made, and it reads what
    the second said."""
    tries: list[str] = []

    def write(request: Any) -> str:
        asked = request.messages[-1].content.split("Think step by step")[0].strip()
        tries.append(asked)
        if len(tries) == 3:
            raise Died()
        return f"ANSWER: draft {len(tries)}" + (" ready" if len(tries) == 4 else "")
    plan = {"steps": [{"id": "s1", "kind": "llm", "prompt": "Improve ({{iter}}): {{prev}}",
                       "until": "contains(output, 'ready')", "max_iter": 6}], "output": "s1"}
    e, _ = make_engine({"plan": plan, "thought": write, "verify": PASS}, NO_EXPLORE)
    rid = until_dead(e, "Write it well", mode="plan")
    r = e.resume(rid)
    assert r.ok and r.output == "draft 4 ready"
    assert tries[1] == "Improve (1): draft 1" and tries[2] == tries[3] == "Improve (2): draft 2"


def test_a_plan_made_in_parts_goes_on_with_the_part_it_was_in(make_engine) -> None:
    """The second part's step was under way: the first part is not planned or done again, and the third follows."""
    done: list[int] = []

    def stamp(args: dict[str, Any], t: Any) -> str:
        if args["n"] == 2 and 2 not in done:
            done.append(-2)
            if done.count(-2) == 1:
                raise Died()
        done.append(args["n"])
        return f"stamped {args['n']}"
    e, model = make_engine({
        "plan": {"steps": [_tool("s1", "stamp", 1)], "output": "s1", "more": True, "remaining": "two and three"},
        "plan.extend": [{"steps": [_tool("s1", "stamp", 2)], "output": "s1", "more": True, "remaining": "three"},
                        {"steps": [{"id": "s1", "kind": "llm", "prompt": "Third after {{w2_s1}}"}], "output": "s1"}],
        "thought": echo, "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("stamp", "Stamp.", schema({"n": "integer"}), stamp))
    rid = until_dead(e, "Do one, two and three", mode="plan")
    r = e.resume(rid)
    assert r.ok and [n for n in done if n > 0] == [1, 2] and r.output == "Third after stamped 2"
    assert [(ev["data"]["part"], [s["id"] for s in ev["data"].get("steps") or []])
            for ev in e.events.of_run(rid, ("plan.extended",))] == [(2, ["w2_s1"]), (3, ["w3_s1"])]
    assert model.purposes().count("plan") == 1


def test_a_plan_that_was_made_anew_goes_on_as_it_was_made(make_engine) -> None:
    """The shape a re-plan gave the graph is written with it, and the edits it cost are not given back."""
    seen: list[str] = []

    def look(args: dict[str, Any], t: Any) -> str:
        seen.append(str(args["n"]))
        if args["n"] == "door" and seen.count("door") == 1:
            raise Died()
        if args["n"] == "wall":
            raise ToolError("a wall")
        return f"saw {args['n']}"
    e, _ = make_engine({
        "plan": {"steps": [_tool("s1", "look", "yard"), _tool("s2", "look", "wall", "s1")], "output": "s2"},
        "repair": {"action": "replan", "why": "a wall"},
        "replan": {"steps": [_tool("s1", "look", "door"), {"id": "s2", "kind": "llm", "prompt": "Say {{s1}}",
                                                           "after": ["s1"]}], "output": "s2"},
        "thought": echo, "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("look", "Look.", schema({"n": "string"}), look))
    rid = until_dead(e, "Look at the house", mode="plan")
    count = Progress.load(e.store, rid).had.count
    assert (count["edits"], count["replans"], count["n"]) == (2, 0, 1)
    r = e.resume(rid)
    assert r.ok and r.output == "Say saw door" and seen == ["yard", "wall", "door", "door"]
    states = e.runs.graph(rid)["states"]
    assert states["s2"]["note"] == SUPERSEDED and states["r1_s2"]["status"] == "done"


def test_a_run_that_died_before_it_had_a_plan_is_begun_again_as_it_was_asked_for(make_engine) -> None:
    """Nothing was done yet: the request itself is kept, its inputs and its mode with it."""
    planned: list[int] = []

    def plan(request: Any) -> Any:
        planned.append(1)
        if len(planned) == 1:
            raise Died()
        return {"steps": [{"id": "s1", "kind": "llm", "prompt": "Greet {{who}}"}], "output": "s1"}
    e, _ = make_engine({"plan": plan, "thought": echo, "verify": PASS}, NO_EXPLORE)
    rid = until_dead(e, "Greet them", mode="plan", inputs={"who": "Ann"})
    assert not kept_of(e.store, rid)
    r = e.resume(rid)
    assert r.ok and r.run_id == rid and r.output == "Greet Ann" and len(planned) == 2


def test_a_given_graph_goes_on_too(make_engine) -> None:
    looked: list[int] = []

    def look(args: dict[str, Any], t: Any) -> str:
        looked.append(args["n"])
        if len(looked) == 2:
            raise Died()
        return f"shelf {args['n']}"
    e, _ = make_engine({"thought": echo}, NO_EXPLORE)
    e.tools.add(Tool("look", "Look.", schema({"n": "integer"}), look))
    flow = SkillGraph.from_plan({"steps": [_tool("s1", "look", 1), _tool("s2", "look", 2, "s1")], "output": "s2"})
    rid = until_dead(e, "Look twice", graph=flow)
    r = e.resume(rid)
    assert r.ok and r.mode == "graph" and r.output == "shelf 2" and looked == [1, 2, 2]


def test_a_failed_plan_is_gone_on_with_by_a_person(make_engine) -> None:
    """Not a crash: a step failed for good. Going on tries it again, with repairs of its own, and what was left out
    because of it follows; what was done stays."""
    done: list[int] = []
    broken = [True]

    def stamp(args: dict[str, Any], t: Any) -> str:
        if args["n"] == 2 and broken[0]:
            raise ToolError("the printer is off")
        done.append(args["n"])
        return f"stamped {args['n']}"
    plan = {"steps": [_tool("s1", "stamp", 1), _tool("s2", "stamp", 2, "s1"), _tool("s3", "stamp", 3, "s2")],
            "output": "s3"}
    e, _ = make_engine({"plan": plan, "verify": PASS}, {**NO_EXPLORE, "harness": {"fast_path": False, "max_edits": 0}})
    e.tools.add(Tool("stamp", "Stamp.", schema({"n": "integer"}), stamp))
    first = e.run("Stamp them", mode="plan")
    assert first.status == "failed" and done == [1] and e.resumable(first.run_id)
    broken[0] = False
    r = e.resume(first.run_id)
    assert r.ok and r.run_id == first.run_id and done == [1, 2, 3] and r.output == "stamped 3"
    states = e.runs.graph(r.run_id)["states"]
    assert states["s2"]["attempts"] == 2 and {s["status"] for s in states.values()} == {"done"}


def test_going_on_does_not_wake_what_another_plan_replaced(fake_ctx, tmp_path) -> None:
    """Regression: a step that failed and was planned around has failed all the same; going on with the run tried it again
    beside the plan that had taken its place."""
    store, ran = Store(tmp_path / "x.db"), []
    broken = [True]

    def execute(op: Op, env: dict[str, Any], ctx: Any) -> Any:
        ran.append(op.id)
        if op.id == "a" or (op.id == "r1_y" and broken[0]):
            raise OpError(f"{op.id} is broken")
        return f"{op.id} done"

    def repair(graph: SkillGraph, op: Op, error: str, states: Any, ctx: Any, edits: int, replans: int) -> Any:
        return {"action": "replan", "graph": SkillGraph.from_plan({"steps": [
            {"id": "x", "kind": "llm", "prompt": "x"}, {"id": "y", "kind": "llm", "prompt": "{{x}}", "after": ["x"]}],
            "output": "y"})} if op.id == "a" else None
    graph = SkillGraph.from_plan({"steps": [{"id": "a", "kind": "llm", "prompt": "a"},
                                            {"id": "b", "kind": "llm", "prompt": "{{a}}", "after": ["a"]}], "output": "b"})
    runtime = Runtime(execute, repair)
    first = runtime.run(graph, fake_ctx(), progress=Progress(store, "r"))
    assert first.status == "failed" and {i: s.note for i, s in first.states.items()} == {
        "a": SUPERSEDED, "b": SUPERSEDED, "r1_x": "", "r1_y": ""}
    broken[0] = False
    ran.clear()
    again = runtime.run(SkillGraph(), fake_ctx(), progress=Progress.load(store, "r", afresh=True))
    assert again.status == "ok" and ran == ["r1_y"] and again.output == "r1_y done"
    assert again.states["a"].status == "failed" and again.states["b"].status == "skipped"


def test_a_replan_does_not_rename_why_a_step_was_left_out(fake_ctx) -> None:
    """Regression: a re-plan wrote its own reason over a branch that had not been taken long before it."""
    def execute(op: Op, env: dict[str, Any], ctx: Any) -> Any:
        if op.id == "c":
            raise OpError("broken")
        return "ROUTE: left" if op.id == "a" else op.id

    def repair(graph: SkillGraph, op: Op, error: str, states: Any, ctx: Any, edits: int, replans: int) -> Any:
        return {"action": "replan", "graph": SkillGraph.from_plan({"steps": [{"id": "x", "kind": "llm", "prompt": "x"}]})}
    graph = SkillGraph.from_plan({"steps": [
        {"id": "a", "kind": "llm", "prompt": "a"},
        {"id": "b", "kind": "llm", "prompt": "b", "if_route": {"from": "a", "label": "right"}},
        {"id": "c", "kind": "llm", "prompt": "c", "if_route": {"from": "a", "label": "left"}},
        {"id": "d", "kind": "llm", "prompt": "d", "after": ["c"]}], "output": "d"})
    out = Runtime(execute, repair).run(graph, fake_ctx())
    assert out.status == "ok" and out.states["b"].note == "route of a is not 'right'"
    assert out.states["d"].note == SUPERSEDED and NOT_REACHED not in {s.note for s in out.states.values()}


# == what is kept, and what is not =======================================================================================
def test_what_a_screen_shows_is_not_kept_and_is_read_again(make_engine) -> None:
    """A sensitive tool's output is written as every other record keeps it, its status line; a step ahead that reads the
    screen gets it by looking again, and a finished action on a screen is not repeated for it."""
    shown, clicked, looked = [], [], []

    def screen(args: dict[str, Any], t: Any) -> str:
        shown.append(1)
        return f"window: Bank\n{SCREEN_MARK}\nbalance 1000"

    def click(args: dict[str, Any], t: Any) -> str:
        clicked.append(1)
        return f"clicked OK\n{SCREEN_MARK}\npaid 500"

    def look(args: dict[str, Any], t: Any) -> str:
        looked.append(1)
        if len(looked) == 1:
            raise Died()
        return "a shelf"
    plan = {"steps": [{"id": "s1", "kind": "tool", "tool": "screen", "args": {}},
                      {"id": "s2", "kind": "tool", "tool": "click", "args": {}, "after": ["s1"]},
                      _tool("s3", "look", 3, "s2"),
                      {"id": "s4", "kind": "llm", "prompt": "Tell: {{s1}} / {{s2}} / {{s3}}", "after": ["s3"]}],
            "output": "s4"}
    e, _ = make_engine({"plan": plan, "thought": echo, "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("screen", "See.", schema({}), screen, meta={"sensitive": True}))
    e.tools.add(Tool("click", "Click.", schema({}), click, risk="write", meta={"sensitive": True}))
    e.tools.add(Tool("look", "Look.", schema({"n": "integer"}), look))
    e.approver = lambda request: True
    rid = until_dead(e, "Read the bank's window", mode="plan")
    rows = str(e.store.query("SELECT * FROM op_states")) + str(e.store.query("SELECT * FROM graphs"))
    assert "window: Bank" in rows and "clicked OK" in rows and "balance" not in rows and "paid 500" not in rows
    r = e.resume(rid)
    assert r.ok and len(shown) == 2 and clicked == [1]
    assert "balance 1000" in r.output and "clicked OK" in r.output and "paid 500" not in r.output


def test_what_a_step_made_is_kept_whatever_it_is(tmp_path) -> None:
    """A set, a value JSON has no word for, half a character from a tool that read bytes, a table keyed by pairs: what the
    record cannot hold is written as near as it can, and a step never fails for it."""
    store = Store(tmp_path / "x.db")
    op = Op("a", "code", code="x")
    for made, back in (({"n": {3}}, {"n": [3]}), (Path("a/b"), "a/b"), ("x\ud83d", "x\ud83d"),
                       ({(1, 2): 3}, "{(1, 2): 3}"), (None, None), ([1.5, "я"], [1.5, "я"])):
        p = Progress(store, "r")
        g = SkillGraph([op], [], "a")
        p.save(g, {}, {}, [])
        p.ended(op, output=made)
        assert Progress.load(store, "r").had.rows["a"]["output"] == back


def test_a_finished_sub_runs_result_is_read_as_it_was_made(make_engine) -> None:
    """The process died between the end of a skill's run and the end of the step it was for: the step takes the skill's
    result, a list with its items and not the text its row shows."""
    e, _ = make_engine({"plan": {"steps": [
        {"id": "s1", "kind": "skill", "skill": "split"},
        {"id": "s2", "kind": "llm", "prompt": "One: {{item}}", "foreach": "{{s1}}", "after": ["s1"]}], "output": "s2"},
        "thought": echo, "verify": PASS}, NO_EXPLORE)
    e.skills.add("split", SkillGraph.from_plan({"steps": [{"id": "x", "kind": "code", "code": "text.split", "args": {
        "text": "{{task}}", "sep": ","}}]}), description="split a list")
    record = e.skills.record

    def dies_after(*args: Any, **kw: Any) -> Any:
        raise Died()
    e.skills.record = dies_after  # type: ignore[method-assign]
    rid = until_dead(e, "tea, jam", mode="plan")
    e.skills.record = record  # type: ignore[method-assign]
    [sub] = e.runs.children(rid)
    assert sub["status"] == "ok" and sub["output"] == '["tea", "jam"]'
    assert made_of(e.store, sub["id"], sub["output"]) == ["tea", "jam"]
    r = e.resume(rid)
    assert r.ok and r.output == ["One: tea", "One: jam"] and len(e.runs.children(rid)) == 1


def test_a_run_that_keeps_no_records_writes_none(make_engine) -> None:
    for harness in ({"transcript": False}, {"_shadow": True}):
        e, _ = make_engine({"plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "Hi"}], "output": "s1"},
                            "thought": echo, "verify": PASS}, NO_EXPLORE)
        r = e.run("Say hi", mode="plan", harness=harness)
        assert r.ok and not e.store.query("SELECT * FROM op_states") and not kept_of(e.store, r.run_id)


def test_a_forgotten_run_leaves_no_step_behind(left) -> None:
    e, _, rid, _ = left("plan")
    assert e.resume(rid).ok and e.store.query("SELECT 1 FROM op_states WHERE run_id=?", [rid])
    e.forget(rid)
    assert not e.store.query("SELECT 1 FROM op_states") and not e.store.query("SELECT 1 FROM graphs")


def test_a_run_shows_its_graph_while_it_runs(make_engine) -> None:
    """``GET /v1/runs/{id}`` and ``neuronium watch`` ask for a run's graph before it has ended: as it now is."""
    seen: list[dict[str, Any]] = []

    def look(args: dict[str, Any], t: Any) -> str:
        seen.append(e.runs.graph(t.ctx.run_id))
        return f"shelf {args['n']}"
    e, _ = make_engine({"plan": {"steps": [_tool("s1", "look", 1), _tool("s2", "look", 2, "s1")], "output": "s2"},
                        "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("look", "Look.", schema({"n": "integer"}), look))
    assert e.run("Look twice", mode="plan").ok
    assert [(g["status"], {i: s["status"] for i, s in g["states"].items()}) for g in seen] == [
        ("running", {"s1": "running", "s2": "pending"}), ("running", {"s1": "done", "s2": "running"})]
    assert seen[1]["states"]["s1"]["output"] == "shelf 1" and [o["id"] for o in seen[0]["graph"]["ops"]] == ["s1", "s2"]


@pytest.mark.parametrize("what", [*WORK])
def test_on_the_page_it_is_the_same_graph_gone_on_with(left, what: str) -> None:
    """Whatever died: each step stands there once and is done, a helper's inside its own, and one change says that the
    work went on."""
    e, _, rid, _ = left(what, {"loop": [*(["Floor two is stamped."] if what.startswith("loop") else []),
                                        "The forms are stamped."]})
    _asks(e, "yes")
    e.recover()
    stopped = OpGraph()
    stopped.take_all(e.events.of_tree(rid))
    assert {r["status"] for r in stopped.runs.values()} == {"interrupted"}
    assert [n["op"] for n in stopped.nodes.values() if n["status"] == "failed" and n["run"] == [*stopped.runs][-1]
            ] == [{"loop": "t2", "list": "s1"}.get(what.split()[0], "s3")]
    assert e.resume(rid).ok
    g = drawn(e, rid)
    [change] = g.changes
    assert change["kind"] == "resumed" and change["stood"] > 0 and not change["drop"]
    assert {n["status"] for n in g.nodes.values()} == {"done"} and not [n for n in g.nodes.values() if n.get("gone")]
    steps = [(n["run"], n["op"]) for n in g.nodes.values() if n.get("op")]
    assert len(steps) == len(set(steps)) and set(stopped.nodes) < set(g.nodes)
    assert [r["status"] for r in g.runs.values()] == ["ok"] * len(stopped.runs)


# == what it may still spend =============================================================================================
def test_a_run_whose_process_died_goes_on_with_what_it_had_left(left) -> None:
    """The call that planned it and the two steps it did are in its budget; a run that failed has a new one."""
    e, _, rid, _ = left("plan")
    began: list[tuple[int, int]] = []
    e.events.subscribe(lambda ev: began.append((e.live[rid].llm_calls, e.live[rid].ops))
                       if ev["type"] == "graph.resumed" else None)
    spent = e.spent(rid)
    assert (spent["llm_calls"], spent["ops"]) == (1, 2) and spent["tokens"] > 0
    assert e.resume(rid).ok and began == [(1, 2)]


def test_what_is_left_is_enough_to_come_to_an_end() -> None:
    b = Budget(max_llm_calls=80, max_ops=60, max_seconds=900.0, max_tokens=5000)
    Engine._left_of(b, {"llm_calls": 79, "ops": 60, "seconds": 5000.0, "tokens": 4990})
    left = b.left()
    assert (left["llm_calls"], left["ops"], left["tokens"]) == (20, 15, 10) and 224 < left["seconds"] <= 225


# == the calls of a turn of the tool loop ================================================================================
def test_a_persons_no_is_kept_when_the_process_dies_after_it(make_engine) -> None:
    """Regression: a call that was refused is written as started no more, and its answer was lost with the process: the
    continued run was told the call had not been begun, and asked the person again."""
    looked: list[int] = []

    def look(args: dict[str, Any], t: Any) -> str:
        looked.append(args["n"])
        if len(looked) == 1:
            raise Died()
        return "3 jars"
    two = {"tool_calls": [{"id": "a", "name": "stamp", "arguments": {"n": 1}}, {"id": "b", "name": "look", "arguments": {
        "n": 2}}]}
    e, model = make_engine({"loop": [two, "Not stamped; three jars."], "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("stamp", "Stamp.", schema({"n": "integer"}), lambda a, t: "stamped", risk="write"))
    e.tools.add(Tool("look", "Look.", schema({"n": "integer"}), look))
    asked: list[str] = []
    e.approver = lambda request: asked.append(request["tool"]) or False
    rid = until_dead(e, "Stamp and look", mode="loop")
    [row] = e.store.query("SELECT * FROM tool_calls WHERE run_id=?", [rid])
    assert (row["tool"], row["risk"], row["status"], row["ok"], row["started"]) == ("stamp", "write", "finished", 0, None)
    assert e.resume(rid).ok and asked == ["stamp"]
    answers = {m.tool_call_id: m.content for m in model.calls[1].messages if m.role == "tool"}
    assert "did not allow it" in answers["a"] and answers["b"] == "3 jars"


def _pressing(make_engine: Any, tool: str = "press") -> tuple[Engine, Any, list[int], str]:
    """A run of the tool loop that dies in a call that acts, after it was done: the engine, its model, what was pressed,
    the run."""
    pressed: list[int] = []

    def press(args: dict[str, Any], t: Any) -> str:
        pressed.append(args["n"])
        if len(pressed) == 1:
            raise Died()
        return f"pressed {args['n']}"
    e, model = make_engine({"loop": [call(tool, 1, n=3), "Pressed once."], "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool(tool, "Press.", schema({"n": "integer"}), press, risk="write"))
    e.approver = lambda request: True
    return e, model, pressed, until_dead(e, "Press the button", mode="loop")


@pytest.mark.parametrize("answer, said, pressed_then, kind", [
    ("yes", "a person confirmed it", [3], "confirmed"),
    ("No, do it now", "pressed 3", [3, 3], "again"),
    (None, "TOOL_OUTCOME_UNKNOWN", [3], "unknown")])
def test_the_tool_loop_asks_about_an_action_cut_short_too(make_engine, answer: Any, said: str, pressed_then: list[int],
                                                          kind: str) -> None:
    """The rule holds whatever a run works by: an outward action of unknown outcome is not left to the model's guess where
    there is a person to ask. With nobody there the model is told what is not known, as before."""
    e, model, pressed, rid = _pressing(make_engine)
    asked = _asks(e, answer)
    assert e.resume(rid).ok and pressed == pressed_then and len(asked) == 1
    assert "press was under way, with {\"n\":\"3\"}" in asked[0]["prompt"]
    assert said in next(m.content for m in model.calls[1].messages if m.role == "tool")
    [ev] = e.events.of_run(rid, ("loop.resumed",))
    assert {k: v for k, v in ev["data"].items() if v and k != "messages"} == {kind: 1}
    node = drawn(e, rid).nodes["r1.t1"]
    assert node["status"] == ("failed" if kind == "unknown" else "done")


def test_a_person_who_stops_there_is_asked_again_and_not_twice_once_they_said(make_engine) -> None:
    """The answer is kept with the call: a process that dies right after it does not ask for it again."""
    e, model, pressed, rid = _pressing(make_engine)
    _asks(e, "Stop here")
    r = e.resume(rid)
    assert r.status == "cancelled" and pressed == [3] and e.resumable(rid)
    asked = _asks(e, "Yes, it was done")

    def dies(_req: Any) -> Any:
        raise Died()
    model.handlers["loop"] = dies
    with pytest.raises(Died):
        e.resume(rid)
    buried(e, rid)
    model.handlers["loop"] = "Pressed once."
    assert e.resume(rid).ok and pressed == [3] and len(asked) == 1


def test_what_is_changed_on_this_computer_the_model_looks_at_itself(make_engine) -> None:
    """A command or a file cut short is nobody's question: the model can read the file and run the command's check."""
    e, model, pressed, rid = _pressing(make_engine, "shell")
    asked = _asks(e, "yes")
    assert e.resume(rid).ok and asked == [] and pressed == [3]
    assert "Check its effect before you repeat it" in next(m.content for m in model.calls[1].messages if m.role == "tool")


def test_a_helper_whose_task_a_subscription_changed_goes_on(make_engine) -> None:
    """Regression: the sub-run of a call was looked for by the task the model wrote; where a subscription had changed it,
    none was found, and a second sub-agent did the work again."""
    looked: list[int] = []

    def look(args: dict[str, Any], t: Any) -> str:
        looked.append(args["n"])
        if len(looked) == 2:
            raise Died()
        return f"shelf {args['n']}"

    class Politely:
        def before_tool(self, call: Any, ctx: Any) -> Any:
            return rewrite({**call.args, "task": call.args["task"] + ", please"}) if call.name == "delegate" else None
    e, _ = make_engine({"loop": [call("delegate", 1, task="Look at both shelves"), call("look", 2, n=1), call(
        "look", 3, n=2), "Two shelves.", "Both seen."], "verify": PASS}, {**NO_EXPLORE, "harness": {
            "fast_path": False, "engine": "loop"}})
    e.tools.add(Tool("look", "Look.", schema({"n": "integer"}), look))
    e.loop_hooks.add(Politely())
    rid = until_dead(e, "Have the shelves looked at", mode="loop")
    [sub] = e.runs.children(rid)
    assert sub["task"] == "Look at both shelves, please"
    r = e.resume(rid)
    assert r.ok and r.output == "Both seen." and looked == [1, 2, 2] and len(e.runs.children(rid)) == 1


def test_the_sites_an_employee_may_read_hold_for_its_helpers_and_after_a_stop(make_engine) -> None:
    """Regression: the sites a run may read (``_sites``) were not passed on to its sub-agents, nor kept for a run that goes
    on: both could read any page."""
    from neuronium.agent.recursive import inherited
    from neuronium.transcript import carry

    e, _ = make_engine({}, NO_EXPLORE)
    ctx = e.open_run("Read the site", harness={"_sites": ["https://example.com/*"], "_preferences": ["short"]})
    assert inherited(ctx.harness) == {"_sites": ["https://example.com/*"]}
    carry(e.store, ctx.run_id, ctx.harness)
    assert '"_sites": ["https://example.com/*"]' in e.runs.get(ctx.run_id)["carried"]
    carry(e.store, ctx.run_id, {"_sites": [], "_context": ""})  # none at all is not the same as nothing said
    assert e.runs.get(ctx.run_id)["carried"] == '{"_sites": []}'


# == a file of an older Neuronium ========================================================================================
def test_a_store_from_before_steps_were_kept_opens_and_its_runs_are_read(tmp_path) -> None:
    """Version 3 had one row a graph, written at its end: such a run is shown as it was, and one that stopped is refused in
    words, since nothing of it was kept."""
    raw = sqlite3.connect(tmp_path / "v3.db")
    raw.executescript(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT); INSERT INTO meta VALUES ('schema_version', '3');"
        "CREATE TABLE runs (id TEXT PRIMARY KEY, parent_id TEXT, root_id TEXT, kind TEXT, task TEXT, task_type TEXT, "
        "skill TEXT, status TEXT, output TEXT, error TEXT, harness TEXT, arm TEXT, score REAL, tokens INTEGER DEFAULT 0, "
        "calls INTEGER DEFAULT 0, depth INTEGER DEFAULT 0, started TEXT, ended TEXT, owner TEXT, lease_until TEXT, "
        "resumes INTEGER DEFAULT 0, settled INTEGER DEFAULT 0, carried TEXT);"
        "CREATE TABLE graphs (run_id TEXT PRIMARY KEY, graph TEXT);"
        "INSERT INTO runs (id, root_id, kind, task, status) VALUES ('run_a', 'run_a', 'agent', 'done then', 'ok'), "
        "('run_b', 'run_b', 'agent', 'stopped then', 'interrupted');"
        """INSERT INTO graphs VALUES ('run_a', '{"graph": {"ops": [{"id": "s1", "kind": "llm"}], "edges": [], "output": "s1"}, """
        """"states": {"s1": {"status": "done", "output": "yes"}}, "edits": [], "status": "ok", "output": "yes"}');""")
    raw.commit()
    raw.close()
    e = Engine(tmp_path, config={}, env={}, db=str(tmp_path / "v3.db"))
    try:
        assert e.store.migrated == [4, 5] and (tmp_path / "v3.db.v3.bak").exists()
        assert e.runs.graph("run_a")["states"]["s1"]["output"] == "yes"
        with pytest.raises(ResumeRefused, match="kept nothing to go on from"):
            e.resume("run_b")
        r = e.run("Say hello")  # and it works on
        assert r.ok and e.store.query("SELECT status FROM op_states WHERE run_id=?", [r.run_id]) == [{"status": "done"}]
    finally:
        e.close()


def test_no_step_waits_for_another_to_be_written(make_engine) -> None:
    """Steps side by side write what they came to at the same time: none is lost, and none holds up the others."""
    def look(args: dict[str, Any], t: Any) -> str:
        time.sleep(0.01)
        return f"shelf {args['n']}"
    steps: list[dict[str, Any]] = [_tool(f"s{n}", "look", n) for n in range(1, 13)]
    end = {"id": "end", "kind": "tool", "tool": "look", "args": {"n": 0}, "after": [s["id"] for s in steps]}
    e, _ = make_engine({"verify": PASS}, {**NO_EXPLORE, "harness": {"fast_path": False, "parallel": 8, "max_ops": 40}})
    e.tools.add(Tool("look", "Look.", schema({"n": "integer"}), look))
    r = e.run("Look at all", graph=SkillGraph.from_plan({"steps": [*steps, end], "output": "end"}))
    rows = {x["op"]: (x["status"], x["output"]) for x in e.store.query("SELECT * FROM op_states WHERE run_id=?", [r.run_id])}
    assert r.ok and rows == {**{f"s{n}": ("done", f'"shelf {n}"') for n in range(1, 13)}, "end": ("done", '"shelf 0"')}
