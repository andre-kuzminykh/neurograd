"""The graph of operations of a run (NG-1402, ``opgraph``): built from the run's events, rebuilt as the engine rebuilds
its plan, the same live and in a replay."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta
from typing import Any

import pytest

from neuronium.opgraph import OpGraph
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import Tool, ToolError, schema
from neuronium.web import facts, outline, words

from scripts import LIST_SCRIPT, NO_EXPLORE, first_line  # noqa: E402
from stopped import Died, until_dead

PASS = {"pass": True, "score": 0.9, "issues": []}


def fold(patches: list[dict[str, Any]]) -> dict[str, Any]:
    """The scene a page has after applying the patches in order, as the page does it."""
    scene: dict[str, Any] = {"run": {}, "node": {}, "edge": {}, "file": {}, "change": []}
    for p in patches:
        for what in ("run", "node", "edge", "file"):
            if what in p:
                scene[what].setdefault(p[what]["id"], {}).update(p[what])
        if "cut" in p:
            del scene["edge"][p["cut"]]
        if "line" in p:
            line = {k: v for k, v in p["line"].items() if k != "node"}
            scene["node"][p["line"]["node"]].setdefault("log", []).append(line)
        if "change" in p:
            scene["change"].append(p["change"])
    return scene


def drawn(e: Any, run_id: str, *, own: bool = True) -> OpGraph:
    """The scene of a finished run, with what holds for every scene checked: the patches add up to it, its edges join
    nodes it has, nothing waits or runs in a run that ended, and no step comes after itself. ``own`` False: the run
    was kept with the graph of another (a search of other ways, with the one that won)."""
    g = OpGraph()
    patches = g.take_all(e.events.of_tree(run_id))
    scene, page = g.scene(), fold(patches)
    assert [*page["run"].values()] == scene["runs"] and [*page["node"].values()] == scene["nodes"]
    assert [*page["edge"].values()] == scene["edges"] and page["change"] == scene["changes"]
    assert [*page["file"].values()] == scene["files"] and not [f["id"] for f in scene["files"] if f.get("now")]
    assert [p["t"] for p in patches] == sorted(p["t"] for p in patches) and g.ended
    assert all(x["src"] in g.nodes and x["dst"] in g.nodes for x in scene["edges"])
    assert not [n["id"] for n in scene["nodes"] if n["status"] in ("running", "asking")]
    assert not [n["id"] for n in scene["nodes"] if n["status"] in ("done", "failed") and n.get("t0", n["t1"] + 1) > n["t1"]]
    left = {n: {x["src"] for x in scene["edges"] if x["dst"] == n and x["kind"] != "again"} for n in g.nodes}
    while free := [n for n, before in left.items() if not before & set(left)]:
        for n in free:
            del left[n]
    assert not left  # (what is tried again is the one way back, and says so)
    for run in g.runs.values():
        assert run.get("in") in g.nodes if "up" in run else run["id"] == "r1"
        realized = e.runs.graph(run["run"])
        if realized and own:  # each step the run was kept with is there, and ended as it did
            shown = {n["op"]: n["status"] for n in scene["nodes"] if n["run"] == run["id"] and n.get("op")}
            kept = {i: s["status"] for i, s in realized["states"].items() if "via fallback" not in str(s.get("note"))}
            for o in realized["graph"]["ops"]:
                if o.get("name") not in ("final answer", "answer at the turn limit") and o["id"] in kept:
                    assert shown[o["id"]] == kept[o["id"]], o["id"]
    return g


def before(g: OpGraph, node: str) -> set[str]:
    """What a node comes after, by the last parts of their ids."""
    return {x["src"].split(".", 1)[1] for x in g.edges.values() if x["dst"] == node}


def of(g: OpGraph, name: str) -> dict[str, Any]:
    return next(n for n in g.nodes.values() if n.get("name") == name and not n.get("gone"))


def of_code(g: OpGraph, code: str) -> dict[str, Any]:
    return next(n for n in g.nodes.values() if n.get("code") == code)


def test_a_plan_is_a_graph_of_its_steps_between_the_task_and_the_answer(make_engine) -> None:
    e, _ = make_engine(LIST_SCRIPT, NO_EXPLORE)
    g = drawn(e, e.run("apples, pears, plums", mode="plan").run_id)
    assert [n["kind"] for n in g.nodes.values() if not n.get("op")] == ["task", "plan", "check", "learn", "answer"]
    assert before(g, "r1.plan") == {"task"} and before(g, "r1.s1") == {"plan"} and before(g, "r1.s2") == {"s1"}
    assert before(g, "r1.check") == {"s3"} and before(g, "r1.answer") == {"check"}
    each = g.nodes["r1.s2"]
    assert each["items"] == ["apples", "pears", "plums"] and each["ticks"] == [1, 1, 1] and each["calls"] == 3
    assert g.nodes["r1.plan"]["steps"] == 3 and g.nodes["r1.check"]["score"] == 0.9
    learned = g.nodes["r1.skill"]
    assert learned["name"] == "describe-list" and g.edges["r1.check>r1.skill"]["kind"] == "aside"
    assert g.changes == [] and g.nodes["r1.answer"]["out"]


def test_the_scene_is_the_same_live_and_from_the_store_and_at_any_moment(make_engine) -> None:
    e, _ = make_engine(LIST_SCRIPT, NO_EXPLORE)
    live, got = OpGraph(), []
    off = e.events.subscribe(lambda ev: got.append(live.take(ev)))
    rid = e.run("apples, pears", mode="plan").run_id
    off()
    again = drawn(e, rid)
    assert live.scene()["nodes"] == again.scene()["nodes"] and live.scene()["edges"] == again.scene()["edges"]
    half, events = OpGraph(), e.events.of_tree(rid)
    part = half.take_all(events[:len(events) // 2])
    assert [*fold(part)["node"].values()] == half.scene()["nodes"] and not half.ended


def test_a_step_replaced_stays_as_what_was_dropped_with_its_repair_after_it(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "name": "read", "tool": "fs_read", "args": {"path": "no.txt"}},
                      {"id": "s2", "kind": "llm", "name": "tell", "prompt": "Tell {{s1}}"}], "output": "s2"}
    fix = {"action": "replace", "why": "the file is called a.txt",
           "step": {"id": "s1", "kind": "tool", "name": "read a", "tool": "fs_read", "args": {"path": "a.txt"}}}
    e, _ = make_engine({"plan": plan, "repair": fix, "thought.cot": first_line, "verify": PASS}, NO_EXPLORE)
    (e.tools.root / "a.txt").write_text("hello", encoding="utf-8")
    g = drawn(e, e.run("read and tell", mode="plan").run_id)
    old, new = g.nodes["r1.s1"], g.nodes["r1.s1~2"]
    assert old["gone"] and old["status"] == "failed" and new["status"] == "done" and new["name"] == "read a"
    assert before(g, "r1.s1-fix") == {"s1"} and before(g, "r1.s1~2") == {"s1-fix"} and before(g, "r1.s2") == {"s1~2"}
    change, = g.changes
    assert (change["kind"], change["why"], change["add"], change["drop"]) == (
        "replace", "the file is called a.txt", ["r1.s1~2"], ["r1.s1"])


def test_a_step_tried_again_is_the_same_step(make_engine) -> None:
    calls: list[int] = []

    def shaky(args: dict[str, Any], ctx: Any) -> str:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("busy")
        return "ok"

    plan = {"steps": [{"id": "s1", "kind": "tool", "tool": "shaky", "args": {}}], "output": "s1"}
    e, _ = make_engine({"plan": plan, "repair": {"action": "retry", "why": "it was busy"}, "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("shaky", "", schema({}), shaky, "read"))
    g = drawn(e, e.run("do it", mode="plan").run_id)
    assert g.nodes["r1.s1"]["tries"] == 2 and g.edges["r1.s1-fix>r1.s1"]["kind"] == "again"
    assert [c["kind"] for c in g.changes] == ["retry"] and g.changes[0]["add"] == []


def test_a_new_plan_after_a_failure_takes_the_place_of_what_had_not_started(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "name": "read", "tool": "fs_read", "args": {"path": "no.txt"}},
                      {"id": "s2", "kind": "llm", "name": "tell", "prompt": "Tell {{s1}}"}], "output": "s2"}
    anew = {"steps": [{"id": "s1", "kind": "llm", "name": "say there is none", "prompt": "There is no file"}],
            "output": "s1"}
    e, _ = make_engine({"plan": plan, "repair": {"action": "replan", "why": "no such file"}, "replan": anew,
                        "thought.cot": first_line, "verify": PASS}, NO_EXPLORE)
    g = drawn(e, e.run("read and tell", mode="plan").run_id)
    assert g.nodes["r1.s2"]["gone"] and g.nodes["r1.s2"]["status"] == "skipped" and not g.nodes["r1.s1"].get("gone")
    new = of(g, "say there is none")
    assert before(g, new["id"]) == {"s1-fix"} and g.nodes["r1.s1-fix"]["calls"] == 2
    assert before(g, "r1.answer") == {"check"} and before(g, "r1.check") == {new["id"].split(".")[1]}
    assert [(c["kind"], c["drop"]) for c in g.changes] == [("replan", ["r1.s2"])]


def test_a_check_that_sends_a_plan_back_is_where_the_new_steps_come_from(make_engine) -> None:
    one = {"steps": [{"id": "s1", "kind": "llm", "name": "first", "prompt": "first"}], "output": "s1"}
    more = {"steps": [{"id": "s2", "kind": "llm", "name": "second", "prompt": "second after {{s1}}"}], "output": "s2"}
    e, _ = make_engine({"plan": one, "plan.amend": more, "thought.cot": first_line,
                        "verify": [{"pass": False, "score": 0.3, "issues": ["the second is missing"]}, PASS]}, NO_EXPLORE)
    g = drawn(e, e.run("say both", mode="plan").run_id)
    assert g.nodes["r1.check"]["status"] == "failed" and g.nodes["r1.check"]["back"] == 1
    assert before(g, "r1.amend") == {"check"} and before(g, "r1.s2") == {"amend", "s1"}
    assert before(g, "r1.check~2") == {"s2"} and before(g, "r1.answer") == {"check~2"}
    change, = g.changes
    assert (change["kind"], change["why"], change["add"]) == ("check", "the second is missing", ["r1.s2"])


def test_a_plan_made_in_parts_grows_from_its_planner(make_engine) -> None:
    one = {"steps": [{"id": "s1", "kind": "llm", "name": "one", "prompt": "one"}], "output": "s1", "more": True,
           "remaining": "the end"}
    two = {"steps": [{"id": "s2", "kind": "llm", "name": "two", "prompt": "two after {{s1}}"}], "output": "s2",
           "more": False}
    e, _ = make_engine({"plan": one, "plan.extend": two, "thought.cot": first_line, "verify": PASS}, NO_EXPLORE)
    g = drawn(e, e.run("a long one", mode="plan").run_id)
    assert before(g, "r1.part") == {"s1"} and before(g, "r1.s2") == {"part", "s1"}
    assert [(c["kind"], c["why"], c["add"]) for c in g.changes] == [("part", "the end", ["r1.s2"])]


def test_a_persons_words_rebuild_the_plan_where_they_were_heard(make_engine) -> None:
    said = threading.Event()
    plan = {"steps": [{"id": "s1", "kind": "llm", "name": "one", "prompt": "one"},
                      {"id": "s2", "kind": "llm", "name": "two", "prompt": "two after {{s1}}"}], "output": "s2"}
    anew = {"steps": [{"id": "s3", "kind": "llm", "name": "two in French", "prompt": "deux after {{s1}}"}],
            "output": "s3"}

    def answer(request: Any) -> str:
        if not said.is_set():
            said.set()
            e.steer("last", "in French, please")
        return first_line(request)

    e, _ = make_engine({"plan": plan, "plan.revise": anew, "thought.cot": answer, "verify": PASS}, NO_EXPLORE)
    g = drawn(e, e.run("count to two", mode="plan").run_id)
    words = g.nodes["r1.words"]
    assert words["kind"] == "human" and words["name"] == "in French, please" and before(g, "r1.words") == {"s1"}
    assert before(g, "r1.revise") == {"words"} and before(g, "r1.s3") == {"revise", "s1"}
    assert g.nodes["r1.s2"]["gone"] and g.runs["r1"]["said"] == []
    change, = g.changes
    assert (change["kind"], change["why"], change["add"], change["drop"]) == (
        "person", "in French, please", ["r1.s3"], ["r1.s2"])


def test_a_branch_not_taken_and_a_fallback_say_so(make_engine) -> None:
    graph = SkillGraph.from_dict({
        "ops": [{"id": "a", "kind": "llm", "prompt": "yes or no"},
                {"id": "b", "kind": "tool", "tool": "fs_read", "args": {"path": "no.txt"}},
                {"id": "c", "kind": "llm", "prompt": "never"},
                {"id": "d", "kind": "code", "code": "text.join", "args": {"items": ["x"]}}],
        "edges": [{"src": "a", "dst": "b", "kind": "cond", "label": "yes"},
                  {"src": "a", "dst": "c", "kind": "cond", "label": "no"}, {"src": "b", "dst": "d", "kind": "fallback"}],
        "output": "b"})
    e, _ = make_engine({"thought.cot": "ANSWER: yes"}, NO_EXPLORE)
    e.skills.add("branchy", graph, description="a branch and a fallback")
    g = drawn(e, e.run("which?", skill="branchy").run_id)
    assert g.nodes["r1.c"]["status"] == "skipped" and "route" in g.nodes["r1.c"]["why"]
    assert g.edges["r1.a>r1.b"]["label"] == "yes" and g.edges["r1.b>r1.d"]["kind"] == "fallback"
    assert g.nodes["r1.b"]["status"] == "failed" and g.nodes["r1.d"]["status"] == "done"
    assert [c["kind"] for c in g.changes] == ["fallback"] and g.nodes["r1.method"]["name"] == "branchy"


def test_the_loops_turns_and_calls_are_steps_with_a_sub_agent_inside_its_own(make_engine) -> None:
    script = [{"tool_calls": [{"name": "fs_read", "arguments": {"path": "a.txt"}},
                              {"name": "fs_read", "arguments": {"path": "no.txt"}}]},
              {"tool_calls": [{"name": "delegate", "arguments": {"task": "count the letters"}}]},
              "All done."]
    inner = {"steps": [{"id": "s1", "kind": "llm", "name": "count", "prompt": "five"}], "output": "s1"}
    e, _ = make_engine({"loop": script, "plan": inner, "thought.cot": first_line, "verify": PASS}, NO_EXPLORE)
    (e.tools.root / "a.txt").write_text("hello", encoding="utf-8")
    g = drawn(e, e.run("look at the files", mode="loop").run_id)
    assert before(g, "r1.t1") == before(g, "r1.t2") == {"turn"} and before(g, "r1.turn~2") == {"t1", "t2"}
    assert g.nodes["r1.t1"]["status"] == "done" and g.nodes["r1.t1"]["out"] and g.nodes["r1.t2"]["status"] == "failed"
    assert g.runs["r2"]["in"] == "r1.t3" and g.nodes["r1.t3"]["kind"] == "agent"
    assert [n["id"] for n in g.nodes.values() if n["run"] == "r2"] == ["r2.plan", "r2.s1", "r2.check"]
    assert before(g, "r1.turn~3") == {"t3"} and before(g, "r1.check") == {"turn~3"}
    assert g.nodes["r1.turn~3"]["out"] == "All done."


# -- the list of steps the tool loop works by (NG-704) ----------------------------------------------------------------

def told(*items: str, why: str = "") -> dict[str, Any]:
    """A call of ``steps``: "done Look in the hall", "now …", "next …"."""
    rows = [{"state": state, "what": what} for state, _, what in (i.partition(" ") for i in items)]
    return {"name": "steps", "arguments": {"steps": rows, **({"why": why} if why else {})}}


def look(at: str) -> dict[str, Any]:
    return {"name": "look", "arguments": {"at": at}}


def looks(e: Any) -> None:
    e.tools.add(Tool("look", "Look at a place.", schema({"at": "string"}), lambda a, t: f"3 jars in {a.get('at')}", "read"))


def listed(g: OpGraph) -> list[tuple[Any, ...]]:
    return [(n["no"], n["name"], n["status"]) for n in g.listed("r1")]


HALL, CELLAR, SAY = "Look in the hall", "Look in the cellar", "Say how many"


def test_the_steps_of_a_list_stand_on_the_way_with_those_ahead_after_them(make_engine) -> None:
    """NG-704: a step still ahead is seen before it begins; what the model does for a step comes after that step."""
    script = [{"text": "I start with the hall.", "tool_calls": [told(f"now {HALL}", f"next {CELLAR}", f"next {SAY}"), look("the hall")]},
              {"tool_calls": [told(f"done {HALL}", f"now {CELLAR}", f"next {SAY}"), look("the cellar"), look("the shelf")]},
              {"tool_calls": [told(f"done {HALL}", f"done {CELLAR}", f"now {SAY}")]}, "Nine jars."]
    e, _ = make_engine({"loop": script, "verify": PASS}, NO_EXPLORE)
    looks(e)
    live, seen = OpGraph(), []
    e.events.subscribe(live.take)
    e.events.subscribe(lambda ev: seen.append((listed(live), {n["id"] for n in live.nodes.values() if n["status"] == "waiting"}))
                       if ev["type"] == "loop.call" else None)
    g = drawn(e, e.run("Count the jars", mode="loop").run_id)
    assert seen[0][0] == [(1, HALL, "running"), (2, CELLAR, "waiting"), (3, SAY, "waiting")]
    assert seen[1][0] == [(1, HALL, "done"), (2, CELLAR, "running"), (3, SAY, "waiting")]
    assert listed(g) == [(1, HALL, "done"), (2, CELLAR, "done"), (3, SAY, "done")]
    assert before(g, "r1.step1") == {"turn"} and before(g, "r1.t1") == {"step1"} and before(g, "r1.turn~2") == {"t1"}
    assert before(g, "r1.step2") == {"turn~2"} and before(g, "r1.t2") == before(g, "r1.t3") == {"step2"}
    assert before(g, "r1.step3") == {"turn~3"} and before(g, "r1.turn~4") == {"step3"}
    # the turn that decided to go on is still of the step it was made in; the check is of the whole
    assert {n["id"]: n.get("step") for n in g.nodes.values() if n.get("step")} == {
        "r1.t1": "r1.step1", "r1.turn~2": "r1.step1", "r1.t2": "r1.step2", "r1.t3": "r1.step2", "r1.turn~3": "r1.step2",
        "r1.turn~4": "r1.step3"}
    assert g.changes == [] and g.nodes["r1.step2"]["of"] == 3


def test_a_changed_list_is_a_rebuild_with_its_reason(make_engine) -> None:
    attic = "Look in the attic"
    script = [{"tool_calls": [told(f"now {HALL}", f"next {CELLAR}", f"next {SAY}"), look("the hall")]},
              {"tool_calls": [told(f"done {HALL}", f"now {attic}", f"next {SAY}", why="The cellar is locked"), look("the attic")]},
              {"tool_calls": [told(f"done {HALL}", f"done {attic}", "now Ask for the key", f"next {SAY}"), look("the key")]},
              "Six jars."]
    e, _ = make_engine({"loop": script, "verify": PASS}, NO_EXPLORE)
    looks(e)
    g = drawn(e, e.run("Count the jars", mode="loop").run_id)
    first, second = g.changes
    assert (first["kind"], first["why"], first["add"], first["drop"]) == (
        "steps", "The cellar is locked", ["r1.step4"], ["r1.step2"])
    assert (second["why"], second["add"], second["drop"]) == ("+ Ask for the key", ["r1.step5"], [])  # it gave no reason
    gone = g.nodes["r1.step2"]
    assert gone["gone"] and gone["status"] == "skipped" and before(g, "r1.step2") == {"step1"}  # it shows where it hung
    # the answer came with one step the model never marked: it is not called done, nor failed
    assert listed(g) == [(1, HALL, "done"), (2, attic, "done"), (3, "Ask for the key", "done"), (4, SAY, "skipped")]
    assert g.nodes["r1.step3"]["why"] == "unmarked"
    assert before(g, "r1.step3") == {"step5"}  # what is ahead always hangs on the step the work is at


def test_a_step_put_off_or_opened_again_is_worked_on_where_the_work_is(make_engine) -> None:
    script = [{"tool_calls": [told(f"now {HALL}", f"next {CELLAR}", f"next {SAY}"), look("the hall")]},
              {"tool_calls": [told(f"next {HALL}", f"now {CELLAR}", f"next {SAY}"), look("the cellar")]},
              {"tool_calls": [told(f"now {HALL}", f"done {CELLAR}", f"next {SAY}"), look("the hall")]},
              {"tool_calls": [told(f"done {HALL}", f"now {CELLAR}", f"next {SAY}"), look("the cellar")]}, "Six jars."]
    e, _ = make_engine({"loop": script, "verify": PASS}, NO_EXPLORE)
    looks(e)
    g = drawn(e, e.run("Count the jars", mode="loop").run_id)
    put_off, again = g.nodes["r1.step1"], g.nodes["r1.step1~2"]
    assert (put_off["status"], put_off["why"]) == ("skipped", "later") and again["status"] == "done" and again["tries"] == 2
    assert before(g, "r1.step2") == {"turn~2"} and before(g, "r1.step1~2") == {"turn~3"}
    assert g.nodes["r1.step2"]["status"] == "done" and before(g, "r1.step2~2") == {"turn~4"}
    assert [c["add"] for c in g.changes] == [["r1.step2~2"]]  # the one done before and opened again; an order is no rebuild


def test_a_run_that_stopped_goes_on_in_the_step_it_was_at(make_engine) -> None:
    from neuronium.models.base import ModelError

    def refused(_req: Any) -> Any:
        raise ModelError("the key was refused", status=401)
    e, model = make_engine({"loop": [{"tool_calls": [told(f"now {HALL}", f"next {CELLAR}"), look("the hall")]}, refused],
                            "verify": PASS}, NO_EXPLORE)
    looks(e)
    rid = e.run("Count the jars", mode="loop").run_id
    g = drawn(e, rid)
    assert [s for *_, s in listed(g)] == ["failed", "skipped"]
    model.handlers["loop"] = [{"tool_calls": [told(f"done {HALL}", f"now {CELLAR}"), look("the cellar")]}, "Six jars."]
    g = drawn(e, e.resume(rid).run_id)
    assert listed(g) == [(1, HALL, "done"), (2, CELLAR, "done")] and "why" not in {
        k for n in g.listed("r1") for k, v in n.items() if v}
    assert [c["kind"] for c in g.changes] == ["resumed"]  # its list did not change


def test_what_a_check_sends_back_is_no_part_of_a_step_till_the_list_says_so(make_engine) -> None:
    script = [{"tool_calls": [told(f"now {HALL}", f"next {SAY}"), look("the hall")]}, "Three jars.",
              {"tool_calls": [look("the cellar")]},
              {"tool_calls": [told(f"done {HALL}", f"done {SAY}", "now Look in the attic", why="It was asked for"),
                              look("the attic")]}, "Nine jars."]
    e, _ = make_engine({"loop": script, "verify": [{"pass": False, "score": 0.2, "issues": ["the cellar is missing"]}, PASS]},
                       NO_EXPLORE)
    looks(e)
    g = drawn(e, e.run("Count the jars", mode="loop").run_id)
    assert [c["kind"] for c in g.changes] == ["check", "steps"]
    assert g.nodes["r1.t1"]["step"] == "r1.step1" and "step" not in g.nodes["r1.t2"] and g.nodes["r1.t3"]["step"] == "r1.step3"
    # a step done meanwhile, while it was still ahead, is passed on the way
    assert before(g, "r1.step2") == {"turn~4"} and before(g, "r1.step3") == {"step2"}


# -- a run that stopped and goes on (NG-1501; each kind of work, with a real death: ``test_progress.py``) ----------------

def dying(make_engine: Any, script: dict[str, Any], at: int) -> tuple[Any, Any, list[str]]:
    """An engine whose tool ``look`` kills the process at its ``at``-th call, and where it has looked."""
    e, model = make_engine({"thought": first_line, "verify": PASS, **script}, {**NO_EXPLORE, "harness": {
        "fast_path": False, "parallel": 1}})
    seen: list[str] = []

    def look_(args: dict[str, Any], t: Any) -> str:
        seen.append(args["at"])
        if len(seen) == at:
            raise Died()
        return f"3 jars in {args['at']}"
    e.tools.add(Tool("look", "Look at a place.", schema({"at": "string"}), look_))
    return e, model, seen


def scene_of(e: Any, rid: str) -> OpGraph:
    g = OpGraph()
    g.take_all(e.events.of_tree(rid))
    return g


THREE = {"steps": [{"id": "s1", "kind": "tool", "tool": "look", "args": {"at": "{{item}}"},
                    "foreach": '["the hall", "the cellar", "the attic"]'},
                   {"id": "s2", "kind": "llm", "prompt": "Sum up {{s1}}", "after": ["s1"]}], "output": "s2"}


def test_a_step_that_was_under_way_is_ahead_again_with_what_it_had_done(make_engine) -> None:
    """The run died in the third item of a list: the two it had are ticked, stopped or gone on with, and stay so."""
    e, _, seen = dying(make_engine, {"plan": THREE}, at=3)
    rid = until_dead(e, "Look everywhere", mode="plan")
    e.recover()
    live = scene_of(e, rid)
    assert live.nodes["r1.s1"]["status"] == "failed" and live.nodes["r1.s1"]["ticks"][:2] == [1, 1]
    assert live.nodes["r1.s2"]["status"] == "waiting" and live.runs["r1"]["status"] == "interrupted"
    then: list[tuple[Any, ...]] = []

    def listen(ev: dict[str, Any]) -> None:
        live.take(ev)
        if ev["type"] in ("graph.resumed", "op.start", "op.items"):
            node = live.nodes["r1.s1"]
            then.append((node["status"], node["ticks"][:2], node["t0"] is None, live.nodes["r1.s2"]["status"]))
    e.events.subscribe(listen)
    assert e.resume(rid).ok and seen == ["the hall", "the cellar", "the attic", "the attic"]
    assert then[:3] == [("waiting", [1, 1], True, "waiting"), *[("running", [1, 1], False, "waiting")] * 2]
    g = drawn(e, rid)
    assert g.nodes["r1.s1"]["ticks"] == [1, 1, 1] and before(g, "r1.s2") == {"s1"}
    assert live.scene() == g.scene()  # live and from the store, across the stop too


def later(events: list[dict[str, Any]], since: str, hours: float) -> list[dict[str, Any]]:
    """The same trace, but from the first event ``since`` on it happened so many hours later."""
    at = next(i for i, ev in enumerate(events) if ev["type"] == since)
    late = [(datetime.fromisoformat(ev["ts"]) + timedelta(hours=hours)).isoformat() for ev in events[at:]]
    return [*events[:at], *({**ev, "ts": ts} for ev, ts in zip(events[at:], late))]


@pytest.mark.parametrize("told_of, since", [(True, "run.interrupted"), (False, "run.resumed")])
def test_the_time_a_run_stood_is_no_time_of_its_work(make_engine, told_of: bool, since: str) -> None:
    """The process died in the evening and the run was gone on with in the morning: the work took seconds, and the change
    says how long it had stood."""
    e, _, _ = dying(make_engine, {"plan": THREE}, at=3)
    rid = until_dead(e, "Look everywhere", mode="plan")
    if told_of:
        e.recover()
    assert e.resume(rid).ok
    g = OpGraph()
    patches = g.take_all(later(e.events.of_tree(rid), since, 9))
    [change] = g.changes
    assert 9 * 3600_000 <= change["stood"] < 9 * 3600_000 + 60_000 and g.scene()["at"] < 60_000
    assert [p["t"] for p in patches] == sorted(p["t"] for p in patches)
    assert g.nodes["r1.s1"]["t1"] - g.nodes["r1.s1"]["t0"] < 60_000
    assert "простояло 9:00:" in "\n".join(outline(g, "ru")) and "it had stood for 9:00:" in "\n".join(outline(g, "en"))
    assert "rebuild" not in facts(g, "en")  # to go on is not to work by another graph


def test_what_a_run_had_ended_with_is_its_answer_no_more(make_engine) -> None:
    """A failed run that a person has gone on with: the answer it had is set aside, and the new one comes after the work.
    What it stood for between the two is said, though nothing had died."""
    broken = [True]

    def printed(args: dict[str, Any], t: Any) -> str:
        if broken[0]:
            raise ToolError("the printer is off")
        return "printed"
    e, _ = make_engine({"plan": {"steps": [{"id": "s1", "kind": "tool", "tool": "print", "args": {}}], "output": "s1"},
                        "verify": PASS}, {**NO_EXPLORE, "harness": {"fast_path": False, "max_edits": 0}})
    e.tools.add(Tool("print", "Print.", schema({}), printed))
    rid = e.run("Print it", mode="plan").run_id
    assert drawn(e, rid).nodes["r1.answer"]["end"] == "failed"
    broken[0] = False
    assert e.resume(rid).ok
    g = drawn(e, rid)
    was, now = [n for n in g.nodes.values() if n["kind"] == "answer"]
    assert was["gone"] and now["end"] == "ok" and now["out"] == "printed" and not now.get("gone")
    assert g.nodes["r1.s1"]["status"] == "done" and g.nodes["r1.s1"]["error"] is None
    [change] = g.changes
    assert (change["kind"], change["drop"]) == ("resumed", ["r1.answer"])
    late = OpGraph()
    late.take_all(later(e.events.of_tree(rid), "run.resumed", 2))
    assert late.changes[0]["stood"] >= 2 * 3600_000 and late.scene()["at"] < 60_000


def test_a_run_begun_again_sets_aside_what_it_had_drawn(make_engine) -> None:
    """It died while it was being planned and had kept nothing: the task is the one it was, the rest is made anew."""
    asked: list[int] = []

    def plan(_req: Any) -> Any:
        asked.append(1)
        if len(asked) == 1:
            raise Died()
        return {"steps": [{"id": "s1", "kind": "llm", "prompt": "Say hello"}], "output": "s1"}
    e, _ = make_engine({"plan": plan, "thought": first_line, "verify": PASS}, NO_EXPLORE)
    rid = until_dead(e, "Say hello", mode="plan")
    e.recover()
    had = [n for n in scene_of(e, rid).nodes if n != "r1.task"]
    assert had and e.resume(rid).ok
    g = drawn(e, rid)
    assert g.changes[0]["drop"] == had and {n["id"] for n in g.nodes.values() if n.get("gone")} == set(had)
    mine = [n for n in g.nodes.values() if n["kind"] == "plan" and not n.get("gone")]
    assert [n["status"] for n in mine] == ["done"] and before(g, mine[0]["id"]) == {"task"}
    assert before(g, "r1.s1") == {mine[0]["id"].split(".", 1)[1]}


@pytest.mark.parametrize("told_of", [True, False])
def test_a_turn_the_process_died_in_does_not_hang(make_engine, told_of: bool) -> None:
    """Regression: a call of the model that had not come back when the process died was still counted as under way after
    the run went on, so the turn that was made again never ended, and the page showed the model at work to the end."""
    asked: list[int] = []

    def turn(_req: Any) -> Any:
        asked.append(1)
        if len(asked) == 2:
            raise Died()
        return {"tool_calls": [look("the hall")]} if len(asked) == 1 else "Three jars."
    e, _ = make_engine({"loop": turn, "verify": PASS}, NO_EXPLORE)
    looks(e)
    rid = until_dead(e, "Count the jars", mode="loop")
    if told_of:
        e.recover()
    hangs: list[str] = []
    live = scene_of(e, rid)

    def listen(ev: dict[str, Any]) -> None:
        live.take(ev)
        if ev["type"] == "llm.result":
            hangs.extend(n["id"] for n in live.nodes.values() if n["status"] == "running" and n.get("code") == "turn")
    e.events.subscribe(listen)
    assert e.resume(rid).ok and len(asked) == 3 and hangs == []
    g = drawn(e, rid)
    assert not [n["id"] for n in g.nodes.values() if n.get("flying") or n["status"] != "done"]


def test_what_became_of_an_action_cut_short_stands_at_its_step(make_engine) -> None:
    """The log of a step says what a person said of it, and no word of it is missing in either language."""
    for said, code in (("done", "was_done"), ("again", "not_done"), ("stop", "left_so"), ("answered", "not_clear"),
                       ("", "unsettled")):
        g = OpGraph()
        for n, (kind, node, data) in enumerate([("run.start", None, {"task": "Pay"}), ("op.start", "s1", {"kind": "tool"}),
                                                ("op.unfinished", "s1", {"tool": "pay", "said": said})]):
            g.take({"id": n, "run_id": "a", "ts": f"2026-01-01T00:00:0{n}+00:00", "type": kind, "node": node, "data": data})
        assert [x["code"] for n in g.nodes.values() for x in n.get("log") or []] == [code]
        assert code in words()["words"]


def test_a_step_that_waits_for_a_person_says_what_it_asks(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "tool": "fs_write", "args": {"path": "a.txt", "content": "x"}}],
            "output": "s1"}
    e, _ = make_engine({"plan": plan, "verify": PASS}, NO_EXPLORE)
    live = OpGraph()
    e.events.subscribe(live.take)
    seen = {}

    def yes(request: dict[str, Any]) -> bool:
        seen.update(live.nodes["r1.s1"])
        return True

    e.approver = yes
    g = drawn(e, e.run("write x", mode="plan").run_id)
    assert seen["status"] == "asking" and seen["ask"]["tool"] == "fs_write" and seen["ask"]["risk"] == "write"
    node = g.nodes["r1.s1"]
    assert node["status"] == "done" and node["ask"] is None
    assert [x["code"] for x in node["log"]] == ["yes", "called", "returned"]


def test_other_ways_are_branches_with_their_runs_inside(make_engine) -> None:
    from test_ways import CONFIG, SCRIPT, TASK  # a search that adopts one change: another shop is asked

    e, _ = make_engine(SCRIPT, CONFIG)
    e.tools.add(Tool("shop", "Ask a shop for a price", schema({"name": "string"}, ["name"]),
                     lambda args, t: "lamp: 100" if args["name"] == "second" else "lamp: ask us", "read"))
    g = drawn(e, e.ways.run(e.run(TASK).run_id).run_id, own=False)
    ways = {n["code"]: n for n in g.nodes.values() if n["kind"] == "way"}
    assert set(ways) >= {"before", "method"} and ways["method"].get("chosen") and not ways["before"].get("chosen")
    assert ways["before"]["out"] == "The first shop names no price."
    assert (ways["method"]["verdict"], ways["method"]["why"]) == ("helped", "the second shop had the price")
    assert ways["knowledge"]["verdict"] == "no effect"
    assert of_code(g, "compare")["decision"] == "adopt" and "names the price" in of_code(g, "choose")["why"]
    assert {r["in"] for r in g.runs.values() if r["kind"] == "try"} == {w["id"] for w in ways.values()
                                                                       if w["code"] != "before"}


def test_a_trace_from_before_the_shapes_is_drawn_too(make_engine) -> None:
    e, _ = make_engine(LIST_SCRIPT, NO_EXPLORE)
    rid = e.run("apples, pears", mode="plan").run_id
    old = [{**ev, "data": {k: v for k, v in ev["data"].items() if k != "shape"}} for ev in e.events.of_tree(rid)]
    g = OpGraph()
    g.take_all(old)
    assert before(g, "r1.s2") == {"s1"} and before(g, "r1.check") == {"s3"} and g.nodes["r1.s2"]["status"] == "done"
    # and a loop whose calls were not steps yet
    e, _ = make_engine({"loop": [{"tool_calls": [{"name": "calc", "arguments": {"expression": "1+1"}},
                                                 {"name": "calc", "arguments": {"expression": "2+2"}}]}, "2 and 4"],
                        "verify": PASS}, NO_EXPLORE)
    rid = e.run("sum", mode="loop").run_id
    old = [{**ev, "node": None} for ev in e.events.of_tree(rid) if not ev["type"].startswith("loop.")]
    g = OpGraph()
    g.take_all(old)
    assert before(g, "r1.x1") == before(g, "r1.x2") == {"turn"} and before(g, "r1.turn~2") == {"x1", "x2"}
    assert g.nodes["r1.x2"]["status"] == "done"


@pytest.mark.parametrize("ts", ["", "yesterday", None])
def test_an_event_with_no_time_or_no_run_harms_nothing(ts: Any) -> None:
    g = OpGraph()
    assert g.take({"id": 1, "run_id": "none", "ts": ts, "type": "op.start", "node": "s1", "data": {}}) == []
    g.take({"id": 2, "run_id": "a", "ts": ts, "type": "run.start", "node": None, "data": {"task": "x"}})
    g.take({"id": 3, "run_id": "a", "ts": ts, "type": "repair", "node": "s9", "data": None})
    assert [n["id"] for n in g.nodes.values()] == ["r1.task"] and g.scene()["at"] == 0
