"""The graph of operations of a run (NG-1402, ``opgraph``): built from the run's events, rebuilt as the engine rebuilds
its plan, the same live and in a replay."""
from __future__ import annotations

import threading
from typing import Any

import pytest

from neuronium.opgraph import OpGraph
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import Tool, schema

from scripts import LIST_SCRIPT, NO_EXPLORE, first_line  # noqa: E402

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
