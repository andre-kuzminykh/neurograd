"""The recursive agent: plan → run → verify → remember; skills chosen before plans; sub-agents; the tool loop."""
from __future__ import annotations

import threading
import time

from neurograd.skills.ir import SkillGraph

from scripts import LIST_PLAN, LIST_SCRIPT, NO_EXPLORE  # noqa: E402


def test_offline_run_is_honest_end_to_end(engine) -> None:
    r = engine.run("List three uses of graphs")
    assert r.ok and r.mode == "plan" and r.score is None  # nothing pretends a model verified it
    assert r.text().startswith("[offline model]")
    run = engine.runs.get(r.run_id)
    assert run["status"] == "ok" and run["task_type"] == "general"
    assert engine.runs.graph(r.run_id)["states"]["s1"]["status"] == "done"
    episodes = engine.graph.nodes("episode")
    assert episodes and r.run_id in episodes[0]["source"]


def test_offline_plan_recalls_memory(engine) -> None:
    engine.ingest(text="The deploy window is Tuesday 14:00 UTC.", source="ops.md")
    r = engine.run("When is the deploy window?")
    assert "Tuesday" in r.text() and "[1]" in r.text()
    assert engine.runs.graph(r.run_id)["graph"]["ops"][0]["tool"] == "memory_ask"


def test_plan_runs_a_dynamic_graph_and_crystallizes_a_skill(make_engine) -> None:
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    r = e.run("apples, pears, plums")
    assert r.ok and r.mode == "plan" and r.score == 0.9
    assert "Describe: apples" in r.text() and "Describe: plums" in r.text()
    states = e.runs.graph(r.run_id)["states"]
    assert {k: v["status"] for k, v in states.items()} == {"s1": "done", "s2": "done", "s3": "done"}
    assert r.created_skill == "describe-list"
    sk = e.skills.get("describe-list")
    assert sk.status == "provisional" and [o.id for o in sk.skill_graph().ops] == ["s1", "s2", "s3"]


def test_a_learned_skill_is_selected_before_planning(make_engine) -> None:
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    plans = model.purposes().count("plan")
    r2 = e.run("apples, pears, plums")
    assert r2.ok and r2.mode == "skill" and r2.skill == "describe-list"
    assert model.purposes().count("plan") == plans  # no new plan: the method was reused
    assert [s.name for s in e.skills.list()] == ["describe-list"]  # and not duplicated
    assert e.skills.get("describe-list").stats["ok"] == 1


def test_skill_failure_falls_back_to_planning(make_engine) -> None:
    e, model = make_engine({**LIST_SCRIPT, "plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "{{task}}"}],
                                                    "output": "s1"}}, NO_EXPLORE)
    e.skills.add("broken", SkillGraph.from_plan({"steps": [{"id": "x", "kind": "tool", "tool": "no_such_tool",
                                                            "args": {}}], "output": "x"}),
                 description="answer the colour question", meta={"examples": ["what colour is the sky"]})
    r = e.run("what colour is the sky")
    assert r.ok and r.mode == "plan"
    types = [ev["type"] for ev in e.events.of_run(r.run_id)]
    assert "skill.fallback" in types
    assert e.skills.get("broken").stats["fail"] == 1


def test_sub_agent_gets_its_own_run_context_and_depth(make_engine) -> None:
    parent_plan = {"steps": [{"id": "a", "kind": "agent", "task": "Find the year {{task}} was founded",
                              "context": "Only the founding year matters.", "tools": ["calc"]},
                             {"id": "b", "kind": "llm", "prompt": "Report: {{a}}", "after": ["a"]}], "output": "b"}
    child_plan = {"steps": [{"id": "c1", "kind": "llm", "prompt": "Year for: {{task}}"}], "output": "c1"}
    e, model = make_engine({**LIST_SCRIPT, "plan": [parent_plan, child_plan]}, {**NO_EXPLORE,
                                                                              "learn": {"auto_skills": False}})
    r = e.run("Acme Corp")
    assert r.ok
    children = e.runs.children(r.run_id)
    assert len(children) == 1 and children[0]["depth"] == 1 and children[0]["kind"] == "agent"
    assert children[0]["task"] == "Find the year Acme Corp was founded"
    child_plan_req = [c for c in model.calls if c.purpose == "plan"][1]
    text = "\n".join(m.content for m in child_plan_req.messages)
    assert "Only the founding year matters." in text and "Context from the parent agent" in text
    starts = [ev for ev in e.events.of_run(r.run_id) if ev["type"] == "child.start"]
    assert starts and starts[0]["node"] == "a"


def test_delegation_at_max_depth_reasons_inline(make_engine) -> None:
    plan = {"steps": [{"id": "a", "kind": "agent", "task": "sub-question about {{task}}"}], "output": "a"}
    e, model = make_engine({**LIST_SCRIPT, "plan": plan}, NO_EXPLORE)
    g = SkillGraph.from_plan(plan)
    r = e.run("topic", graph=g, harness={"max_depth": 0})
    assert r.ok and e.runs.children(r.run_id) == []
    assert any(ev["type"] == "agent.inline" for ev in e.events.of_run(r.run_id))


def test_tool_loop_mode(make_engine) -> None:
    e, model = make_engine({
        "loop": [{"tool_calls": [{"name": "fs_read", "arguments": {"path": "notes.txt"}}]},
                 "The notes say: hello from the file."],
        "verify": {"pass": True, "score": 0.8},
        "distill": {"name": "read-notes", "description": "read a notes file"},
    }, NO_EXPLORE)
    (e.workspace.project_root / "notes.txt").write_text("hello from the file")
    r = e.run("What do my notes say?", mode="loop")
    assert r.ok and r.mode == "loop" and "hello from the file" in r.text()
    real = e.runs.graph(r.run_id)
    assert [o["kind"] for o in real["graph"]["ops"]] == ["tool", "llm"]
    assert any("hello from the file" in m.content for c in model.calls for m in c.messages if m.role == "tool")


def test_budget_stops_a_run_in_words(make_engine) -> None:
    e, _ = make_engine(LIST_SCRIPT, NO_EXPLORE)
    r = e.run("apples, pears, plums", harness={"max_llm_calls": 2})
    assert r.status == "failed" and "budget" in (r.error or "")
    assert any(ev["type"] == "budget.exceeded" for ev in e.events.of_run(r.run_id))


def test_risky_tools_need_approval(make_engine) -> None:
    g = SkillGraph.from_plan({"steps": [{"id": "w", "kind": "tool", "tool": "fs_write",
                                         "args": {"path": "out.txt", "content": "hi"}}], "output": "w"})
    e, _ = make_engine({"repair": "not json"}, NO_EXPLORE)
    r = e.run("write it", graph=g)
    assert r.status == "failed" and "not allowed" in r.error
    assert not (e.workspace.project_root / "out.txt").exists()
    asked = []
    e.approver = lambda req: asked.append(req) or True
    assert e.run("write it", graph=g).ok and (e.workspace.project_root / "out.txt").read_text() == "hi"
    assert asked[0]["tool"] == "fs_write" and asked[0]["risk"] == "write"


def test_human_operation_asks_a_person(engine) -> None:
    g = SkillGraph.from_plan({"steps": [{"id": "q", "kind": "human", "prompt": "Which region, for {{task}}?"}],
                              "output": "q"})
    engine.approver = lambda req: "eu-west" if req["kind"] == "question" else False
    r = engine.run("the deploy", graph=g)
    assert r.ok and r.output == "eu-west"


def test_cancel_stops_the_tree(make_engine) -> None:
    gate = threading.Event()

    def slow(req):
        gate.wait(5)
        return "ANSWER: late"
    e, _ = make_engine({**LIST_SCRIPT, "plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "{{task}}"},
                                                          {"id": "s2", "kind": "llm", "prompt": "more {{s1}}"}],
                                                "output": "s2"},
                        "thought.cot": slow}, NO_EXPLORE)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", e.run("slow task", run_id="run_cancelme")))
    t.start()
    for _ in range(200):
        if "run_cancelme" in e.live:
            break
        time.sleep(0.01)
    assert e.cancel("run_cancelme")
    gate.set()
    t.join(10)
    assert out["r"].status == "cancelled" and "cancelled" in out["r"].error
    assert not e.cancel("run_cancelme")  # no longer running


def test_context_given_with_the_task_reaches_the_planner(make_engine) -> None:
    e, model = make_engine({**LIST_SCRIPT, "plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "{{task}}"}],
                                                    "output": "s1"}}, NO_EXPLORE)
    e.run("and in French?", context="User: say hello\nAssistant: hello")
    plan_req = next(c for c in model.calls if c.purpose == "plan")
    text = "\n".join(m.content for m in plan_req.messages)
    assert "Context given with the task" in text and "say hello" in text
