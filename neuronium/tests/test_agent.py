"""The recursive agent: plan → run → verify → remember; skills chosen before plans; sub-agents; the tool loop."""
from __future__ import annotations

import threading
import time

from neuronium.agent.recursive import restates
from neuronium.skills.ir import SkillGraph

from scripts import LIST_SCRIPT, NO_EXPLORE, first_line  # noqa: E402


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


def test_a_provisional_skill_is_reused_for_a_similar_task(make_engine) -> None:
    """Regression: the gate was on the rank (relevance × status × reliability), so a fresh provisional skill
    needed a relevance of 0.86, a near-verbatim repeat of its task, and could never earn its promotion."""
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    assert e.skills.get("describe-list").status == "provisional"
    r = e.run("apples, pears, cherries")  # relevance 0.67 to the task the skill solved
    assert r.ok and r.mode == "skill" and r.skill == "describe-list" and r.created_skill is None
    assert [s.name for s in e.skills.list()] == ["describe-list"]


def test_the_plan_that_worked_becomes_the_failed_skills_next_version(make_engine) -> None:
    """Regression: the plan that succeeded after a skill failed was saved as a second skill (or not at all), so
    the failing method stayed current and was chosen first again."""
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    broken = SkillGraph.from_plan({"steps": [{"id": "x", "kind": "tool", "tool": "no_such_tool", "args": {}}],
                                   "output": "x"})
    e.skills.add("describe-items", broken, description="describe each item of a list",
                 meta={"examples": ["apples, pears, plums"]})
    r = e.run("apples, pears, plums")
    assert r.ok and r.mode == "plan" and r.created_skill == "describe-items"
    v1, v2 = e.skills.versions("describe-items")
    assert v1.stats["fail"] == 1 and not v1.current
    assert v2.current and v2.status == "provisional" and [o.id for o in v2.skill_graph().ops] == ["s1", "s2", "s3"]
    assert v2.stats["examples"] == ["apples, pears, plums"] and v2.description == "describe each item of a list"
    assert v2.doc.startswith("Refined after version 1 failed on: apples, pears, plums")  # its own method, documented
    assert "distill" not in model.purposes()  # the method keeps its name; nothing new to name
    assert [ev["data"]["version"] for ev in e.events.of_run(r.run_id) if ev["type"] == "skill.refined"] == [2]
    assert e.run("apples, pears, cherries").skill == "describe-items"  # the refined method is chosen next


NOTES_SCRIPT = {
    "plan": {"steps": [{"id": "s1", "kind": "llm", "name": "summarize",
                        "prompt": "Summarize these meeting notes in one line that starts with 'Summary:': {{task}}"}],
             "output": "s1"},
    "thought.cot": first_line,
    "verify": {"pass": True, "score": 0.9, "issues": []},
    "distill": {"name": "summarize-meeting-notes", "description": "Summarize meeting notes in one line"},
}


def test_a_one_step_method_is_learned_and_serves_the_same_instruction(make_engine) -> None:
    """Regression (live run): a real model plans a summary as one step whose instruction is the method, and
    one-step plans were never kept; and tasks that carry their input inline were matched on that input, so
    "Summarize these meeting notes: <other notes>" scored 0.18 against the skill and never reused it."""
    e, model = make_engine(NOTES_SCRIPT, NO_EXPLORE)
    first = e.run("Summarize these meeting notes: Acme Corp - revenue grew 20% in 2025; hiring is frozen until Q3.")
    assert first.ok and first.created_skill == "summarize-meeting-notes"
    second = e.run("Summarize these meeting notes: Beta Ltd - signed two new suppliers; the CFO leaves in March.")
    assert second.mode == "skill" and second.skill == "summarize-meeting-notes" and second.created_skill is None
    other = e.run("Translate these meeting notes: Beta Ltd - signed two new suppliers; the CFO leaves in March.")
    assert other.skill is None  # the same notes under another instruction are another task


def test_a_plan_is_kept_only_if_it_reads_its_input(make_engine) -> None:
    """Regression (live run): a plan that wrote the task's particulars into its steps ("Who founded Acme
    Corp?") became a skill, which would answer about Acme Corp for every later task it was chosen for."""
    constant = {"steps": [{"id": "s1", "kind": "tool", "tool": "memory_ask",
                           "args": {"question": "Who founded Acme Corp and in what year?"}},
                          {"id": "s2", "kind": "llm", "prompt": "State the founder of Acme Corp in one sentence: {{s1}}"}],
                "output": "s2"}
    trivial = {"steps": [{"id": "s1", "kind": "llm", "prompt": "Answer: {{task}}"}], "output": "s1"}
    e, model = make_engine({**NOTES_SCRIPT, "plan": [constant, trivial]}, NO_EXPLORE)
    assert e.run("Find the founder of Acme Corp").created_skill is None
    assert e.run("What is the boiling point of water?").created_skill is None  # the instruction is the task
    assert e.skills.list() == [] and "distill" not in model.purposes()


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


def test_restates_tells_a_narrower_sub_task_from_the_same_task() -> None:
    task = "Find the founder and the founding year of Acme Corp"
    assert not restates("Find the founding year of Acme Corp", task)  # narrower: worth a sub-agent
    assert not restates("Find the founder of Acme Corp", task)
    assert restates("find the founder and the founding year of Acme Corp.", task)  # the same task again
    assert restates("Find the founder and founding year of Acme Corp", task)  # one word dropped
    assert not restates("", task)


def test_a_narrower_sub_task_gets_a_sub_agent_and_a_restated_one_does_not(make_engine) -> None:
    """Regression: overlap of stemmed word sets ("founder", "founding" → "found") called the narrower task the
    same as its parent's, so it was reasoned inline and no sub-agent ever ran for it."""
    task = "Find the founder and the founding year of Acme Corp"
    parent = {"steps": [{"id": "a", "kind": "agent", "task": "Find the founding year of Acme Corp"},
                        {"id": "b", "kind": "agent", "task": task, "after": ["a"]}], "output": "b"}
    child = {"steps": [{"id": "c1", "kind": "llm", "prompt": "Year for: {{task}}"}], "output": "c1"}
    e, model = make_engine({**LIST_SCRIPT, "plan": [parent, child]}, {**NO_EXPLORE, "learn": {"auto_skills": False}})
    r = e.run(task)
    assert r.ok
    assert [c["task"] for c in e.runs.children(r.run_id)] == ["Find the founding year of Acme Corp"]
    assert [ev["node"] for ev in e.events.of_run(r.run_id) if ev["type"] == "agent.inline"] == ["b"]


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


def test_a_plan_that_does_not_add_up_is_asked_for_once_more(make_engine) -> None:
    """Regression (Qwen3-4B, a live run): a plan with five of its six steps beside the list ran as one step; and a
    result no step makes (``{{s1_result}}``) was read as those very words."""
    stray = {"steps": [{"id": "s1", "kind": "llm", "name": "one", "prompt": "one"}],
             "s2": {"kind": "llm", "name": "two", "prompt": "two after {{s1_result}}"}, "output": "s2"}
    good = {"steps": [{"id": "s1", "kind": "llm", "name": "one", "prompt": "one"},
                      {"id": "s2", "kind": "llm", "name": "two", "prompt": "two after {{s1}}"}], "output": "s2"}
    e, model = make_engine({"plan": [stray, good], "thought.cot": first_line, "verify": LIST_SCRIPT["verify"]}, NO_EXPLORE)
    r = e.run("say one, then two", mode="plan")
    assert r.passed and r.text() == "two after one"
    assert model.purposes() == ["plan", "plan", "thought.cot", "thought.cot", "verify"]
    asked = model.calls[1].messages[-1].content
    assert "s2: written beside" in asked and "{{s1_result}} is read, but no step makes it" in asked
    # one that says it again is taken as it is read: with every step it has
    e, model = make_engine({"plan": stray, "thought.cot": first_line, "verify": LIST_SCRIPT["verify"]}, NO_EXPLORE)
    r = e.run("say one, then two", mode="plan")
    assert model.purposes().count("plan") == 2 and list(e.runs.graph(r.run_id)["states"]) == ["s1", "s2"]


def test_a_plan_may_read_the_inputs_its_run_was_given(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "llm", "name": "sum", "prompt": "Sum up {{notes}}"}], "output": "s1"}
    e, model = make_engine({"plan": plan, "thought.cot": first_line, "verify": LIST_SCRIPT["verify"]}, NO_EXPLORE)
    r = e.run("sum up the notes", mode="plan", inputs={"notes": "a, b"})
    assert r.text() == "Sum up a, b" and model.purposes().count("plan") == 1


def test_context_given_with_the_task_reaches_the_planner(make_engine) -> None:
    e, model = make_engine({**LIST_SCRIPT, "plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "{{task}}"}],
                                                    "output": "s1"}}, NO_EXPLORE)
    e.run("and in French?", context="User: say hello\nAssistant: hello")
    plan_req = next(c for c in model.calls if c.purpose == "plan")
    text = "\n".join(m.content for m in plan_req.messages)
    assert "Context given with the task" in text and "say hello" in text


def test_a_result_the_verifier_rejected_is_not_reported_as_ok(make_engine) -> None:
    """Regression (live run): a task that gave no meeting notes ended with the verifier rejecting the answer twice
    (score 0.30); the engine filed the case as a failure, yet the command line's headline read a green "✔ ok". A
    finished run scored below the bar now says that its check did not pass, and lists why."""
    from neuronium.cli import App, Style, _summary_line, build_parser

    e, _ = make_engine({**LIST_SCRIPT, "verify": {"pass": False, "score": 0.3, "issues": ["the notes were not given"]}},
                       NO_EXPLORE)
    r = e.run("apples, pears, cherries")
    assert r.ok and r.score == 0.3 and e.cases.get(r.run_id)["outcome"] == "failed"  # what the engine itself files
    app = App(build_parser().parse_args(["run", "x"]))
    app.engine, app.style = e, Style(color=False)
    line = _summary_line(app, r, time.time())
    assert "check did not pass" in line and " ok " not in f" {line} "
    assert not r.passed  # finished, and below the bar
    good = e.run("figs, plums", harness={"verify": False})
    assert good.passed and "ok" in _summary_line(app, good, time.time()).split("·")[0]
