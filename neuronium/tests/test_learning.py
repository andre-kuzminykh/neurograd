"""Learning from feedback: statistics, the backward pass, proposals and their gate, the harness bandit, evals."""
from __future__ import annotations

import pytest

from neuronium.agent.recursive import inherited
from neuronium.learn.evals import coverage
from neuronium.learn.harness import Harness, classify
from neuronium.learn.memory import reward_of
from neuronium.skills.ir import Op, SkillGraph
from neuronium.store import Store

from scripts import LIST_SCRIPT, NO_EXPLORE

LEARN_SCRIPT = {
    **LIST_SCRIPT,
    "diagnose": {"step": "s3", "evidence": "the list is not numbered", "argument": "the combine step formats it",
                 "edit": {"target": "prompt", "text": "number the items"}},
    "gradient": {"blame": 0.8, "gradient": "Number the items and keep every one."},
    "reflect": {"lessons": [{"section": "format", "text": "Number the items in list answers.",
                             "evidence": "the list came without numbers"}]},
    "update": {"text": "Combine into one numbered list, keeping every item: {{s2}}",
               "change": "number and keep every item"},
}


@pytest.mark.parametrize("rating,expected", [("+", 1.0), ("-", 0.0), (5, 1.0), (1, 1.0), (2, 0.25), (3, 0.5), (-1, 0.0),
                                             (0.25, 0.25), ("good", 1.0), ("bad", 0.0), (None, 0.5)])
def test_ratings_become_rewards(rating, expected) -> None:
    assert reward_of(rating) == expected


def test_offline_feedback_adds_a_lesson_and_a_regression_case(engine) -> None:
    r = engine.run("Summarize the plan")
    fb = engine.feedback(r.run_id, "-", comment="always end with next steps")
    kinds = {p["kind"]: p["status"] for p in fb["learn"]["proposals"]}
    assert kinds == {"eval_add": "applied", "playbook_add": "applied"}
    assert engine.playbook.list()[0]["text"] == "always end with next steps"
    case = engine.evals.load("feedback")[0]
    assert case["source"] == r.run_id and case["checks"][0]["type"] == "judge"
    # the lesson is used by the next run, and the next verdict counts for it
    r2 = engine.run("Summarize the roadmap")
    ctx_ev = [ev for ev in engine.events.of_run(r2.run_id) if ev["type"] == "context"][0]
    assert ctx_ev["data"]["playbook"]
    engine.feedback(r2.run_id, "+")
    assert engine.playbook.list()[0]["helpful"] == 1


def test_a_correction_becomes_a_similarity_case(engine) -> None:
    r = engine.run("Capital of France?")
    engine.feedback(r.run_id, "-", correction="Paris")
    case = engine.evals.load("feedback")[0]
    assert case["checks"] == [{"type": "similar", "value": "Paris", "min": 0.5}]


def test_feedback_can_wait_for_learn(engine) -> None:
    r = engine.run("x")
    out = engine.feedback(r.run_id, "-", comment="be specific", learn=False)
    assert out["learn"] is None and engine.feedbacks.pending()
    report = engine.learn()
    assert report["feedback"] == 1 and not engine.feedbacks.pending()


LETTER = "Sort this letter from Kestrel Media: the bill was taken twice"
ALIKE = "Sort this letter from Delta Foods: the bill was taken twice"


def shown(model) -> str:
    """What the newest run of the tool loop was given."""
    return str([m.content for m in [c for c in model.calls if c.purpose == "loop"][-1].messages])


@pytest.mark.parametrize("learn, whose", [(True, {}), (False, {"_person": "p_anna"})])
def test_the_next_similar_task_is_shown_the_right_answer_not_the_refused_one(make_engine, learn, whose) -> None:
    """Regression: where nothing is learned (an employee that does not learn), an answer a person had put right stayed
    "✓ … result: <the wrong answer>" in the prompt of the next similar task."""
    e, model = make_engine({"loop": "queue: product", "reflect": {"lessons": []}}, {**NO_EXPLORE, "harness": {
        "engine": "loop", "fast_path": False, "verify": False}})
    r = e.run(LETTER, harness=whose)
    e.run(ALIKE, harness=whose)
    assert "✓" in shown(model) and "result: queue: product" in shown(model)
    e.feedback(r.run_id, "-", correction="queue: billing", learn=learn)
    e.run(ALIKE.replace("Delta Foods", "Fjord Travel"), harness=whose)
    said = next(line for line in shown(model).split("\\n") if "Kestrel" in line and "→" in line)
    assert "✗ 0.00" in said and said.endswith("llm:final answer | the right answer, from a person: queue: billing")
    kept = next(n["text"] for n in e.graph.nodes("episode") if "Kestrel" in n["text"])
    assert kept == f"Task: {LETTER}\nOutcome: a person gave the right answer\nResult: queue: billing"
    # the person changes their mind: the last word counts, and the episode is not kept twice
    e.feedback(r.run_id, "-", comment="too short", learn=learn)
    assert e.cases.get(r.run_id)["said"] == "llm:final answer | a person refused it: too short | result: queue: product"
    e.feedback(r.run_id, "+", learn=learn)
    case = e.cases.get(r.run_id)
    assert (case["outcome"], case["score"], case["said"]) == ("ok", 1.0, None) and case["summary"].endswith("queue: product")
    kept = [n["text"] for n in e.graph.nodes("episode") if "Kestrel" in n["text"]]
    assert kept == [f"Task: {LETTER}\nOutcome: ok, a person accepted it\nResult: queue: product"]


def test_a_correction_nobody_learns_from_is_told_to_nobody(make_engine) -> None:
    """Regression: a correction given with ``learn=False`` stood in the prompts of the next similar tasks at once, the
    planner's among them. The refused answer is not shown as one that worked either; when it is learned, it is told."""
    e, model = make_engine({"loop": "queue: product", "reflect": {"lessons": []}}, {**NO_EXPLORE, "harness": {
        "engine": "loop", "fast_path": False, "verify": False}})
    r = e.run(LETTER)
    e.feedback(r.run_id, "-", correction="queue: billing", learn=False)
    e.run(ALIKE)
    said = next(line for line in shown(model).split("\\n") if "Kestrel" in line and "→" in line)
    assert "✗ 0.00" in said and said.endswith("llm:final answer | a person refused it and gave another answer")
    assert "billing" not in shown(model) and "billing" not in str(e.graph.nodes("episode"))
    assert "Outcome: a person refused it and gave another answer" in str(e.graph.nodes("episode"))
    e.learner.learn(r.run_id)
    e.run(ALIKE.replace("Delta Foods", "Fjord Travel"))
    assert "the right answer, from a person: queue: billing" in shown(model)


def test_a_step_put_right_is_not_taken_for_the_answer(engine) -> None:
    r = engine.run("Summarize the plan")
    engine.feedback(r.run_id, "-", node="s1", correction="read the whole plan", learn=False)
    assert "a person corrected the step s1 | result: " in engine.cases.get(r.run_id)["said"]
    engine.learner.learn(r.run_id)
    case, episode = engine.cases.get(r.run_id), engine.graph.nodes("episode")[0]["text"]
    assert "a person corrected the step s1: read the whole plan | result: " in case["said"]
    assert "Outcome: a person corrected the step s1: read the whole plan\nResult: " in episode and r.text()[:40] in episode


def test_an_evaluation_asks_as_if_for_the_first_time(make_engine) -> None:
    """Regression: a case made of a person's correction found that very answer among the "similar past tasks", so it
    passed whatever was being measured."""
    e, model = make_engine({"loop": lambda req: "queue: billing" if "from a person: queue: billing" in str(
        req.messages[-1].content) else "queue: product"}, {**NO_EXPLORE, "harness": {
            "engine": "loop", "fast_path": False, "verify": False}})
    r = e.run(LETTER)
    e.feedback(r.run_id, "-", correction="queue: billing")
    e.run(ALIKE)  # at work the right answer is shown, that is what it is kept for
    assert "from a person: queue: billing" in shown(model)
    case = e.evals.load("feedback")[0]
    assert case["task"] == LETTER
    assert e.evals.run_case({**case, "checks": [{"type": "contains", "value": "billing"}]})["score"] == 0.0
    assert "Similar past tasks" in shown(model) and "from a person" not in shown(model)  # the other letter is
    # nor does the tool that searches memory find it, for the run or for a sub-agent of it
    case = {"_unseen": "sort  THIS letter from Kestrel Media: the bill was taken twice", "_checklist": []}
    for harness in (case, inherited(case)):
        found = e.tools.call("memory_search", {"query": LETTER}, ctx=e.open_run("t", harness=harness)).text()
        assert "Delta Foods" in found and "Kestrel" not in found
    assert "Kestrel" in e.tools.call("memory_search", {"query": LETTER}, ctx=e.open_run("t")).text()


def test_the_backward_pass_edits_the_blamed_skill_step(make_engine) -> None:
    e, model = make_engine(LEARN_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    r2 = e.run("apples, pears, plums")
    assert r2.skill == "describe-list"
    fb = e.feedback(r2.run_id, "-", comment="List is not numbered")
    edits = [p for p in fb["learn"]["proposals"] if p["kind"] == "skill_edit"]
    assert edits and edits[0]["target"] == "describe-list#s3" and edits[0]["status"] == "applied"
    sk = e.skills.get("describe-list")
    assert sk.version == 2 and sk.status == "provisional"
    assert sk.skill_graph().op("s3").prompt.startswith("Combine into one numbered list")
    # the verdict replaced the run's self-check: v1 counted a failure, not an extra run
    v1 = e.skills.get("describe-list", 1).stats
    assert (v1["runs"], v1["ok"], v1["fail"]) == (1, 0, 1)
    # and the change is reversible
    assert e.skills.rollback("describe-list").version == 1


def test_the_gate_rejects_an_edit_that_regresses_an_eval(make_engine) -> None:
    script = {**LEARN_SCRIPT, "update": {"text": "Merge everything: {{s2}}", "change": "shorter"}}
    e, model = make_engine(script, NO_EXPLORE)
    e.run("apples, pears, plums")
    e.evals.add_case("lists", {"task": "kiwis, figs", "skill": "describe-list",
                               "checks": [{"type": "contains", "value": "Combine"}]})
    r2 = e.run("apples, pears, plums")
    fb = e.feedback(r2.run_id, "-", comment="List is not numbered")
    edit = next(p for p in fb["learn"]["proposals"] if p["kind"] == "skill_edit")
    assert edit["status"] == "rejected" and "regressed" in edit["reason"]
    assert e.skills.get("describe-list").version == 1  # nothing changed
    stored = e.learner.get(edit["id"])
    assert stored["gate"]["baseline"] == 1.0 and stored["gate"]["candidate"] == 0.0
    # a person may still accept it — and the next optimizer call sees the rejected edit
    assert e.learner.accept(edit["id"])["status"] == "applied"
    assert e.skills.get("describe-list").version == 2


def test_the_gate_accepts_an_edit_that_holds_the_evals(make_engine) -> None:
    e, model = make_engine(LEARN_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    e.evals.add_case("lists", {"task": "kiwis, figs", "skill": "describe-list",
                               "checks": [{"type": "contains", "value": "Combine"}]})
    r2 = e.run("apples, pears, plums")
    fb = e.feedback(r2.run_id, "-", comment="List is not numbered")
    edit = next(p for p in fb["learn"]["proposals"] if p["kind"] == "skill_edit")
    assert edit["status"] == "applied" and edit["reason"].startswith("validated")


@pytest.mark.parametrize("config,expected", [(None, 20), ({"gate_cases": 12}, 12)])
def test_the_learners_gate_takes_as_many_cases_as_the_plugin_gate(make_engine, config, expected) -> None:
    """Regression: the learner judged a skill edit on at most ten eval cases, however many the skill had. In a
    simulation with the real comparison (benchmarks/gate_sim.py), ten cases of which a tenth are flaky let a
    harmful edit through about one time in five, twenty about one in twenty-five. It now takes
    ``learn.gate_cases`` cases, the plug-in gate's setting (20)."""
    e, model = make_engine(LEARN_SCRIPT, {"learn": {**NO_EXPLORE["learn"], **(config or {})}})
    e.run("apples, pears, plums")
    for i in range(25):
        e.evals.add_case("lists", {"task": f"kiwis, figs, item {i}", "skill": "describe-list",
                                   "checks": [{"type": "contains", "value": "Combine"}]})
    r2 = e.run("apples, pears, plums")
    fb = e.feedback(r2.run_id, "-", comment="List is not numbered")
    edit = next(p for p in fb["learn"]["proposals"] if p["kind"] == "skill_edit")
    assert e.learner.get(edit["id"])["gate"]["cases"] == expected


def test_both_arms_of_a_skill_edits_gate_run_the_same_way(make_engine) -> None:
    """Regression: the gate ran the current version through the whole solve (lessons, the verifier, a refinement
    after a failed check) and the candidate as a bare graph, so it compared a method plus a harness with a bare
    method. Both now run as graphs with their version's documentation."""
    e, model = make_engine(LEARN_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    e.evals.add_case("lists", {"task": "kiwis, figs", "skill": "describe-list",
                               "checks": [{"type": "contains", "value": "Combine"}]})
    r2 = e.run("apples, pears, plums")
    model.calls.clear()
    fb = e.feedback(r2.run_id, "-", comment="List is not numbered")
    edit = next(p for p in fb["learn"]["proposals"] if p["kind"] == "skill_edit")
    assert edit["status"] == "applied"
    assert not {"verify", "refine", "checklist.judge"} & set(model.purposes())  # no harness around either arm
    v1 = e.skills.get("describe-list", 1)
    judged = ["\n".join(m.content for m in c.messages) for c in model.calls]
    baseline = [t for t in judged if "Combine into one list: " in t and "kiwis" in t]  # v1's step on the case
    assert baseline and all(v1.doc in t for t in baseline)


def test_an_edit_the_cases_reject_is_not_probed_for_injections(make_engine, monkeypatch) -> None:
    """The probes cost a pass of runs per edit: they run only for an edit the eval cases would admit."""
    script = {**LEARN_SCRIPT, "update": {"text": "Merge everything: {{s2}}", "change": "shorter"}}
    for make, expect in ((script, "rejected"), (LEARN_SCRIPT, "applied")):
        e, _ = make_engine(make, NO_EXPLORE)
        probed: list = []
        monkeypatch.setattr(e.security, "probe", lambda *a, **k: probed.append(k) or {"measured": False,
                                                                                     "reason": "stubbed"})
        e.run("apples, pears, plums")
        e.evals.add_case("lists", {"task": "kiwis, figs", "skill": "describe-list",
                                   "checks": [{"type": "contains", "value": "Combine"}]})
        r2 = e.run("apples, pears, plums")
        fb = e.feedback(r2.run_id, "-", comment="List is not numbered")
        edit = next(p for p in fb["learn"]["proposals"] if p["kind"] == "skill_edit")
        assert edit["status"] == expect
        security = e.learner.get(edit["id"])["gate"]["security"]
        if expect == "rejected":
            assert probed == [] and security["reason"] == "not probed: the eval cases rejected the edit"
        else:
            assert len(probed) == 2 and security["reason"] == "stubbed"  # the current version, then the edit


def test_later_edits_of_one_version_reuse_its_baseline_until_something_changes(make_engine) -> None:
    script = {**LEARN_SCRIPT, "update": {"text": "Merge everything: {{s2}}", "change": "shorter"}}
    e, model = make_engine(script, NO_EXPLORE)
    e.run("apples, pears, plums")
    e.evals.add_case("lists", {"task": "kiwis, figs", "skill": "describe-list",
                               "checks": [{"type": "contains", "value": "Combine"}]})

    def gate() -> dict:
        r = e.run("apples, pears, plums")
        fb = e.feedback(r.run_id, "-", comment="List is not numbered")
        edit = next(p for p in fb["learn"]["proposals"] if p["kind"] == "skill_edit")
        assert edit["status"] == "rejected"  # v1 stays current: every gate compares with it
        return e.learner.get(edit["id"])["gate"]

    def reused(g: dict) -> bool:  # every case but the one the last feedback added was measured before
        return g["baseline_cached"] == g["cases"] - 1 > 0

    first, second = gate(), gate()
    assert first["baseline_cached"] == 0 and reused(second) and second["cases"] == 2
    assert first["baseline"] == 1.0  # v1 on the list case
    e.workspace.config["roles"] = {"worker": {"temperature": 0.4}}  # another setting: measured afresh
    assert gate()["baseline_cached"] == 0
    assert reused(gate())
    e.workspace.config["learn"]["baseline_cache_hours"] = 0  # expired
    assert gate()["baseline_cached"] == 0
    e.workspace.config["learn"].update(baseline_cache=False, baseline_cache_hours=24)
    assert gate()["baseline_cached"] == 0


def test_a_baseline_that_reads_the_world_is_never_reused(make_engine) -> None:
    e, _ = make_engine(LIST_SCRIPT, NO_EXPLORE)
    words = SkillGraph.single("Describe: {{task}}")
    assert e.evals.stamp(words, "doc") and e.evals.stamp(words, "doc") != e.evals.stamp(words, "other doc")
    reads = SkillGraph([Op("s1", "tool", name="look", tool="calc", args={"expression": "1+1"})], [], "s1")
    assert e.evals.stamp(reads, "") is None
    e.skills.add("looker", reads, description="Look something up")
    calls = SkillGraph([Op("s1", "skill", name="call", skill="looker", inputs={"task": "{{task}}"})], [], "s1")
    assert e.evals.stamp(calls, "") is None  # through a skill it calls
    group = SkillGraph.from_plan({"steps": [{"id": "g", "kind": "skill", "graph": {"steps": [
        {"id": "a", "kind": "tool", "tool": "calc", "args": {"expression": "1+1"}}]}}]})
    assert e.evals.stamp(group, "") is None  # Regression: in a group it was not seen


def test_an_edited_version_documents_its_edit_and_the_gate_judges_it_so(make_engine) -> None:
    """Regression (live run): a version made by a feedback edit kept the old documentation ("one bullet per
    fact") beside its new instruction ("one line"), shown to the model wherever it ran; and the gate judged the
    candidate with no documentation at all, unlike the baseline and unlike production."""
    e, model = make_engine(LEARN_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    e.evals.add_case("lists", {"task": "kiwis, figs", "skill": "describe-list",
                               "checks": [{"type": "contains", "value": "Combine"}]})
    r2 = e.run("apples, pears, plums")
    model.calls.clear()
    e.feedback(r2.run_id, "-", comment="List is not numbered")
    v1, v2 = e.skills.get("describe-list", 1), e.skills.get("describe-list")
    assert v2.version == 2 and v2.doc.startswith(v1.doc)
    assert v2.doc.endswith(f"Changed after feedback on {r2.run_id} (step s3): number and keep every item")
    judged = ["\n".join(m.content for m in c.messages) for c in model.calls]
    candidate = [text for text in judged if "Combine into one numbered list" in text]  # the gate's candidate run
    assert candidate and all("Changed after feedback on" in text for text in candidate)


def test_manual_review_policy_keeps_changes_pending(engine) -> None:
    engine.workspace.config["learn"]["no_eval"] = "manual"
    r = engine.run("x")
    fb = engine.feedback(r.run_id, "-", comment="be brief")
    assert {p["status"] for p in fb["learn"]["proposals"]} == {"pending"}
    pid = fb["learn"]["proposals"][0]["id"]
    assert engine.learner.reject(pid)["status"] == "rejected"
    with pytest.raises(ValueError):
        engine.learner.accept(engine.learner.accept(fb["learn"]["proposals"][1]["id"])["id"])


def test_a_good_rating_turns_a_run_into_a_skill(make_engine) -> None:
    e, _ = make_engine({**LIST_SCRIPT, "verify": {"pass": True, "score": 0.6}}, NO_EXPLORE)
    r = e.run("apples, pears, plums")
    assert r.created_skill is None  # 0.6 is below crystallize_min_score
    fb = e.feedback(r.run_id, "+")
    assert any(p["kind"] == "skill_new" and p["status"] == "applied" for p in fb["learn"]["proposals"])
    assert e.skills.get("describe-list") is not None


def test_praise_names_no_problem_so_nothing_is_blamed_or_edited(make_engine) -> None:
    """Regression (live run): `accept -m "clear and concrete"` (reward 1.0) still ran the backward pass. Its
    diagnosis prompt asks for "the operation that CAUSED the problem", so the model had to name one ("s1 — the
    output operation"), and the gradients could feed a skill edit nobody asked for. A verdict this positive with
    no correction now skips the backward pass; the statistics and the lessons from reflection still count."""
    e, model = make_engine(LEARN_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    r2 = e.run("apples, pears, plums")
    assert r2.skill == "describe-list"
    before = len(model.calls)
    fb = e.feedback(r2.run_id, "+", comment="clear and concrete")
    asked = model.purposes()[before:]
    assert "diagnose" not in asked and "gradient" not in asked and "reflect" in asked
    kinds = [p["kind"] for p in fb["learn"]["proposals"]]
    assert "skill_edit" not in kinds and "playbook_add" in kinds
    assert e.skills.get("describe-list").version == 1  # praise edits no skill
    assert any(ev["type"] == "learn.backward_skipped" for ev in e.events.of_tree(fb["learn"]["run_id"]))
    # a mixed verdict still looks for the cause
    r3 = e.run("figs, kiwis")
    before = len(model.calls)
    e.feedback(r3.run_id, 0.6, comment="fine, but number them")
    assert "diagnose" in model.purposes()[before:]

def test_a_lesson_reaches_the_tasks_like_the_one_it_came_from(make_engine) -> None:
    """Regression (live run): a lesson learned on "List three uses of graphs in retrieval" ("for 'list N uses'
    tasks give exactly N numbered lines") was put into every later prompt: the weekly digest, the injection
    probes, the gate's eval cases. With twelve lessons or fewer the playbook gave all of them to every task. A
    learned lesson now reaches the tasks like the one it was learned on; a rule a person wrote still applies
    everywhere."""
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    origin = e.run("List three uses of graphs in retrieval")
    learned, _ = e.playbook.add("format", "For 'list N uses' tasks give exactly N numbered lines, each a short "
                                          "label plus one concrete sentence.", source=origin.run_id)
    rule, _ = e.playbook.add("strategy", "Name the source of every figure you give.", source="person")

    def shown(task: str) -> list[str]:
        r = e.run(task)
        return next(ev["data"]["playbook"] for ev in e.events.of_run(r.run_id) if ev["type"] == "context")

    before = len(model.calls)
    assert shown("Write the weekly digest of my meeting notes") == [rule]
    assert all("list N uses" not in c.messages[0].content for c in model.calls[before:])
    assert shown("Summarize this customer email in one sentence.") == [rule]  # shares words, not the kind
    assert set(shown("List five uses of embeddings in search")) == {learned, rule}

def test_lessons_move_to_another_workspace_with_their_trust(make_engine) -> None:
    """A playbook exported from one workspace is taken into another with its ids, counters and status (a
    benchmark learns on its train tasks and measures each test task in a fresh workspace). A lesson from
    elsewhere has no run here, so it applies to every task, as a person's rule does; a retired one stays out."""
    a, _ = make_engine(LIST_SCRIPT, NO_EXPLORE)
    origin = a.run("List three uses of graphs in retrieval")
    good, _ = a.playbook.add("format", "Give exactly N numbered lines for 'list N uses' tasks.", source=origin.run_id)
    bad, _ = a.playbook.add("strategy", "Answer in one word.", source=origin.run_id)
    a.playbook.mark([good], helpful=True)
    for _ in range(3):
        a.playbook.mark([bad], helpful=False)
    assert a.playbook.get(bad)["status"] == "retired"
    items = a.playbook.export()
    assert {i["id"] for i in items} == {good, bad}

    b, _ = make_engine(LIST_SCRIPT, NO_EXPLORE)
    assert b.playbook.load(items, source="tau2:train") == 2
    assert b.playbook.load(items, source="tau2:train") == 0  # an id already here is left as it is
    moved = b.playbook.get(good)
    assert (moved["helpful"], moved["harmful"], moved["status"], moved["source"]) == (1, 0, "active", "tau2:train")
    assert b.playbook.get(bad)["status"] == "retired"
    r = b.run("Write the weekly digest of my meeting notes")
    assert next(ev["data"]["playbook"] for ev in b.events.of_run(r.run_id) if ev["type"] == "context") == [good]
    with pytest.raises(ValueError):
        b.playbook.load(items, source=origin.run_id)


def test_feedback_recurses_into_sub_agents(make_engine) -> None:
    parent_plan = {"steps": [{"id": "a", "kind": "agent", "task": "Research {{task}} history"},
                             {"id": "b", "kind": "llm", "prompt": "Write up {{a}}", "after": ["a"]}], "output": "b"}
    child_plan = {"steps": [{"id": "c1", "kind": "llm", "prompt": "Facts about {{task}}"}], "output": "c1"}
    e, model = make_engine({**LEARN_SCRIPT, "plan": [parent_plan, child_plan],
                            "diagnose": {"step": "a", "evidence": "wrong facts", "argument": "research was off"}},
                           {**NO_EXPLORE, "learn": {"auto_skills": False}})
    r = e.run("Acme")
    assert len(e.runs.children(r.run_id)) == 1
    e.feedback(r.run_id, "-", comment="the dates are wrong")
    assert model.purposes().count("diagnose") == 2  # the parent's diagnosis blamed 'a': the sub-agent's run is next


def test_harness_bandit_explores_and_prunes(tmp_path) -> None:
    h = Harness(Store(tmp_path / "h.db"), explore=True, min_pulls=5)
    arm, config = h.choose("code")
    assert config == {}
    for _ in range(3):
        h.reward(arm, 0.9)
    child, child_cfg = h.choose("code")  # the 4th choice mutates one knob of a good parent
    assert child != arm and len(child_cfg) == 1
    for _ in range(5):
        h.reward(child, 0.1)
    assert h.get(child)["status"] == "retired" and h.get(arm)["status"] == "active"
    assert h.best("code")["id"] == arm


def test_harness_without_exploration_keeps_the_default(tmp_path) -> None:
    h = Harness(Store(tmp_path / "h.db"), explore=False)
    ids = set()
    for _ in range(8):
        a, _ = h.choose("general")
        ids.add(a)
        h.reward(a, 0.5)
    assert len(ids) == 1


def test_task_types() -> None:
    assert classify("fix the failing python test") == "code"
    assert classify("исправь баг в функции") == "code"
    assert classify("Hello there") == "general"


def test_eval_checks(engine) -> None:
    case = {"task": "t", "checks": [{"type": "contains", "value": "Lisbon"}, {"type": "not_contains", "value": "Rome"},
                                    {"type": "regex", "value": r"\d{4}"}, {"type": "min_len", "value": 5},
                                    {"type": "json_field", "path": "city", "value": "Lisbon"},
                                    {"type": "judge", "criteria": "polite"}]}
    score, details = engine.evals.check(case, '{"city": "Lisbon", "year": 1999}')
    assert details[-1]["ok"] is None and details[-1]["note"] == "skipped offline"
    assert score == round(5 / 6, 3) and coverage(details) == round(5 / 6, 3)  # the skipped judge is not a pass
    score, _ = engine.evals.check(case, '{"city": "Rome"}')
    assert score < 0.5


def test_an_unrunnable_check_never_raises_the_score(engine) -> None:
    """Regression: a check that could not run was left out of the denominator, so an answer that broke the
    judge (or any check) scored higher than one the judge failed: 1/1 = 1.0 against 1/2 = 0.5. It now counts
    against the score, and the gate refuses a candidate whose coverage fell."""
    from neuronium.gate import compare

    case = {"task": "t", "checks": [{"type": "contains", "value": "Lisbon"}, {"type": "judge", "criteria": "polite"}]}
    judged_fail = [{"ok": True}, {"ok": False}]
    broke_judge = [{"ok": True}, {"ok": None}]
    assert engine.evals.check(case, "Lisbon")[0] == 0.5  # offline: the judge cannot run
    def report(details):
        return {"cases": 1, "score": sum(1 for d in details if d["ok"]) / len(details), "coverage": coverage(details),
                "results": [{"id": "c", "score": 0.5, "coverage": coverage(details)}]}
    verdict = compare(report(judged_fail), report(broke_judge))
    assert verdict["verdict"] == "rejected" and "coverage fell" in verdict["reason"]


def test_eval_suite_runs_without_touching_memory(engine) -> None:
    engine.evals.add_case("smoke", {"task": "Say hi", "checks": [{"type": "contains", "value": "offline"}]})
    before = engine.cases.similar("Say hi")
    report = engine.evals.run_suite("smoke")
    assert report["score"] == 1.0 and report["cases"] == 1
    assert engine.cases.similar("Say hi") == before  # eval runs are not remembered as experience
