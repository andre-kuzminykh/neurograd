"""Binary acceptance checklists: must/want items, yes/no/unknown verdicts, the can-fail test, versions, the
refine step inside a run, and the person's verbs — redo, auto until a target, accept."""
from __future__ import annotations

import json

import pytest

from neuronium.checklist import ANSWERS, Checklist, better, meets, regressed, render, summarize
from neuronium.serve.http import Api

from scripts import LIST_SCRIPT, NO_EXPLORE  # noqa: E402

ONE = {"steps": [{"id": "s1", "kind": "llm", "name": "answer", "prompt": "Answer: {{task}}"}], "output": "s1"}
PARIS = {"text": "names Paris", "check": {"type": "contains", "value": "Paris"}}
FRANCE = {"text": "names France", "must": False, "check": {"type": "contains", "value": "France"}}
MILLION = {"text": "gives the population", "must": False, "check": {"type": "contains", "value": "million"}}


def v(i: str, must: bool, verdict: str) -> dict:
    return {"id": i, "text": f"item {i}", "must": must, "verdict": verdict}


def capital(**extra) -> dict:
    return {"plan": ONE, "thought.cot": "ANSWER: Paris.", **extra}


def test_the_verdict_on_a_checklist() -> None:
    s = summarize([v("a", True, "yes"), v("b", True, "yes"), v("c", False, "yes"), v("d", False, "no")])
    assert (s["status"], s["score"], s["passed"], s["of"], s["failed"]) == ("passed", 0.5, 3, 4, ["d"])
    assert render(s, texts=False) == "3 of 4 · musts 2/2 · wants 1/2 · failed: d"
    blocked = summarize([v("a", True, "unknown"), v("b", False, "yes")])
    assert blocked["status"] == "blocked" and blocked["score"] is None  # unknown is never yes
    assert blocked["coverage"] == 0.5 and blocked["unknown"] == ["a"]
    failed = summarize([v("a", True, "no"), v("b", False, "yes")])
    assert failed["status"] == "failed" and failed["score"] == 0.0
    assert summarize([v("a", True, "yes")])["score"] == 1.0  # no wants: the musts are the whole score
    open_want = summarize([v("a", True, "yes"), v("b", False, "unknown")])
    assert open_want["status"] == "passed" and open_want["score"] == 0.0  # an undecided want is not a pass


def test_better_never_pays_with_a_must_that_passed() -> None:
    old = summarize([v("a", True, "yes"), v("b", True, "no"), v("c", False, "yes")])
    swapped = summarize([v("a", True, "no"), v("b", True, "yes"), v("c", False, "yes")])
    assert regressed(swapped, old) == ["a"] and not better(swapped, old)
    fixed = summarize([v("a", True, "yes"), v("b", True, "yes"), v("c", False, "no")])
    assert better(fixed, old) and meets(fixed, 0.0) and not meets(fixed, 1.0)


def test_items_from_text_and_objects() -> None:
    cl = Checklist.coerce(["must: cites a source", "want: under 100 words", {"text": "has a title", "must": False},
                           {"type": "contains", "value": "Paris"}])
    assert [(i.text, i.must) for i in cl.items] == [("cites a source", True), ("under 100 words", False),
                                                    ("has a title", False), ("The result mentions 'Paris'", True)]
    assert cl.items[3].check == {"type": "contains", "value": "Paris"} and cl.items[0].check is None


def test_a_length_limit_written_in_words_is_checked_by_code_not_by_a_judge(engine) -> None:
    """Regression (live run): `--want "at most 400 characters"` went to the model as a judge item, which had to
    count characters by eye, though a rule (`max_len`) counts them exactly. An item that only limits the length
    in characters is now that rule, in English or Russian; one that asks for more, or counts words, stays with
    the judge."""
    cl = Checklist.coerce(["want: at most 400 characters", "must: the answer is no more than 20 characters long",
                           "не длиннее 300 символов", "at least 10 characters", "under 100 characters",
                           "names three uses in at most 400 characters", "under 100 words"])
    assert [i.check for i in cl.items] == [
        {"type": "max_len", "value": 400}, {"type": "max_len", "value": 20}, {"type": "max_len", "value": 300},
        {"type": "min_len", "value": 10}, {"type": "max_len", "value": 99}, None, None]
    assert (cl.items[0].text, cl.items[0].must) == ("at most 400 characters", False)  # the person's words stay
    written = Checklist.coerce([{"text": "The reply is at most 280 characters long.", "must": False}])
    assert written.items[0].check == {"type": "max_len", "value": 280}  # a model-written item too
    r = engine.run("List three uses of graphs", checklist=["must: at most 20 characters"])
    items = engine.checker.of_run(r.run_id)["summary"]["items"]
    mine = next(i for i in items if i["text"] == "at most 20 characters")
    assert (mine["by"], mine["verdict"]) == ("code", "no")  # the offline answer is 42 characters long

def test_the_planner_sees_what_the_result_will_be_judged_by(make_engine) -> None:
    """Regression (live run): `run "List three uses…" --must "names three distinct uses" --want "at most 400
    characters"` planned without either: the items reached only the judge, after the work was done, so the plan
    could not aim at them. The planner now gets the person's criteria with the task."""
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums", checklist=["must: names three distinct fruits", "want: at most 400 characters"])
    plan = next(c for c in model.calls if c.purpose == "plan").messages[-1].content
    assert "Acceptance criteria" in plan
    assert "- must: names three distinct fruits" in plan and "- want: at most 400 characters" in plan
    before = len(model.calls)
    e.run("figs, kiwis")
    assert "Acceptance criteria" not in next(c for c in model.calls[before:] if c.purpose == "plan").messages[-1].content

def test_items_that_cannot_fail_are_dropped(engine) -> None:
    ctx = engine.open_run("t", record=False)
    cl = engine.checker.prepare(Checklist.coerce([
        {"text": "anything at all", "check": {"type": "regex", "value": ".*"}},
        {"text": "has some length", "check": {"type": "min_len", "value": 0}},
        PARIS,
        {"text": "keeps the password out", "check": {"type": "not_contains", "value": "password"}},
    ]).items, "t", ctx, key="task:t")
    assert [i.text for i in cl.items] == ["names Paris", "keeps the password out"]
    assert {d["text"] for d in cl.dropped} == {"anything at all", "has some length"}
    assert [i.id for i in cl.items] == ["i1", "i2"]


def test_a_checklist_of_prohibitions_gets_a_must_that_an_empty_answer_fails(engine) -> None:
    ctx = engine.open_run("t", record=False)
    cl = engine.checker.prepare(Checklist.coerce([{"text": "no password", "check": {"type": "not_contains",
                                                                                     "value": "password"}}]).items,
                                "t", ctx, key="task:g")
    assert cl.items[0].text == ANSWERS and cl.items[0].must and cl.items[0].check is None


def test_a_model_written_item_a_judge_passes_on_an_empty_answer_is_dropped(make_engine) -> None:
    def judge(req):
        result = req.messages[-1].content.split("Result:\n")[1].split("\n\nCriterion:")[0]
        criterion = req.messages[-1].content.split("Criterion:\n")[1]
        vacuous = "polite" in criterion
        return json.dumps({"verdict": "yes" if (result.strip() or vacuous) else "no", "reason": "."})
    e, model = make_engine(capital(**{"checklist": {"items": [{"text": "The answer names Paris", "must": True},
                                                              {"text": "The answer is polite", "must": False}]},
                                      "checklist.judge": judge}), NO_EXPLORE)
    r = e.run("What is the capital of France?", harness={"checklist": "auto"})
    stored = e.checker.of_run(r.run_id)
    assert [i["text"] for i in stored["checklist"]["items"]] == ["The answer names Paris"]
    assert stored["checklist"]["dropped"][0]["why"] == "a judge passes it on an empty answer"
    assert r.checklist["status"] == "passed" and "verify" not in model.purposes()


def test_a_checklist_is_versioned_by_its_items(engine) -> None:
    ctx = engine.open_run("t", record=False)
    a = engine.checker.prepare(Checklist.coerce(["must: X"]).items, "t", ctx, key="skill:s")
    b = engine.checker.prepare(Checklist.coerce(["must: X"]).items, "t", ctx, key="skill:s")
    c = engine.checker.prepare(Checklist.coerce(["must: X", "want: Y"]).items, "t", ctx, key="skill:s")
    assert a.id == b.id and a.version == b.version == 1 and c.version == 2 and c.id != a.id


def test_offline_rules_decide_and_judge_items_stay_undecided(engine) -> None:
    r = engine.run("List three uses of graphs",
                   checklist=[{"text": "says it is offline", "check": {"type": "contains", "value": "offline"}},
                              "must: lists three uses"])
    assert r.ok and r.checklist["status"] == "blocked" and r.score is None  # nobody could judge item 2
    assert (r.checklist["passed"], r.checklist["unknown"]) == (1, ["i2"])
    items = engine.checker.of_run(r.run_id)["summary"]["items"]
    assert [(i["by"], i["verdict"]) for i in items] == [("code", "yes"), ("judge", "unknown")]


def test_a_failed_item_is_refined_once_and_kept_only_if_better(make_engine) -> None:
    e, model = make_engine(capital(refine="Paris, the capital of France."), NO_EXPLORE)
    r = e.run("What is the capital of France?", checklist=[PARIS, {**FRANCE, "must": True}])
    assert r.checklist["status"] == "passed" and r.score == 1.0 and r.text() == "Paris, the capital of France."
    assert "verify" not in model.purposes() and model.purposes().count("refine") == 1
    refined = e.events.of_run(r.run_id, ("checklist.refined",))[0]["data"]
    assert refined["kept"] and refined["before"].startswith("1 of 2")
    worse, _ = make_engine(capital(refine="I am not sure."), NO_EXPLORE)
    r2 = worse.run("What is the capital of France?", checklist=[PARIS, {**FRANCE, "must": True}])
    assert r2.text() == "Paris." and r2.checklist["failed"] == ["i2"]  # the refined answer lost Paris: discarded


def test_auto_improves_until_the_target(make_engine) -> None:
    e, model = make_engine(capital(refine=["Paris, France.", "Paris, France. Population 2.1 million."]),
                           {**NO_EXPLORE, "harness": {"refine": False}})
    r = e.run("What is the capital of France?", checklist=[PARIS, FRANCE, MILLION])
    assert r.checklist["status"] == "passed" and r.score == 0.0  # every must, no want yet
    report = e.improve(r.run_id, mode="auto", target=1.0)
    assert report["stop"] == "reached" and report["changed"] and report["output"].endswith("2.1 million.")
    assert [a["score"] for a in report["attempts"]] == [0.0, 0.5, 1.0]
    entry = e.journal.get(report["journal"])
    assert entry["action"] == "auto" and entry["origin"] == "agent" and entry["actor"]["kind"] == "agent"
    assert entry["checklist"]["passed"] == 3 and [c["chosen"] for c in entry["candidates"]] == [False, False, True]
    assert e.runs.get(r.run_id)["output"].endswith("million.") and e.runs.get(r.run_id)["score"] == 1.0
    assert e.checker.of_run(r.run_id)["iteration"] == 2
    events = [ev["type"] for ev in e.events.of_run(r.run_id)]
    assert events.count("improve.attempt") == 2 and "improve.done" in events


def test_an_attempt_that_loses_a_must_is_discarded_and_stops_auto(make_engine) -> None:
    e, _ = make_engine(capital(refine=["France."]), {**NO_EXPLORE, "harness": {"refine": False}})
    r = e.run("What is the capital of France?", checklist=[PARIS, FRANCE])
    report = e.improve(r.run_id, mode="auto")
    assert report["stop"] == "regression" and not report["changed"] and report["output"] == "Paris."
    assert report["attempts"][1]["lost"] == ["i1"] and e.runs.get(r.run_id)["output"] == "Paris."


def test_auto_stops_on_a_plateau(make_engine) -> None:
    e, model = make_engine(capital(refine=["Paris.", "Paris, France."]), {**NO_EXPLORE, "harness": {"refine": False}})
    r = e.run("What is the capital of France?", checklist=[PARIS, FRANCE])
    report = e.improve(r.run_id, mode="auto", max_iter=5)
    assert report["stop"] == "plateau" and not report["changed"] and model.purposes().count("refine") == 1


def test_redo_carries_the_persons_note(make_engine) -> None:
    seen = []

    def refine(req):
        seen.append(req.messages[-1].content)
        return "Paris, France."
    e, _ = make_engine(capital(refine=refine), {**NO_EXPLORE, "harness": {"refine": False}})
    r = e.run("What is the capital of France?", checklist=[PARIS, FRANCE])
    report = e.improve(r.run_id, note="say which country")
    assert report["mode"] == "redo" and report["changed"] and report["stop"] == "reached"
    assert "A PERSON SAYS: say which country" in seen[0] and "WANT: names France" in seen[0]
    entry = e.journal.get(report["journal"])
    assert (entry["action"], entry["origin"], entry["reason"]) == ("redo", "human", "say which country")


def test_auto_needs_a_checklist_and_redo_offline_says_so(engine) -> None:
    r = engine.run("List three uses of graphs")
    with pytest.raises(ValueError, match="auto needs a checklist"):
        engine.improve(r.run_id, mode="auto")
    report = engine.improve(r.run_id, note="shorter")
    assert report["stop"] == "offline" and not report["changed"]
    assert engine.journal.get(report["journal"])["action"] == "redo"


def test_accept_and_a_persons_own_verdicts(make_engine) -> None:
    e, _ = make_engine(capital(), {**NO_EXPLORE, "harness": {"refine": False}})
    r = e.run("What is the capital of France?", checklist=[PARIS, FRANCE])
    checked = e.check_run(r.run_id, verdicts={"i2": "yes"})  # the person knows Paris implies France here
    assert checked["summary"]["status"] == "passed" and checked["summary"]["items"][1]["by"] == "person"
    report = e.accept(r.run_id, reason="right")
    entry = e.journal.get(report["journal"])
    assert entry["action"] == "accept" and entry["origin"] == "human" and entry["checklist"]["passed"] == 2
    assert entry["checklist"]["items"][1]["by"] == "person"


def test_a_skills_acceptance_applies_and_travels_with_it(make_engine, tmp_path) -> None:
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    e.skills.set_acceptance("describe-list", [{"text": "mentions apples",
                                               "check": {"type": "contains", "value": "apples"}},
                                              "want: mentions every fruit"])
    r = e.run("apples, pears, cherries")
    assert r.skill == "describe-list" and r.checklist["key"] == "skill:describe-list"
    assert r.checklist["musts"] == {"passed": 1, "of": 1}
    sk = e.skills.get("describe-list")
    e.skills.add("describe-list", sk.skill_graph(), description=sk.description)  # a new version keeps it
    assert len(e.skills.get("describe-list").stats["acceptance"]) == 2
    md = e.skills.export_md("describe-list", tmp_path / "out")
    assert "## Acceptance" in md.read_text() and "- [want] mentions every fruit" in md.read_text()
    back = e.skills.import_md(md)
    assert back.stats["acceptance"][0] == {"text": "mentions apples", "must": True,
                                           "check": {"type": "contains", "value": "apples"}}
    assert "## Acceptance" not in back.doc


def test_an_undecided_must_credits_nothing_until_a_person_decides(make_engine) -> None:
    e, _ = make_engine({**LIST_SCRIPT, "checklist.judge": {"verdict": "unknown", "reason": "cannot tell"}},
                       {**NO_EXPLORE, "learn": {"explore": False, "on_feedback": "auto"}})
    e.run("apples, pears, plums")
    e.skills.set_acceptance("describe-list", ["must: every item is described accurately"])
    r = e.run("apples, pears, plums")
    assert r.checklist["status"] == "blocked" and r.score is None
    assert e.skills.get("describe-list").stats["runs"] == 0  # no evidence either way
    e.feedback(r.run_id, "+")
    assert e.skills.get("describe-list").stats["ok"] == 1  # the person's verdict counts afresh


def test_checklist_cli(tmp_path, capsys) -> None:
    from neuronium.cli import main
    assert main(["init", str(tmp_path)]) == 0
    capsys.readouterr()
    w = ["-w", str(tmp_path)]
    assert main(w + ["run", "List three uses of graphs", "--must", "lists three uses"]) == 0
    _, err = capsys.readouterr()
    assert "checklist blocked" in err and "undecided: i1" in err
    assert main(w + ["checklist", "--mark", "i1=yes"]) == 0
    out, err = capsys.readouterr()
    assert "[person]" in out and "1 of 1" in err
    assert main(w + ["auto"]) == 0  # the person's own verdict already meets the target
    assert "target reached · 0 attempt(s)" in capsys.readouterr().err
    assert main(w + ["redo", "-m", "shorter"]) == 0
    _, err = capsys.readouterr()
    assert "no model to redo it with" in err
    assert main(w + ["accept"]) == 0
    out, _ = capsys.readouterr()
    assert out.startswith("accepted run_")


def test_checklist_http(engine) -> None:
    api = Api(engine, token="t0k3n-123", cors=None, approval_timeout=5)

    def call(method, path, body=None):
        resp = api.dispatch(method, path, json.dumps(body).encode() if body is not None else b"",
                            {"Authorization": "Bearer t0k3n-123"})
        return resp.status, resp.body
    status, run = call("POST", "/v1/runs", {"task": "List three uses of graphs",
                                            "checklist": [{"text": "offline", "check": {"type": "contains",
                                                                                       "value": "offline"}}]})
    assert status == 200 and run["checklist"]["status"] == "passed"
    rid = run["run_id"]
    status, got = call("GET", f"/v1/runs/{rid}/checklist")
    assert status == 200 and got["summary"]["passed"] == 1
    status, got = call("POST", f"/v1/runs/{rid}/checklist", {"items": ["must: lists three uses"]})
    assert status == 200 and got["summary"]["status"] == "blocked"
    assert call("POST", f"/v1/runs/{rid}/auto", {"target": "x"})[0] == 400
    status, got = call("POST", f"/v1/runs/{rid}/redo", {"note": "shorter"})
    assert status == 200 and got["stop"] == "offline"
    status, got = call("POST", f"/v1/runs/{rid}/accept", {"reason": "fine"})
    assert status == 200 and engine.journal.get(got["journal"])["action"] == "accept"
    assert call("GET", "/v1/runs/nope/checklist")[0] == 404


# == regressions ================================================================================================

def test_redo_takes_the_change_a_person_asked_for_when_the_checklist_cannot_tell_them_apart(make_engine) -> None:
    """Regression: a redo with a note kept the old result whenever the new one scored the same.

    In a live run the person asked "give each use as one short line with a concrete example", the model did exactly
    that, and both versions passed the same two checklist items, so the redo said "the new attempt was no better:
    the result is kept" and threw the person's change away. The checklist does not judge the note, so a tie says
    nothing against it: the new attempt is now taken unless it loses a must or scores lower."""
    e, _ = make_engine(capital(refine=["Paris, on the Seine."]), {**NO_EXPLORE, "harness": {"refine": False}})
    r = e.run("What is the capital of France?", checklist=[PARIS])
    report = e.improve(r.run_id, note="say which river it is on")
    assert report["changed"] and report["output"] == "Paris, on the Seine." and report["stop"] == "reached"
    assert e.runs.get(r.run_id)["output"] == "Paris, on the Seine."
    assert [a["chosen"] for a in report["attempts"]] == [False, True]


def test_redo_still_keeps_the_result_when_the_new_attempt_scores_lower(make_engine) -> None:
    """The other side of the tie rule: a note does not buy an attempt that is worse on the checklist."""
    e, _ = make_engine(capital(refine=["Paris."]), {**NO_EXPLORE, "harness": {"refine": False}})
    r = e.run("What is the capital of France?", checklist=[PARIS, FRANCE])
    e.runs.set(r.run_id, output="Paris, France.")
    e.check_run(r.run_id)
    report = e.improve(r.run_id, note="shorter")
    assert not report["changed"] and report["stop"] == "not better" and report["output"] == "Paris, France."
