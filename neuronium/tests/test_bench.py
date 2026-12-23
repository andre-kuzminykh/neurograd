"""Honest numbers: bounds and trust labels, the paired gate with a held-out stage and a regression set, the
windowed cost-aware bandit, the benchmark with its response cache, and experiments on people's verdicts."""
from __future__ import annotations

import json

import pytest

from neuronium.bench import classify
from neuronium.cli import main
from neuronium.gate import compare, split
from neuronium.learn.harness import Harness
from neuronium.models.base import Message, ModelRequest
from neuronium.models.cache import CachedModel
from neuronium.models.offline import ScriptedModel
from neuronium.serve.http import Api
from neuronium.skills.library import SkillLibrary
from neuronium.stats import (bootstrap_mean, bootstrap_mean_diff, exact_lower, exact_upper, runs_needed, sign_test,
                             trust, two_proportions, wilson)
from neuronium.store import Store

from scripts import LIST_SCRIPT, NO_EXPLORE  # noqa: E402

ONE = {"steps": [{"id": "s1", "kind": "llm", "name": "answer", "prompt": "Answer: {{task}}"}], "output": "s1"}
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


def answer(req) -> str:
    text = req.messages[-1].content
    return "ANSWER: hello world" if "hello" in text else "ANSWER: one two three"


# -- the numbers ------------------------------------------------------------------------------------------------
def test_three_clean_runs_prove_little() -> None:
    assert round(1 - exact_lower(3, 3), 3) == 0.632  # failure up to 63% is still consistent with 3/3
    assert runs_needed(0.10) == 29 and runs_needed(0.05) == 59
    assert exact_upper(0, 10) == pytest.approx(1 - 0.05 ** (1 / 10))
    assert exact_lower(0, 5) == 0.0 and exact_lower(5, 10) < 0.5 < exact_upper(5, 10)
    lo, hi = wilson(3, 3)
    assert 0.43 < lo < 0.44 and hi == 1.0 and wilson(0, 0) == (0.0, 1.0)


def test_trust_labels() -> None:
    assert trust(0, 0)["label"] == "untested"
    three = trust(3, 3, target=0.8)
    assert three["label"] == "unproven" and three["more"] and three["more"] > 10  # it says how many more runs
    assert trust(40, 40, target=0.8)["label"] == "proven"
    assert trust(1, 10, target=0.8)["label"] == "failing"
    assert trust(5, 10, target=0.8)["more"] is None  # below the target: no number of runs at this rate proves it


def test_paired_statistics_are_exact_and_reproducible() -> None:
    assert sign_test(5, 0) == pytest.approx(0.0625) and sign_test(0, 0) == 1.0 and sign_test(3, 3) == 1.0
    assert bootstrap_mean_diff([0, 0, 1, 1], [1, 1, 1, 1]) == bootstrap_mean_diff([0, 0, 1, 1], [1, 1, 1, 1])
    d, lo, hi = bootstrap_mean_diff([0.0] * 8, [1.0] * 8)
    assert (d, lo, hi) == (1.0, 1.0, 1.0)
    mean, lo, hi = bootstrap_mean([0.0, 1.0, 1.0, 1.0])
    assert mean == 0.75 and lo <= mean <= hi
    d, lo, hi = two_proportions(1, 10, 10, 10)
    assert d == 0.9 and lo > 0  # a clear difference
    d, lo, hi = two_proportions(1, 3, 3, 3)
    assert lo < 0 < hi  # three against three settles nothing


# -- skills earn trust by a bound, not a count -----------------------------------------------------------------
def test_bound_based_promotion_waits_for_enough_evidence(tmp_path) -> None:
    lib = SkillLibrary(Store(tmp_path / "s.db"), promote_by="bound", promote_target=0.6)
    lib.add("s", ONE, description="answer")
    changes = [lib.record("s", 1, ok=True) for _ in range(6)]
    assert changes[:5] == [None] * 5 and changes[5] == "confirmed"  # 2/2 would have done it by count
    sk = lib.get("s")
    assert sk.to_dict()["trust"]["label"] in ("proven", "unproven")
    count = SkillLibrary(Store(tmp_path / "c.db"), promote_after=2)
    count.add("s", ONE, description="answer")
    assert [count.record("s", 1, ok=True) for _ in range(2)] == [None, "confirmed"]


# -- the gate ---------------------------------------------------------------------------------------------------
def _report(scores: list[float | None]) -> dict:
    results = [{"id": f"c{i}", "score": s} for i, s in enumerate(scores)]
    scored = [s for s in scores if s is not None]
    return {"cases": len(scores), "score": sum(scored) / len(scored) if scored else None, "coverage": 1.0,
            "results": results}


def test_the_comparison_is_paired_and_knows_its_noise() -> None:
    got = compare(_report([0.5, 0.5, 0.5, 0.5]), _report([1.0, 1.0, 1.0, 0.5]))
    assert got["verdict"] == "accepted" and got["paired"] == {"wins": 3, "losses": 0, "ties": 1, "p": 0.25}
    tiny = compare(_report([0.5, 0.5]), _report([0.55, 0.5]), noise=0.1)
    assert any("noise floor" in f for f in tiny["flags"]) and tiny["noise"] == 0.1


def test_the_held_out_split_is_deterministic() -> None:
    cases = [{"id": f"case-{i}"} for i in range(40)]
    dev, held = split(cases, 0.25)
    assert (dev, held) == split(list(cases), 0.25) and dev and held and len(dev) + len(held) == 40
    assert split(cases, 0.0) == (cases, [])
    pinned = [{"id": "a", "split": "dev"}, {"id": "b", "split": "holdout"}]
    assert split(pinned, 0.5) == ([pinned[0]], [pinned[1]])
    assert split([{"id": "a", "split": "dev"}], 0.5) == ([{"id": "a", "split": "dev"}], [])  # too few: all dev


def _edit(e, *checks: tuple[str, str]):
    e.run("apples, pears, plums")
    for value, where in checks:
        e.evals.add_case("lists", {"task": "kiwis, figs", "skill": "describe-list", "split": where,
                                   "checks": [{"type": "contains", "value": value}]})
    r2 = e.run("apples, pears, plums")
    fb = e.feedback(r2.run_id, "-", comment="List is not numbered")
    return next(p for p in fb["learn"]["proposals"] if p["kind"] == "skill_edit")


def test_a_held_out_stage_catches_what_the_development_cases_miss(make_engine) -> None:
    e, _ = make_engine(LEARN_SCRIPT, {"learn": {"explore": False, "holdout": 0.5}})
    edit = _edit(e, ("Combine", "dev"), ("one list", "holdout"))  # the edit keeps "Combine", loses "one list"
    assert edit["status"] == "rejected" and edit["reason"].startswith("held-out cases: regressed")
    gate = e.learner.get(edit["id"])["gate"]
    assert gate["cases"] == 1 and gate["holdout"]["verdict"] == "rejected"
    assert e.skills.get("describe-list").version == 1


def test_an_accepted_edit_carries_a_regression_set(make_engine) -> None:
    e, _ = make_engine(LEARN_SCRIPT, {"learn": {"explore": False, "noise_runs": 1}})
    edit = _edit(e, ("Combine", "dev"))
    assert edit["status"] == "applied"
    gate = e.learner.get(edit["id"])["gate"]
    assert gate["noise"] == 0.0 and gate["paired"]["ties"] == 1  # a deterministic baseline has no noise
    case = e.evals.load("lists")[0]["id"]
    assert gate["must_pass"] == [case]
    assert e.skills.get("describe-list").stats["must_pass"] == [case]


# -- the harness bandit ------------------------------------------------------------------------------------------
def test_the_bandit_forgets_old_pulls_and_counts_tokens(tmp_path) -> None:
    h = Harness(Store(tmp_path / "h.db"), explore=False, window=3, cost_weight=0.5)
    cheap = h.set("general", {"strategy": "direct"})
    dear = h.set("general", {"strategy": "tot"})
    for _ in range(4):
        h.reward(cheap, 1.0, run_id="r", tokens=100)
        h.reward(dear, 1.0, run_id="r", tokens=1000)
    for _ in range(3):  # the cheap arm got worse lately: the window sees only that
        h.reward(cheap, 0.0, run_id="r", tokens=100)
    arms = h.arms("general")
    est = {a["id"]: h.estimate(a, arms) for a in arms}
    assert est[cheap]["n"] == 3 and est[cheap]["mean"] == 0.0 and est[dear]["mean"] == 1.0
    assert est[dear]["tokens"] == 1000 and est[dear]["utility"] < est[dear]["pooled"]  # cost is paid
    assert h.choose("general")[0] == dear


def test_equal_rewards_go_to_the_cheaper_arm(tmp_path) -> None:
    h = Harness(Store(tmp_path / "h.db"), explore=False, cost_weight=0.5)
    cheap = h.set("general", {"strategy": "direct"})
    dear = h.set("general", {"strategy": "tot"})
    for _ in range(10):
        h.reward(cheap, 0.8, run_id="r", tokens=100)
        h.reward(dear, 0.8, run_id="r", tokens=1000)
    assert h.choose("general")[0] == cheap
    est = h.estimate(h.get(cheap))
    assert est["trust"]["n"] == 10 and est["pooled"] == pytest.approx((8 + 2 * 0.8) / 12, abs=1e-3)


# -- the response cache and the bench ------------------------------------------------------------------------------
def test_the_response_cache_keys_on_everything_sent(tmp_path) -> None:
    store = Store(tmp_path / "c.db")
    inner = ScriptedModel({"*": lambda req: f"#{len(inner.calls)}"})
    req = ModelRequest([Message("user", "hi")], purpose="answer")
    a = CachedModel(inner, store, namespace="rep0")
    assert a.complete(req).text == "#1" and a.complete(req).text == "#1" and (a.hits, a.misses) == (1, 1)
    assert a.complete(ModelRequest([Message("user", "hi")], purpose="answer", temperature=0.7)).text == "#2"
    b = CachedModel(inner, store, namespace="rep1")  # another repeat samples afresh
    assert b.complete(req).text == "#3"
    again = CachedModel(inner, store, namespace="rep0")  # a rerun reads from disk
    assert again.complete(req).text == "#1" and again.misses == 0


def test_a_router_wraps_every_model_once_and_unwraps(make_engine) -> None:
    e, model = make_engine({"*": "x"})
    seen = []
    e.router.wrap = lambda m: seen.append(m) or CachedModel(m, e.store)
    w1, w2 = e.router.for_role("worker"), e.router.for_role("critic")
    assert isinstance(w1, CachedModel) and w1 is w2 and seen == [model]
    e.router.unwrap()
    assert e.router.for_role("worker") is model


def test_cases_are_classified() -> None:
    assert classify({"a": [1.0, 1.0], "b": [1.0]}) == "solid"
    assert classify({"a": [0.0, 0.5], "b": [0.0]}) == "capability"
    assert classify({"a": [1.0, 0.0], "b": [1.0]}) == "flaky"
    assert classify({"a": [1.0, 1.0], "b": [0.0, 0.0]}) == "tuning"
    assert classify({"a": [None], "b": [None]}) == "unscored"


def test_a_bench_reports_intervals_and_reruns_for_free(make_engine) -> None:
    e, model = make_engine({"plan": ONE, "thought.cot": answer, "*": answer}, NO_EXPLORE)
    e.evals.add_case("smoke", {"id": "c1", "task": "say hello", "checks": [{"type": "contains", "value": "hello"}]})
    e.evals.add_case("smoke", {"id": "c2", "task": "count to three", "checks": [{"type": "contains", "value": "zebra"}]})
    arms = {"base": {}, "lean": {"verify": False}}
    r = e.bench.run("smoke", arms=arms, repeat=2)
    assert r["arms"]["base"]["pass"] == 2 and r["arms"]["base"]["of"] == 4
    assert r["arms"]["lean"]["tokens"] < r["arms"]["base"]["tokens"]  # no verifier call
    assert r["versus"]["lean"]["verdict"] == "no clear difference" and r["versus"]["lean"]["ties"] == 2
    assert r["classes"] == {"solid": 1, "capability": 1} and r["models"]["worker"] == "scripted"
    assert r["cache"]["hits"] > 0  # the arms shared identical requests within a repeat
    calls = len(model.calls)
    again = e.bench.run("smoke", arms=arms, repeat=2)
    assert again["cache"]["misses"] == 0 and len(model.calls) == calls and again["arms"] == r["arms"]
    assert e.router.wrap is None  # the cache is gone once the bench ends
    assert e.bench.get(r["id"])["arms"] == r["arms"] and len(e.bench.list()) == 2


def test_a_bench_warns_when_the_models_changed(make_engine) -> None:
    e, _ = make_engine({"plan": ONE, "*": answer}, NO_EXPLORE)
    e.evals.add_case("smoke", {"id": "c1", "task": "say hello", "checks": [{"type": "contains", "value": "hello"}]})
    e.store.insert("benches", {"id": "bench_old", "suite": "smoke", "created": "2020-01-01T00:00:00+00:00",
                               "report": {"models": {"worker": "another-model"}}})
    r = e.bench.run("smoke")
    assert r["warnings"] and "models changed" in r["warnings"][0]


# -- experiments -----------------------------------------------------------------------------------------------------
def test_an_experiment_splits_runs_and_decides_on_peoples_verdicts(make_engine) -> None:
    e, _ = make_engine({"plan": ONE, "*": "ANSWER: ok"}, {"learn": {"explore": False, "on_feedback": "off"}})
    x = e.experiments.create("A lean harness is accepted more", arms={"control": {}, "lean": {"verify": False}},
                             min_n=10)
    runs = [e.run(f"write note {i}").run_id for i in range(20)]
    arms = [e.experiments.of_run(r)["arm"] for r in runs]
    assert arms.count("control") == arms.count("lean") == 10
    assert all(e.runs.get(r)["arm"] is None for r in runs)  # the experiment, not the bandit, set them
    assert e.experiments.decide(x["id"])["reason"].startswith("not yet")
    for i, (rid, arm) in enumerate(zip(runs, arms)):
        e.feedback(rid, "+" if arm == "lean" or i == 0 else "-")
    m = e.experiments.measure(x["id"])
    assert (m["control"]["n"], m["control"]["rate"], m["lean"]["rate"]) == (10, 0.1, 1.0)
    out = e.experiments.decide(x["id"], apply=True)
    assert out["decided"] and out["winner"] == "lean" and out["versus"]["lean"]["ci"][0] > 0
    assert out["applied"] and e.harness.get(out["applied"])["config"] == {"verify": False}
    entry = e.journal.get(out["journal"])
    assert (entry["action"], entry["target"]["kind"]) == ("decide", "experiment")
    with pytest.raises(ValueError):
        e.experiments.decide(x["id"])
    assert e.experiments.assign("general") is None  # a decided experiment takes no more runs


def test_an_experiment_without_a_clear_difference_keeps_the_control(make_engine) -> None:
    e, _ = make_engine({"plan": ONE, "*": "ANSWER: ok"}, {"learn": {"explore": False, "on_feedback": "off"}})
    x = e.experiments.create("lean is as good", arms={"control": {}, "lean": {"verify": False}}, min_n=3)
    for i in range(6):
        e.feedback(e.run(f"note {i}").run_id, "+" if i % 3 else "-")
    out = e.experiments.decide(x["id"], apply=True)
    assert out["winner"] == "control" and out["applied"] is None and "stays" in out["verdict"]


def test_experiments_refuse_what_they_cannot_measure(engine) -> None:
    with pytest.raises(ValueError):
        engine.experiments.create("", arms={"a": {}, "b": {}})
    with pytest.raises(ValueError):
        engine.experiments.create("h", arms={"a": {}})
    with pytest.raises(ValueError):
        engine.experiments.create("h", arms={"a": {}, "b": {}}, metric="vibes")
    with pytest.raises(ValueError):
        engine.experiments.create("h", arms={"a": {}, "b": {"_checklist": []}})
    x = engine.experiments.create("h", arms={"a": {}, "b": {}}, task_type="code")
    assert engine.experiments.assign("general") is None and engine.experiments.assign("code")[1] == "a"
    engine.experiments.stop(x["id"], "changed our mind")
    assert engine.experiments.get(x["id"])["status"] == "stopped" and engine.experiments.assign("code") is None


def test_the_checklist_metric_reads_the_runs_checklists(engine) -> None:
    x = engine.experiments.create("h", arms={"a": {}, "b": {}}, metric="checklist_pass", min_n=1)
    ok = engine.run("List three uses", checklist=[{"text": "offline", "check": {"type": "contains",
                                                                               "value": "offline"}}])
    bad = engine.run("List three uses", checklist=[{"text": "zebra", "check": {"type": "contains",
                                                                              "value": "zebra"}}])
    m = engine.experiments.measure(x["id"])
    assert engine.experiments.of_run(ok.run_id)["arm"] == "a" and engine.experiments.of_run(bad.run_id)["arm"] == "b"
    assert (m["a"]["rate"], m["b"]["rate"]) == (1.0, 0.0)


# -- the surfaces ----------------------------------------------------------------------------------------------------
def test_bench_and_experiments_over_http(engine) -> None:
    api = Api(engine, token="t0k3n-123", cors=None, approval_timeout=5)

    def call(method, path, body=None):
        resp = api.dispatch(method, path, json.dumps(body).encode() if body is not None else b"",
                            {"Authorization": "Bearer t0k3n-123"})
        return resp.status, resp.body
    engine.evals.add_case("smoke", {"id": "c1", "task": "say hi", "checks": [{"type": "contains", "value": "hi"}]})
    status, report = call("POST", "/v1/bench", {"suite": "smoke", "arms": {"a": {}, "b": {"verify": False}}})
    assert status == 200 and set(report["arms"]) == {"a", "b"}
    assert call("GET", f"/v1/bench/{report['id']}")[1]["id"] == report["id"]
    assert call("GET", "/v1/bench")[1]["benches"][0]["id"] == report["id"]
    assert call("POST", "/v1/bench", {"suite": "smoke", "repeat": 99})[0] == 400
    assert call("POST", "/v1/bench", {"suite": "nope"})[0] == 400
    assert call("GET", "/v1/bench/bench_missing")[0] == 404
    status, x = call("POST", "/v1/experiments", {"hypothesis": "b is better", "arms": {"a": {}, "b": {}},
                                                 "min_n": 1})
    assert status == 200 and x["status"] == "running"
    assert call("POST", "/v1/experiments", {"hypothesis": "h", "arms": {"a": {}}})[0] == 400
    engine.run("one")
    status, got = call("GET", f"/v1/experiments/{x['id']}")
    assert status == 200 and got["measurement"]["a"]["runs"] == 1
    status, out = call("POST", f"/v1/experiments/{x['id']}/decide", {})
    assert status == 200 and out["decided"] is False
    assert call("POST", f"/v1/experiments/{x['id']}/stop", {"reason": "enough"})[1]["status"] == "stopped"
    assert call("POST", f"/v1/experiments/{x['id']}/decide", {})[0] == 409
    assert call("GET", "/v1/experiments?status=stopped")[1]["experiments"][0]["id"] == x["id"]


def test_bench_and_experiments_on_the_command_line(tmp_path, capsys) -> None:
    w = ["-w", str(tmp_path)]
    assert main(["init", str(tmp_path)]) == 0
    assert main(w + ["eval", "add", "smoke", "--task", "say hi", "--check", "contains=hi"]) == 0
    capsys.readouterr()
    assert main(w + ["bench", "run", "smoke", "--arm", "base=", "--arm", 'lean={"verify": false}']) == 0
    out, _ = capsys.readouterr()
    assert "lean vs base" in out and "cache:" in out
    assert main(w + ["bench", "list"]) == 0 and "smoke" in capsys.readouterr()[0]
    with pytest.raises(SystemExit):
        main(w + ["bench", "run", "smoke", "--arm", "bad"])
    assert main(w + ["experiment", "new", "lean", "is", "fine", "--arm", "control=", "--arm",
                     'lean={"verify": false}', "--min-n", "1"]) == 0
    assert "started exp_" in capsys.readouterr()[0]
    main(w + ["run", "hello"])
    capsys.readouterr()
    assert main(w + ["--json", "experiment", "list"]) == 0
    xid = json.loads(capsys.readouterr()[0])[0]["id"]
    assert main(w + ["experiment", "show", xid]) == 0 and "control" in capsys.readouterr()[0]
    assert main(w + ["experiment", "decide", xid]) == 1 and "not yet" in capsys.readouterr()[0]
    assert main(w + ["experiment", "stop", xid]) == 0


def test_a_decided_experiment_cannot_be_stopped(make_engine) -> None:
    """Regression: ``stop`` worked on a decided experiment: it overwrote the decision's status and time, and
    journaled "stopped without a decision" after the decision."""
    from neuronium.serve.http import Api

    e, _ = make_engine({"plan": ONE, "*": "ANSWER: ok"}, {"learn": {"explore": False, "on_feedback": "off"}})
    x = e.experiments.create("lean is as good", arms={"control": {}, "lean": {"verify": False}}, min_n=3)
    for i in range(2):
        e.run(f"note {i}")
    e.experiments.decide(x["id"], force=True)
    with pytest.raises(ValueError, match="decided"):
        e.experiments.stop(x["id"])
    assert e.experiments.get(x["id"])["status"] == "decided"
    assert Api(e).dispatch("POST", f"/v1/experiments/{x['id']}/stop", b"{}", {}).status == 409
