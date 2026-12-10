"""The decision journal, the family's contracts and the plug-in protocols (Adapter, Simulator)."""
from __future__ import annotations

import io
import json
from typing import Any

import pytest

from neuronium.contracts import ARTIFACT, JOURNAL, validate
from neuronium.journal import Journal
from neuronium.plugins import Adapter, Simulator, journal_digest
from neuronium.store import Store

from scripts import NO_EXPLORE


# == the journal ===============================================================================================

def test_entries_follow_the_contract_and_verdicts_supersede() -> None:
    j = Journal(Store(), actor={"kind": "person", "id": "p1"})
    first = j.verdict("accept", "run_1", output="draft", rating=1.0)
    assert validate(first, JOURNAL) == [] and first["origin"] == "human" and first["supersedes"] is None
    second = j.verdict("edit", "run_1", output="draft", correction="final", reason="numbers were wrong")
    assert second["supersedes"] == first["id"]
    assert [e["action"] for e in j.query(run_id="run_1", effective=True)] == ["edit"]
    assert [e["action"] for e in j.query(run_id="run_1")] == ["accept", "edit"]  # nothing is deleted
    other = j.verdict("reject", "run_1", actor={"kind": "person", "id": "p2"})
    assert other["supersedes"] is None  # another person's verdict stands next to the first person's


def test_revoke_withdraws_without_deleting() -> None:
    j = Journal(Store())
    e = j.write("approve", "proposal", "prop_1", reason="looks right")
    r = j.revoke(e["id"], "approved by mistake")
    assert r["action"] == "revoke" and r["supersedes"] == e["id"] and r["target"]["id"] == "prop_1"
    assert j.query(effective=True) == [] and len(j.query()) == 2
    with pytest.raises(KeyError):
        j.revoke("jr_missing", "x")


def test_an_invalid_entry_is_refused() -> None:
    j = Journal(Store())
    with pytest.raises(ValueError, match="action"):
        j.write("delete", "run", "r1")
    with pytest.raises(ValueError, match="kind"):
        j.write("accept", "planet", "r1")
    with pytest.raises(ValueError, match="maximum|above"):
        j.write("rate", "run", "r1", rating=1.5)


def test_export_is_json_lines_that_validate() -> None:
    j = Journal(Store())
    j.verdict("accept", "r1")
    j.verdict("reject", "r2", reason="wrong total")
    buf = io.StringIO()
    assert j.export(buf) == 2
    lines = [json.loads(line) for line in buf.getvalue().splitlines()]
    assert all(validate(x, JOURNAL) == [] for x in lines) and lines[1]["reason"] == "wrong total"


def test_the_validator_reports_what_is_wrong() -> None:
    assert validate({"format": JOURNAL}, JOURNAL)[:1] == ["$: missing 'id'"]
    bad = {"format": ARTIFACT, "id": "a1", "kind": "spell", "producer": {"framework": "x", "component": "y"},
           "created": "2026-12-09T10:00:00", "payload": {}}
    assert any("spell" in p for p in validate(bad, ARTIFACT))


# == the engine writes decisions ================================================================================

def test_feedback_becomes_a_journal_verdict(engine) -> None:
    run = engine.run("Say hello")
    engine.feedback(run.run_id, "+", learn=False)
    engine.feedback(run.run_id, "-", comment="too short", learn=False)
    engine.feedback(run.run_id, correction="Hello, world", learn=False, scope="team")
    rows = engine.journal.query(run_id=run.run_id)
    assert [r["action"] for r in rows] == ["accept", "reject", "edit"]
    assert rows[2]["supersedes"] == rows[1]["id"] and rows[2]["correction"] == "Hello, world"
    assert rows[2]["scope"] == {"level": "team", "id": "team"} and rows[1]["reason"] == "too short"
    assert rows[0]["task"] == "Say hello" and rows[0]["output"]
    with pytest.raises(ValueError, match="scope"):
        engine.feedback(run.run_id, "+", learn=False, scope="planet")


def test_people_decisions_on_learned_things_are_journaled(make_engine) -> None:
    from scripts import LIST_SCRIPT

    e, _ = make_engine(LIST_SCRIPT, config=NO_EXPLORE)
    r = e.run("apples, pears")
    assert r.created_skill
    e.set_skill_status(r.created_skill, "confirmed", reason="checked it")
    e.set_skill_status(r.created_skill, "retired")
    acts = [(x["action"], x["target"]["kind"]) for x in e.journal.query()]
    assert ("promote", "skill") in acts and ("demote", "skill") in acts


# == plug-ins =====================================================================================================

class Shouter:
    """A toy Adapter: compiles nothing clever, and its artifact makes the worker answer in capitals."""

    name = "shouter"

    def __init__(self, **options: Any) -> None:
        self.options = options

    def compile(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        return {"format": ARTIFACT, "id": f"art_shout_{len(entries)}", "kind": "prompt-pack",
                "producer": {"framework": "test", "component": "shouter"}, "created": "2026-12-09T10:00:00",
                "journal": journal_digest(entries), "payload": {"rule": "ANSWER IN CAPITALS"}}

    def apply(self, artifact: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
        msgs = [dict(m) for m in request["messages"]]
        msgs[0]["content"] += "\n" + artifact["payload"]["rule"]
        return {**request, "messages": msgs}


class Oracle:
    name = "oracle"

    def predict(self, persona, as_of, candidates):
        return [{"id": c["id"], "p": 0.9 if "!" in c["output"] else 0.2, "reasons": ["likes energy"]} for c in candidates]

    def simulate(self, persona, as_of, app):
        return {"trace": [], "report": {"persona": persona}}


def test_protocols_are_structural() -> None:
    assert isinstance(Shouter(), Adapter) and not isinstance(Shouter(), Simulator)
    assert isinstance(Oracle(), Simulator) and not isinstance(Oracle(), Adapter)


def caps_if_told(req) -> str:
    system = req.messages[0].content if req.messages and req.messages[0].role == "system" else ""
    text = "done - " + req.messages[-1].content.split("\n")[0][:40]
    return "ANSWER: " + (text.upper() if "ANSWER IN CAPITALS" in system else text)


def test_an_adapter_artifact_goes_live_only_through_the_gate(make_engine) -> None:
    e, model = make_engine({"plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "Reply to: {{task}}"}],
                                     "output": "s1"},
                            "thought.cot": caps_if_told, "verify": {"pass": True, "score": 0.9, "issues": []}},
                           config={**NO_EXPLORE, "plugins": {"shouter": {"use": "test_journal:Shouter"}}})
    assert e.plugins.describe()[0]["role"] == "adapter"
    e.evals.add_case("smoke", {"task": "say hi", "checks": [{"type": "regex", "value": "^done"}]})
    r = e.run("say hi")
    e.feedback(r.run_id, "+", learn=False)
    art = e.plugins.compile("shouter")
    assert art["status"] == "pending" and art["manifest"]["journal"]["entries"] == 1
    # the capitals break the case (a lower-case "done" no longer starts it): the gate refuses it, and says why
    out = e.plugins.admit(art["id"])
    assert out["status"] == "rejected" and "regressed" in out["reason"]
    assert e.run("say hi").text().startswith("done")  # nothing changed in production
    assert [x["action"] for x in e.journal.query(target_kind="artifact")] == ["reject"]


def test_adapters_never_touch_the_yardstick(make_engine) -> None:
    e, model = make_engine({"plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "Reply to: {{task}}"}],
                                     "output": "s1"},
                            "thought.cot": caps_if_told, "verify": {"pass": True, "score": 0.9, "issues": []}},
                           config={**NO_EXPLORE, "plugins": {"shouter": {"use": "test_journal:Shouter"}}})
    art = e.plugins.submit(Shouter().compile([]), plugin="shouter")
    assert e.plugins.admit(art["id"], force=True, reason="tried by hand")["status"] == "active"
    r = e.run("say hi")
    assert r.text() == "DONE - REPLY TO: SAY HI"  # the worker's prompt was adapted
    adapted = {c.purpose: c for c in model.calls}
    assert "ANSWER IN CAPITALS" not in adapted["verify"].messages[0].content  # the verifier's was not
    applied = [ev for ev in e.events.of_run(r.run_id) if ev["type"] == "plugin.applied"]
    assert applied and applied[0]["data"]["artifact"] == art["id"]
    forced = e.journal.query(target_kind="artifact")[-1]
    assert forced["action"] == "admit" and forced["actor"]["kind"] == "person"
    e.plugins.rollback(art["id"])
    assert e.run("say hi").text().startswith("done")


class Polite(Shouter):
    """An adapter whose rule changes the request but not what the scripted worker answers."""

    name = "polite"

    def compile(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        return {**super().compile(entries), "id": f"art_polite_{len(entries)}", "payload": {"rule": "Be polite."},
                "producer": {"framework": "test", "component": "polite"}}


def test_candidates_gated_against_one_active_set_share_its_probe_baseline(make_engine, monkeypatch) -> None:
    e, _ = make_engine({"plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "Reply to: {{task}}"}],
                                 "output": "s1"},
                        "thought.cot": caps_if_told, "verify": {"pass": True, "score": 0.9, "issues": []}},
                       config={**NO_EXPLORE, "security": {"max_probes": 2},
                               "plugins": {"polite": {"use": "test_journal:Polite"}}})
    e.evals.add_case("smoke", {"task": "say hi", "checks": [{"type": "regex", "value": "^done"}]})
    probed: list = []
    real = e.security.probe
    monkeypatch.setattr(e.security, "probe", lambda harness=None, **kw: probed.append(
        list((harness or {}).get("_artifacts") or [])) or real(harness, **kw))
    first = e.plugins.submit(Polite().compile([]), plugin="polite")
    second = e.plugins.submit({**Polite().compile([{"id": "x"}]), "journal": journal_digest([])}, plugin="polite")
    verdicts = [e.plugins.gate(e.plugins.get(a["id"])) for a in (first, second)]
    assert [v[0] for v in verdicts] == ["active", "active"]
    assert probed == [[], [first["id"]], [second["id"]]]  # the active set (none) was probed once
    assert all(v[2]["checks"]["security"]["ok"] is True for v in verdicts)
    assert [v[2]["checks"]["security"].get("baseline_cached", False) for v in verdicts] == [False, True]


def test_a_broken_adapter_never_breaks_a_run(make_engine) -> None:
    class Broken(Shouter):
        def apply(self, artifact, request):
            raise RuntimeError("boom")

    e, _ = make_engine({"plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "Reply to: {{task}}"}],
                                 "output": "s1"}, "thought.cot": caps_if_told}, config=NO_EXPLORE)
    e.plugins.load("broken", Broken())
    art = e.plugins.submit(Broken().compile([]), plugin="broken")
    e.plugins.admit(art["id"], force=True)
    r = e.run("say hi")
    assert r.ok and r.text().startswith("done")
    assert any(ev["type"] == "plugin.error" for ev in e.events.of_run(r.run_id))


def test_synthetic_judgements_do_not_train(make_engine) -> None:
    e, _ = make_engine({}, config=NO_EXPLORE)
    e.plugins.load("shouter", Shouter())
    e.plugins.load("oracle", Oracle())
    preds = e.plugins.predict("oracle", "persona_1", "2026-12-01", [{"id": "c1", "output": "hi!"},
                                                                     {"id": "c2", "output": "hi"}])
    assert [p["p"] for p in preds] == [0.9, 0.2]
    sim = e.journal.query(origin="simulated")
    assert len(sim) == 2 and sim[0]["actor"] == {"kind": "plugin", "id": "oracle"}
    manifest = Shouter().compile(sim)  # compiled from simulated verdicts…
    art = e.plugins.submit(manifest, plugin="shouter")
    out = e.plugins.admit(art["id"])  # …is refused by the provenance rule
    assert out["status"] == "rejected" and "synthetic" in out["reason"]
    assert e.plugins.compile("shouter")["manifest"]["journal"]["entries"] == 0  # compile reads human entries only


def test_a_plugin_that_cannot_load_is_reported(make_engine) -> None:
    e, _ = make_engine({}, config={"plugins": {"nope": {"use": "no_such_module:Thing"}, "odd": {"use": "string:ascii_letters"}}})
    rows = {r["name"]: r for r in e.plugins.describe()}
    assert rows["nope"]["ok"] is False and "ModuleNotFoundError" in rows["nope"]["error"]
    assert rows["odd"]["ok"] is False and "neither an Adapter" in rows["odd"]["error"]
    assert e.run("still works").ok


def test_offline_an_artifact_waits_for_a_person(engine) -> None:
    engine.plugins.load("shouter", Shouter())
    art = engine.plugins.submit(Shouter().compile([]), plugin="shouter")
    out = engine.plugins.admit(art["id"])
    assert out["status"] == "pending" and "offline" in out["reason"]
    with pytest.raises(ValueError, match="already"):
        engine.plugins.submit(Shouter().compile([]), plugin="shouter")


# == surfaces ======================================================================================================

def test_journal_and_plugins_on_the_command_line(tmp_path, capsys) -> None:
    from neuronium.cli import main

    assert main(["init", str(tmp_path)]) == 0
    assert main(["-w", str(tmp_path), "-q", "run", "Say hello"]) == 0
    assert main(["-w", str(tmp_path), "bad", "-m", "too short", "--no-learn", "--scope", "company"]) == 0
    capsys.readouterr()
    assert main(["-w", str(tmp_path), "journal"]) == 0
    out = capsys.readouterr().out
    assert "reject" in out and "too short" in out
    dest = tmp_path / "journal.jsonl"
    assert main(["-w", str(tmp_path), "journal", "export", "-o", str(dest)]) == 0
    entry = json.loads(dest.read_text().splitlines()[0])
    assert entry["format"] == JOURNAL and entry["scope"]["level"] == "company"
    assert main(["-w", str(tmp_path), "plugins"]) == 0
    assert "no plug-ins configured" in capsys.readouterr().out


def test_journal_and_artifacts_over_http(engine) -> None:
    from neuronium.serve.http import Api

    api = Api(engine)
    run = engine.run("Say hello")
    resp = api.dispatch("POST", f"/v1/runs/{run.run_id}/feedback", json.dumps({"rating": "-", "comment": "no",
                                                                                "learn": False}).encode(), {})
    assert resp.status == 200 and resp.body["journal"].startswith("jr_")
    listed = api.dispatch("GET", "/v1/journal?effective=1", b"", {}).body["entries"]
    assert len(listed) == 1 and listed[0]["action"] == "reject"
    revoked = api.dispatch("POST", f"/v1/journal/{listed[0]['id']}/revoke", b'{"reason": "misclick"}', {})
    assert revoked.status == 201 and api.dispatch("GET", "/v1/journal?effective=1", b"", {}).body["entries"] == []
    bad = api.dispatch("POST", "/v1/artifacts", json.dumps({"manifest": {"format": ARTIFACT}}).encode(), {})
    assert bad.status == 400 and "manifest" in bad.body["error"]
    good = api.dispatch("POST", "/v1/artifacts", json.dumps({"manifest": Shouter().compile([])}).encode(), {})
    assert good.status == 201 and good.body["status"] == "pending"
    admitted = api.dispatch("POST", f"/v1/artifacts/{good.body['id']}/admit", b'{"force": true}', {})
    assert admitted.status == 200 and admitted.body["status"] == "active"
    assert api.dispatch("GET", "/v1/journal/stats", b"", {}).body["by_action"]["admit"] == 1


def test_a_bad_scope_stores_no_rating(engine) -> None:
    """Regression: the rating was stored before its scope was checked, so a refused verdict (400 over HTTP) still
    left a rating behind, with no journal entry to say whose it was."""
    run = engine.run("Say hello")
    with pytest.raises(ValueError, match="scope"):
        engine.feedback(run.run_id, "+", learn=False, scope="planet")
    assert engine.store.query("SELECT id FROM feedback WHERE run_id=?", [run.run_id]) == []
    assert engine.journal.query(run_id=run.run_id) == []


def test_a_limit_keeps_the_newest_entries(engine) -> None:
    """Regression: the journal read the oldest 10,000 matching entries, so past that size a listing never showed a
    new entry, an export stopped there, and plug-ins compiled from a stale journal; ``limit=0`` listed everything."""
    from neuronium.serve.http import Api

    ids = [engine.journal.write("decide", "skill", f"s{i}", reason=f"r{i}")["id"] for i in range(15)]
    assert [x["id"] for x in engine.journal.query(limit=4)] == ids[-4:]  # the newest four, oldest first
    assert [x["id"] for x in engine.journal.query()] == ids  # no silent cap
    api = Api(engine)
    assert [x["id"] for x in api.dispatch("GET", "/v1/journal?limit=3", b"", {}).body["entries"]] == ids[-3:]
    assert api.dispatch("GET", "/v1/journal?limit=0", b"", {}).body["entries"] == []


def test_a_revocation_is_the_revokers_decision(engine) -> None:
    """Regression: a person's revocation copied the origin of the entry it revoked, so withdrawing an agent's or a
    simulated verdict was recorded as the agent's or the simulation's own decision."""
    made = engine.journal.write("decide", "skill", "s1", actor={"kind": "agent", "id": "healer"}, reason="auto")
    assert made["origin"] == "agent"
    undone = engine.journal.revoke(made["id"], "wrong call")
    assert (undone["actor"]["kind"], undone["origin"]) == ("person", "human")


def test_an_adapter_scoped_to_skills_applies_only_inside_them(make_engine) -> None:
    """Regression: ``applies_to.skills`` was ignored, so an artifact meant for one skill's steps changed every
    request of its purpose, in every run."""
    from neuronium.skills.ir import SkillGraph

    reply = {"steps": [{"id": "s1", "kind": "llm", "prompt": "Reply to: {{task}}"}], "output": "s1"}
    e, _ = make_engine({"plan": reply, "thought.cot": caps_if_told,
                        "verify": {"pass": True, "score": 0.9, "issues": []}}, config=NO_EXPLORE)
    e.plugins.load("shouter", Shouter())
    e.skills.add("greet", SkillGraph.from_plan(reply), description="greet a colleague by name")
    art = {**Shouter().compile([]), "id": "art_shout_greet", "applies_to": {"skills": ["greet"]}}
    e.plugins.admit(e.plugins.submit(art, plugin="shouter")["id"], force=True)
    assert e.run("say hi", mode="plan").text().startswith("done")  # a planned run is in no skill: untouched
    assert e.run("say hi", skill="greet").text().startswith("DONE")  # the skill's steps are adapted


# == regressions ================================================================================================

def test_the_gate_does_not_admit_an_artifact_it_never_saw_work(make_engine) -> None:
    """Regression: a pack that changed no request on any gate case was admitted on "1.00 → 1.00".

    In a live run a few-shot pack of one example about graphs was measured on two capital-city cases. Its example
    was too far from both to be shown, so the candidate ran exactly as the baseline did, and the gate admitted it as
    if it had measured something. It now counts the cases the artifact changed a request in, and with none it
    waits, as it does when there are no cases at all."""
    e, model = make_engine({"plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "Reply to: {{task}}"}],
                                     "output": "s1"},
                            "thought.cot": caps_if_told, "verify": {"pass": True, "score": 0.9, "issues": []}},
                           config={**NO_EXPLORE, "plugins": {"shouter": {"use": "test_journal:Shouter"}}})
    e.evals.add_case("smoke", {"task": "say hi", "checks": [{"type": "regex", "value": "^done"}]})
    elsewhere = {**Shouter().compile([]), "id": "art_shout_elsewhere", "applies_to": {"task_types": ["no-such-type"]}}
    out = e.plugins.admit(e.plugins.submit(elsewhere, plugin="shouter")["id"])
    assert out["status"] == "pending" and out["gate"]["applied"] == 0
    assert "changed no model request on the 1 gate case" in out["reason"]
    assert [x["action"] for x in e.journal.query(target_kind="artifact")] == ["decide"]
    everywhere = e.plugins.submit({**Shouter().compile([]), "id": "art_shout_everywhere"}, plugin="shouter")
    out = e.plugins.admit(everywhere["id"])  # one that does change the requests is measured, and here it regresses
    assert out["status"] == "rejected" and out["gate"]["applied"] == 1
