"""Syntropy and Pygmalion plugged into Neuronium, end to end, with a scripted model and no network.

The model answers by purpose. Its worker writes "Dear …" only when its system message carries worked examples,
so the tests can see — in the requests themselves, in the outputs, and in the gate's measurements — whether a
person's correction reached the worker, and that it never reached the yardstick."""
from __future__ import annotations

from typing import Any

import pytest

from neuronium import Engine, ScriptedModel
from neuronium.plugins import journal_digest
from pygmalion import PersonaSimulator
from syntropy import FewShotCompiler, validate as syntropy_validate

PLAN = {"steps": [{"id": "s1", "kind": "llm", "prompt": "Reply to: {{task}}"}], "output": "s1"}
CORRECTION = "Dear Acme team, thank you for choosing us. Your account manager will call you on Monday."
SUMMARY = "Customer feedback, March: twelve complaints about late deliveries, three about billing."
YARDSTICK = ("verify", "diagnose", "gradient", "update", "reflect", "distill", "eval.judge", "thought.score",
             "rag.judge", "ways.propose", "ways.compose", "ways.choose")
LEARNER = {"diagnose": {"step": "s1", "evidence": "the greeting is too casual", "argument": "s1 wrote it",
                        "edit": {"target": "prompt", "text": "greet formally"}},
           "gradient": {"blame": 0.8, "gradient": "Greet a new client formally."},
           "reflect": {"lessons": [{"section": "tone", "text": "Greet new clients formally.",
                                    "evidence": "the greeting of step s1 was casual"}]},
           "update": {"text": "Reply formally to: {{task}}", "change": "greet formally"},
           "distill": {"name": "greet-client", "description": "Write a greeting for a client", "doc": "One step."}}

PERSONA = {"id": "persona_buyer", "born": "1985-07-01", "traits": "A synthetic procurement manager.",
           "big5": {"O": 0.5, "C": 0.7, "E": 0.4, "A": 0.5, "N": 0.4},
           "events": [{"id": "e1", "at": "2021-03-01", "kind": "vendor", "salience": 0.8, "valence": -0.7,
                       "text": "A vendor greeted the team with emoji and slang in a formal tender",
                       "preferences": [{"topic": "formal greeting", "value": "likes"}]}]}


def worker(request: Any) -> str:
    """The scripted worker: formal when it was shown worked examples, casual otherwise."""
    system = request.messages[0].content if request.messages and request.messages[0].role == "system" else ""
    task = request.messages[-1].content.split("\n")[0]
    return f"Dear team, {task}" if "## Worked examples" in system else f"hey! {task}"


@pytest.fixture
def make(tmp_path):
    made: list[Engine] = []

    def build(**config: Any) -> tuple[Engine, ScriptedModel]:
        # the responder of the fast path hands every task to the planner, so the scripted plan does the work
        model = ScriptedModel({"direct": "NEEDS_PLAN", "plan": PLAN, "thought.cot": worker,
                               "verify": {"pass": True, "score": 0.9, "issues": []}, **LEARNER})
        cfg = {"learn": {"explore": False}, **config}  # the scripted model replaces every provider: no network
        root = tmp_path / f"ws{len(made)}"
        root.mkdir()
        engine = Engine(root, config=cfg, model=model, env={})
        made.append(engine)
        return engine, model

    yield build
    for engine in made:
        engine.close()


def corrected(engine: Engine) -> str:
    """Run a first task and give the right answer for it, as a person does with ``neuronium bad --fix``."""
    first = engine.run("Write a greeting for Acme")
    assert first.ok and first.text().startswith("hey!")
    engine.feedback(first.run_id, correction=CORRECTION, comment="too casual for a new client", learn=False)
    return first.run_id


def texts(call: Any) -> str:
    return "\n".join(m.content for m in call.messages)


# == Syntropy ====================================================================================================

def test_a_correction_reaches_the_worker_and_never_the_yardstick(make) -> None:
    engine, model = make()
    run_id = corrected(engine)
    assert engine.plugins.load("fewshot", FewShotCompiler(k=2)) is not None
    art = engine.plugins.compile("fewshot")
    manifest = art["manifest"]
    assert art["status"] == "pending" and syntropy_validate(manifest, "neurograd.artifact/1") == []
    edit = engine.journal.query(run_id=run_id, actions=["edit"])
    assert manifest["journal"] == journal_digest(edit)  # Syntropy's digest is the host's own, entry for entry
    assert manifest["applies_to"] == {"task_types": ["writing"]}
    assert manifest["payload"]["examples"][0]["entry"] == edit[0]["id"]

    admitted = engine.plugins.admit(art["id"], force=True, reason="read the examples, they are right")
    assert admitted["status"] == "active"

    model.calls.clear()
    second = engine.run("Write a greeting for Globex")
    assert second.ok and second.text().startswith("Dear team")
    by_purpose: dict[str, list[Any]] = {}
    for call in model.calls:
        by_purpose.setdefault(call.purpose, []).append(call)
    worker_call = by_purpose["thought.cot"][0]
    assert worker_call.messages[0].role == "system" and CORRECTION in worker_call.messages[0].content
    assert "too casual for a new client" in worker_call.messages[0].content
    assert worker_call.messages[-1].content.startswith("Reply to: Write a greeting for Globex")
    assert by_purpose["verify"] and all(CORRECTION not in texts(c) for c in by_purpose["verify"])
    assert all(CORRECTION not in texts(c) for c in by_purpose.get("plan", []))  # the planner is not the worker
    applied = [ev for ev in engine.events.of_run(second.run_id) if ev["type"] == "plugin.applied"]
    assert "thought.cot" in {ev["data"]["purpose"] for ev in applied}


def test_the_learners_calls_stay_clean_while_a_pack_is_live(make) -> None:
    """With a pack active, a person's feedback starts the host's learner (diagnosis, gradients, lessons): none of
    those requests may carry worked examples, whoever filters them — the host or Syntropy's own guard.

    The pack is built from entries without a task type, so it applies to every run, the learner's included, and
    its example is about customer feedback, which resembles the learner's own task ("learn from 1 feedback
    item(s)"). The host hands the learner's ``diagnose`` request to adapters (that purpose maps to the worker's
    role), so here it is Syntropy's guard that keeps the example out."""
    engine, model = make()
    first = engine.run("Summarize the customer feedback from March")
    engine.feedback(first.run_id, correction=SUMMARY, learn=False)
    entries = [{**e, "task_type": None} for e in engine.journal.query(origin="human", effective=True)]
    engine.plugins.load("fewshot", FewShotCompiler())
    art = engine.plugins.submit(FewShotCompiler().compile(entries), plugin="fewshot")
    assert art["manifest"]["applies_to"] == {}
    engine.plugins.admit(art["id"], force=True)
    second = engine.run("Summarize the customer feedback from April")
    assert second.text().startswith("Dear team")  # the worker saw the example
    model.calls.clear()
    engine.feedback(second.run_id, "-", comment="still misses the complaints", learn=True)
    purposes = [c.purpose for c in model.calls]
    assert "diagnose" in purposes and "gradient" in purposes  # the learner did call the model
    for call in model.calls:
        if call.purpose in YARDSTICK or call.purpose.startswith(("checklist", "eval")):
            assert SUMMARY not in texts(call), f"the {call.purpose} request carried a worked example"


def test_the_gate_measures_a_pack_before_it_goes_live(make) -> None:
    engine, _ = make()
    engine.evals.add_case("greetings", {"task": "Write a greeting for Initech",
                                        "checks": [{"type": "regex", "value": "^Dear"}]})
    corrected(engine)
    engine.plugins.load("fewshot", FewShotCompiler())
    art = engine.plugins.compile("fewshot")
    out = engine.plugins.admit(art["id"])  # no force: the gate runs the eval case with and without the pack
    assert out["status"] == "active", out["reason"]
    assert out["gate"]["baseline"] == 0.0 and out["gate"]["candidate"] == 1.0
    assert engine.journal.query(target_kind="artifact")[-1]["actor"] == {"kind": "system", "id": "gate"}
    assert engine.run("Write a greeting for Globex").text().startswith("Dear team")
    engine.plugins.rollback(art["id"])
    assert engine.run("Write a greeting for Hooli").text().startswith("hey!")


def test_syntropy_loads_from_the_documented_config(make) -> None:
    engine, _ = make(plugins={"fewshot": {"use": "syntropy.fewshot:FewShotCompiler", "options": {"k": 4}},
                              "pygmalion": {"use": "pygmalion.simulator:PersonaSimulator",
                                            "options": {"personas": {"persona_buyer": PERSONA}}}})
    rows = {r["name"]: r for r in engine.plugins.describe()}
    assert rows["fewshot"]["ok"] and rows["fewshot"]["role"] == "adapter"
    assert rows["pygmalion"]["ok"] and rows["pygmalion"]["role"] == "simulator"
    assert engine.plugins.loaded["fewshot"].k == 4


def test_compiling_twice_submits_nothing_new(make) -> None:
    engine, _ = make()
    corrected(engine)
    engine.plugins.load("fewshot", FewShotCompiler())
    engine.plugins.compile("fewshot")
    with pytest.raises(ValueError, match="already submitted"):
        engine.plugins.compile("fewshot")  # the same slice and options: the same artifact id


# == Pygmalion ======================================================================================================

def test_predictions_are_journaled_as_simulated(make) -> None:
    engine, _ = make()
    first = engine.run("Write a greeting for Acme")
    engine.plugins.load("pygmalion", PersonaSimulator({"persona_buyer": PERSONA}))
    candidates = [{"id": "formal", "output": "A formal greeting: Dear Acme team, welcome.", "run_id": first.run_id},
                  {"id": "casual", "output": "yo acme, emoji and slang inside"},
                  {"id": "weather", "output": "It may rain on Tuesday."}]
    preds = {p["id"]: p for p in engine.plugins.predict("pygmalion", "persona_buyer", "2026-12-01", candidates)}
    assert preds["formal"]["p"] > 0.5 > preds["casual"]["p"] and preds["weather"]["abstain"] is True
    entries = engine.journal.query(origin="simulated")
    assert len(entries) == 3 and {e["actor"]["kind"] for e in entries} == {"plugin"}
    by_candidate = {e["data"]["candidate"]: e for e in entries}
    assert by_candidate["formal"]["target"]["id"] == first.run_id  # the run the candidate came from
    assert by_candidate["weather"]["rating"] is None and by_candidate["weather"]["reason"].startswith("abstained")
    assert engine.journal.query(origin="human") == []  # a persona's verdict is never a person's


def test_a_pack_compiled_from_simulated_verdicts_is_refused_by_the_gate(make) -> None:
    engine, _ = make()
    engine.plugins.load("pygmalion", PersonaSimulator({"persona_buyer": PERSONA}))
    engine.plugins.load("fewshot", FewShotCompiler())
    engine.plugins.predict("pygmalion", "persona_buyer", "2026-12-01",
                           [{"id": "c1", "output": "A formal greeting for the tender"},
                            {"id": "c2", "output": "emoji and slang for the tender"}])
    simulated = engine.journal.query(origin="simulated")
    assert FewShotCompiler().compile(simulated)["journal"]["entries"] == 0  # the default ignores them

    manifest = FewShotCompiler(allow_simulated=True).compile(simulated)
    assert manifest["journal"]["origins"] == ["simulated"]  # labelled honestly…
    art = engine.plugins.submit(manifest, plugin="fewshot")
    out = engine.plugins.admit(art["id"])  # …and refused without a person's override
    assert out["status"] == "rejected" and "synthetic data does not train synthetic" in out["reason"]
    assert engine.plugins.active() == []
    assert engine.journal.query(target_kind="artifact")[-1]["action"] == "reject"


# == Syntropy's Work Models at the gate ============================================================================
def test_syntropy_copies_the_hosts_purpose_table() -> None:
    """Syntropy splits a trajectory by Work Model with a copy of the host's purpose → role table (copied, never
    imported); the copy must not drift."""
    from neuronium.models.router import PURPOSE_ROLES
    from syntropy.roles import HOST_PURPOSE_ROLES

    assert HOST_PURPOSE_ROLES == PURPOSE_ROLES


@pytest.mark.parametrize("role", ["cortex", "reflex", "aimed at the critic"])
def test_a_trained_work_model_at_the_hosts_gate(make, tmp_path, role: str) -> None:
    """What the host does today with a trained Work Model's manifest: it checks the provenance against its own
    journal and the aim. cortex and reflex pass those checks and stay pending, since no plug-in of the host can serve
    a model yet. A manifest edited by hand to aim a model at the critic's purposes (the yardstick) is refused from the
    manifest alone: no Work Model grades the work."""
    from syntropy import recipes
    from syntropy.artifacts import manifest

    engine, _ = make()
    corrected(engine)
    entries = engine.journal.query(effective=True, origin="human")
    critic = role == "aimed at the critic"
    work_model = "reflex" if critic else role
    adapter = tmp_path / work_model / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    r = recipes.recipe(work_model, "sft", data=str(tmp_path / "data"), out=str(tmp_path / work_model))
    m = manifest({"recipe": r, "adapter": str(adapter), "merged": None, "data": {}}, entries=entries)
    assert "guard" not in m["applies_to"]["purposes"]  # no Work Model is aimed at the yardstick
    if critic:
        m["applies_to"]["purposes"] = ["guard", "checklist", "verify"]
    assert syntropy_validate(m, "neurograd.artifact/1") == [] and m["journal"]["entries"] >= 1
    engine.plugins.submit(m)
    res = engine.plugins.admit(m["id"])
    if critic:
        assert res["status"] == "rejected" and "yardstick" in res["reason"]
    else:
        assert res["status"] == "pending" and "not loaded" in res["reason"]
