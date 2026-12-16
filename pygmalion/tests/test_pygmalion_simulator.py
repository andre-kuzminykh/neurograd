"""The reference simulator: predictions that abstain rather than guess, and a persona walking through an app."""
from __future__ import annotations

import pytest

from pygmalion import PersonaSimulator, polarity, save_personas

PUSH = {"id": "c_push", "output": "We will send you push notifications about every order."}
DIGEST = {"id": "c_digest", "output": "A weekly email digest of your orders."}
PLANTS = {"id": "c_plants", "output": "Water the office plants on Fridays."}


@pytest.fixture
def sim(ops_lead) -> PersonaSimulator:
    return PersonaSimulator({"persona_ops": ops_lead})


def test_it_has_the_simulator_shape(sim) -> None:
    assert sim.name == "pygmalion" and callable(sim.predict) and callable(sim.simulate)


def test_predict_abstains_when_the_persona_has_nothing_relevant(sim) -> None:
    out = sim.predict("persona_ops", "2026-12-01", [PLANTS, {"id": "c_empty"}])
    assert out[0]["id"] == "c_plants" and out[0]["abstain"] is True and "p" not in out[0]
    assert "nothing persona persona_ops has lived through or said bears on it" in out[0]["why"]
    assert out[1] == {"id": "c_empty", "abstain": True, "why": "the candidate has no text to judge"}


def test_predict_reads_preferences_and_memories_as_of_the_date(sim) -> None:
    early = sim.predict("persona_ops", "2015-01-01", [PUSH])[0]
    assert early["abstain"] is True  # the app that spammed them had not happened yet: no future leakage

    mid = {p["id"]: p for p in sim.predict("persona_ops", "2026-01-01", [PUSH, DIGEST])}
    assert mid["c_push"]["p"] < 0.5 and mid["c_digest"]["p"] > 0.5
    assert "dislikes push notifications (said so on 2019-03-10)" in mid["c_push"]["reasons"]
    assert any(r.startswith("remembers a bad experience (app, 2019-03-10)") for r in mid["c_push"]["reasons"])

    late = sim.predict("persona_ops", "2026-12-01", [PUSH])[0]
    assert late["p"] > 0.5 and "likes push notifications (said so on 2026-05-01)" in late["reasons"]


def test_predict_is_deterministic_and_keeps_the_run(sim) -> None:
    candidates = [{**PUSH, "run_id": "run_7"}, DIGEST]
    first = sim.predict("persona_ops", "2026-01-01", candidates)
    assert first == sim.predict("persona_ops", "2026-01-01", candidates)
    assert first[0]["run_id"] == "run_7" and "run_id" not in first[1]
    assert all(0.0 <= p["p"] <= 1.0 for p in first)


def test_polarity_of_stated_preferences() -> None:
    assert [polarity(v) for v in (True, False, 0.4, -3, 0, "likes", "Dislikes it", "not a fan of", "doesn't like",
                                  "нравится", "не нравится", "formal", "", None)] == [
        1.0, -1.0, 0.4, -1.0, None, 1.0, -1.0, None, -1.0, 1.0, -1.0, None, None, None]


def test_simulate_returns_a_trace_per_step_and_a_report(sim) -> None:
    app = {"name": "Order tracker", "steps": [
        {"id": "s1", "text": "Allow push notifications"},
        {"id": "s2", "text": "Subscribe to the weekly email digest"},
        {"id": "s3", "text": "Calibrate the spectrometer"},
    ]}
    out = sim.simulate("persona_ops", "2026-01-01", app)
    trace, report = out["trace"], out["report"]
    assert [t["step"] for t in trace] == ["s1", "s2", "s3"]
    for t in trace:
        assert set(t) == {"step", "text", "memories", "preferences", "think_aloud", "seq", "basis"}
        assert isinstance(t["seq"], int) and 1 <= t["seq"] <= 7 and t["think_aloud"].startswith(t["text"][:20])
    push, digest, unknown = trace
    assert push["memories"][0]["event"] == "spam" and push["basis"] == "memories and preferences"
    assert push["seq"] < digest["seq"]  # a bad memory and a dislike against a good memory and a liking
    assert unknown == {**unknown, "memories": [], "preferences": [], "basis": "prior only", "seq": 5}
    assert "nothing I have done before" in unknown["think_aloud"]
    assert report["steps"] == 3 and report["hardest"] == ["s1"] and report["informed_steps"] == 2
    assert report["mean_seq"] == round(sum(t["seq"] for t in trace) / 3, 2)
    assert report["age"] == 35.7 and report["stage"] == "young adulthood" and report["epoch"] == "III"
    assert set(report["big5"]) == set("OCEAN")
    assert "not a validated model of a person" in report["simulator"]
    assert sim.simulate("persona_ops", "2026-01-01", app) == out


def test_simulate_checks_the_app(sim) -> None:
    for bad in ({"name": "x"}, {"steps": [{"id": "s1"}]}, {"steps": ["click"]}, "not an app"):
        with pytest.raises(ValueError):
            sim.simulate("persona_ops", "2026-01-01", bad)  # type: ignore[arg-type]
    empty = sim.simulate("persona_ops", "2026-01-01", {"name": "blank", "steps": []})["report"]
    assert empty["steps"] == 0 and empty["mean_seq"] is None and empty["hardest"] == []


def test_unknown_personas_and_unborn_dates_are_refused(sim) -> None:
    with pytest.raises(KeyError, match="known: persona_ops"):
        sim.predict("nobody", "2026-01-01", [PUSH])
    with pytest.raises(ValueError, match="not born yet"):
        sim.predict("persona_ops", "1980-01-01", [PUSH])


def test_personas_load_from_a_file(tmp_path, persona) -> None:
    path = tmp_path / "personas.json"
    save_personas([persona], path)
    from_file = PersonaSimulator(str(path))
    assert from_file.predict("persona_ops", "2026-01-01", [PUSH]) == PersonaSimulator({"persona_ops": persona}).predict(
        "persona_ops", "2026-01-01", [PUSH])
    with pytest.raises(FileNotFoundError):
        PersonaSimulator(str(tmp_path / "missing.json"))
    with pytest.raises(ValueError):
        PersonaSimulator({}, k=0)


def test_a_relative_persona_file_is_found_under_the_root_a_host_gives(tmp_path, ops_lead, monkeypatch) -> None:
    """Regression: a host started elsewhere passed "personas.json" and the file was looked for in its cwd."""
    save_personas(PersonaSimulator({"persona_ops": ops_lead}).personas, tmp_path / "personas.json")
    monkeypatch.chdir(tmp_path.parent)
    sim = PersonaSimulator("personas.json", root=tmp_path)
    assert list(sim.personas) == ["persona_ops"]
    with pytest.raises(FileNotFoundError):
        PersonaSimulator("personas.json")  # without a root: the current directory, which has no such file
