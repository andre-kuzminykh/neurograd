"""Personas in time: age and stage, Big Five over age and events, recall as of a date, preferences, the file."""
from __future__ import annotations

import json

import pytest

import pygmalion.persona
from pygmalion import GENERIC_STAGES, Persona, load_personas, save_personas

FLAT = {"O": 0.5, "C": 0.5, "E": 0.5, "A": 0.5, "N": 0.5}


def bare(**fields) -> Persona:
    """A persona with a flat profile measured at 30 and no events, unless told otherwise."""
    return Persona.from_dict({"id": "p_bare", "born": "1990-04-12", "big5": dict(FLAT), **fields})


# == age and stage ================================================================================================

def test_age_is_exact_and_whole_on_the_birthday(persona) -> None:
    assert persona.age("2020-04-12") == 30.0
    assert persona.age("2020-04-11") == pytest.approx(29.997, abs=1e-3)
    assert persona.age("2020-10-12") == pytest.approx(30.5, abs=0.01)
    assert persona.age("2020-04-12T12:00:00Z") == pytest.approx(30.0014, abs=1e-4)
    leap = Persona(id="p_leap", born="2000-02-29")
    assert leap.age("2021-02-28") == 21.0 and leap.age("2024-02-29") == 24.0


def test_stage_is_ryzhovs_epoch_unless_the_persona_gives_its_own(persona) -> None:
    assert [persona.stage(d) for d in ("1991-01-01", "2000-01-01", "2005-01-01", "2010-01-01", "2035-01-01")] == [
        "childhood", "childhood", "youth", "youth", "adulthood"]
    custom = bare(periodization=[[20, "second"], [0, "first"]])
    assert custom.stage("2009-01-01") == "first" and custom.stage("2011-01-01") == "second"
    assert custom.epoch("2011-01-01")["number"] == "II"  # the epoch stays Ryzhov's whatever the stage names
    generic = bare(periodization=GENERIC_STAGES)
    assert generic.stage("1991-01-01") == "infancy" and generic.stage("2035-01-01") == "middle adulthood"


def test_the_periodization_names_its_source() -> None:
    doc = pygmalion.persona.__doc__ or ""
    assert "Ryzhov" in doc and "not encoded yet" not in doc
    assert "2012" in pygmalion.RYZHOV_2012 and "с. 5–24" in pygmalion.RYZHOV_2012


def test_a_moment_before_birth_is_refused(persona) -> None:
    with pytest.raises(ValueError, match="not born yet"):
        persona.age("1989-12-31")
    with pytest.raises(ValueError, match="not born yet"):
        persona.recall("1980-01-01", "anything")


# == Big Five over age and events ===================================================================================

def test_conscientiousness_rises_and_neuroticism_falls_most_between_20_and_40() -> None:
    p = bare()
    at = {age: p.big5(f"{1990 + age}-04-12") for age in (20, 40, 60)}
    assert at[40]["C"] > at[20]["C"] and at[40]["N"] < at[20]["N"]
    assert at[40]["C"] - at[20]["C"] > at[60]["C"] - at[40]["C"] > 0
    assert at[20]["N"] - at[40]["N"] > at[40]["N"] - at[60]["N"] > 0
    assert p.big5("2020-04-12") == FLAT  # the baseline describes the persona at 30


def test_agreeableness_rises_late_and_openness_rises_young_then_falls() -> None:
    p = bare(big5_age=40)
    a = {age: p.big5(f"{1990 + age}-04-12")["A"] for age in (20, 40, 50, 70)}
    assert a[70] - a[50] > 0.03 > a[40] - a[20]
    o = {age: p.big5(f"{1990 + age}-04-12")["O"] for age in (12, 24, 60, 80)}
    assert o[24] > o[12] and o[80] < o[60]
    e = {p.big5(f"{1990 + age}-04-12")["E"] for age in (15, 35, 75)}
    assert e == {0.5}  # extraversion's two facets are not combined: no drift


def test_traits_stay_within_the_scale() -> None:
    p = bare(big5={"O": 0.0, "C": 1.0, "E": 0.5, "A": 1.0, "N": 0.0})
    old = p.big5("2070-04-12")
    assert old["C"] == 1.0 and old["N"] == 0.0 and old["A"] == 1.0 and old["O"] == 0.0


def test_an_event_shift_applies_only_after_the_event_and_decays() -> None:
    event = {"id": "loss", "at": "2015-06-01", "kind": "life", "text": "a hard year", "big5": {"N": 0.2},
             "half_life_days": 365}
    with_event, without = bare(events=[event]), bare()

    def shift(day: str) -> float:
        return with_event.big5(day)["N"] - without.big5(day)["N"]

    assert shift("2015-05-31") == 0.0 and shift("2015-06-01") == 0.0  # not before, nor on the day itself
    assert shift("2015-06-02") == pytest.approx(0.2, abs=1e-3)
    assert shift("2016-05-31") == pytest.approx(0.1, abs=1e-3)  # one half-life (2016 is a leap year)
    assert shift("2017-05-31") == pytest.approx(0.05, abs=1e-3)
    lasting = bare(events=[{**event, "half_life_days": None}])
    assert lasting.big5("2030-01-01")["N"] - without.big5("2030-01-01")["N"] == pytest.approx(0.2, abs=1e-3)


def test_an_interval_holds_its_shift_while_it_lasts_then_fades() -> None:
    job = {"id": "night_shifts", "start": "2016-01-01", "end": "2018-01-01", "kind": "job", "text": "night shifts",
           "big5": {"C": -0.1}, "half_life_days": 180}
    p, base = bare(events=[job]), bare()
    assert p.big5("2017-12-31")["C"] - base.big5("2017-12-31")["C"] == pytest.approx(-0.1, abs=1e-3)
    assert p.big5("2018-06-30")["C"] - base.big5("2018-06-30")["C"] == pytest.approx(-0.05, abs=1e-3)


# == recall and preferences ==========================================================================================

def test_recall_never_returns_future_events(persona) -> None:
    query = "push notifications from an app"
    early = persona.recall("2015-01-01", query, k=10)
    assert {m["event"] for m in early} <= {"school", "first_job"}
    assert "spam" not in {m["event"] for m in persona.recall("2019-03-10", query, k=10)}  # not on the day itself
    assert "spam" in {m["event"] for m in persona.recall("2019-03-11", query, k=10)}
    for day in ("2015-01-01", "2020-06-01", "2026-12-01"):
        assert all(m["when"] < day for m in persona.recall(day, "", k=10))
    assert "quiet_app" not in {m["event"] for m in persona.recall("2026-04-30", query, k=10)}


def test_recall_is_bounded_and_ranked_by_relevance_recency_and_salience(persona) -> None:
    free = persona.recall("2026-12-01", "", k=3)
    assert len(free) == 3 and free == sorted(free, key=lambda m: -m["score"])  # unasked: the recent and salient
    assert persona.recall("2026-12-01", "", k=0) == []
    ranked = persona.recall("2026-12-01", "push notifications app", k=5)
    assert [m["event"] for m in ranked[:2]] == ["spam", "quiet_app"]  # the vivid one first, though seven years older
    assert [m["event"] for m in free[:2]] == ["digest", "quiet_app"]  # unasked, the recent come to mind
    # asked: recency counts half
    assert ranked == sorted(ranked, key=lambda m: -m["score"])
    assert all(m["score"] == pytest.approx(m["relevance"] * m["salience"] * (0.5 + 0.5 * m["recency"]), abs=2e-4)
               for m in ranked)
    assert all(m["score"] == pytest.approx(m["recency"] * m["salience"], abs=2e-4) for m in free)  # unasked: in full
    # nothing shares a word with the query: nothing comes back, however salient
    assert persona.recall("2026-12-01", "quantum chromodynamics", k=5) == []


def test_an_interval_still_going_on_does_not_reveal_its_end(persona) -> None:
    during = {m["event"]: m for m in persona.recall("2022-01-01", "cycled to the warehouse", k=5)}["river_town"]
    assert during["ongoing"] is True and during["until"] is None and during["recency"] == 1.0
    after = {m["event"]: m for m in persona.recall("2025-01-01", "cycled to the warehouse", k=5)}["river_town"]
    assert after["ongoing"] is False and after["until"] == "2024-06-30"


def test_a_later_preference_supersedes_an_earlier_one(persona) -> None:
    assert persona.preferences("2019-01-01") == {}
    mid = persona.preferences("2026-01-01")
    assert mid["push notifications"]["value"] == "dislikes" and mid["push notifications"]["since"] == "2019-03-10"
    assert mid["email digest"]["value"] == "likes"
    late = persona.preferences("2026-12-01")["push notifications"]
    assert late == {"topic": "push notifications", "value": "likes", "since": "2026-05-01", "event": "quiet_app"}


# == the file format ===================================================================================================

def test_personas_round_trip_through_their_file(tmp_path, persona) -> None:
    path = tmp_path / "personas.json"
    save_personas({persona.id: persona}, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "pygmalion.personas/1" and data["personas"][0]["id"] == "persona_ops"
    again = load_personas(path)["persona_ops"]
    assert again.to_dict() == persona.to_dict()
    assert again.recall("2026-12-01", "email digest") == persona.recall("2026-12-01", "email digest")
    assert set(load_personas({"x": {"born": "2001-01-01"}})) == {"x"}
    with pytest.raises(ValueError, match="format"):
        load_personas({"format": "pygmalion.personas/9", "personas": []})


def test_a_file_of_the_first_release_keeps_its_generic_stages(ops_lead) -> None:
    old = load_personas({"format": "pygmalion.personas/0", "personas": [ops_lead]})["persona_ops"]
    assert old.stage("2005-01-01") == "adolescence" and old.periodization == GENERIC_STAGES
    assert old.to_dict()["periodization"][0] == [0.0, "infancy"]  # written out, so the meaning survives /1
    new = load_personas({"format": "pygmalion.personas/1", "personas": [ops_lead]})["persona_ops"]
    assert new.stage("2005-01-01") == "youth" and "periodization" not in new.to_dict()


@pytest.mark.parametrize("change, message", [
    ({"start": "2019-01-01"}, "either 'at', or 'start'"),
    ({"at": None, "start": "2019-01-01", "end": "2018-01-01"}, "ends before it starts"),
    ({"big5": {"X": 0.1}}, "not a Big Five trait"),
    ({"salience": 2}, "salience"),
    ({"preferences": [{"value": "likes"}]}, "a preference is"),
    ({"mood": "grim"}, "unknown field"),
    ({"at": "last spring"}, "not an ISO date"),
])
def test_a_malformed_event_is_refused(ops_lead, change, message) -> None:
    ops_lead["events"][2].update(change)
    with pytest.raises(ValueError, match=message):
        Persona.from_dict(ops_lead)


def test_a_malformed_persona_is_refused(ops_lead) -> None:
    with pytest.raises(ValueError, match="big5 needs"):
        Persona.from_dict({**ops_lead, "big5": {"O": 0.5}})
    with pytest.raises(ValueError, match="repeat"):
        Persona.from_dict({**ops_lead, "events": ops_lead["events"][:2] * 2})
    with pytest.raises(ValueError, match="unknown field"):
        Persona.from_dict({**ops_lead, "nickname": "someone"})
