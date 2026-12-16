"""The memory of an assistant: the pyramid of periods, summaries consolidated and reflected on, an assistant and its
users as personas, relations that change, a context for one conversation with nothing from anyone else, forgetting."""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta

import pytest

from pygmalion import (Event, Extractive, Layer, Memory, ModelSummarizer, Persona, Relation, Summaries, Summary,
                       consolidate, persona_time_prompt, pyramid, reflect)
from pygmalion.periods import chain
from pygmalion.summaries import in_force, request_for

CONSENT = {"by": "u_17", "at": "2026-02-01", "scope": "assistant memory"}


def _memory() -> Memory:
    m = Memory()
    m.add(Persona(id="asst", name="Aide", kind="assistant", born="2026-01-15", traits="Patient, precise, brief.",
                  periodization=((0.0, "pilot"), (0.5, "general availability")),
                  human=[Layer(id="avatar", kind="appearance", text="A round blue avatar")]))
    m.add(Persona(id="u_17", born="1990-04-12", synthetic=False, consent=CONSENT, traits="An operations lead."))
    m.add(Persona(id="u_42", born="1985-07-01", synthetic=False, consent={**CONSENT, "by": "u_42"}))
    m.meet("asst", "u_17", at="2026-02-01", role_a="user", role_b="assistant", closeness_a=0.3, closeness_b=0.2)
    m.meet("asst", "u_42", at="2026-03-01", role_a="user", role_b="assistant")
    m.record("asst", {"id": "release", "kind": "release", "text": "Got a new memory module from the developers",
                      "at": "2026-06-01", "salience": 0.7})
    m.interact("asst", "u_17", at="2026-02-03T10:00", kind="chat", interaction="digest",
               text_a="Helped u_17 plan a weekly email digest for the team",
               text_b="Asked the assistant to plan a weekly email digest", salience=0.6, valence_a=0.5)
    m.interact("asst", "u_17", at="2026-12-16T09:30", kind="chat", interaction="report",
               text_a="Drafted the quarterly report outline with u_17",
               text_b="Drafted a quarterly report outline with the assistant")
    m.interact("asst", "u_42", at="2026-03-05", kind="chat", interaction="settlement",
               text_a="Explained a property settlement to u_42", text_b="Asked about a property settlement",
               salience=0.9)
    m.record("u_17", {"id": "promo", "kind": "job", "text": "Was promoted to head of operations",
                      "at": "2026-09-01", "salience": 0.9, "source": "u_17"})
    m.change("asst", "u_17", at="2026-10-01", closeness=0.7, role="regular user", note="Talks to it daily")
    return m


# == the pyramid =======================================================================================================

def test_the_pyramid_cuts_the_whole_life_without_gaps_or_overlaps() -> None:
    rng = random.Random(7)
    for _ in range(400):
        born = datetime(rng.randint(1930, 2020), rng.randint(1, 12), rng.randint(1, 28))
        kind = rng.choice(["human", "assistant"])
        p = Persona(id="p", born=born.date().isoformat(), kind=kind)
        moment = born + timedelta(days=rng.randint(0, 33000), hours=rng.randint(0, 23))
        pyr = pyramid(p, moment)
        cuts = [*pyr.parts, pyr.today]
        assert cuts[0].start == p.birth and cuts[-1].end == moment
        assert kind == "assistant" or len(pyr.parts) <= 40  # the past costs at most forty summaries
        assert all(a.end == b.start and a.start < a.end for a, b in zip(cuts, cuts[1:]))
        assert [c.level for c in pyr.parts] == sorted((c.level for c in pyr.parts),
                                                      key=["era", "year", "month", "week", "day"].index)
        for c in pyr.parts:  # the same period in the pyramid of every later moment: its key is stable
            assert {q.level: q for q in chain(p, c.start)}[c.level] == c


def test_yesterday_is_a_day_last_week_a_week_and_so_on_up() -> None:
    p = Persona(id="p", born="1990-04-12")
    pyr = pyramid(p, "2026-12-16T12:00")  # a Wednesday
    labels = [(c.level, c.label) for c in pyr.parts]
    assert labels[:2] == [("era", "I"), ("era", "II")]
    assert ("year", "2015") in labels and ("year", "2025") in labels and ("year", "2026") not in labels
    assert labels[-4:] == [("week", "2026-W49"), ("week", "2026-W50"), ("day", "2026-12-14"), ("day", "2026-12-15")]
    assert pyr.parts[2].start == datetime(2015, 4, 12)  # the first year of epoch III starts with the epoch
    week_49 = next(c for c in pyr.parts if c.label == "2026-W49")
    assert week_49.start == datetime(2026, 12, 1)  # the week is cut at the first of the month
    assert pyr.today.start == datetime(2026, 12, 16) and pyr.today.end == datetime(2026, 12, 16, 12)


def test_an_assistant_without_stages_has_years_under_its_life() -> None:
    a = Persona(id="a", born="2024-05-20", kind="assistant")
    levels = [c.level for c in pyramid(a, "2026-02-10").parts]
    assert levels[:2] == ["year", "year"] and "era" not in levels


# == summaries =========================================================================================================

def _person() -> Persona:
    return Persona(id="p", name="Ops lead", born="1990-04-12", events=[
        Event(id="job", kind="job", text="Started at a logistics firm", at="2015-06-01", salience=0.6),
        Event(id="loss", kind="family", text="Lost a grandparent", at="2015-09-01", salience=0.7, valence=-0.8),
        Event(id="move", kind="move", text="Moved to the river district", at="2015-11-20", salience=0.4),
        Event(id="lead", kind="job", text="Became team lead at the logistics firm", at="2019-03-01", salience=0.8),
    ])


def test_a_summary_keeps_the_peak_the_most_intense_moment_and_the_end() -> None:
    store = Summaries()
    written = consolidate(_person(), store, "2016-01-01")
    year = next(s for s in written if s.level == "year")
    assert year.text == ("3 record(s). Peak: Lost a grandparent (2015-09-01); ended with: Moved to the river district "
                         "(2015-11-20).")
    assert year.written == "2016-01-01" and year.covers == ["job", "loss", "move"] and year.highlights == []
    assert {s.level for s in written} == {"day", "week", "month", "year"}  # epoch III is not over
    assert consolidate(_person(), store, "2016-01-01") == []  # what is written stays written


def test_reflection_changes_the_view_of_the_past_only_from_its_moment() -> None:
    p, store = _person(), Summaries()
    consolidate(p, store, "2020-01-01")
    year = next(c for c in pyramid(p, "2020-01-01").parts if c.label == "2015")
    later = reflect(p, store, "2020-01-01", period=year)
    assert later.reflection and later.written == "2020-01-01" and "lead" in later.covers
    assert later.text.endswith("; it led on to: Became team lead at the logistics firm (2019-03-01).")
    assert "In hindsight, Started at a logistics firm" in later.text  # what came of it outweighs the rest now
    assert in_force(p, store, year, datetime(2019, 12, 31)).text.startswith("3 record(s). Peak: Lost a grandparent")
    assert in_force(p, store, year, datetime(2020, 1, 1)) is later
    assert len(store.versions("p", "all", year.key)) == 2  # the earlier view is kept
    with pytest.raises(ValueError, match="has not closed"):
        reflect(p, store, "2015-12-01", period=year)
    text = persona_time_prompt(p, "2020-06-01", summaries=store)["text"]
    assert "- 2015: 3 record(s). In hindsight, Started at a logistics firm" in text
    assert "[looking back from 2020-01-01]" in text


def test_a_model_summarizer_sees_nothing_after_its_moment_and_writes_in_the_third_person() -> None:
    p = _person()
    year = next(c for c in pyramid(p, "2016-01-01").parts if c.label == "2015")
    prompts: list[str] = []

    def complete(prompt: str) -> str:
        prompts.append(prompt)
        return "  A year of change: a new job, a loss in the family and a move to the river district.  "

    store = Summaries()
    s = reflect(p, store, "2016-01-01", period=year, summarizer=ModelSummarizer(complete, name="local"))
    assert s.by == "local" and s.text == "A year of change: a new job, a loss in the family and a move to the river district."
    assert "Lost a grandparent" in prompts[0] and "Became team lead" not in prompts[0]
    assert "Write as of 2016-01-01" in prompts[0] and "never \"I\" or \"we\"" in prompts[0]
    for answer, message in (("I had a hard year.", "first person"), ("   ", "empty")):
        with pytest.raises(ValueError, match=message):
            reflect(p, Summaries(), "2016-01-01", period=year, summarizer=ModelSummarizer(lambda _: answer))
    request, _, _ = request_for(p, "all", year, datetime(2016, 1, 1), lang="ru")
    assert ModelSummarizer(lambda _: "").prompt(request).startswith("Напишите одну запись биографии Ops lead")


def test_a_highlight_survives_a_summary_that_leaves_it_out() -> None:
    p = Persona(id="p", born="1990-04-12", events=[
        Event(id="wedding", kind="family", text="Married at the lake house", at="2020-08-08", salience=0.95),
        Event(id="gym", kind="habit", text="Joined a gym", at="2020-08-01", salience=0.3)])
    store = Summaries()
    consolidate(p, store, "2021-01-01", summarizer=ModelSummarizer(lambda _: "A summer of new habits.", name="m"))
    text = persona_time_prompt(p, "2021-02-01", summaries=store)["text"]
    assert "## Defining moments\n- 2020-08-08 · family: Married at the lake house" in text
    assert "  - 2020-08-08 · family: Married at the lake house" not in text  # not again under the year
    # beyond the defining moments a highlight is shown under its period's summary, as before
    text = persona_time_prompt(p, "2021-02-01", summaries=store, k_defining=0)["text"]
    assert "## Defining moments" not in text
    assert "- 2020: A summer of new habits.\n  - 2020-08-08 · family: Married at the lake house" in text


def test_a_timeline_of_another_scope_is_refused() -> None:
    from pygmalion.summaries import Timeline
    m = _memory()
    asst = m.persona("asst")
    period = pyramid(asst, "2026-12-16").life
    with pytest.raises(ValueError, match="another persona or scope"):
        request_for(asst, "self", period, datetime(2026, 12, 16), timeline=Timeline(asst, "with:u_17"))
    request, covers, _ = request_for(asst, "self", period, datetime(2026, 12, 16), timeline=Timeline(asst, "self"))
    assert covers == ["release"] and request.total == 1


def test_a_malformed_summary_is_refused() -> None:
    base = dict(persona="p", scope="all", level="year", label="2015", start="2015-01-01", end="2016-01-01",
                written="2016-01-01", text="A quiet year.")
    Summary(**base)
    for change, message in (({"written": "2015-12-31"}, "before the period ended"), ({"text": "My year."}, "third"),
                            ({"level": "decade"}, "level"), ({"covers": ["a"], "highlights": ["b"]}, "highlight")):
        with pytest.raises(ValueError, match=message):
            Summary(**{**base, **change})
    store = Summaries([Summary(**base)])
    with pytest.raises(ValueError, match="already written"):
        store.add(Summary(**base))


# == the assistant, relations, scopes ==================================================================================

def test_an_assistant_is_not_a_person() -> None:
    a = Persona(id="a", kind="assistant", born="2026-01-15", baseline={"O": 0.6, "C": 0.9, "E": 0.4, "A": 0.8, "N": 0.1})
    assert a.epoch("2030-01-01") is None and a.stage("2030-01-01") == "in service"
    assert a.big5("2060-01-01") == {"O": 0.6, "C": 0.9, "E": 0.4, "A": 0.8, "N": 0.1}  # no age drift
    text = persona_time_prompt(a, "2026-12-16", mode="embody")["text"]
    assert "An AI assistant, not a person." in text and "Started 2026-01-15; 0.9 years in service" in text
    assert "Epoch" not in text and "Speak as this assistant" in text
    for bad, message in (({"synthetic": False, "consent": CONSENT}, "not a person"), ({"epochs": {"III": 27}}, "Ryzhov"),
                         ({"kind": "robot"}, "kind")):
        with pytest.raises(ValueError, match=message):
            Persona(**{"id": "a", "kind": "assistant", "born": "2026-01-15", **bad})
    with pytest.raises(ValueError, match="no Ryzhov epochs"):
        a.recall("2027-01-01", epochs=["I"])


def test_a_relation_changes_and_nothing_later_is_revealed() -> None:
    r = Relation(id="u", role="user", start="2026-02-01", closeness=0.3, history=[
        {"at": "2026-05-01", "closeness": 0.5}, {"at": "2026-10-01", "role": "regular user", "note": "Daily now"}])
    assert (r.closeness_at(datetime(2026, 4, 1)), r.role_at(datetime(2026, 4, 1))) == (0.3, "user")
    assert (r.closeness_at(datetime(2026, 11, 1)), r.role_at(datetime(2026, 11, 1))) == (0.5, "regular user")
    assert r.changes_before(datetime(2026, 6, 1)) == [{"at": "2026-05-01", "closeness": 0.5}]
    for history, message in (([{"at": "2026-01-01", "closeness": 0.5}], "outside"),
                             ([{"at": "2026-05-01", "closeness": 0.5}, {"at": "2026-04-01", "role": "x"}], "oldest first"),
                             ([{"at": "2026-05-01"}], "neither"), ([{"at": "2026-05-01", "closeness": 2}], "closeness"),
                             ([{"at": "2026-05-01", "role": "my friend"}], "third person"),
                             ([{"at": "2026-05-01", "role": "x", "mood": "ok"}], "unknown")):
        with pytest.raises(ValueError, match=message):
            Relation(id="u", role="user", start="2026-02-01", history=history)


def test_links_between_personas_are_checked() -> None:
    with pytest.raises(ValueError, match="itself"):
        Persona(id="a", born="2000-01-01", relations=[Relation(id="x", role="self", persona="a")])
    with pytest.raises(ValueError, match="same persona"):
        Persona(id="a", born="2000-01-01", relations=[Relation(id="x", role="r", persona="b"),
                                                      Relation(id="y", role="r", persona="b")])
    with pytest.raises(ValueError, match="not in this memory"):
        Memory([Persona(id="a", born="2000-01-01", relations=[Relation(id="b", role="r", persona="b")])])


def test_a_scope_shows_only_what_was_shared_in_it() -> None:
    m = _memory()
    asst = m.persona("asst")
    assert [e.id for e in asst.view("self").events] == ["release"]
    assert [e.id for e in asst.view("with:u_17").events] == ["digest", "report"]
    assert [e.id for e in asst.view("self+u_42").events] == ["release", "settlement"]
    assert [r.id for r in asst.view("self").relations] == []
    group = Event(id="group", kind="chat", text="Answered u_17 and u_42 together", at="2026-07-01",
                  people=["u_17", "u_42"])
    both = Persona(**{**{k: getattr(asst, k) for k in ("id", "name", "kind", "born", "traits", "periodization",
                                                       "human", "relations")}, "events": asst.events + [group]})
    assert "group" not in [e.id for e in both.view("with:u_17").events]  # a group is nobody's alone
    assert both.scope_key("self") == "self" and m.persona("u_17").scope_key("self+asst") == "all"
    with pytest.raises(ValueError, match="no relation links"):
        asst.view("with:u_99")
    with pytest.raises(ValueError, match="a scope is"):
        asst.view("everyone")


# == the memory ========================================================================================================

def test_the_context_of_a_conversation_holds_nothing_from_another_user() -> None:
    m = _memory()
    m.consolidate("2026-12-16")
    ctx = m.context("asst", "u_17", "2026-12-16T12:00")
    text = ctx["text"]
    assert text.startswith("# Context: Aide speaking with u_17, as of 2026-12-16T12:00")
    assert "## Persona-time prompt: Aide" in text and "## Persona-time prompt: u_17" in text
    assert "Speak as this assistant" in text and "Reason about this person in the third person" in text
    assert "- asst → u_17: regular user, since 2026-02-01, closeness 0.70" in text
    assert "  - 2026-10-01: closeness 0.7, role regular user — Talks to it daily" in text
    assert "- u_17 → asst: assistant, since 2026-02-01, closeness 0.20" in text
    assert "## Together today (2026-12-16)\n- 2026-12-16T09:30 · chat: Drafted the quarterly report outline" in text
    assert "u_42" not in text and "settlement" not in text
    assert "u_42" not in json.dumps(ctx["used"]) and "settlement" not in json.dumps(ctx["used"])
    assert not ctx["over_budget"] and ctx["chars"] == len(text) <= 9000
    small = m.context("asst", "u_17", "2026-12-16T12:00", max_chars=1200)
    assert small["over_budget"] and "## The relationship" in small["text"] and "Drafted the quarterly" in small["text"]
    before = m.context("asst", "u_17", "2026-09-01")["text"]
    assert "- asst → u_17: user, since 2026-02-01, closeness 0.30" in before and "regular" not in before
    with pytest.raises(ValueError, match="have not met"):
        Memory([Persona(id="a", born="2000-01-01"), Persona(id="b", born="2000-01-01")]).context("a", "b", "2020-01-01")


def test_an_interaction_is_kept_on_both_sides_under_one_id() -> None:
    m = _memory()
    assert m.persona("asst").events[1].interaction == m.persona("u_17").events[0].interaction == "digest"
    assert m.relationship("asst", "u_17", "2026-12-16T12:00")["together"] == 2
    assert m.relationship("asst", "u_17", "2026-02-02")["together"] == 0
    with pytest.raises(ValueError, match="already recorded"):
        m.interact("asst", "u_17", at="2026-04-01", kind="chat", text_a="a", text_b="b", interaction="digest")
    with pytest.raises(ValueError, match="not met"):
        Memory([Persona(id="a", born="2000-01-01"), Persona(id="b", born="2000-01-01")]).interact(
            "a", "b", at="2020-01-01", kind="chat", text_a="a", text_b="b")
    n = len(m.persona("u_17").events)
    with pytest.raises(ValueError, match="third person"):
        m.interact("asst", "u_17", at="2026-04-01", kind="chat", text_a="Helped", text_b="I asked")
    assert len(m.persona("u_17").events) == n and len(m.persona("asst").events) == 4  # nothing half-written


def test_an_interaction_refused_on_one_side_leaves_no_trace() -> None:
    """Regression: an interaction refused on the second side was undone there but stayed in the index of ids."""
    m = _memory()
    with pytest.raises(ValueError, match="event ids repeat"):
        m.interact("asst", "u_17", at="2026-11-01", kind="chat", text_a="Checked a draft", text_b="Sent a draft",
                   interaction="promo")  # u_17 already has a record "promo"
    assert all(e.id != "promo" for e in m.persona("asst").events)
    a, b = m.interact("asst", "u_42", at="2026-11-02", kind="chat", text_a="Checked a draft", text_b="Sent a draft",
                      interaction="promo")
    assert a.interaction == b.interaction == "promo"


def test_forgetting_a_user_removes_everything_about_them() -> None:
    m = _memory()
    m.consolidate("2026-12-16")
    gone = m.forget("u_42")
    assert gone["personas"] == 1 and gone["relations"] == 1 and gone["events"] == 2 and gone["summaries"] > 0
    assert "u_42" not in m.personas and "settlement" not in json.dumps(m.to_dict())
    assert "u_42" not in json.dumps(m.to_dict())
    m.context("asst", "u_17", "2026-12-16T12:00")  # the rest still holds together


def test_forgetting_a_conversation_removes_both_sides_and_what_was_written_from_it() -> None:
    m = _memory()
    m.consolidate("2026-12-16")
    assert any("digest" in s.covers for s in m.summaries)
    gone = m.forget_events("u_17", ["digest"])
    assert gone["events"] == 2 and gone["summaries"] > 0
    assert not any("digest" in s.covers for s in m.summaries)
    assert "weekly email digest" not in json.dumps(m.to_dict())
    with pytest.raises(KeyError, match="no record"):
        m.forget_events("u_17", ["nothing"])


def test_a_memory_round_trips_through_its_file(tmp_path) -> None:
    m = _memory()
    m.consolidate("2026-12-16")
    m.reflect("asst", "2026-12-16", scope="with:u_17")
    m.save(tmp_path / "memory.json")
    again = Memory.load(tmp_path / "memory.json")
    assert again.to_dict() == m.to_dict()
    assert again.context("asst", "u_17", "2026-12-16T12:00")["sha256"] == m.context("asst", "u_17",
                                                                                    "2026-12-16T12:00")["sha256"]
    with pytest.raises(ValueError, match="not a memory file"):
        Memory.from_dict({"format": "pygmalion.personas/1", "personas": []})


def test_consolidation_keeps_each_scope_apart() -> None:
    m = _memory()
    written = m.consolidate("2026-12-16")
    assert m.scopes("asst") == ["self", "with:u_17", "with:u_42"] and m.scopes("u_17") == ["self", "with:asst", "all"]
    for s in written:
        if s.persona == "asst" and s.scope == "with:u_17":
            assert not set(s.covers) & {"settlement", "release"}
        if s.persona == "asst" and s.scope == "self":
            assert set(s.covers) <= {"release"}
    assert m.consolidate("2026-12-16") == []


def test_the_pyramid_of_a_persona_names_the_summary_in_force_for_each_period() -> None:
    m = _memory()
    m.consolidate("2026-12-16")
    rows = m.pyramid("u_17", "2026-12-16T12:00", scope="self+asst")
    assert rows[0]["level"] == "life" and rows[-1]["level"] == "today" and rows[-1]["events"] == ["report"]
    month = next(r for r in rows if r["label"] == "2026-09")
    assert month["summary"]["text"] == "1 record(s). Peak: Was promoted to head of operations (2026-09-01)."
    assert month["summary"]["written"] == "2026-10-01"


# == what stays current, and what a life is told by ====================================================================

def _moves() -> Persona:
    """A synthetic life with changes of state written as facts, and talk in between."""
    events = [Event(id="lisbon", kind="move", text="Moved to Lisbon for a job at a water utility", at="2010-03-01",
                    facts=[{"topic": "city", "value": "Lisbon"}, {"topic": "work", "value": "analyst"}]),
              Event(id="car", kind="buy", text="Bought a small car", at="2011-06-01",
                    facts=[{"topic": "car", "value": "a small hatchback"}]),
              Event(id="oslo", kind="move", text="Moved to Oslo", at="2016-03-01",
                    facts=[{"topic": "City", "value": "Oslo"}]),
              Event(id="sold", kind="sell", text="Sold the car before the move", at="2016-02-01",
                    facts=[{"topic": "car", "value": None}])]
    events += [Event(id=f"t{i}", kind="chat", text=f"Talked about the weather ({i})", at=f"20{17 + i // 12}-"
                     f"{1 + i % 12:02d}-10") for i in range(60)]
    return Persona(id="p", born="1985-05-05", events=events)


def test_a_fact_holds_until_another_on_its_topic_replaces_it() -> None:
    p = _moves()
    assert {k: v["value"] for k, v in p.facts("2012-01-01").items()} == {
        "city": "Lisbon", "work": "analyst", "car": "a small hatchback"}
    later = p.facts("2022-01-01")
    assert {k: v["value"] for k, v in later.items()} == {"work": "analyst", "city": "Oslo"}  # the car is gone
    assert later["city"] == {"topic": "City", "value": "Oslo", "since": "2016-03-01", "event": "oslo"}
    text = persona_time_prompt(p, "2022-01-01")["text"]
    assert "## Current facts\n- work: analyst (since 2010-03-01)\n- City: Oslo (since 2016-03-01)" in text
    assert "Lisbon (since" not in text and "hatchback" not in text
    ru = persona_time_prompt(p, "2022-01-01", lang="ru")["text"]
    assert "## Как обстоят дела\n- work: analyst (с 2010-03-01)" in ru
    assert Persona.from_dict(p.to_dict()).facts("2022-01-01") == later  # kept in the file
    # a fact can be searched for by its topic and value
    found = persona_time_prompt(p, "2022-01-01", query="which city")["text"].split("## Bearing on:")[1]
    assert "Moved to Oslo" in found


def test_a_fact_is_a_topic_and_a_value() -> None:
    for facts, match in (([{"topic": "city"}], "a fact is"), ([{"topic": " ", "value": "x"}], "a fact is"),
                         ([{"topic": "city", "value": " "}], "a fact is"),
                         ([{"topic": "city", "value": "a", "since": "x"}], "a fact is"),
                         ([{"topic": "city", "value": "a"}, {"topic": "City", "value": "b"}], "repeats")):
        with pytest.raises(ValueError, match=match):
            Event(id="x", kind="move", text="Moved", at="2020-01-01", facts=facts)


def test_an_interaction_keeps_what_each_side_said_of_itself() -> None:
    m = _memory()
    m.interact("asst", "u_17", at="2026-12-10T10:00", kind="chat", text_a="Heard that u_17 moved to Porto",
               text_b="Told the assistant about the move to Porto", facts_b=[{"topic": "city", "value": "Porto"}],
               preferences_b=[{"topic": "reminders", "value": "in the evening"}])
    assert m.persona("u_17").facts("2026-12-11")["city"]["value"] == "Porto"
    assert m.persona("u_17").preferences("2026-12-11")["reminders"]["value"] == "in the evening"
    assert m.persona("asst").facts("2026-12-11") == {}  # the user's facts are not the assistant's own
    ctx = m.context("asst", "u_17", "2027-12-16T12:00")
    assert "- city: Porto (since 2026-12-10" in ctx["listener_prompt"]["text"]
    assert "## Current facts" not in ctx["speaker_prompt"]["text"]


def test_the_defining_moments_are_the_most_salient_of_a_long_life() -> None:
    events = [Event(id=f"h{i}", kind="life", text=f"Turning point number {i}", at=f"{2000 + i}-06-01",
                    salience=0.8 + 0.01 * (i % 3)) for i in range(14)]
    events += [Event(id=f"d{i}", kind="chat", text=f"An ordinary day ({i})", at=f"{2000 + i // 3}-0{1 + i % 3}-02",
                     salience=0.3) for i in range(40)]
    events.append(Event(id="today", kind="life", text="Something big this morning", at="2030-01-01T08:00",
                        salience=1.0))
    p = Persona(id="p", born="1980-01-01", events=events)
    out = persona_time_prompt(p, "2030-01-01T12:00", max_chars=20000)
    section = out["text"].split("## Defining moments\n")[1].split("\n## ")[0].splitlines()
    # ten of the fourteen: the four of 0.82, the five of 0.81, and of those of 0.80 the latest; shown oldest
    # first; today's record is in today's section, not here
    chosen = [i for i in range(14) if i % 3 == 2] + [i for i in range(14) if i % 3 == 1] + [12]
    assert [line.split(" · ")[0] for line in section] == [f"- {2000 + i}-06-01" for i in sorted(chosen)]
    assert "Something big this morning" not in "\n".join(section) and "Something big this morning" in out["text"]
    # under a tight budget they go before the answers to a question
    tight = persona_time_prompt(p, "2030-01-01T12:00", query="turning point number 13", max_chars=1200)
    assert "Turning point number 13" in tight["text"].split("## Bearing on:")[1]
    with pytest.raises(ValueError, match="must not be negative"):
        persona_time_prompt(p, "2030-01-01", k_defining=-1)


def test_a_context_keeps_to_its_budget_and_passes_on_what_a_part_leaves() -> None:
    """Regression: a context ran over its budget when its parts filled their shares (2,503 characters of 2,500): the
    title, the blank lines between the parts and the headings put a level down were not counted."""
    busy = _memory()  # an assistant whose own records, and its records with the user, fill every share
    for i in range(120):
        day = f"2026-{3 + i // 30:02d}-{1 + i % 28:02d}"
        busy.record("asst", {"kind": "release", "text": f"Shipped improvement {i} to the routing of requests",
                             "at": f"{day}T0{i % 9}:00", "salience": 0.85})
        busy.interact("asst", "u_17", at=f"{day}T1{i % 9}:30", kind="chat", text_a=f"Helped u_17 with part {i} of "
                      f"the audit", text_b=f"Did part {i} of the audit", salience=0.85)
    busy.consolidate("2026-12-01")
    for budget in (2500, 4000, 6000, 9000, 14000):
        for query in ("", "audit"):
            ctx = busy.context("asst", "u_17", "2026-12-16T12:00", query=query, max_chars=budget)
            assert ctx["chars"] <= budget and not ctx["over_budget"], (budget, query, ctx["chars"])
    # an assistant with a short prompt of its own: the user's gets what it leaves, beyond its own 35%
    m = _memory()
    for i in range(120):
        m.interact("asst", "u_17", at=f"2026-{3 + i // 30:02d}-{1 + i % 28:02d}T1{i % 9}:00", kind="chat",
                   text_a=f"Helped u_17 with step {i} of the warehouse migration plan",
                   text_b=f"Worked through step {i} of the warehouse migration plan with the assistant",
                   salience=0.8 if i % 15 == 0 else 0.3)
    m.consolidate("2026-12-01")
    ctx = m.context("asst", "u_17", "2026-12-16T12:00", max_chars=9000)
    assert ctx["chars"] <= 9000
    assert ctx["speaker_prompt"]["chars"] < 0.4 * 9000 and ctx["listener_prompt"]["chars"] > 0.35 * 9000
