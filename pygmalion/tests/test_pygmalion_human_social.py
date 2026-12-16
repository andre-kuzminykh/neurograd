"""Human (look, voice, style) and Social (the people around) as of a date; real people and their consent."""
from __future__ import annotations

import json

import pytest

from pygmalion import Layer, Persona, Relation, load_personas, save_personas


# == Human =============================================================================================================

def test_the_look_is_the_layers_that_hold_at_the_date(rich) -> None:
    def texts(day, kind):
        return [x["text"] for x in rich.look(day)[kind]]

    assert texts("2014-01-01", "appearance") == ["Tall, short dark hair"]
    assert texts("2017-01-01", "appearance") == ["Tall, short dark hair", "Wears thin-rimmed glasses",
                                                 "Kept a short beard"]
    assert texts("2021-01-01", "appearance") == ["Tall, short dark hair", "Wears thin-rimmed glasses"]
    assert texts("2010-01-01", "style") == [] and texts("2013-01-01", "style") == ["Writes short messages in lists"]
    during = {x["layer"]: x for x in rich.look("2017-01-01")["appearance"]}["beard_phase"]
    assert "end" not in during and "until" not in during  # a layer's end is not revealed while it lasts
    assert rich.look("2021-01-01")["voice"][0]["assets"] == [{"uri": "assets/voice.wav", "sha256": "a" * 64}]


@pytest.mark.parametrize("data, message", [
    ({"id": "x", "kind": "smell", "text": "Smells of coffee"}, "kind is one of"),
    ({"id": "x", "kind": "voice", "text": "My voice is low"}, "third person"),
    ({"id": "x", "kind": "voice", "text": "Low", "assets": [{"media": "audio/wav"}]}, "an asset is"),
    ({"id": "x", "kind": "voice", "text": "Low", "assets": [{"uri": "a.wav", "sha256": "abc"}]}, "sha256"),
    ({"id": "x", "kind": "voice", "text": "Low", "assets": [{"uri": "a.wav", "bytes": "…"}]}, "unknown asset"),
    ({"id": "x", "kind": "voice", "text": "Low", "start": "2020-01-01", "end": "2019-01-01"}, "ends before"),
    ({"id": "x", "kind": "voice", "text": "Low", "colour": "red"}, "unknown field"),
])
def test_a_malformed_layer_is_refused(data, message) -> None:
    with pytest.raises(ValueError, match=message):
        Layer.from_dict(data)


# == Social ============================================================================================================

def test_the_circle_is_assembled_for_each_date(rich) -> None:
    assert [c["id"] for c in rich.circle("2013-06-01")] == ["sibling_1", "manager_1"]
    now = rich.circle("2026-12-01")
    assert [c["id"] for c in now] == ["sibling_1", "colleague_1"]  # the mentor comes later; the manager has gone
    sibling, colleague = now
    assert sibling["since"] == "1990-04-12" and sibling["interactions"] == 1
    assert sibling["last"] == {"event": "wedding", "when": "2024-08-10", "text": "Helped to organise the sibling's wedding"}
    assert colleague["last"]["event"] == "digest" and colleague["until"] is None and colleague["ongoing"] is True
    assert rich.circle("2025-01-01")[1]["last"] is None  # the digest had not happened yet
    ended = {c["id"]: c for c in rich.circle("2026-12-01", include_ended=True)}["manager_1"]
    assert ended["ongoing"] is False and ended["until"] == "2014-12-31" and ended["interactions"] == 1
    during = {c["id"]: c for c in rich.circle("2013-06-01")}["manager_1"]
    assert during["until"] is None  # an ongoing relation's end is not revealed


def test_equally_close_people_come_most_recently_met_first() -> None:
    p = Persona.from_dict({"id": "p", "born": "1990-01-01", "relations": [
        {"id": "a", "role": "friend", "closeness": 0.5}, {"id": "b", "role": "friend", "closeness": 0.5},
        {"id": "c", "role": "friend", "closeness": 0.5}],
        "events": [{"id": "e1", "at": "2020-01-01", "kind": "meet", "text": "Coffee", "people": ["a"]},
                   {"id": "e2", "at": "2021-01-01", "kind": "meet", "text": "A walk", "people": ["b"]}]})
    assert [c["id"] for c in p.circle("2022-01-01")] == ["b", "a", "c"]
    old = Persona.from_dict({"id": "p_old", "born": "1930-01-01", "relations": [
        {"id": "a", "role": "friend"}, {"id": "b", "role": "friend"}],
        "events": [{"id": "e1", "at": "1950-01-01", "kind": "meet", "text": "A dance", "people": ["a"]},
                   {"id": "e2", "at": "1960-01-01", "kind": "meet", "text": "A wedding", "people": ["b"]}]})
    assert [c["id"] for c in old.circle("1965-01-01")] == ["b", "a"]  # dates before 1970 sort as well


@pytest.mark.parametrize("data, message", [
    ({"id": "x", "role": ""}, "needs an id and a role"),
    ({"id": "x", "role": "friend", "closeness": 3}, "closeness"),
    ({"id": "x", "role": "my friend"}, "third person"),
    ({"id": "x", "role": "friend", "start": "2020-01-01", "end": "2010-01-01"}, "ends before"),
    ({"id": "x", "role": "friend", "name": "someone"}, "unknown field"),
])
def test_a_malformed_relation_is_refused(data, message) -> None:
    with pytest.raises(ValueError, match=message):
        Relation.from_dict(data)


# == real people, consent, the file ======================================================================================

CONSENT = {"by": "subject_17", "at": "2026-11-30", "scope": "product research inside the team"}


def test_a_persona_from_a_real_person_needs_consent_and_a_synthetic_one_none(ops_lead) -> None:
    with pytest.raises(ValueError, match="needs their consent"):
        Persona.from_dict({**ops_lead, "synthetic": False})
    with pytest.raises(ValueError, match="needs their consent"):
        Persona.from_dict({**ops_lead, "synthetic": False, "consent": {"by": "subject_17", "at": "2026-11-30"}})
    with pytest.raises(ValueError, match="needs no consent"):
        Persona.from_dict({**ops_lead, "consent": CONSENT})
    with pytest.raises(ValueError, match="true or false"):
        Persona.from_dict({**ops_lead, "synthetic": "no"})
    real = Persona.from_dict({**ops_lead, "synthetic": False, "consent": CONSENT})
    assert real.to_dict()["synthetic"] is False and real.to_dict()["consent"] == CONSENT


def test_the_whole_persona_round_trips_through_its_file(tmp_path, rich) -> None:
    path = tmp_path / "personas.json"
    save_personas([rich], path)
    data = json.loads(path.read_text(encoding="utf-8"))["personas"][0]
    assert {"human", "relations", "name"} <= set(data) and data["events"][1]["people"] == ["manager_1"]
    again = load_personas(path)["persona_rich"]
    assert again.to_dict() == rich.to_dict()
    assert again.look("2021-01-01") == rich.look("2021-01-01")
    assert again.circle("2026-12-01") == rich.circle("2026-12-01")
