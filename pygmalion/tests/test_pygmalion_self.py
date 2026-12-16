"""Self: records in the third person with their sources, memories cut by epochs, a pluggable embedder."""
from __future__ import annotations

import pytest

from pygmalion import Event, Persona, Selfhood
from pygmalion._text import first_person


# == the third person ==================================================================================================

def test_first_person_words_are_found_in_both_languages() -> None:
    assert first_person("I moved; my team liked it") == ["I", "my"]
    assert first_person("Мне понравилось, и мы остались") == ["Мне", "мы"]
    assert first_person("Moved to the US with them") == []  # the country is not a pronoun
    assert first_person("Переехала в Казань; ей там понравилось") == []


def test_numerals_acronyms_and_initials_are_not_taken_for_the_first_person() -> None:
    """Regression: "Петру I", "World War I", "ME Corp" and "Я. Иванов" were refused as first-person records."""
    for text in ("Он посетил памятник Петру I", "Занял I место на олимпиаде", "Read a book about World War I",
                 "Finished Part I of the course", "The poster showed Elizabeth I, then Victoria",
                 "Works at ME Corp", "Launched the MY-2020 programme", "Его наставник — Я. Иванов"):
        assert first_person(text) == [], text
    for text in ("In Berlin I met her", "In part I explained the reasons", "Then came Anna and I.",
                 "Я переехал", "Он и я.", "Peter I founded the city"):  # the last: a word check, not a parser
        assert first_person(text), text


def test_a_record_in_the_first_person_is_refused_and_the_quote_keeps_their_words() -> None:
    with pytest.raises(ValueError, match="third person.*'quote'"):
        Event(id="e1", kind="work", at="2020-01-01", text="I moved the team to a digest")
    with pytest.raises(ValueError, match="third person"):
        Event(id="e2", kind="работа", at="2020-01-01", text="Мы перешли на дайджест")
    e = Event(id="e3", kind="work", at="2020-01-01", text="Moved the team to a digest",
              quote="I finally sleep at night", source="self")
    assert e.to_dict()["quote"] == "I finally sleep at night" and Event.from_dict(e.to_dict()) == e


@pytest.mark.parametrize("change, message", [
    ({"motivations": ["greed"]}, "not a kind of motivation"),
    ({"people": ["stranger_9"]}, "no relation"),
    ({"people": ["sibling_1", "sibling_1"]}, "people repeat"),
    ({"at": "1980-01-01"}, "before the persona is born"),
    ({"source": " "}, "short label"),
])
def test_a_malformed_record_is_refused(rich_data, change, message) -> None:
    rich_data["events"][2].update(change)
    with pytest.raises(ValueError, match=message):
        Persona.from_dict(rich_data)


# == memories cut by epochs ============================================================================================

def test_each_memory_carries_the_epoch_it_began_in(rich) -> None:
    by_id = {m["event"]: m for m in rich.recall("2026-12-01", "", k=10)}
    assert by_id["school"]["epoch"] == "I" and by_id["first_job"]["epoch"] == "II"
    assert by_id["digest"]["epoch"] == "III"
    assert by_id["first_job"]["source"] == "self" and by_id["first_job"]["people"] == ["manager_1"]
    assert by_id["first_job"]["quote"].startswith("I read")


def test_recall_can_be_narrowed_to_epochs_of_life(rich) -> None:
    def ids(epochs):
        return {m["event"] for m in rich.recall("2026-12-01", "", k=10, epochs=epochs)}

    assert ids(["I"]) == {"school"}
    assert ids(["II"]) == {"school", "first_job"}  # school, 1997–2007, spans epochs I and II
    assert ids(["III"]) == {"spam", "river_town", "digest", "quiet_app", "wedding"}
    assert ids(["VII"]) == set()
    with pytest.raises(ValueError, match="no epoch"):
        rich.recall("2026-12-01", "", epochs=["IX"])


def test_the_motivation_boost_is_off_by_default_and_lifts_only_the_leading_motivation(rich) -> None:
    plain = {m["event"]: m for m in rich.recall("2026-12-01", "", k=10)}
    assert all(m["boost"] == 1.0 for m in plain.values())
    boosted = {m["event"]: m for m in rich.recall("2026-12-01", "", k=10, motivation_boost=1.0)}
    assert rich.epoch("2026-12-01")["motivation"] == "reproductive"
    assert boosted["wedding"]["score"] == pytest.approx(2 * plain["wedding"]["score"], rel=1e-4)
    assert boosted["digest"]["score"] == plain["digest"]["score"]  # self-realization does not lead in epoch III
    with pytest.raises(ValueError, match="must not be negative"):
        rich.recall("2026-12-01", "", motivation_boost=-1)


def test_the_life_by_epochs_lists_every_epoch_lived_and_its_most_salient_memories(rich) -> None:
    me = Selfhood(rich)
    life = me.by_epoch("2026-12-01", k=2)
    assert [b["number"] for b in life] == ["I", "II", "III"]
    assert [b["current"] for b in life] == [False, False, True]
    assert life[2]["from_age"] == 25.0 and life[2]["until_age"] == 37.0
    assert life[2]["remembered"] == 5 and [m["event"] for m in life[2]["memories"]] == ["spam", "wedding"]
    assert life[0]["memories"][0]["until"] == "2007-06-30"
    early = me.by_epoch("2003-01-01", k=2)  # aged 12: still childhood; school goes on, its end not revealed
    assert [b["number"] for b in early] == ["I"] and early[0]["memories"][0]["ongoing"] is True
    assert early[0]["memories"][0]["until"] is None
    quiet = Persona(id="p_quiet", born="1990-01-01")
    assert [b["remembered"] for b in Selfhood(quiet).by_epoch("2020-01-01")] == [0, 0, 0]


# == the embedder =====================================================================================================

class Concepts:
    """A fake embedder: one axis per concept, so 'holiday' and 'vacation' meet with no word in common."""

    AXES = (("holiday", "vacation", "trip"), ("notification", "push", "alert"), ("digest", "email", "letter"))

    def __init__(self) -> None:
        self.calls = 0
        self.texts: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.texts += texts
        return [[float(any(w in t.lower() for w in axis)) for axis in self.AXES] + [0.1] for t in texts]


@pytest.fixture
def traveller() -> Persona:
    return Persona.from_dict({"id": "p_trip", "born": "1990-01-01", "events": [
        {"id": "sea", "at": "2019-07-01", "kind": "rest", "text": "A vacation by the sea", "salience": 0.8},
        {"id": "alerts", "at": "2020-01-01", "kind": "app", "text": "Turned off every push alert", "salience": 0.6}]})


def test_without_an_embedder_the_self_finds_by_words_as_recall_does(traveller) -> None:
    assert Selfhood(traveller).search("2021-01-01", "holiday plans") == []
    assert Selfhood(traveller).search("2021-01-01", "vacation", k=3) == traveller.recall("2021-01-01", "vacation", 3)


def test_an_embedder_finds_a_memory_with_no_word_in_common_and_embeds_each_text_once(traveller) -> None:
    emb = Concepts()
    me = Selfhood(traveller, emb, min_similarity=0.5)
    found = me.search("2021-01-01", "holiday plans")
    assert [m["event"] for m in found] == ["sea"] and found[0]["relevance"] > 0.9
    calls = emb.calls
    me.search("2021-01-01", "holiday plans")
    assert emb.calls == calls  # every vector was kept
    assert me.search("2019-06-30", "holiday plans") == []  # still nothing from the future
    loose = Selfhood(traveller, Concepts(), min_similarity=0.0)
    assert {m["event"] for m in loose.search("2021-01-01", "holiday plans")} == {"sea", "alerts"}  # bounded by k


def test_a_broken_embedder_is_caught(traveller) -> None:
    class Short:
        def embed(self, texts):
            return [[1.0]]

    with pytest.raises(ValueError, match="vectors for"):
        Selfhood(traveller, Short()).search("2021-01-01", "holiday")
    with pytest.raises(ValueError, match="min_similarity"):
        Selfhood(traveller, Concepts(), min_similarity=2)
