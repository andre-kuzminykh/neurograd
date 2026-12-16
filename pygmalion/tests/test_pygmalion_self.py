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


def test_without_an_embedder_the_self_finds_by_words(traveller) -> None:
    assert Selfhood(traveller).search("2021-01-01", "holiday plans") == []
    assert [m["event"] for m in Selfhood(traveller).search("2021-01-01", "vacation", k=3)] == ["sea"]


def _life(*records) -> Persona:
    return Persona.from_dict({"id": "p_mia", "born": "1985-01-01", "events": [
        {"id": i, "at": at, "kind": "life", "text": text, "salience": sal} for i, at, text, sal in records]})


def test_a_question_finds_what_answers_it_however_long_ago() -> None:
    """Regression: a question about something long ago lost its answer to newer memories that matched it less,
    because recency multiplied relevance; on LoCoMo the search ranked the evidence below the host's search alone."""
    p = _life(("dog", "2006-05-01", "Mia adopted a dog named Biscuit from the shelter", 0.5),
              *((f"walk{i}", f"2026-0{i}-10", "Mia walked a neighbour's dog past the shelter", 0.9)
                for i in range(1, 8)))
    asked = Selfhood(p).search("2026-12-01", "When did Mia adopt the dog Biscuit from the shelter?", k=3)
    assert [m["event"] for m in asked] == ["dog", "walk7", "walk6"]  # the answer, twenty years on; then the recent
    assert asked[0]["recency"] < 0.1 < asked[0]["relevance"] * asked[0]["salience"] / 2 <= asked[0]["score"]
    assert "dog" not in {m["event"] for m in p.recall("2026-12-01", "", k=3)}  # unasked, the recent comes to mind


def test_a_rare_word_tells_more_than_one_every_memory_carries() -> None:
    p = _life(("kyoto", "2020-03-01", "Booked a trip to Kyoto for the spring holidays", 0.5),
              *((f"anna{i}", f"2021-0{i}-01", "Anna called", 0.5) for i in range(1, 7)))
    question = "Anna's Kyoto plans"
    assert p.recall("2021-12-01", question, k=1)[0]["event"].startswith("anna")  # words counted alike: the short one
    assert Selfhood(p).search("2021-12-01", question, k=1)[0]["event"] == "kyoto"  # weighed: the rare word wins


def test_how_rare_a_word_is_is_counted_only_among_what_was_known_then() -> None:
    p = _life(("kyoto", "2020-03-01", "Booked a trip to Kyoto for the spring holidays", 0.5),
              ("anna", "2020-04-01", "Anna called", 0.5),
              *((f"later{i}", f"2023-0{i}-01", "Anna's cousin moved to Kyoto", 0.5) for i in range(1, 7)))
    then = Persona.from_dict({**p.to_dict(), "events": [e.to_dict() for e in p.events if e.at < "2021"]})
    question = "Anna's Kyoto plans"
    assert Selfhood(p).search("2021-12-01", question, k=5) == Selfhood(then).search("2021-12-01", question, k=5)
    assert Selfhood(p).index("2021-12-01").n == 2 and Selfhood(p).index().n == 8


class _Host:
    """A host that returns the hits it was given, in order."""

    def __init__(self, ids):
        self.ids = ids

    def search(self, query, *, owner, k, groups=None, before=None):
        return [{"id": i} for i in self.ids][:k]


def test_a_hosts_hit_counts_by_its_rank_and_old_ones_keep_half_their_weight() -> None:
    p = _life(("old", "2010-01-01", "Signed the lease on the flat by the river", 0.5),
              ("new", "2026-01-01", "Repainted the flat", 0.5),
              ("other", "2026-02-01", "Bought a kettle", 0.5))
    found = Selfhood(p, retriever=_Host(["old", "new"])).search("2026-12-01", "where do they live", k=3)
    assert [m["event"] for m in found] == ["old", "new"]  # the first hit, sixteen years old, stays first
    assert [m["relevance"] for m in found] == [1.0, 0.5]  # no word in common: 1/rank


def test_a_hosts_hit_counts_the_same_however_many_hits_it_returns() -> None:
    """Regression: a host's hit counted 1 − i/n over the n hits it returned, so asking for more memories (a larger
    k, so more hits) changed the relevance of the first ones and the order of the top five."""
    p = _life(*((f"e{i}", f"2026-0{1 + i % 9}-0{1 + i // 9}", f"Note number {i}", 0.5) for i in range(30)))
    ids = [f"e{i}" for i in range(30)]
    few = Selfhood(p, retriever=_Host(ids)).relevance("2026-12-01", "where do they live", k=1)
    many = Selfhood(p, retriever=_Host(ids)).relevance("2026-12-01", "where do they live", k=10)
    assert len(few) == 20 and len(many) == 30
    assert all(many[eid] == value for eid, value in few.items())


def test_the_hosts_ranking_is_taken_whole_and_the_words_add_what_it_missed() -> None:
    """Regression: fused with the host's ranking, which already counts the words, Pygmalion's BM25 counted them twice
    and pushed down what the host found by meaning (on LoCoMo with an embedding model, 0.640 of the evidence in the
    top ten against 0.646 for the host alone)."""
    p = _life(("rent", "2024-01-01", "Paid the rent for the flat", 0.5),
              ("lease", "2024-01-02", "Signed a lease on an apartment", 0.5),  # found by the host's vectors only
              ("tidy", "2024-01-03", "Cleaned the flat", 0.5))
    assert list(Selfhood(p).relevance("2024-06-01", "the flat")) == ["tidy", "rent"]
    rel = Selfhood(p, retriever=_Host(["lease", "rent"])).relevance("2024-06-01", "the flat")
    assert list(rel) == ["lease", "rent", "tidy"]  # the host's order, then the word match it did not return


def test_a_short_memory_about_the_question_beats_a_long_one_that_mentions_it_in_passing() -> None:
    """BM25's length normalization: the same word counts for more in a record that is about little else."""
    p = _life(("long", "2024-01-01", "Mia listed her week: the dentist, a bank, a meeting, the garden, a film, "
                                     "a concert, the gym, a dinner and the piano lesson", 0.5),
              ("short", "2024-01-02", "Mia took her first piano lesson", 0.5),
              ("none", "2024-01-03", "Mia fixed the fence", 0.5))
    found = Selfhood(p).search("2024-06-01", "piano lesson", k=3)
    assert [m["event"] for m in found] == ["short", "long"]
    assert found[0]["relevance"] == 1.0 and 0 < found[1]["relevance"] < 1


def test_a_word_repeated_counts_more_but_not_without_limit() -> None:
    """BM25's term frequency saturates: twice the word is more evidence, not twice as much."""
    p = _life(("once", "2024-01-01", "Mia sang a song about rain at the party", 0.5),
              ("thrice", "2024-01-02", "Mia sang about rain, rain and more rain at the party", 0.5),
              ("filler", "2024-01-03", "Mia cooked dinner at the party", 0.5))
    rel = Selfhood(p).relevance("2024-06-01", "rain")
    assert rel["thrice"] == 1.0 and 0.5 < rel["once"] < 1.0 and "filler" not in rel


class _Hashing(Concepts):
    """An embedder that knows words, not meanings, like Neuronium's offline hashing one."""

    offline = True


def test_an_offline_embedder_only_adds_what_the_words_missed(traveller) -> None:
    me, words = Selfhood(traveller, _Hashing(), min_similarity=0.0), Selfhood(traveller)
    both = "push alert vacation"
    assert me.relevance("2021-01-01", both) == words.relevance("2021-01-01", both)  # BM25's order and weights
    assert me.relevance("2021-01-01", "push alert") == {"alerts": 1.0, "sea": 0.5}  # added after BM25's match
    assert me.relevance("2021-01-01", "holiday plans") == {"sea": 1.0, "alerts": 0.5}  # no word: the vectors' order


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


def test_asked_about_a_state_the_present_one_comes_first() -> None:
    p = _life(("j1", "2004-03-01", "Mia started work as a hydrologist at the river authority", 0.7),
              ("j2", "2013-03-01", "Mia started work at the dam", 0.7),
              ("j3", "2024-03-01", "Mia started work at the lake institute", 0.7))
    found = Selfhood(p).search("2026-12-01", "Where has Mia started work?", k=3)
    assert [m["event"] for m in found] == ["j3", "j2", "j1"]  # matched alike: the present first
    assert found[0]["relevance"] < found[1]["relevance"]  # though the shorter record matches a little better
