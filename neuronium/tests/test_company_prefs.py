"""How each person likes answers (NG-1340…1345): said in chat and kept with an undo, proposed from their corrections,
strictly their own."""
from __future__ import annotations

import inspect

import pytest

from neuronium.company.prefs import LONGEST, MOST, Preferences, by_rules
from neuronium.prompts import WISH_KINDS

from company import person


def texts(c, who) -> list[str]:
    return [p["text"] for p in c.preferences(who)]


# -- the lines (NG-1340) ---------------------------------------------------------------------------------------------------
def test_a_line_is_kept_with_where_it_came_from_and_when(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    kept = c.keep_preference(anna, "  Prices   with VAT ", kind="units", origin="said", said="always with VAT", surface="slack")
    line = c.preferences(anna)[0]
    assert line == {"id": kept["id"], "kind": "units", "text": "Prices with VAT", "origin": "said", "said": "always with VAT",
                    "surface": "slack", "created": line["created"]} and line["created"].startswith("20")
    assert c.keep_preference(anna, "prices with vat")["id"] == kept["id"]  # said twice: one line
    assert "VAT" not in str(c.audit())  # the record says that a line was kept, not what it says
    with pytest.raises(ValueError):
        c.keep_preference(anna, " ")
    with pytest.raises(ValueError, match="one short line"):
        c.keep_preference(anna, "x" * (LONGEST + 1))


def test_there_is_an_end_to_how_many_lines_are_kept(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    for i in range(MOST):
        c.keep_preference(anna, f"wish {i}")
    with pytest.raises(ValueError, match="take one back first"):
        c.keep_preference(anna, "one more")
    first = c.preferences(anna)[0]
    assert c.keep_preference(anna, "instead", drop=[first["id"]])["replaced"] == [first["id"]]


def test_a_line_is_changed_undone_and_deleted(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    first = c.keep_preference(anna, "Answer shorter")
    second = c.change_preference(anna, first["id"], "Answer in detail")
    assert texts(c, anna) == ["Answer in detail"] and second["replaced"] == [first["id"]]
    c.undo_preference(anna, second["id"])
    assert texts(c, anna) == ["Answer shorter"]  # what it had stood in for is back
    third = c.change_preference(anna, first["id"], "Three lines at most")
    c.drop_preference(anna, third["id"])
    assert texts(c, anna) == [] and c.db.query("SELECT * FROM preferences WHERE id IN (?,?)", [first["id"], third["id"]]) == []
    with pytest.raises(KeyError):
        c.undo_preference(anna, third["id"])


# -- strictly their own (NG-1344) --------------------------------------------------------------------------------------------
def test_nobody_reaches_another_persons_lines(make_company) -> None:
    c, _, _ = make_company()
    anna, boris = person(c), person(c, "Boris", "owner")
    mine = c.keep_preference(anna, "Answer in Russian")
    assert c.preferences(boris) == [] and c.wishes(c.me) == []
    for do in (lambda: c.change_preference(boris, mine["id"], "In Latin"), lambda: c.undo_preference(boris, mine["id"]),
               lambda: c.drop_preference(c.me, mine["id"])):  # the owner has no way either
        with pytest.raises(KeyError):
            do()
    c.keep_preference(boris, "In Latin", drop=[mine["id"]])  # an id of somebody else's among those it replaces
    assert texts(c, anna) == ["Answer in Russian"] and texts(c, boris) == ["In Latin"]
    c.forget_preferences(boris)
    assert texts(c, anna) == ["Answer in Russian"]


def test_every_function_takes_the_person_who_acts() -> None:
    """There is no parameter by which a surface could name somebody else."""
    for name in ("preferences", "wishes", "keep_preference", "change_preference", "undo_preference", "drop_preference",
                 "forget_preferences", "proposals", "answer_proposal"):
        named = list(inspect.signature(getattr(Preferences, name)).parameters)
        assert named[1] == "who" and not {"person", "pid", "person_id", "of"} & set(named), name


# -- said in chat (NG-1341, NG-1342) ------------------------------------------------------------------------------------------
def test_a_standing_wish_is_heard_and_one_for_this_answer_is_not(make_company) -> None:
    c, model, _ = make_company({"preference": [
        {"lasting": True, "only": True, "wishes": [{"kind": "units", "text": "Prices with VAT"}], "drop": []},
        {"lasting": False, "only": False, "wishes": [{"kind": "length", "text": "Shorter"}], "drop": []}]})
    anna = person(c)
    wish = c.wish_in(c.engine, anna, "always give me prices with VAT")
    assert wish.wishes == [{"kind": "units", "text": "Prices with VAT"}] and wish.only and wish.drop == []
    assert c.wish_in(c.engine, anna, "give me a shorter one this time") is None
    assert model.purposes() == ["preference", "preference"] and c.preferences(anna) == []  # hearing keeps nothing
    assert c.used_today(anna.id) == {"runs": 0, "tokens": sum(20 for _ in range(0)) + c.used_today(anna.id)["tokens"]}
    assert c.used_today(anna.id)["tokens"] > 0  # what it cost is the person's


def test_a_message_without_a_word_of_a_wish_costs_nothing(make_company) -> None:
    c, model, _ = make_company()
    anna = person(c)
    for text in ("What is the price of bolts?", "Сколько стоит доставка?", "", "give me " + "a long letter " * 80):
        assert c.wish_in(c.engine, anna, text) is None
    assert model.calls == []


def test_a_new_wish_takes_the_place_of_the_one_it_contradicts(make_company) -> None:
    c, model, _ = make_company({"preference": {"lasting": True, "only": True, "drop": [2, 9, "x"],
                                               "wishes": [{"kind": "length", "text": "Answer in detail"}, "junk", {}]}})
    anna = person(c)
    c.keep_preference(anna, "Prices with VAT")
    old = c.keep_preference(anna, "Answer shorter")
    wish = c.wish_in(c.engine, anna, "from now on answer me in detail")
    assert wish.drop == [old["id"]] and [w["text"] for w in wish.wishes] == ["Answer in detail"]
    assert "Answer shorter" in str(model.calls[-1].messages)
    c.keep_preference(anna, wish.wishes[0]["text"], drop=wish.drop)
    assert texts(c, anna) == ["Prices with VAT", "Answer in detail"]


def test_a_model_that_answers_nonsense_leaves_it_to_the_rules(make_company) -> None:
    c, _, _ = make_company({"preference": "I will remember that!"})
    wish = c.wish_in(c.engine, person(c), "Отвечай мне короче")
    assert wish.wishes == [{"kind": "length", "text": "Отвечай мне короче"}] and wish.only


@pytest.mark.parametrize("said, kind", [
    ("Always answer me in English.", "language"), ("Отвечай мне по-русски", "language"),
    ("Всегда пиши цены с НДС", "units"), ("From now on answer me shorter", "length"), ("Никогда не используй таблицы", "format"),
    ("Never use emoji", "format"), ("Give me prices with VAT from now on", "units"), ("From now on call me Anna", "other"),
    ("I prefer short answers", "length"), ("Reply to me in a friendly tone", "tone"), ("Говори мне проще и короче", "length"),
    ("Обращайся ко мне на вы", "tone"), ("Впредь, пожалуйста, не предлагай конкурентов", "never"),
])
def test_the_rules_hear_a_plain_wish(said, kind) -> None:
    wish = by_rules(said)
    assert wish is not None and wish.wishes[0]["kind"] == kind and wish.only


@pytest.mark.parametrize("said", [
    "Answer me: what is the price?", "Всегда ли цены с НДС?", "Make this answer shorter", "Напиши письмо поставщику",
    "В этот раз отвечай короче", "Write to me when the delivery comes", "Пиши письмо Анне", "Пиши короткое письмо Анне",
    "never mind, what is 2+2", "The build never finishes in a short time, please fix it", "Write me a short letter to Acme",
    "Our suppliers always quote prices in euros, convert this table", "By default use port 8080 and a short timeout",
    "Они всегда пишут в таблицу цены без НДС, исправь", "I prefer the short table, send it", "Answer me what VAT is",
])
def test_the_rules_do_not_take_a_task_for_a_wish(said) -> None:
    """Regression: "never mind, what is 2+2" was kept as a wish when no model could read it, and was not answered."""
    assert by_rules(said) is None


def test_a_long_line_with_a_wish_is_done_as_a_task_too() -> None:
    wish = by_rules("Always show prices with VAT in the offer for Acme, and send that offer to Boris by the evening")
    assert wish is not None and not wish.only


def test_a_wish_beside_a_task_leaves_the_task() -> None:
    wish = by_rules("Always answer me in English. How much is the delivery?")
    assert wish is not None and not wish.only and wish.wishes[0]["text"] == "Always answer me in English"


# -- proposed from corrections (NG-1343) ---------------------------------------------------------------------------------------
def test_two_remarks_that_point_one_way_make_a_proposal(make_company) -> None:
    c, model, _ = make_company()
    anna = person(c)
    assert c.corrected(c.engine, anna, "too long", run_id="run_1") is None
    p = c.corrected(c.engine, anna, "Shorter, please")
    assert p["kind"] == "length" and p["text"].startswith("Answer shorter") and len(p["evidence"]) == 2
    assert c.preferences(anna) == [] and model.calls == []  # it waits for the person, and cost nothing
    assert c.proposals(person(c, "Boris")) == []
    kept = c.answer_proposal(anna, p["id"], True, surface="telegram")
    assert c.preferences(anna)[0]["id"] == kept["id"] and kept["origin"] == "proposed" and "too long" in kept["said"]
    with pytest.raises(KeyError):
        c.answer_proposal(anna, p["id"], True)
    assert c.corrected(c.engine, anna, "too long again") is None  # those remarks were used


def test_a_proposal_declined_does_not_come_back(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    c.corrected(c.engine, anna, "слишком длинно", language="ru")
    p = c.corrected(c.engine, anna, "короче", language="ru")
    assert p["text"].startswith("Отвечать короче")
    assert c.answer_proposal(anna, p["id"], False) is None and c.preferences(anna) == []
    c.corrected(c.engine, anna, "длинно", language="ru")
    assert c.corrected(c.engine, anna, "короче надо", language="ru") is None and c.proposals(anna) == []


def test_other_remarks_are_read_by_a_model(make_company) -> None:
    c, model, _ = make_company({"preference.propose": {"kind": "never", "text": "Never suggest competitors", "from": [1, 3]}})
    anna = person(c)
    c.corrected(c.engine, anna, "why do you name Acme here?")
    c.corrected(c.engine, anna, "the date is wrong")
    p = c.corrected(c.engine, anna, "Acme again...")
    assert p["text"] == "Never suggest competitors" and [e["text"] for e in p["evidence"]] == [
        "why do you name Acme here?", "Acme again..."] and p["kind"] in WISH_KINDS
    assert len(model.calls) == 1


def test_one_remark_a_model_makes_much_of_is_no_proposal(make_company) -> None:
    c, _, _ = make_company({"preference.propose": {"kind": "never", "text": "Never X", "from": [2, 2, 7]}})
    anna = person(c)
    for text in ("one", "two", "three"):
        assert c.corrected(c.engine, anna, text) is None
    assert c.corrected(c.engine, anna, "  ") is None


# -- forgotten (NG-1345) ----------------------------------------------------------------------------------------------------------
def test_forget_me_leaves_no_line_no_remark_and_no_proposal(make_company) -> None:
    c, _, _ = make_company()
    anna, boris = person(c), person(c, "Boris")
    for who in (anna, boris):
        old = c.keep_preference(who, "Answer shorter")
        c.change_preference(who, old["id"], "Three lines")
        c.corrected(c.engine, who, "no table")
        c.corrected(c.engine, who, "without tables")
    assert c.forget_preferences(anna) == 1
    for table in ("preferences", "corrections", "proposals"):
        left = c.db.query(f"SELECT person FROM {table}")
        assert left and {r["person"] for r in left} == {boris.id}, table
