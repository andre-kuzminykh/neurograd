"""Ryzhov's systemic periodization (2012) as encoded: Table 2 of the source, the boundaries, a persona's shifts."""
from __future__ import annotations

import pytest

from pygmalion import MOTIVATIONS, RYZHOV_EPOCHS, Persona
from pygmalion.stages import NUMBERS, describe, epoch_at, epoch_starts

# Table 2 of the source (p. 13): era, epoch, leading motivation, years of life — in its own words.
TABLE_2 = [
    ("эра становления", "интенсивное развитие", "I", "детство", "витальная", 0),
    ("эра становления", "интенсивное развитие", "II", "юность", "познавательная", 13),
    ("эра расцвета", "экстенсивное развитие", "III", "молодость", "репродуктивная", 25),
    ("эра расцвета", "экстенсивное развитие", "IV", "взрослость", "самореализации", 37),
    ("эра сохранения", "диссипация", "V", "средний возраст", "нравственная", 49),
    ("эра сохранения", "диссипация", "VI", "зрелый возраст", "альтруистическая", 61),
    ("эра возврата", "распад", "VII", "пожилой возраст", "защиты Я", 73),
    ("эра возврата", "распад", "VIII", "преклонный возраст", "самосохранения", 85),
]


def test_the_epochs_are_table_2_of_the_source() -> None:
    rows = [(e.era_ru, e.phase_ru, e.number, e.name_ru, e.leading.name_ru, e.start) for e in RYZHOV_EPOCHS]
    assert rows == TABLE_2
    assert [e.crisis for e in RYZHOV_EPOCHS][-1] is None and all(e.crisis_ru for e in RYZHOV_EPOCHS[:-1])


def test_the_scheme_is_a_mirror_of_development_and_preservation() -> None:
    objects = [e.leading.object for e in RYZHOV_EPOCHS]
    assert objects[:4] == ["individual", "personality", "species", "society"]
    assert objects[4:] == objects[3::-1]
    assert [e.leading.group for e in RYZHOV_EPOCHS] == ["development"] * 4 + ["preservation"] * 4
    assert sorted(e.motivation for e in RYZHOV_EPOCHS) == sorted(MOTIVATIONS)  # each motivation leads once


@pytest.mark.parametrize("age, number", [
    (0, "I"), (12.99, "I"), (13, "II"), (24.99, "II"), (25, "III"), (36.99, "III"), (37, "IV"), (48.5, "IV"),
    (49, "V"), (61, "VI"), (73, "VII"), (84.99, "VII"), (85, "VIII"), (104, "VIII")])
def test_an_age_falls_in_one_epoch(age, number) -> None:
    assert epoch_at(age).number == number


def test_describe_gives_the_ages_the_epoch_spans() -> None:
    iii = describe(36.6)
    assert (iii["number"], iii["from_age"], iii["until_age"], iii["years_left"]) == ("III", 25.0, 37.0, 0.4)
    assert iii["motivation"] == "reproductive" and iii["crisis"] == "the crisis of 37" and "2012" in iii["source"]
    last = describe(90)
    assert last["number"] == "VIII" and last["until_age"] is None and last["years_left"] is None
    with pytest.raises(ValueError, match="before birth"):
        epoch_at(-1)


def test_a_persona_can_shift_the_starts_and_only_sensibly() -> None:
    late = Persona(id="p_late", born="1990-01-01", epochs={"III": 27, "IV": 39})
    assert late.epoch("2016-01-01")["number"] == "II" and late.stage("2016-01-01") == "youth"  # 26: still youth
    assert late.epoch("2018-01-01")["number"] == "III"
    assert late.epoch("2018-01-01")["from_age"] == 27.0 and late.epoch("2018-01-01")["until_age"] == 39.0
    assert epoch_starts({"III": 27})["IV"] == 37.0  # the others keep the source's starts
    for bad, message in (({"I": 1}, "starts at birth"), ({"III": 40}, "must rise"), ({"IX": 90}, "no epoch")):
        with pytest.raises(ValueError, match=message):
            Persona(id="p_bad", born="1990-01-01", epochs=bad)
    assert NUMBERS == ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")
