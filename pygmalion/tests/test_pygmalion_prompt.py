"""The persona-time prompt: assembled for one moment from the core, Human, Self and Social; traceable; bounded."""
from __future__ import annotations

import hashlib

import pytest

from pygmalion import Persona, PersonaSimulator, Selfhood, persona_time_prompt


def test_it_is_deterministic_and_traceable(rich) -> None:
    first = persona_time_prompt(rich, "2026-12-01", query="push notifications")
    assert first == persona_time_prompt(rich, "2026-12-01", query="push notifications")
    assert first["format"] == "pygmalion.ptp/0" and first["chars"] == len(first["text"])
    assert first["sha256"] == hashlib.sha256(first["text"].encode("utf-8")).hexdigest()
    assert first["used"]["layers"] == ["build", "glasses", "voice", "lists"]
    assert first["used"]["relations"] == ["sibling_1", "colleague_1"]
    assert {"spam", "quiet_app", "wedding", "digest"} <= set(first["used"]["events"])
    assert first["assets"] == [{"uri": "assets/build.png", "media": "image/png"},
                               {"uri": "assets/voice.wav", "sha256": "a" * 64}]
    assert first["epoch"]["number"] == "III" and first["dropped"] == 0 and first["over_budget"] is False


def test_the_time_left_in_an_epoch_is_never_shown_as_zero_years() -> None:
    """Regression: in the last days of an epoch the prompt said the crisis was "in 0.0 years" ("до него 0.0 г.")."""
    p = Persona(id="p_eve", born="1989-12-20")

    def line(day: str, lang: str) -> str:
        text = persona_time_prompt(p, day, lang=lang)["text"]
        return next(x for x in text.splitlines() if "closes" in x or "завершает" in x)

    assert line("2020-06-10", "en").endswith("in 6.5 years.") and line("2020-06-10", "ru").endswith("до него 6.5 г.")
    assert line("2026-11-01", "en").endswith("in 1 month.") and line("2026-11-01", "ru").endswith("до него 1 мес.")
    assert line("2026-12-19T23:00", "en").endswith("in 1 day.") and line("2026-12-19T23:00", "ru").endswith("1 дн.")


def test_it_carries_the_core_human_self_and_social(rich) -> None:
    text = persona_time_prompt(rich, "2026-12-01", query="push notifications", history="epochs")["text"]
    assert text.startswith("# Persona-time prompt: Ops lead (synthetic), as of 2026-12-01")
    assert "A synthetic persona: made up, not a real person." in text
    assert "Epoch III, young adulthood (from 25 to 37), in the era of flourishing (extensive development); " \
           "leading motivation: reproductive — development of the species." in text
    assert "The epoch closes with the crisis of 37, in 4 months." in text
    assert "- appearance: Tall, short dark hair; Wears thin-rimmed glasses (1 file(s))" in text
    assert "## Life by epochs (Ryzhov, 2012)" in text and "III. young adulthood, from 25 to 37 — now (5 remembered)" in text
    assert "“I read the same script forty times a day.” [source: self] (with manager_1)" in text
    assert "## Bearing on: push notifications" in text
    assert "- sibling_1 — sibling, since 1990-04-12, closeness 0.80; last together 2024-08-10" in text
    assert "Kept a short beard" not in text and "mentor_1" not in text and "manager_1 — manager" not in text
    unrelated = persona_time_prompt(rich, "2026-12-01", query="quantum chromodynamics")["text"]
    assert "## Bearing on: quantum chromodynamics\n- Nothing remembered bears on it." in unrelated
    assert "## Bearing on" not in persona_time_prompt(rich, "2026-12-01")["text"]


def test_an_earlier_moment_is_another_prompt_with_nothing_from_later(rich) -> None:
    then = persona_time_prompt(rich, "2016-06-01", query="push notifications")
    later_records = ("spam", "river_town", "digest", "quiet_app", "wedding")
    assert not set(then["used"]["events"]) & set(later_records)
    assert "colleague_1" not in then["used"]["relations"] and "Kept a short beard" in then["text"]
    assert "Epoch III" in then["text"] and "email digest" not in then["text"]
    assert then["sha256"] != persona_time_prompt(rich, "2026-12-01")["sha256"]
    child = persona_time_prompt(rich, "1995-01-01")["text"]
    assert "Epoch I, childhood (from 0 to 13)" in child and "- Nobody recorded." not in child  # the sibling is there


def test_the_mode_changes_only_how_to_use_it(rich) -> None:
    observe = persona_time_prompt(rich, "2026-12-01")["text"]
    embody = persona_time_prompt(rich, "2026-12-01", mode="embody")["text"]
    head = observe.split("## How to use")[0]
    assert embody.split("## How to use")[0] == head and observe != embody
    assert "Speak as this person, in the first person, as of 2026-12-01" in embody
    assert "Reason about this person in the third person" in observe


def test_it_speaks_russian_too(rich) -> None:
    text = persona_time_prompt(rich, "2026-12-01", lang="ru", mode="embody")["text"]
    assert "Эпоха III, молодость (с 25 до 37 лет), эра расцвета (экстенсивное развитие); " \
           "ведущая мотивация — репродуктивная: развитие вида." in text
    assert "Эпоху завершает кризис 37 лет" in text and "## Жизнь до сегодняшнего дня: от целого к вчерашнему" in text
    assert "- Эпоха I, детство (0–13 лет): Записей: 1. Главное: School in a river town" in text
    assert "## Облик" in text and "## Круг общения" in text and "Говорите от лица этого человека" in text
    epochs = persona_time_prompt(rich, "2026-12-01", lang="ru", history="epochs")["text"]
    assert "## Жизнь по эпохам (Рыжов, 2012)" in epochs


def test_a_persona_from_a_real_person_says_so(ops_lead) -> None:
    from pygmalion import Persona

    real = Persona.from_dict({**ops_lead, "synthetic": False,
                              "consent": {"by": "subject_17", "at": "2026-11-30", "scope": "product research"}})
    text = persona_time_prompt(real, "2026-12-01")["text"]
    assert "Built from records about a real person, with their consent of 2026-11-30 for: product research." in text
    assert "synthetic persona" not in text
    assert "- Nothing recorded about how the persona looks" in text and "- Nobody recorded." in text


def test_the_budget_drops_the_least_needed_lines_first(rich) -> None:
    full = persona_time_prompt(rich, "2026-12-01", query="push notifications")
    tight = persona_time_prompt(rich, "2026-12-01", query="push notifications", max_chars=1500)
    assert tight["chars"] <= 1500 and tight["dropped"] > 0 and tight["over_budget"] is False
    assert "Epoch III" in tight["text"] and "## How to use" in tight["text"]
    assert "School in a river town" not in tight["text"]  # a past epoch's memory goes before the current ones
    assert set(tight["used"]["events"]) < set(full["used"]["events"])
    tiny = persona_time_prompt(rich, "2026-12-01", max_chars=50)
    assert tiny["over_budget"] is True and "Epoch III" in tiny["text"]  # the core is never dropped


def test_the_budget_drops_no_more_lines_than_it_must(rich) -> None:
    """Regression: the budget rendered the whole text again after every line it dropped, which took seconds on a
    long life; it now bisects, and must still drop the fewest lines that fit, always in the same order."""
    full = persona_time_prompt(rich, "2026-12-01", query="push notifications")
    chars_after = {0: full["chars"]}  # lines dropped -> the length of what is left
    for budget in range(full["chars"], 200, -7):
        result = persona_time_prompt(rich, "2026-12-01", query="push notifications", max_chars=budget)
        assert result["chars"] <= budget or result["over_budget"]
        assert chars_after.setdefault(result["dropped"], result["chars"]) == result["chars"]
        if result["dropped"] - 1 in chars_after:
            assert chars_after[result["dropped"] - 1] > budget  # one line fewer dropped would not have fitted
    assert len(chars_after) > 10


def test_a_flood_of_preferences_does_not_crowd_out_the_life_by_epochs() -> None:
    """Regression: preferences beyond the first five outranked the life by epochs, so a persona that had stated
    hundreds of them got a prompt of preferences with one line of its life."""
    from pygmalion import Event, Persona
    said = [Event(id=f"said_{i}", kind="said", text=f"Said something about topic {i}", at=f"2015-01-{i % 28 + 1:02d}",
                  preferences=[{"topic": f"topic {i}", "value": "likes"}]) for i in range(300)]
    life = [Event(id="school", kind="study", text="Went to a school by the river", at="1997-09-01", salience=0.9),
            Event(id="university", kind="study", text="Studied physics", start="2008-09-01", end="2013-06-30")]
    persona = Persona(id="talker", born="1990-04-12", events=said + life)
    result = persona_time_prompt(persona, "2026-12-01", history="epochs")
    assert result["dropped"] > 0 and not result["over_budget"]
    assert "Went to a school by the river" in result["text"] and "Studied physics" in result["text"]
    assert "- topic 0: likes" in result["text"] and "- topic 299: likes" not in result["text"]
    pyramid = persona_time_prompt(persona, "2026-12-01")["text"]
    assert "- Epoch I, childhood (0–13): 1 record(s). Peak: Went to a school by the river" in pyramid
    assert "- Epoch II, youth (13–25): 301 record(s)." in pyramid and "- topic 299: likes" not in pyramid


def test_bad_options_are_refused(rich) -> None:
    for options, message in (({"mode": "pretend"}, "mode"), ({"lang": "de"}, "lang"), ({"k_epoch": -1}, "k's"),
                             ({"max_chars": 0}, "max_chars")):
        with pytest.raises(ValueError, match=message):
            persona_time_prompt(rich, "2026-12-01", **options)
    with pytest.raises(ValueError, match="another persona"):
        from pygmalion import Persona
        persona_time_prompt(rich, "2026-12-01", selfhood=Selfhood(Persona(id="other", born="1990-01-01")))
    with pytest.raises(ValueError, match="not born yet"):
        persona_time_prompt(rich, "1980-01-01")


def test_the_last_time_together_is_listed_among_the_records_used(rich) -> None:
    """Regression: the circle put the text of the last time together into the prompt without listing its event
    among the records used."""
    result = persona_time_prompt(rich, "2026-12-01", k_epoch=0)
    assert "last together 2024-08-10: Helped to organise the sibling's wedding" in result["text"]
    assert "wedding" in result["used"]["events"]


def test_the_simulator_gives_the_prompt_of_its_personas(rich_data, rich) -> None:
    sim = PersonaSimulator({"persona_rich": rich_data})
    out = sim.persona_prompt("persona_rich", "2026-12-01", query="push notifications", lang="ru")
    assert out == persona_time_prompt(rich, "2026-12-01", query="push notifications", lang="ru")
    assert sim.selfhood("persona_rich") is sim.selfhood("persona_rich")
