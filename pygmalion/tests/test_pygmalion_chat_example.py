"""The chat example (``examples/chat.py``), offline: a made-up model answers and writes the exchange down."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from pygmalion import Store

_SPEC = importlib.util.spec_from_file_location("pygmalion_chat_example",
                                               Path(__file__).resolve().parents[1] / "examples" / "chat.py")
chat = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chat)  # type: ignore[union-attr]


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 3, 2, 9, 0)

    def __call__(self) -> datetime:
        self.now += timedelta(minutes=7)
        return self.now


def model(notes):
    """A model that answers plainly and writes down each exchange with ``notes(words)``; it keeps what it was sent."""
    sent: list[list[dict[str, str]]] = []

    def complete(messages):
        sent.append(messages)
        last = messages[-1]["content"]
        if last.startswith("You keep the memory"):
            words = last.rsplit("\nAda: ", 1)[1].split("\nAssistant:", 1)[0]
            return notes(words)
        if last.startswith("You are summarizing") or "summary" in last.lower():
            return "Ada spoke with the assistant about her move and her work."
        return "Noted."
    complete.sent = sent  # type: ignore[attr-defined]
    return complete


def tidy(words: str) -> str:
    if "Kazan" in words:
        return json.dumps({"user": "Ada said that she moved to Kazan for a job at a ferry company",
                           "assistant": "The assistant congratulated Ada on the move",
                           "facts": [{"topic": "city", "value": "Kazan"}, {"topic": "work", "value": "ferry company"}],
                           "preferences": [], "salience": 0.8})
    if "quit" in words:
        return "```json\n" + json.dumps({"user": "Ada said that she left the ferry company",
                                         "assistant": "The assistant asked Ada what comes next",
                                         "facts": [{"topic": "work", "value": None}],
                                         "preferences": [{"topic": "coffee", "value": "likes it black"}],
                                         "salience": 0.6}) + "\n```"
    return json.dumps({"user": "Ada asked where she lives", "assistant": "The assistant reminded Ada",
                       "facts": [], "preferences": [], "salience": 0.3})


def test_a_chat_answers_from_memory_and_writes_each_exchange_down_in_the_third_person() -> None:
    st, complete = Store(), model(tidy)
    c = chat.Chat(st, complete, user="u_ada", name="Ada", born="1991", clock=Clock())
    assert c.reply("I moved to Kazan, I work at a ferry company now") == "Noted."
    c.reply("I quit the ferry company")
    assert c.facts() == {"city": {"topic": "city", "value": "Kazan", "since": "2026-03-02T09:21",
                                  "event": c.facts()["city"]["event"]}}  # work no longer holds
    c.reply("Where do I live?")
    system = complete.sent[-2][0]["content"]  # the last answer's context
    assert "## Current facts" in system and "city: Kazan" in system and "ferry company" not in system.split(
        "## Current facts")[1].split("##")[0]
    assert len(complete.sent[-2]) == 1 + 4 + 1  # the context, this session's last turns, the message
    ada = st.persona("u_ada")
    assert [e.text for e in ada.events][:2] == ["Ada said that she moved to Kazan for a job at a ferry company",
                                                "Ada said that she left the ferry company"]
    assert ada.events[0].quote == "I moved to Kazan, I work at a ferry company now"  # her words, as the quote
    assert ada.events[0].salience == 0.8 and ada.synthetic is False and ada.consent["scope"] == "assistant memory"
    assert ada.preferences("2026-03-03")["coffee"]["value"] == "likes it black"


@pytest.mark.parametrize("notes", [
    lambda words: json.dumps({"user": "I moved to Kazan", "assistant": "Congratulated her", "facts": [],
                              "preferences": [], "salience": 0.5}),  # the first person
    lambda words: "Sure! Ada moved.",  # not JSON
    lambda words: json.dumps({"user": "Ada moved", "assistant": "Noted it", "facts": [{"topic": "", "value": 1}],
                              "preferences": [], "salience": "high"}),  # not a salience
])
def test_what_the_model_writes_wrongly_is_recorded_plainly_with_the_words_kept(notes) -> None:
    st = Store()
    c = chat.Chat(st, model(notes), user="u_ada", name="Ada", born="1991-05-04", clock=Clock())
    c.reply("I moved to Kazan")
    [e] = st.persona("u_ada").events
    assert e.text == "Ada wrote to Assistant" and e.quote == "I moved to Kazan" and not e.facts


def test_a_new_user_needs_a_birth_year_and_the_assistant_is_met_once() -> None:
    st = Store()
    with pytest.raises(ValueError, match="--born"):
        chat.Chat(st, model(tidy), user="u_new", clock=Clock())
    chat.Chat(st, model(tidy), user="u_ada", born="1991", clock=Clock())
    chat.Chat(st, model(tidy), user="u_ada", clock=Clock())  # a second session: already met
    assert list(st.persona("asst").linked().values()) == ["u_ada"]


def test_sleep_writes_the_summaries_and_falls_back_when_the_models_cannot_be_kept() -> None:
    st, clock = Store(), Clock()
    c = chat.Chat(st, model(tidy), user="u_ada", name="Ada", born="1991", clock=clock)
    c.reply("I moved to Kazan, I work at a ferry company now")
    clock.now += timedelta(days=2)
    assert c.sleep() > 0
    first = chat.Chat(st, lambda m: "I talked with Ada." if "summar" in m[-1]["content"].lower() else "Noted.",
                      user="u_ada", clock=clock)
    first.reply("Hello again")
    clock.now += timedelta(days=2)
    assert first.sleep() > 0  # the model's summary is in the first person: the extractive one is written


def test_the_client_posts_to_the_server_with_the_key_and_drops_the_think_block() -> None:
    calls = []

    def post(url, headers, body):
        calls.append((url, headers, json.loads(body)))
        return {"choices": [{"message": {"content": "<think>x</think> Hello"}}]}

    complete = chat.chat_client("http://127.0.0.1:8000/v1/", "m", "k-local", post=post)
    assert complete([{"role": "user", "content": "hi"}]) == "Hello"
    url, headers, body = calls[0]
    assert url == "http://127.0.0.1:8000/v1/chat/completions" and headers["Authorization"] == "Bearer k-local"
    assert body["model"] == "m" and body["temperature"] == 0
    chat.chat_client("http://127.0.0.1:8000/v1", "m", post=post)([{"role": "user", "content": "hi"}])
    assert "Authorization" not in calls[1][1]  # no key: none sent


def test_two_messages_in_one_second_still_see_each_other() -> None:
    """Regression: the second of two messages sent within a second did not see the first, nor the assistant its
    user right after they met, because a record is known only after the moment it began."""
    st = Store()
    c = chat.Chat(st, model(tidy), user="u_ada", name="Ada", born="1991", clock=lambda: datetime(2026, 3, 2, 9, 0, 0, 5))
    c.reply("I moved to Kazan, I work at a ferry company now")
    c.reply("Where do I live?")
    assert c.facts()["city"]["value"] == "Kazan" and "city: Kazan" in c.last_context
    assert "user, since 2026-03-02T09:00" in c.last_context  # the relation, met a second before
