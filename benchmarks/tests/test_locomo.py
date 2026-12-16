"""The LoCoMo measure's own logic, offline, on a made-up conversation in the dataset's shape."""
from __future__ import annotations

import json
from datetime import datetime

import pytest

from benchmarks import locomo

SAMPLE = {
    "sample_id": "conv-x",
    "conversation": {
        "speaker_a": "Ada", "speaker_b": "Bo",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [
            {"speaker": "Ada", "dia_id": "D1:1", "text": "I'm adopting a greyhound next week, we met her today!"},
            {"speaker": "Bo", "dia_id": "D1:2", "text": "Your greyhound sounds lovely. My cello recital is Friday."},
            {"speaker": "Ada", "dia_id": "D1:3", "text": "Look at this", "blip_caption": "a photo of a red kayak"},
        ],
        "session_2_date_time": "10:37 am on 27 June, 2023",
        "session_2": [
            {"speaker": "Bo", "dia_id": "D2:1", "text": "The recital went well, our teacher cried."},
            {"speaker": "Ada", "dia_id": "D2:2", "text": "Congratulations! The greyhound is called Pixel."},
        ],
    },
    "qa": [
        {"question": "What dog is Ada adopting?", "answer": "a greyhound", "evidence": ["D1:1"], "category": 4},
        {"question": "When was Bo's cello recital?", "answer": "Friday", "evidence": ["D1:2", "D:2:1"],
         "category": 2},
        {"question": "What is the greyhound called?", "answer": "Pixel", "evidence": ["D2:2; D1:1"], "category": 1},
        {"question": "What did Bo adopt?", "adversarial_answer": "a greyhound", "evidence": ["D1:1"],
         "category": 5},
        {"question": "Unanswerable", "answer": "", "evidence": ["D", "D9:9"], "category": 3},
    ],
}


def test_dates_and_evidence_are_read_as_the_data_writes_them() -> None:
    assert locomo.when("1:56 pm on 8 May, 2023") == datetime(2023, 5, 8, 13, 56)
    assert locomo.when("10:37  am on 27 June, 2023") == datetime(2023, 6, 27, 10, 37)
    turns = ["D1:1", "D1:2", "D2:1", "D11:26"]
    assert locomo.evidence(["D:11:26", "D1:2; D2:1", "D1:1 D9:9", "D", "D1:1"], turns) == [
        "D11:26", "D1:2", "D2:1", "D1:1"]


def test_a_turn_is_kept_in_the_third_person_with_its_words_as_the_quote() -> None:
    assert locomo.third_person("I'm sure we met; your dog likes me. You'd agree, US rules.", "Ada", "Bo") == (
        "Ada is sure Ada and Bo met; Bo's dog likes Ada. Bo would agree, US rules.")
    text, quote = locomo.turn_record(SAMPLE["conversation"]["session_1"][2], "Bo")
    assert text == "Ada to Bo: Look at this [shares a photo: a photo of a red kayak]" and quote == "Look at this"


def test_a_conversation_becomes_two_personas_who_met() -> None:
    conv = locomo.build(json.loads(json.dumps(SAMPLE)))
    memory = conv["memory"]
    a, b = memory.persona("a"), memory.persona("b")
    assert (a.name, b.name) == ("Ada", "Bo") and memory.scopes("a") == ["self", "with:b", "all"]
    assert [e.id for e in a.events] == ["D1:1", "D1:2", "D1:3", "D2:1", "D2:2"] == [e.id for e in b.events]
    assert a.events[1].quote == "Your greyhound sounds lovely. My cello recital is Friday."
    assert a.events[1].text.startswith("Bo to Ada: Ada's greyhound sounds lovely. Bo's cello recital")
    assert a.events[1].at == "2023-05-08T13:56:30" and conv["as_of"] == "2023-06-28T10:37:00"
    assert [q["evidence"] for q in conv["questions"]] == [["D1:1"], ["D1:2", "D2:1"], ["D2:2", "D1:1"], ["D1:1"]]
    assert conv["dropped"] == 1  # no evidence left: not scored


def test_the_measures_are_computed_and_summarized() -> None:
    result = locomo.run([json.loads(json.dumps(SAMPLE))], ks=[1, 5], budgets=[3000])
    assert (result["conversations"], result["turns"], result["questions"], result["dropped"]) == (1, 5, 4, 1)
    res = result["results"]
    assert res["search/recency/recall@1"]["1-4"]["mean"] == pytest.approx((0 + 0 + 0.5) / 3, abs=1e-4)
    assert res["search/host/recall@5"]["1-4"]["mean"] == 1.0  # five turns, k of five: every turn is in
    assert res["search/pygmalion/recall@5"]["5 adversarial"] == {"mean": 1.0, "n": 1}
    assert res["search/host/recall@1"]["4 single-hop"]["n"] == 1 and res["search/host/recall@1"]["all"]["n"] == 4
    for name in locomo.PROMPTS:
        assert 0.0 <= res[f"prompt/{name}/recall@3000"]["1-4"]["mean"] <= 1.0
    assert res["prompt/pyramid+query+host/recall@3000"]["4 single-hop"]["mean"] == 1.0
    assert "| search: host |" in locomo.table(result)


def test_a_record_counts_as_shown_by_the_part_a_prompt_keeps() -> None:
    from pygmalion._text import clip

    record = "Ada to Bo: Ada is adopting a greyhound next week, Ada and Bo met her today at the shelter by the river!"
    assert locomo.shown(f"The peak: {clip(record, 90)} (2023-05-08).", record)  # as a summary clips it
    assert not locomo.shown("Ada to Bo: Ada is adopting a cat", record)
