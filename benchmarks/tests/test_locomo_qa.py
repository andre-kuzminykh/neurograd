"""LoCoMo answers, offline: the authors' scoring, the contexts a model is shown, and a run with a made-up model."""
from __future__ import annotations

import json

import pytest

from benchmarks import locomo_qa
from benchmarks.tests.test_locomo import SAMPLE


def same(w: str) -> str:
    return w


def test_answers_are_normalized_and_scored_as_the_authors_score_them() -> None:
    assert locomo_qa.normalize("The cat, and a Dog!") == "cat dog"
    assert locomo_qa.f1_score("a greyhound", "Greyhound", same) == 1.0
    assert locomo_qa.f1_score("a big greyhound", "greyhound", same) == pytest.approx(2 / 3)
    assert locomo_qa.score(4, "nothing alike", "greyhound", same) == 0.0
    # multi-hop: each part of the gold answer matched with the best part of the answer, then averaged
    assert locomo_qa.score(1, "Pixel, kayak", "kayak, cello", same) == pytest.approx(0.5)
    # open-domain: only the gold answer before ";" counts
    assert locomo_qa.score(3, "likely yes", "likely yes; she said so twice", same) == 1.0
    # adversarial: the answer must say the conversation does not tell
    assert locomo_qa.score(5, "Not mentioned in the conversation", None, same) == 1.0
    assert locomo_qa.score(5, "a greyhound", None, same) == 0.0
    stems = {"adopting": "adopt", "adopted": "adopt"}
    assert locomo_qa.f1_score("adopting", "adopted", lambda w: stems.get(w, w)) == 1.0  # with a stemmer, as theirs


def test_without_nltk_the_result_says_its_words_were_not_stemmed(monkeypatch) -> None:
    import builtins

    real = builtins.__import__

    def no_nltk(name, *args, **kwargs):
        if name.startswith("nltk"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_nltk)
    name, stem = locomo_qa.stemmer()
    assert name == "none" and stem("adopting") == "adopting"


def test_a_judges_reply_is_read_only_when_it_is_one_verdict() -> None:
    assert locomo_qa.verdict("CORRECT") == 1.0 and locomo_qa.verdict("wrong.") == 0.0
    assert locomo_qa.verdict("Correct, not wrong") is None and locomo_qa.verdict("maybe") is None


def test_the_full_transcript_is_dated_by_session_and_keeps_the_latest_when_cut() -> None:
    whole = locomo_qa.transcript(SAMPLE)
    assert "DATE: 1:56 pm on 8 May, 2023\nCONVERSATION:\nAda said, \"I'm adopting a greyhound" in whole
    assert "and shared a photo of a red kayak." in whole
    cut = locomo_qa.transcript(SAMPLE, 300)
    assert len(cut) <= 300 and cut.endswith("The greyhound is called Pixel.\"")


def test_a_run_asks_each_question_with_its_context_and_scores_the_answers() -> None:
    asked: list[str] = []
    gold = {q["question"]: q.get("answer") for q in SAMPLE["qa"]}

    def model(prompt: str) -> str:
        asked.append(prompt)
        question = prompt.rsplit("Question: ", 1)[1].split(" Use the dates", 1)[0].removesuffix(" Short answer:")
        return str(gold.get(question.strip()) or "")

    def judge(prompt: str) -> str:
        return "CORRECT" if "Answer: Friday" in prompt else "WRONG"

    result = locomo_qa.run([SAMPLE], model, judge=judge, workers=2)
    rows = {r["question"]: r for r in result["rows"]}
    assert set(rows) == {"What dog is Ada adopting?", "When was Bo's cello recital?", "What is the greyhound called?"}
    assert all(r["f1"] == 1.0 for r in rows.values())  # the gold answers, said back
    assert rows["When was Bo's cello recital?"]["judge"] == 1.0 and rows["What dog is Ada adopting?"]["judge"] == 0.0
    assert result["results"]["f1"]["all"]["mean"] == 1.0 and result["results"]["judge"]["all"]["n"] == 3
    temporal = next(p for p in asked if "Question: When was Bo's cello recital?" in p)
    assert temporal.endswith(locomo_qa.TEMPORAL + " Short answer:") and "Ada to Bo" in temporal  # the persona's records
    assert "## " in temporal and "DATE:" not in temporal  # a persona-time prompt, not the transcript

    asked.clear()
    full = locomo_qa.run([SAMPLE], model, context="full", categories=[4])
    assert full["questions"] == 1 and asked[0].startswith("Below is a conversation between two people: Ada and Bo")
    with pytest.raises(ValueError, match="context"):
        locomo_qa.run([SAMPLE], model, context="everything")


def test_the_host_context_searches_the_passages_too() -> None:
    result = locomo_qa.run([SAMPLE], lambda p: "Pixel", context="pygmalion+host", categories=[1])
    assert result["questions"] == 1 and result["rows"][0]["f1"] == 1.0


def test_the_command_reads_the_key_from_the_environment_and_keeps_the_answers_out_of_the_results(
        tmp_path, monkeypatch) -> None:
    data = tmp_path / "locomo10.json"
    data.write_text(json.dumps([SAMPLE]), encoding="utf-8")
    seen: dict[str, str] = {}

    def fake_client(base_url, model, key="", **_):
        seen[model] = key
        return lambda prompt: "a greyhound"

    saved: dict[str, dict] = {}
    monkeypatch.setattr(locomo_qa, "client", fake_client)
    monkeypatch.setattr(locomo_qa, "save", lambda name, result: saved.setdefault(name, result) and tmp_path / name)
    monkeypatch.setattr(locomo_qa, "CACHE", tmp_path)
    monkeypatch.setenv("LOCAL_KEY", "k-local")
    assert locomo_qa.main(["--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--key-env", "LOCAL_KEY",
                           "--data", str(data), "--label", "t"]) == 0
    assert seen == {"m": "k-local"}
    result = saved["locomo-qa-t"]
    assert "rows" not in result and "greyhound" not in json.dumps(result)  # no text of the data in the scores
    assert (tmp_path / "locomo-qa" / "t.jsonl").read_text(encoding="utf-8").count("\n") == 3
