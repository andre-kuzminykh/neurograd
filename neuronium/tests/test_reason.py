"""The reasoning graph inside an llm operation: each strategy's shape, answer extraction and the saved thoughts."""
from __future__ import annotations

import pytest

from neuronium.models.base import Declined
from neuronium.reason.thoughts import answer_of


def test_answer_marker() -> None:
    assert answer_of("step 1\nstep 2\nANSWER: 42") == "42"
    assert answer_of("no marker") == "no marker"
    assert answer_of("ANSWER: a\nlater ANSWER: b") == "b"


def test_offline_is_always_direct(engine) -> None:
    res = engine.think("What is 2+2?", strategy="got")
    assert res["strategy"] == "direct" and res["answer"].startswith("[offline model]")


def test_cot(make_engine) -> None:
    e, model = make_engine({"thought.cot": "Two and two make four.\nANSWER: 4"})
    res = e.think("What is 2+2?", strategy="cot")
    assert res["answer"] == "4"
    assert [n["kind"] for n in res["graph"]["nodes"]] == ["chain", "answer"]
    assert e.runs.thoughts(res["run_id"])[0]["graph"]["strategy"] == "cot"


def test_a_model_that_may_not_be_asked_for_its_reasoning_is_asked_for_the_answer(make_engine) -> None:
    """Regression: the step failed four times over, and the task with it."""
    def no(request) -> str:
        raise Declined("the provider's safeguard declined this request (reasoning_extraction)")

    e, model = make_engine({"thought.cot": no, "thought.generate": no, "thought.direct": "4"})
    res = e.think("What is 2+2?", strategy="cot")
    assert res["answer"] == "4" and res["strategy"] == "direct"
    assert model.purposes() == ["thought.cot", "thought.direct"] and "step by step" not in str(model.calls[1].messages)
    said = e.events.of_run(res["run_id"], ("thought.declined",))[0]["data"]
    assert said["strategy"] == "cot" and "reasoning_extraction" in said["error"]
    assert e.think("What is 2+3?", strategy="got")["answer"] == "4"
    assert model.purposes().count("thought.generate") == 0  # it is not asked for its reasoning again

    e, model = make_engine({"thought": no})  # what it will not answer either way is said, not made up
    with pytest.raises(Declined):
        e.think("What is 2+2?", strategy="cot")


def test_self_consistency_votes(make_engine) -> None:
    e, model = make_engine({"thought.generate": ["ANSWER: 4", "ANSWER: 4", "ANSWER: 5"]})
    res = e.think("2+2?", strategy="sc", k=3)
    assert res["answer"] == "4"
    assert any(n["kind"] == "vote" and n["text"].startswith("2/3") for n in res["graph"]["nodes"])
    assert "thought.aggregate" not in model.purposes()


def test_self_consistency_merges_without_majority(make_engine) -> None:
    e, model = make_engine({"thought.generate": ["ANSWER: a", "ANSWER: b", "ANSWER: c"],
                            "thought.aggregate": "Combining: ANSWER: b"})
    assert e.think("pick", strategy="sc", k=3)["answer"] == "b"


def test_graph_of_thoughts_scores_merges_critiques_refines(make_engine) -> None:
    e, model = make_engine({
        "thought.generate": ["draft A", "draft B", "draft C"],
        "thought.score": [{"score": 3}, {"score": 9}, {"score": 6}],
        "thought.aggregate": "merged B+C\nANSWER: merged",
        "thought.critique": "Missing a unit.",
        "thought.refine": "ANSWER: merged, in metres",
    })
    res = e.think("measure it", strategy="got", k=3)
    kinds = [n["kind"] for n in res["graph"]["nodes"]]
    assert kinds == ["sample", "sample", "sample", "aggregate", "critique", "refine"]
    assert res["answer"] == "merged, in metres"
    agg = next(n for n in res["graph"]["nodes"] if n["kind"] == "aggregate")
    assert len(agg["parents"]) == 3


def test_graph_of_thoughts_stops_when_critique_is_clean(make_engine) -> None:
    e, model = make_engine({"thought.generate": "ANSWER: x", "thought.score": {"score": 5},
                            "thought.aggregate": "ANSWER: x", "thought.critique": "NO ISSUES"})
    assert e.think("q", strategy="got", k=2)["answer"] == "x"
    assert "thought.refine" not in model.purposes()


def test_tree_of_thoughts_beam(make_engine) -> None:
    e, model = make_engine({
        "thought.expand": {"steps": ["try left", "try right"]},
        "thought.score": lambda req: {"score": 9 if "right" in req.messages[-1].content else 2},
        "thought.final": "ANSWER: go right",
    })
    res = e.think("which way?", strategy="tot", k=2)
    assert res["answer"] == "go right"
    assert sum(1 for n in res["graph"]["nodes"] if n["kind"] == "step") >= 4  # two levels of expansion


@pytest.mark.parametrize("strategy,expected", [("direct", "Answer: ok"), ("heavy", "ok")])
def test_other_strategies_run(make_engine, strategy: str, expected: str) -> None:
    e, _ = make_engine({"*": "Answer: ok"})
    # direct keeps the text as written (no marker was asked for); the others extract the marked answer
    assert e.think("q", strategy=strategy, k=2)["answer"] == expected
