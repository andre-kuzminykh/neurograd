"""What a τ² train conversation may teach: the verdict of the checks code computes, never a model's judgement."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from benchmarks import tau2_agent
from benchmarks.tau2_agent import Lessons, code_verdict, reference_calls


def info(basis: list[str], **parts: object) -> NS:
    fields = {"db_check": None, "env_assertions": None, "action_checks": None, "communicate_checks": None,
              "nl_assertions": None}
    return NS(reward_basis=[NS(value=b) for b in basis], **{**fields, **parts})


def test_retail_learns_from_its_database_alone_never_from_the_judges_assertions() -> None:
    """Retail's reward is the database and assertions τ²'s LLM judge decides: the judge is left out, so a
    conversation whose database is right is right here even when the judge found an assertion unmet."""
    unmet = [NS(nl_assertion="the agent was polite", met=False, justification="model's opinion")]
    verdict, failed, judged = code_verdict(info(["DB", "NL_ASSERTION"], db_check=NS(db_match=True, db_reward=1.0),
                                                nl_assertions=unmet))
    assert (verdict, failed, judged) == (1.0, [], ["NL_ASSERTION"])
    verdict, failed, _ = code_verdict(info(["DB", "NL_ASSERTION"], db_check=NS(db_match=False, db_reward=0.0)))
    assert verdict == 0.0 and failed == ["the records at the end are not what the task required"]


def test_telecom_learns_from_the_end_state_and_the_expected_actions() -> None:
    off = NS(env_type="user", func_name="assert_mobile_data_status", arguments={"expected_status": True},
             assert_value=True, message="data is on")
    action = NS(name="enable_roaming", arguments={"customer_id": "C1"})
    verdict, failed, judged = code_verdict(info(["ENV_ASSERTION", "ACTION"],
                                                env_assertions=[NS(env_assertion=off, met=False, reward=0.0)],
                                                action_checks=[NS(action=action, action_match=False,
                                                                  action_reward=0.0)]))
    assert verdict == 0.0 and not judged
    assert failed == ['on the user\'s side, assert_mobile_data_status({"expected_status": true}) should be True '
                      "(data is on)", 'the expected call enable_roaming({"customer_id": "C1"}) was not made']


def test_airlines_information_counts_when_matched_by_code_and_not_when_a_judge_decides_it() -> None:
    told = [NS(info="the refund is $120", met=False, justification="")]
    right_db = NS(db_match=True, db_reward=1.0)
    assert code_verdict(info(["DB", "COMMUNICATE"], db_check=right_db, communicate_checks=told))[:2] == \
        (0.0, ["the customer was not told: the refund is $120"])
    assert code_verdict(info(["DB", "COMMUNICATE"], db_check=right_db, communicate_checks=told),
                        communicate="semantic") == (1.0, [], ["COMMUNICATE"])


def test_a_task_no_code_decides_teaches_nothing() -> None:
    assert code_verdict(info(["NL_ASSERTION"])) == (None, [], ["NL_ASSERTION"])
    assert code_verdict(info(["DB"]))[0] is None  # τ² could not check the database: no verdict, not a pass


def test_the_reference_calls_say_who_makes_each() -> None:
    task = NS(evaluation_criteria=NS(actions=[
        NS(name="get_customer_by_phone", arguments={"phone_number": "555"}, requestor=NS(value="assistant")),
        NS(name="toggle_airplane_mode", arguments={}, requestor="user")]))
    assert reference_calls(task) == 'agent: get_customer_by_phone({"phone_number": "555"})\n' \
                                    "customer: toggle_airplane_mode({})"
    assert reference_calls(NS(evaluation_criteria=None)) == ""


def test_a_lessons_file_belongs_to_one_domain_and_says_what_it_holds(tmp_path: Path) -> None:
    path = tmp_path / "tau2-airline-x-lessons.json"
    path.write_text(json.dumps({"domain": "airline", "learned_on": ["3", "3"], "lessons": [
        {"id": "pb-1", "text": "a", "status": "active"}, {"id": "pb-2", "text": "b", "status": "retired"}]}))
    book = Lessons(path, "airline", learn=False)
    assert book.digest()["active"] == 1 and book.digest()["retired"] == 1 and book.digest()["learned_on"] == 2
    with pytest.raises(SystemExit, match="airline's lessons, not retail's"):
        Lessons(path, "retail", learn=False)
    assert tau2_agent.taught({"verdict": 0.0, "counted": ["pb-1"], "proposals": [{"status": "applied"}]}) == \
        "verdict 0 by code, 1 lesson(s) counted, 1 of 1 new lesson(s) applied"
    assert tau2_agent.taught({"verdict": None, "skipped": "no check"}) == "learned nothing: no check"
