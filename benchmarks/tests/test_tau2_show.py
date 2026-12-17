"""The τ² conversation printer reads a pilot's files only: rows, conversations and τ²'s task file."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks import tau2_show

LABEL = "ab-test"


def write_pilot(pilot: Path, tau2: Path) -> None:
    base = pilot / f"tau2-airline-{LABEL}"
    (pilot / f"tau2-airline-{LABEL}-neuronium").mkdir(parents=True)
    rows = [{"id": "3", "reward": 1.0, "termination": "user_stop"},  # a first try, run again
            {"id": "3", "reward": 0.0, "termination": "user_stop", "model_calls": 6, "agent_cost": 0.01,
             "guards": [{"action": "cancel_reservation({\"reservation_id\": \"AB12\"})", "allowed": False,
                         "reason": "basic economy, no insurance"},
                        {"action": "update_reservation_flights({})", "allowed": False,
                         "reason": "the check could not run", "error": "ModelError: HTTP 503"}],
             "purposes": {"verify": 1, "loop": 4, "guard": 2},
             "errors": [{"tool": "get_user_details", "error": "ToolError: no such id"},
                        {"checklist": "k1", "error": "ModelError: HTTP 503"}],
             "failed_turns": ["verify: reply declines what the rules allow"]}]
    Path(f"{base}-neuronium.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    sim = {"reward_info": {"reward": 0.0, "reward_breakdown": {"DB": 1.0, "COMMUNICATE": 0.0},
                           "db_check": {"db_match": True}, "communicate_checks": [{"info": "4", "met": False}]},
           "messages": [{"role": "assistant", "content": "Hi! How can I help you today?"},
                        {"role": "user", "content": "How many bags   can I take?"},
                        {"role": "assistant", "content": None,
                         "tool_calls": [{"name": "get_user_details", "arguments": {"user_id": "anya_1"}}]},
                        {"role": "tool", "content": "x" * 50, "error": False},
                        {"role": "tool", "tool_messages": [{"role": "tool", "content": "no such id", "error": True}]}]}
    (pilot / f"tau2-airline-{LABEL}-neuronium" / "3.json").write_text(json.dumps(sim), encoding="utf-8")
    tasks = tau2 / "data" / "tau2" / "domains" / "airline"
    tasks.mkdir(parents=True)
    (tasks / "tasks.json").write_text(json.dumps([{"id": "3", "description": {"purpose": "Checks the tier."},
                                                   "evaluation_criteria": {
                                                       "reward_basis": ["DB", "COMMUNICATE"],
                                                       "actions": [{"name": "get_user_details",
                                                                    "arguments": {"user_id": "anya_1"}}],
                                                       "communicate_info": ["4"]}}]), encoding="utf-8")


def test_tau2_show_prints_what_the_task_expected_beside_what_the_arm_did(tmp_path: Path, monkeypatch:
                                                                          pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tau2_show, "PILOT", tmp_path / "pilot")
    write_pilot(tmp_path / "pilot", tmp_path / "tau2")
    text = tau2_show.main(["--label", LABEL, "--tasks", "3,9", "--tau2", str(tmp_path / "tau2"),
                           "--tool-width", "20"])
    lines = text.splitlines()
    assert lines[:5] == ["=== task 3 ===", "expected:", "  basis: DB, COMMUNICATE",
                         '  action: get_user_details({"user_id": "anya_1"})', "  must say: 4"]
    # the row run last is the one shown, with the check's decision and the turn that failed
    assert "--- neuronium: reward 0.0, user_stop, 6 model calls, $0.01 agent" in lines
    assert "  said '4': False" in lines
    assert ('  check before write: HELD BACK cancel_reservation({"reservation_id": "AB12"}) — '
            "basic economy, no insurance") in lines
    assert "  failed turn: verify: reply declines what the rules allow" in lines
    # every message in order, a batch's results each on its own, long results cut and said so
    assert "  [1] user: How many bags can I take?" in lines
    assert '  [2] assistant → get_user_details({"user_id": "anya_1"})' in lines
    assert f"  [3] ← tool: {'x' * 20} … [+30 chars]" in lines
    assert "  [4] ← tool ERROR: no such id" in lines
    # an arm or a task with no files says so instead of failing
    assert "--- standard: not run" in lines
    assert lines[-7:] == ["=== task 9 ===", "expected:", "  (not in τ²'s task file: see --tau2 and --domain)", "",
                          "--- neuronium: not run", "", "--- standard: not run"]


def test_tau2_show_prints_a_later_trial_with_the_judges_verdicts_and_what_the_check_said_to_do_instead(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pilot = tmp_path / "pilot"
    monkeypatch.setattr(tau2_show, "PILOT", pilot)
    folder = pilot / f"tau2-retail-{LABEL}-neuronium"
    folder.mkdir(parents=True)
    rows = [{"id": "7", "reward": 1.0, "termination": "user_stop"},
            {"id": "7", "trial": 1, "reward": 0.0, "termination": "user_stop",
             "guards": [{"action": "exchange_items({})", "allowed": False, "reason": "the order is not delivered",
                         "instead": "offer to modify the pending order"}]}]
    (pilot / f"tau2-retail-{LABEL}-neuronium.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                                encoding="utf-8")
    sim = {"reward_info": {"reward": 0.0, "nl_assertions": [
        {"nl_assertion": "Agent offers to modify the order", "met": False, "justification": "it never offered"}]},
        "messages": [{"role": "user", "content": "Swap my lamp."}]}
    (folder / "7.t1.json").write_text(json.dumps(sim), encoding="utf-8")
    (folder / "7.json").write_text(json.dumps({"messages": [{"role": "user", "content": "first run"}]}),
                                   encoding="utf-8")
    lines = tau2_show.main(["--label", LABEL, "--tasks", "7", "--domain", "retail", "--arms", "neuronium",
                            "--trial", "1", "--tau2", str(tmp_path / "tau2")]).splitlines()
    assert lines[0] == "=== task 7, trial 1 ==="
    assert "--- neuronium: reward 0.0, user_stop, None model calls, $None agent" in lines
    assert "  judged 'Agent offers to modify the order': False — it never offered" in lines
    assert "    instead: offer to modify the pending order" in lines
    assert "  [0] user: Swap my lamp." in lines and "  [0] user: first run" not in lines


def test_tau2_show_brief_puts_every_task_of_the_label_on_a_few_lines_and_totals_each_arm(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tau2_show, "PILOT", tmp_path / "pilot")
    write_pilot(tmp_path / "pilot", tmp_path / "tau2")
    lines = tau2_show.main(["--label", LABEL, "--all", "--brief", "--tau2", str(tmp_path / "tau2"),
                            "--tool-width", "40"]).splitlines()
    assert lines[0] == "=== task 3 ===" and "  [1] user: How many bags can I take?" not in lines
    assert '  call: get_user_details({"user_id": "anya_1"})' in lines  # its result had no error
    assert "  model calls by purpose: loop 4, guard 2, verify 1" in lines
    # Regression (retail, task 17): a failure inside the check before a write was kept nowhere
    assert "    error: ModelError: HTTP 503" in lines
    assert "  failed call get_user_details: ToolError: no such id" in lines
    assert "  failed checklist k1: ModelError: HTTP 503" in lines
    assert lines[-3:] == ["=== totals ===",
                          "neuronium: runs 1, passed 0, database as expected 1, assertions all met 0, checks held "
                          "back 2, checks 2, failed turns 1, failed calls 2",
                          "standard: runs 0, passed 0, database as expected 0, assertions all met 0, checks held "
                          "back 0, checks 0, failed turns 0, failed calls 0"]
    with pytest.raises(SystemExit):
        tau2_show.main(["--label", LABEL])


def test_a_telecom_conversation_is_found_by_its_id_and_shows_the_customers_own_calls(tmp_path, monkeypatch) -> None:
    """Telecom's task ids hold ``[``, ``|`` and ``:``: the driver names the file after a safe form of the id
    (``tau2_agent.file_name``, the same function here), the printer finds it by the id, says what the end state was
    checked against, and marks the calls the customer made on their own phone (dual control)."""
    from benchmarks import tau2_agent

    tid = "[mobile_data_issue]airplane_mode_on|data_saver_mode_on[PERSONA:Easy]"
    assert tau2_agent.file_name(tid) == tau2_show.file_name(tid) != tid
    assert tau2_agent.file_name("8") == "8" and tau2_agent.file_name("8.t1") == "8.t1"
    assert tau2_agent.file_name(tid) != tau2_agent.file_name(tid.replace("|", "_"))
    assert all(ch.isalnum() or ch in "._-" for ch in tau2_agent.file_name(tid + ".t1"))
    folder = tmp_path / "tau2-telecom-t-neuronium"
    folder.mkdir()
    (tmp_path / "tau2-telecom-t-neuronium.jsonl").write_text(json.dumps({"id": tid, "reward": 1.0}) + "\n")
    sim = {"task_id": tid, "reward_info": {"reward": 1.0, "env_assertions": [
               {"env_assertion": {"env_type": "user", "func_name": "assert_mobile_data_status",
                                  "arguments": {"expected_status": True}, "assert_value": True}, "met": True}]},
           "messages": [{"role": "user", "content": "My data is off."},
                        {"role": "user", "tool_calls": [{"id": "u1", "name": "toggle_airplane_mode", "arguments": {}}]},
                        {"role": "tool", "id": "u1", "content": "Airplane mode is now OFF."},
                        {"role": "assistant", "content": "Is it working now?"}]}
    (folder / f"{tau2_agent.file_name(tid)}.json").write_text(json.dumps(sim))
    monkeypatch.setattr(tau2_show, "PILOT", tmp_path)
    brief = tau2_show.show("t", "telecom", ["neuronium"], [tid], tmp_path, 120, 80, brief=True)
    assert "customer call: toggle_airplane_mode" in brief and "not run" not in brief
    assert "state user.assert_mobile_data_status" in brief and ": True" in brief
