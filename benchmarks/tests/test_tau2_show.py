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
                         "reason": "basic economy, no insurance"}],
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
