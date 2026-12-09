"""Training data for a closed perimeter: supervised examples, preference pairs and binary feedback."""
from __future__ import annotations

import json

import pytest

from syntropy import binary_feedback, export, journal, preference_pairs, sft_examples


@pytest.fixture
def entries(entry):
    return [
        entry("edit", task="Write a greeting for Acme", output="hey acme", correction="Dear Acme team, welcome."),
        entry("edit", task="Fix the typo", output="same text", correction="same text"),  # an edit that changed nothing
        entry("accept", task="Summarize the Q3 report", output="Q3 sales rose 4%.", rating=1.0),
        entry("accept", task="Translate the invoice", output="Rechnung", rating=0.5),
        entry("reject", task="Draft the refund policy", output="No refunds.", rating=0.0),
        entry("rate", task="Plan the offsite", output="Somewhere warm.", rating=0.5),
        entry("accept", task="Write a greeting for Globex", output="Dear Globex team.", rating=1.0,
              origin="simulated", actor={"kind": "plugin", "id": "pygmalion"}),
    ]


def test_sft_examples_come_from_edits_and_good_accepts(entries) -> None:
    rows = sft_examples(entries)
    assert [r["messages"][-1]["content"] for r in rows] == ["Dear Acme team, welcome.", "same text",
                                                             "Q3 sales rose 4%."]
    assert rows[0]["messages"] == [{"role": "user", "content": "Write a greeting for Acme"},
                                   {"role": "assistant", "content": "Dear Acme team, welcome."}]
    with_system = sft_examples(entries, system="You write for a logistics company.")
    assert with_system[0]["messages"][0] == {"role": "system", "content": "You write for a logistics company."}
    assert set(rows[0]) == {"messages"}  # the format's keys only: provenance lives in export.json


def test_preference_pairs_come_from_edits(entries) -> None:
    assert preference_pairs(entries) == [{"prompt": "Write a greeting for Acme", "chosen": "Dear Acme team, welcome.",
                                          "rejected": "hey acme"}]


def test_binary_feedback_comes_from_accepts_and_rejects(entries) -> None:
    assert binary_feedback(entries) == [
        {"prompt": "Summarize the Q3 report", "completion": "Q3 sales rose 4%.", "label": True},
        {"prompt": "Draft the refund policy", "completion": "No refunds.", "label": False},
    ]  # the lukewarm accept and the middling rating say neither "good" nor "bad"


def test_datasets_follow_the_provenance_rule(entries) -> None:
    assert "Dear Globex team." not in json.dumps(sft_examples(entries))
    allowed = sft_examples(entries, allow_simulated=True)
    assert allowed[-1]["messages"][-1]["content"] == "Dear Globex team."


def test_superseded_verdicts_are_not_exported(entry) -> None:
    first = entry("accept", task="Write a greeting for Acme", output="Hi", rating=1.0)
    later = entry("reject", task="Write a greeting for Acme", output="Hi", rating=0.0, supersedes=first["id"])
    assert binary_feedback([first, later]) == [{"prompt": "Write a greeting for Acme", "completion": "Hi",
                                                "label": False}]


def test_export_writes_the_files_and_their_provenance(tmp_path, entries) -> None:
    summary = export(entries, tmp_path / "out")
    folder = tmp_path / "out"
    lines = {name: (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
             for name in ("sft", "pairs", "binary")}
    assert {k: len(v) for k, v in lines.items()} == {"sft": 3, "pairs": 1, "binary": 2}
    assert json.loads(lines["pairs"][0])["chosen"] == "Dear Acme team, welcome."
    on_disk = json.loads((folder / "export.json").read_text(encoding="utf-8"))
    assert on_disk == summary
    assert summary["journal"] == journal.digest(journal.learnable(entries))
    assert summary["journal"]["origins"] == ["human"]
    assert summary["counts"] == {"sft": 3, "pairs": 1, "binary": {"true": 1, "false": 1}}
    assert summary["sources"]["pairs"] == [entries[0]["id"]]
    assert summary["sources"]["binary"] == [entries[2]["id"], entries[4]["id"]]
    assert "not done by Syntropy" in summary["training"]


def test_an_invalid_journal_is_refused(entry) -> None:
    with pytest.raises(ValueError, match="not a valid journal"):
        sft_examples([entry("accept", origin="dreamed")])
