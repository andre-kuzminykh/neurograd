"""Reading the decision journal: loading, the effective entries, the provenance rule and the digest."""
from __future__ import annotations

import hashlib
import io
import json

import pytest

from syntropy import JOURNAL, journal, validate


def test_entries_built_by_the_fixture_follow_the_contract(entry) -> None:
    assert validate(entry("accept", task="t", output="o", rating=1.0), JOURNAL) == []


def test_load_reads_json_lines_and_validates_every_entry(tmp_path, entry) -> None:
    path = tmp_path / "journal.jsonl"
    rows = [entry("accept", task="a", output="b"), entry("reject", task="c", output="d")]
    path.write_text(json.dumps(rows[0]) + "\n\n" + json.dumps(rows[1], ensure_ascii=False) + "\n", encoding="utf-8")
    assert journal.load(path) == rows  # blank lines are skipped
    assert journal.load(str(path)) == rows
    assert journal.load(io.StringIO(path.read_text(encoding="utf-8"))) == rows
    assert journal.load(rows) == rows

    path.write_text(json.dumps(rows[0]) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        journal.load(path)
    with pytest.raises(ValueError, match="action"):
        journal.load([entry("delete")])  # never skipped silently: the slice would differ from the one named


def test_check_says_which_entry_is_wrong(entry) -> None:
    problems = journal.check([entry("accept"), entry("accept", rating=1.5), "not an entry"])
    assert problems[0].startswith("entry 1 (jr_0002)") and "above" in problems[0]
    assert problems[1].startswith("entry 2:") and "expected object" in problems[1]


def test_effective_drops_superseded_entries_and_revocations(entry) -> None:
    first = entry("accept", task="t", output="draft", rating=1.0)
    changed = entry("edit", task="t", output="draft", correction="final", supersedes=first["id"])
    approved = entry("approve", target={"kind": "proposal", "id": "prop_1"})
    revoked = entry("revoke", target={"kind": "proposal", "id": "prop_1"}, supersedes=approved["id"])
    assert journal.effective([first, changed, approved, revoked]) == [changed]


def test_effective_is_computed_before_the_origin_filter(entry) -> None:
    """A person's verdict that a later entry superseded is gone, whoever wrote the later entry."""
    person = entry("accept", task="t", output="o", rating=1.0)
    check = entry("reject", task="t", output="o", origin="agent", actor={"kind": "agent", "id": "check"},
                  supersedes=person["id"])
    assert journal.learnable([person, check]) == []


def test_only_verdicts_about_results_are_learnable(entry) -> None:
    run_verdict = entry("rate", task="t", output="o", rating=0.5)
    on_proposal = entry("reject", target={"kind": "proposal", "id": "prop_1"}, reason="not this edit")
    admitted = entry("admit", target={"kind": "artifact", "id": "art_1"})
    assert journal.learnable([run_verdict, on_proposal, admitted]) == [run_verdict]


def test_the_provenance_rule(entry) -> None:
    human = entry("accept", task="t", output="o", rating=1.0)
    simulated = entry("rate", rating=0.9, origin="simulated", actor={"kind": "plugin", "id": "pygmalion"})
    agent = entry("accept", task="t", output="o", rating=1.0, origin="agent", actor={"kind": "agent", "id": "a"})
    rows = [human, simulated, agent]
    assert journal.learnable(rows) == [human]
    assert journal.learnable(rows, allow_simulated=True) == [human, simulated]  # an agent judging itself: never
    assert journal.origins_allowed() == ("human",)
    assert journal.with_origin(rows, "agent") == [agent]


def test_the_digest_is_the_hosts_formula(entry) -> None:
    rows = [entry("edit", task="Привет", output="a", correction="б"), entry("accept", task="t", output="o")]
    blob = "\n".join(json.dumps(e, sort_keys=True, ensure_ascii=False) for e in rows)
    assert journal.digest(rows) == {"entries": 2, "first": rows[0]["id"], "last": rows[1]["id"],
                                    "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
                                    "ids": [rows[0]["id"], rows[1]["id"]], "origins": ["human"]}
    assert journal.digest([]) == {"entries": 0, "first": None, "last": None,
                                  "sha256": hashlib.sha256(b"").hexdigest(), "ids": [], "origins": []}


def test_the_wanted_answer(entry) -> None:
    assert journal.wanted_answer(entry("edit", output="a", correction=" b ")) == "b"
    assert journal.wanted_answer(entry("accept", output="o", rating=0.9)) == "o"
    assert journal.wanted_answer(entry("accept", output="o", rating=0.5)) is None
    assert journal.wanted_answer(entry("accept", output="o")) == "o"  # accepted without a grade: still "right"
    assert journal.wanted_answer(entry("accept", output="o", rating=0.5), min_rating=0.5) == "o"
    assert journal.wanted_answer(entry("reject", output="o", rating=0.0)) is None
    assert journal.wanted_answer(entry("edit", output="a", correction="  ")) is None
