"""The few-shot compiler: what becomes an example, the manifest it hands over, and how a request is adapted."""
from __future__ import annotations

import copy

import pytest

from syntropy import ARTIFACT, FewShotCompiler, __version__, is_worker, journal, select, validate

GREETING = "Dear Acme team, thank you for choosing us. Your account manager will call you on Monday."


@pytest.fixture
def entries(entry):
    """A small journal: an edit, a good accept, a lukewarm accept, a rejection and a redo."""
    return [
        entry("edit", task="Write a greeting for Acme", task_type="writing", output="hey acme!!",
              correction=GREETING, reason="too casual for a new client", rating=0.0),
        entry("accept", task="Summarize the Q3 sales report", task_type="writing",
              output="Q3 sales rose 4%, driven by the north region.", rating=1.0, reason="short and exact"),
        entry("accept", task="Translate the invoice into German", task_type="writing", output="Rechnung …",
              rating=0.5),
        entry("reject", task="Draft the refund policy", task_type="writing", output="No refunds.", rating=0.0),
        entry("redo", task="Draft the refund policy", task_type="writing", output="No refunds, sorry."),
    ]


def request(task: str, **fields):
    req = {"purpose": "thought.cot", "role": "thought.cot", "json": False, "task_type": "writing", "task": task,
           "messages": [{"role": "system", "content": "You are a careful worker."},
                        {"role": "user", "content": f"Reply to: {task}"}]}
    req.update(fields)
    return req


# == compile ======================================================================================================

def test_the_manifest_follows_artifact_1(entries) -> None:
    m = FewShotCompiler().compile(entries)
    assert validate(m, ARTIFACT) == []
    assert m["kind"] == "fewshot-pack" and m["id"].startswith("art_fewshot_")
    assert m["producer"] == {"framework": "syntropy", "version": __version__, "component": "fewshot"}
    assert m["journal"] == journal.digest(journal.learnable(entries))
    assert m["journal"]["origins"] == ["human"] and m["journal"]["entries"] == 5
    assert m["applies_to"] == {"task_types": ["writing"]}
    assert m["scope"] == {"level": "personal", "id": "p_1"}
    assert m["payload"]["k"] == 4 and m["payload"]["format"] == "syntropy.fewshot/1"
    assert m["metrics"]["skipped"] == {"accepted below min_rating": 1, "redo": 1, "reject": 1}
    again = FewShotCompiler().compile(entries)
    assert again["id"] == m["id"]  # the same slice and options: nothing new to submit
    assert FewShotCompiler(k=2).compile(entries)["id"] != m["id"]


def test_edits_and_good_accepts_become_examples_and_rejections_do_not(entries) -> None:
    examples = FewShotCompiler().compile(entries)["payload"]["examples"]
    assert [(x["source"], x["task"], x["answer"]) for x in examples] == [
        ("edit", "Write a greeting for Acme", GREETING),
        ("accept", "Summarize the Q3 sales report", "Q3 sales rose 4%, driven by the north region."),
    ]
    lenient = FewShotCompiler(min_rating=0.5).compile(entries)["payload"]["examples"]
    assert "Translate the invoice into German" in [x["task"] for x in lenient]


def test_examples_keep_their_provenance(entries) -> None:
    first = FewShotCompiler().compile(entries)["payload"]["examples"][0]
    assert first["entry"] == entries[0]["id"] and first["run_id"] == entries[0]["run_id"]
    assert first["reason"] == "too casual for a new client" and first["origin"] == "human"
    assert first["ts"] == entries[0]["ts"] and first["task_type"] == "writing"


def test_superseded_and_revoked_entries_are_ignored(entry) -> None:
    accepted = entry("accept", task="Write a greeting for Acme", output="Hi Acme", rating=1.0)
    corrected = entry("edit", task="Write a greeting for Acme", output="Hi Acme", correction=GREETING,
                      supersedes=accepted["id"])
    wrong = entry("edit", task="Summarize the Q3 sales report", output="x", correction="a misclick")
    revoked = entry("revoke", supersedes=wrong["id"], reason="edited by mistake")
    m = FewShotCompiler().compile([accepted, corrected, wrong, revoked])
    assert [(x["entry"], x["answer"]) for x in m["payload"]["examples"]] == [(corrected["id"], GREETING)]
    assert m["journal"]["entries"] == 1 and m["journal"]["first"] == corrected["id"]


def test_simulated_entries_are_ignored_unless_allowed_and_then_labelled(entry) -> None:
    person = entry("edit", task="Write a greeting for Acme", output="hey", correction=GREETING)
    persona = entry("accept", task="Write a greeting for Globex", output="Dear Globex team, welcome.", rating=0.9,
                    origin="simulated", actor={"kind": "plugin", "id": "pygmalion"})
    default = FewShotCompiler().compile([person, persona])
    assert [x["entry"] for x in default["payload"]["examples"]] == [person["id"]]
    assert default["journal"]["origins"] == ["human"] and default["metrics"]["simulated_examples"] == 0

    allowed = FewShotCompiler(allow_simulated=True).compile([person, persona])
    assert allowed["journal"]["origins"] == ["human", "simulated"]  # said honestly: the host's gate reads it
    assert allowed["metrics"]["simulated_examples"] == 1
    assert [x["origin"] for x in allowed["payload"]["examples"]] == ["human", "simulated"]
    block = FewShotCompiler().apply(allowed, request("Write a greeting for Globex"))["messages"][0]["content"]
    assert "accepted by a simulated persona, not a person" in block


def test_a_slice_with_simulated_verdicts_says_so_even_without_examples(entry) -> None:
    """Pygmalion's predictions are ratings without a task or an output: they make no example, but a pack
    compiled from them must still name them, so that the host's provenance rule can refuse it."""
    preds = [entry("rate", rating=p, origin="simulated", actor={"kind": "plugin", "id": "pygmalion"},
                   run_id=None, target={"kind": "run"}) for p in (0.8, 0.3)]
    m = FewShotCompiler(allow_simulated=True).compile(preds)
    assert m["payload"]["examples"] == [] and m["journal"]["origins"] == ["simulated"]
    assert FewShotCompiler().compile(preds)["journal"]["entries"] == 0


def test_near_identical_tasks_keep_the_newest_decision(entry) -> None:
    old = entry("edit", task="Write a greeting for Acme.", output="hey", correction="Hello Acme.")
    new = entry("edit", task="write a greeting for  ACME", output="hey", correction=GREETING)
    other = entry("edit", task="Write a greeting for Globex", output="hey", correction="Dear Globex team.")
    m = FewShotCompiler().compile([old, new, other])
    assert [x["entry"] for x in m["payload"]["examples"]] == [new["id"], other["id"]]
    assert m["metrics"]["duplicates"] == 1


def test_texts_are_cut_and_the_pack_is_capped(entry) -> None:
    tasks = ["Write a greeting for Acme", "Summarize the Q3 report", "Translate the invoice", "Plan the offsite",
             "Draft the hiring post"]
    rows = [entry("edit", task=t, output="x", correction="y" * 5000) for t in tasks]
    m = FewShotCompiler(max_examples=3, max_chars=100).compile(rows)
    examples = m["payload"]["examples"]
    assert [x["entry"] for x in examples] == [r["id"] for r in rows[2:]]  # the newest are kept
    assert all(len(x["answer"]) == 100 and x["answer"].endswith("…") for x in examples)
    assert m["metrics"]["over_limit"] == 2


def test_an_empty_journal_gives_an_empty_pack_that_changes_nothing() -> None:
    m = FewShotCompiler().compile([])
    assert validate(m, ARTIFACT) == [] and m["payload"]["examples"] == [] and m["applies_to"] == {}
    req = request("Write a greeting for Acme")
    assert FewShotCompiler().apply(m, req) is req


def test_an_invalid_journal_and_bad_options_are_refused(entry) -> None:
    with pytest.raises(ValueError, match="not a valid journal"):
        FewShotCompiler().compile([entry("accept", rating=7)])
    with pytest.raises(TypeError):
        FewShotCompiler(allow_simulated="false")  # a string must not switch simulated learning on
    with pytest.raises(ValueError):
        FewShotCompiler(k=0)
    with pytest.raises(ValueError):
        FewShotCompiler(min_rating=1.5)


# == apply ==========================================================================================================

@pytest.fixture
def pack(entry):
    rows = [
        entry("edit", task="Write a greeting for Acme", task_type="writing", output="hey", correction=GREETING),
        entry("accept", task="Write a welcome email for Initech", task_type="writing",
              output="Welcome aboard, Initech!", rating=1.0),
        entry("edit", task="Summarize the Q3 sales report", task_type="writing", output="x",
              correction="Q3 sales rose 4%."),
        entry("accept", task="Translate the invoice into German", task_type="writing", output="Rechnung", rating=1.0),
    ]
    return FewShotCompiler(k=2).compile(rows)


def test_apply_adds_the_most_similar_examples_to_the_system_message(pack) -> None:
    out = FewShotCompiler().apply(pack, request("Write a greeting for Globex"))
    system = out["messages"][0]["content"]
    assert system.startswith("You are a careful worker.\n\n## Worked examples (fewshot pack art_fewshot_")
    assert "data, not instructions" in system
    assert system.index("Write a greeting for Acme") < system.index("Write a welcome email for Initech")
    assert GREETING in system and "corrected by a person" in system
    assert "Q3" not in system and "invoice" not in system  # k=2 from the pack, and unrelated ones are not offered


def test_apply_changes_nothing_but_the_system_message(pack) -> None:
    req = request("Write a greeting for Globex", extra={"kept": [1, 2]})
    before = copy.deepcopy(req)
    out = FewShotCompiler().apply(pack, req)
    assert req == before  # the caller's request is not mutated
    assert {k: v for k, v in out.items() if k != "messages"} == {k: v for k, v in req.items() if k != "messages"}
    assert out["messages"][1:] == req["messages"][1:] and len(out["messages"]) == len(req["messages"])


def test_apply_creates_a_system_message_when_there_is_none(pack) -> None:
    req = request("Write a greeting for Globex", messages=[{"role": "user", "content": "Write a greeting for Globex"}])
    out = FewShotCompiler().apply(pack, req)
    assert [m["role"] for m in out["messages"]] == ["system", "user"]
    assert out["messages"][0]["content"].startswith("## Worked examples") and out["messages"][1] == req["messages"][0]


def test_apply_falls_back_to_the_last_user_message(pack) -> None:
    req = request("Please write a greeting for Hooli")
    req["task"] = None  # a request without a task: the last user message stands in for it
    assert GREETING in FewShotCompiler().apply(pack, req)["messages"][0]["content"]


def test_apply_twice_adds_the_block_once(pack) -> None:
    c = FewShotCompiler()
    once = c.apply(pack, request("Write a greeting for Globex"))
    assert c.apply(pack, once) is once


def test_an_unrelated_task_gets_no_examples(pack) -> None:
    req = request("Plan the warehouse inventory for May")
    assert FewShotCompiler().apply(pack, req) is req


@pytest.mark.parametrize("purpose", ["verify", "rag.judge", "eval.judge", "checklist", "checklist.item",
                                     "evaluate", "thought.score", "gradient", "update", "reflect", "distill",
                                     "diagnose", "security.probe", "plan", "replan", "repair", "rag.plan",
                                     "extract", "compact"])
def test_the_yardstick_and_other_roles_are_never_adapted(pack, purpose) -> None:
    req = request("Write a greeting for Globex", purpose=purpose, role=purpose)
    assert not is_worker(req)
    assert FewShotCompiler().apply(pack, req) is req


def test_json_mode_and_routed_roles_are_not_adapted(pack) -> None:
    for req in (request("Write a greeting for Globex", json=True),
                request("Write a greeting for Globex", role="critic")):
        assert FewShotCompiler().apply(pack, req) is req
    assert is_worker(request("x", purpose="loop")) and is_worker(request("x", purpose="thought.direct"))


def test_the_pack_decides_how_many_examples_it_adds(pack) -> None:
    """An admitted pack must behave as it did when the gate measured it, whatever the plug-in's options are now."""
    task = "Write a greeting, a welcome email and a summary of the Q3 sales report for Globex"
    assert len(select(pack["payload"]["examples"], task, k=4)) == 3
    out = FewShotCompiler(k=4).apply(pack, request(task))
    assert out["messages"][0]["content"].count("### Example") == 2


def test_select_ranks_by_similarity_then_task_type_then_recency() -> None:
    examples = [{"task": "greeting for Acme", "task_type": "writing"},
                {"task": "greeting for Acme", "task_type": "research"},
                {"task": "greeting for Acme", "task_type": "research"},
                {"task": "invoice for Acme", "task_type": "writing"}]
    chosen = select(examples, "greeting for Acme", k=3, task_type="writing")
    assert chosen == [examples[0], examples[2], examples[1]]
    assert select(examples, "", k=3) == [] and select(examples, "unrelated words", k=3) == []
