"""Conversations with the employees (NG-1305, NG-1307), what a crash leaves, and the common part of the channels."""
from __future__ import annotations

import json
from typing import Any

import pytest

from neuronium.channels import common
from neuronium.channels.common import Progress, moves, tables, window
from neuronium.company import Company
from neuronium.company.desk import Answered
from neuronium.company.talks import SUMMARY, Talks
from neuronium.journal import acting
from neuronium.util import now

from company import employee, person


def turn(who: Any, question: str, answer: str = "ok", eid: str = "suppliers", **kw: Any) -> dict[str, Any]:
    return {"employee": eid, "person": who.id, "question": question, "answer": answer, **kw}


# -- messages in and answers out -------------------------------------------------------------------------------------------
def test_a_message_is_taken_once_and_an_answer_is_kept_until_it_is_sent(make_company) -> None:
    c, _, _ = make_company()
    anna, t = person(c), Talks(c, "slack:T1")
    n = t.receive("m1", "D1", anna.id, {"text": "hi"})
    assert n and t.receive("m1", "D1", anna.id, {"text": "hi"}) == 0  # sent again by the messenger
    assert Talks(c, "slack:T2").receive("m1", "D1", anna.id, {}) != 0  # another line's message
    assert t.message(n)["payload"] == {"text": "hi"} and Talks(c, "slack:T2").message(n) is None
    assert t.move(n, "choosing", was="waiting") and not t.move(n, "waiting", was="steered")
    assert t.move(n, "waiting", was="choosing", payload={"text": "hi", "employee": "suppliers"})
    assert [m["id"] for m in t.messages("waiting", "D1")] == [n]
    out = t.answer("D1", "Hello!", number=n, extra={"run": "run_1"}, turn=turn(anna, "hi", "Hello!", run_id="run_1"))
    assert t.messages("waiting") == [] and t.message(n)["status"] == "done"
    assert [(o["text"], o["extra"]) for o in t.to_send()] == [("Hello!", {"run": "run_1"})]
    assert Talks(c, "slack:T2").to_send() == [] and t.turn_of("run_1")["answer"] == "Hello!"
    t.was_sent(out, ["17.1"])
    assert t.to_send() == [] and t.one_to_send(out) is None


def test_a_fact_is_claimed_and_taken_by_one(make_company) -> None:
    c, _, _ = make_company()
    one, two = Talks(c, "telegram:1"), Talks(c, "telegram:1")
    assert one.claim("D1", "ask:a", "7") and not two.claim("D1", "ask:a", "8")
    assert two.get("D1", "ask:a") == "7" and [f["key"] for f in one.facts("ask:")] == ["ask:a"]
    assert one.take("D1", "ask:a") == "7" and two.take("D1", "ask:a") == "" and one.facts("ask:") == []
    one.put("D1", "employee", "suppliers")
    one.put("D1", "employee", "")
    assert one.get("D1", "employee", "none") == "none"


# -- a conversation -----------------------------------------------------------------------------------------------------------
def test_each_employee_has_a_conversation_of_its_own_in_a_chat(make_company) -> None:
    c, _, _ = make_company()
    anna, boris, t = person(c), person(c, "Boris"), Talks(c, "slack:T1")
    employee(c)
    engine = c.engine_of("suppliers")
    t.keep_turn("C1", **turn(anna, "Who sells bolts?", "Bolt Ltd", files=["list.csv"]))
    t.keep_turn("C1", **turn(boris, "And nuts?", "Nut Ltd"))
    t.keep_turn("C1", **turn(anna, "What do I earn?", "ten", eid="payroll"))
    t.keep_turn("C2", **turn(anna, "Another thread"))
    parts, asked = t.earlier("C1", "suppliers", engine, anna)
    assert parts == ["Person: Who sells bolts?\n(files given: list.csv)\nAssistant: Bolt Ltd",
                     "Another person: And nuts?\nAssistant: Nut Ltd"]  # told apart, without a name
    assert asked == ["Who sells bolts?"] and t.earlier("C1", "suppliers", engine, anna, cap=0) == ([], [])
    t.start_anew("C1", "suppliers")
    assert t.earlier("C1", "suppliers", engine, anna) == ([], []) and t.turns("C1", "payroll")
    t.keep_turn("C2", **turn(anna, "Go on", run_id="run_1"))
    t.keep_turn("C2", **turn(anna, "Go on", "whole", run_id="run_1"), instead="run_1")  # a stopped run went on
    assert [r["answer"] for r in t.turns("C2", "suppliers")] == ["whole", "ok"]


def test_older_turns_are_summed_up_once(make_company) -> None:
    c, model, _ = make_company({"compact": "They talked of bolts."})
    anna, t, told = person(c), Talks(c, "slack:T1"), []
    employee(c)
    engine = c.engine_of("suppliers")
    for n in range(8):
        t.keep_turn("D1", **turn(anna, f"question {n}"))
    parts, _ = t.earlier("D1", "suppliers", engine, anna, cap=3, summing=lambda: told.append(1))
    assert parts[0] == f"{SUMMARY}\nThey talked of bolts." and [p.splitlines()[0] for p in parts[1:]] == [
        "Person: question 5", "Person: question 6", "Person: question 7"]
    t.earlier("D1", "suppliers", engine, anna, cap=3, summing=lambda: told.append(1))
    assert told == [1] and len([r for r in model.calls if r.purpose == "compact"]) == 1


def test_what_is_past_its_time_goes(make_company) -> None:
    c, _, clock = make_company()
    anna, t = person(c), Talks(c, "slack:T1")
    old = t.receive("m1", "D1", anna.id, {})
    t.was_sent(t.answer("D1", "a", number=old, turn=turn(anna, "q")), [])
    waits = t.receive("m2", "D1", anna.id, {})
    clock.add(31 * 86400)
    t.keep_turn("D1", **turn(anna, "new"))
    t.forget_old(0)  # 0: nothing has a time
    assert len(t.turns("D1", "suppliers")) == 2
    t.forget_old(30)
    assert [r["question"] for r in t.turns("D1", "suppliers")] == ["new"]
    assert t.message(old) is None and t.message(waits)["status"] == "waiting"  # what waits is never thrown away


# -- after a crash ---------------------------------------------------------------------------------------------------------------
def test_a_run_of_a_dead_process_is_over_and_its_question_is_taken_back(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    employee(c)
    engine = c.engine_of("suppliers")
    done = c.run(anna, "suppliers", "hi").run_id
    long_ago = "2020-01-01T00:00:00+00:00"
    for rid, owner, lease in (("run_dead", "elsewhere:1", long_ago), ("run_live", engine.runs.get(done)["owner"], now())):
        work = c.begin(anna, "suppliers", run_id=rid)
        engine.runs.start("task", kind="agent", run_id=rid, owner=owner, lease_until=lease)
        c.live.pop(work.run_id)  # as a process that was killed leaves it
        c.db.insert("approvals", {"id": f"ask_{rid}", "kind": "tool", "employee": "suppliers", "run_id": rid,
                                  "tool": "fs_write", "risk": "write", "asker": anna.id, "status": "waiting",
                                  "created": now(), "expires": c.clock() + 100})
    c.begin(anna, "suppliers", run_id="run_begun")
    c.live.pop("run_begun")
    c.db.update("work", {"run_id": "run_begun"}, {"started": long_ago})  # it never came to a run
    assert sorted(c.settle()) == ["run_begun", "run_dead"]
    assert c.work_of("run_dead")["status"] == "interrupted" and c.work_of("run_live")["status"] == "running"
    assert c.approval("ask_run_dead")["status"] == "withdrawn" and c.approval("ask_run_live")["status"] == "waiting"
    assert c.settle() == []


def test_what_a_dead_run_asked_is_not_shown_nor_answered(make_company) -> None:
    """Regression: a run stopped by closing its terminal went on asking for half an hour, and a yes to it was taken and led
    to nothing."""
    c, _, _ = make_company()
    anna = person(c)
    employee(c)
    engine = c.engine_of("suppliers")
    mine = engine.runs.get(c.run(anna, "suppliers", "hi").run_id)["owner"]
    for rid, owner, lease in (("run_a", "elsewhere:1", "2020-01-01T00:00:00+00:00"), ("run_b", mine, now()),
                              ("run_c", "elsewhere:1", "2020-01-01T00:00:00+00:00")):
        work = c.begin(anna, "suppliers", run_id=rid)
        engine.runs.start("task", kind="agent", run_id=rid, owner=owner, lease_until=lease)
        if rid != "run_c":
            c.db.insert("approvals", {"id": f"ask_{rid}", "kind": "tool", "employee": "suppliers", "run_id": rid,
                                      "tool": "fs_write", "risk": "write", "asker": anna.id, "status": "waiting",
                                      "created": now(), "expires": c.clock() + 100})
        c.live.pop(work.run_id)  # as a process that was killed, or another that lives, leaves it here
    with pytest.raises(Answered, match="withdrawn"):
        c.answer(c.me, "ask_run_a", yes=True)
    assert not [r for r in c.audit() if r["action"].startswith("approval.")]  # no yes that led to nothing
    c.db.update("approvals", {"id": "ask_run_a"}, {"status": "waiting"})
    c.db.update("work", {"run_id": "run_a"}, {"status": "running"})
    assert [r["id"] for r in c.approvals()] == ["ask_run_b"] and c.approval("ask_run_a")["status"] == "withdrawn"
    assert c.work_of("run_c")["status"] == "running"  # it asked nothing: the next start of a server sees to it
    assert c.answer(c.me, "ask_run_b", yes=True)["status"] == "allowed"


def test_another_company_object_leaves_a_live_run_alone(make_company) -> None:
    """Two processes over one file: the bot that starts does not end what the API works on."""
    c, _, _ = make_company({"loop": lambda req: seen.append(Company(c.engine).settle()) or "ok"})
    seen: list[Any] = []
    employee(c)
    assert c.run(person(c), "suppliers", "hi").status == "ok" and seen == [[]]


# -- who acts ------------------------------------------------------------------------------------------------------------------------
def test_a_decision_is_of_whoever_acts_in_the_thread(engine) -> None:
    journal = engine.journal
    with acting("p_1"):
        assert journal.write("accept", "artifact", "a")["actor"] == {"kind": "person", "id": "p_1"}
        assert journal.write("accept", "artifact", "a")["scope"]["id"] == "p_1"
        said = journal.write("admit", "artifact", "a", actor={"kind": "system", "id": "gate"})
        assert said["actor"]["id"] == "gate"
        with acting(""):  # nobody in particular: the workspace's person
            assert journal.actor["id"] == "local"
    assert journal.write("accept", "artifact", "a")["actor"]["id"] == "local"


# -- what the channels share ------------------------------------------------------------------------------------------------------
def test_the_two_languages_of_the_status_say_the_same_things() -> None:
    import re

    en, ru = common.STATUS["en"], common.STATUS["ru"]
    assert set(en) == set(ru)
    assert {k: sorted(re.findall(r"\{\w+\}", v)) for k, v in en.items()} == \
        {k: sorted(re.findall(r"\{\w+\}", v)) for k, v in ru.items()}
    assert set(common.ICONS) <= set(en)


def test_a_status_follows_the_events_of_a_run() -> None:
    p = Progress(lambda key, values: common.STATUS["en"][key].format(**values), lambda s: s.replace("pass1", "[hidden]"))
    show = lambda: p.render(lambda s: f"*{s}*", lambda s: f"_{s}_", lambda s: s).splitlines()[2:]  # noqa: E731
    assert show() == ["💭 _Thinking_"]
    search = {"type": "tool.call", "data": {"tool": "company_search", "args": {"query": "terms pass1"}}}
    assert moves(search) and not moves({"type": "tool.result", "data": {"tool": "fs_read"}})
    p.take(search, True)
    assert show() == ["📚 _Looking in the company's documents: terms [hidden]_"]
    p.take({"type": "tool.call", "data": {"tool": "fs_read", "args": {"path": "a.md"}}}, False)
    assert show() == ["✅ 1. Looking in the company's documents: terms [hidden]", "📄 _Reading a.md_"]
    p.take({"type": "plan", "data": {"graph": {"ops": [{"id": "s1", "name": "Collect"}, {"id": "s2"}]}}}, True)
    p.take({"type": "op.start", "node": "s1", "data": {}}, True)
    p.take({"type": "op.end", "node": "s2", "data": {"status": "failed"}}, False)  # a sub-run's step of the same id
    assert show()[:3] == ["*Plan*", "▶️ 1. Collect", "▫️ 2. s2"]
    p.take({"type": "op.end", "node": "s1", "data": {"status": "done"}}, True)
    assert p.summary() == ["✅ 1. Collect"]


def test_the_window_of_a_conversation_and_a_table_as_lines() -> None:
    rows = [f"{n}" * 10 for n in range(9, 0, -1)]  # newest first
    latest, older = window(rows, len, 20, 1000)
    assert latest == rows[::-1] and older == []
    latest, older = window(rows, len, 4, 1000)
    assert latest == rows[:4][::-1] and older == rows[4:][::-1]
    latest, older = window(rows, len, 7, 1000)  # two over: not worth a call yet
    assert latest == rows[::-1] and older == []
    latest, older = window(["x" * 5000, "y" * 5000], len, 20, 1000)  # the newest goes whole, whatever its length
    assert latest == ["x" * 5000] and older == ["y" * 5000]
    text = "Prices:\n\n| Item | Price |\n|---|---|\n| Bolt | 5 |\n| Nut | 3 |\n\nThat is all."
    assert json.dumps(tables(text, lambda s: f"*{s}*"), ensure_ascii=False).count("|") == 0
    assert "*" in tables(text, lambda s: f"*{s}*") and "Bolt" in tables(text, str)


@pytest.mark.parametrize("pid, there", [("1", True), (0x7FFFFFF0, False), ("", False), (None, False)])
def test_a_process_is_there_or_not(pid: Any, there: bool) -> None:
    assert common.alive(pid) is there
