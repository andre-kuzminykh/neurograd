"""Conversations with the employees (NG-1305, NG-1307), what a crash leaves, and the common part of the channels."""
from __future__ import annotations

import json
from typing import Any

import pytest

from neuronium.channels import common
from neuronium.channels.common import Progress, apart, tables, window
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


def status(lang: str = "en", **options: Any) -> tuple[Progress, Any]:
    """A status without markup, and what tells it an event of its run: ``say(type, node, run=…, **data)``."""
    p = Progress(lambda key, values: common.STATUS[lang][key].format(**values), lambda s: s.replace("pass1", "[hidden]"),
                 lang=lang, **options)

    def say(event: str, node: str = "", /, run: str = "run_a", **data: Any) -> None:
        p.take({"type": event, "node": node, "run_id": run, "data": data})
    say("run.start", kind="agent", task="Get the terms")
    return p, say


def shown(p: Progress) -> list[str]:
    return p.render(lambda s: f"*{s}*", lambda s: f"_{s}_", lambda s: s).splitlines()[2:]


def plan(*names: str) -> dict[str, Any]:
    """A plan's shape: a chain of steps, s1, s2 …"""
    ops = [{"id": f"s{n}", "kind": "agent", "name": name} for n, name in enumerate(names, 1)]
    return {"ops": ops, "edges": [[a["id"], b["id"], "data", ""] for a, b in zip(ops, ops[1:])], "output": ops[-1]["id"]}


def test_a_status_follows_the_events_of_a_run() -> None:
    p, say = status()
    assert shown(p) == ["💭 _Thinking_"]
    say("loop.turn", n=1, ops=[{"id": "t1", "kind": "tool", "tool": "company_search"},
                               {"id": "t2", "kind": "tool", "tool": "fs_read"}], after=[])
    say("loop.call", "t1", tool="company_search")
    say("tool.call", "t1", tool="company_search", args={"query": "terms pass1"})
    assert shown(p) == ["📚 _Looking in the company's documents: terms [hidden]_"]
    say("loop.call", "t2", tool="fs_read")
    say("tool.call", "t2", tool="fs_read", args={"path": "a.md"})
    # Regression: of calls made at once, all but the last were shown as done while they still ran
    assert shown(p) == ["📚 _Looking in the company's documents: terms [hidden]_", "📄 _Reading a.md_"]
    say("loop.called", "t2", tool="fs_read", ok=False, error="no such file")
    say("loop.called", "t1", tool="company_search", ok=True)
    say("llm.call", purpose="loop")
    assert shown(p) == ["✅ 1. Looking in the company's documents: terms [hidden]", "⚠️ 2. Reading a.md", "💭 _Thinking_"]
    assert p.summary() == ["✅ 1. Looking in the company's documents: terms [hidden]"]
    p.note("st_compact", {})
    assert shown(p)[-1] == "🗜 _Compressing the conversation_"


def test_a_status_lists_a_plan_and_what_each_sub_agent_is_at_under_its_step() -> None:
    p, say = status("ru")
    say("graph.start", ops=3, shape=plan("Найти сайты", "Выписать цены", "Сравнить"))
    say("op.start", "s1", kind="agent", name="Найти сайты")
    say("tool.call", "s1", tool="web_search", args={"query": "кофемашины"})
    assert shown(p) == ["*План*", "▶️ 1. Найти сайты", "   ↳ 🔎 _Ищу в интернете: кофемашины_", "▫️ 2. Выписать цены",
                        "▫️ 3. Сравнить"]
    say("op.end", "s1", status="done")
    say("op.start", "s2", kind="agent", name="Выписать цены")
    say("op.items", "s2", items=["Ромашка", "Василёк", "Лютик"])
    for n, name in enumerate(("Ромашка", "Василёк", "Лютик")):
        say("run.start", run=f"run_{n}", kind="agent", task=f"Найди цену у {name} на сайте", parent="run_a", depth=1)
        say("child.start", "s2", child=f"run_{n}", kind="agent", task=f"Найди цену у {name} на сайте")
    say("tool.call", "t1", run="run_1", tool="http_get", args={"url": "https://vasilek.example/price"})
    say("run.start", run="run_9", kind="agent", task="Курс", parent="run_2", depth=2)  # what a sub-agent's own does is
    say("tool.call", "", run="run_9", tool="calc", args={})  # said on the line of the one that is in the step
    say("run.end", run="run_0", status="ok")
    say("op.item", "s2", index=0, ok=True)
    assert shown(p)[1:6] == ["✅ 1. Найти сайты", "▶️ 2. Выписать цены · 1/3", "   ↳ ✅ Ромашка",
                             "   ↳ 🌐 _Василёк: Открываю vasilek.example_", "   ↳ 🧮 _Лютик: Считаю_"]
    say("op.end", "s2", status="done")
    say("op.start", "s3", kind="llm", name="Сравнить")
    say("llm.call", "s3", purpose="thought.cot")  # that a model works in a step goes without saying
    assert shown(p) == ["*План*", "✅ 1. Найти сайты", "✅ 2. Выписать цены", "▶️ 3. Сравнить"]
    assert p.summary() == ["✅ 1. Найти сайты", "✅ 2. Выписать цены"]


def test_a_status_says_at_which_step_of_its_list_the_work_is() -> None:
    """NG-704: a task done by the tool loop has steps too: which one it is at, of how many, and what is ahead."""
    names = ("Найти сайты", "Выписать цены", "Сравнить", "Написать письмо")

    def steps(*states: str, **more: Any) -> dict[str, Any]:
        return {"steps": [{"id": f"step{n}", "what": name, "state": state}
                          for n, (name, state) in enumerate(zip(more.pop("names", names), states), 1)], **more}
    p, say = status("ru")
    say("loop.steps", **steps("now", "next", "next", "next"))
    say("loop.turn", n=1, ops=[{"id": "t1", "kind": "tool", "tool": "web_search"},
                               {"id": "t2", "kind": "agent", "tool": "delegate", "task": "Узнай курс"}], after=[])
    say("loop.call", "t1", tool="web_search")
    say("tool.call", "t1", tool="web_search", args={"query": "кофемашины"})
    say("loop.call", "t2", tool="delegate")
    say("run.start", run="run_b", kind="agent", task="Узнай курс", parent="run_a", depth=1)
    say("child.start", "t2", child="run_b", kind="agent", task="Узнай курс")
    say("tool.call", "", run="run_b", tool="calc", args={})
    got = shown(p)
    assert got[:2] == ["*Шаг 1 из 4*", "▶️ 1. Найти сайты"] and got[-3:] == ["▫️ 2. Выписать цены", "▫️ 3. Сравнить",
                                                                            "▫️ 4. Написать письмо"]
    assert got[2] == "   ↳ 🔎 _Ищу в интернете: кофемашины_" and got[4] == "      ↳ 🧮 _Считаю_"
    say("loop.called", "t1", tool="web_search", ok=True)
    say("loop.called", "t2", tool="delegate", ok=True)
    say("loop.steps", **steps("done", "done", "now", "next"))
    say("llm.call", purpose="loop")
    assert shown(p) == ["*Шаг 3 из 4*", "✅ 1. Найти сайты", "✅ 2. Выписать цены", "▶️ 3. Сравнить", "▫️ 4. Написать письмо"]
    assert p.summary() == ["✅ 1. Найти сайты", "✅ 2. Выписать цены"]
    say("loop.steps", **steps("done", "done", "now", "dropped", "next", names=(*names, "Показать таблицу"), add=["step5"],
                              drop=["step4"], why="Письмо не нужно"))
    assert shown(p) == ["*Шаг 3 из 4*", "✅ 1. Найти сайты", "✅ 2. Выписать цены", "▶️ 3. Сравнить", "▫️ 4. Показать таблицу", "",
                        "🔁 Список шагов изменился: Письмо не нужно (+1 −1)"]
    say("loop.steps", **steps("done", "done", "done", "dropped", "done", names=(*names, "Показать таблицу")))
    say("llm.call", purpose="verify")
    assert shown(p)[0] == "*Шаг 4 из 4*" and shown(p)[-1] == "🔍 _Проверяю результат_"


def test_of_many_sub_agents_a_status_names_those_at_work() -> None:
    p, say = status()
    say("graph.start", ops=1, shape=plan("Ask each shop"))
    say("op.start", "s1", kind="agent", name="Ask each shop")
    say("op.items", "s1", items=[f"shop {n}" for n in range(20)])
    for n in range(8):
        say("run.start", run=f"run_{n}", kind="agent", task=f"Ask shop {n}", parent="run_a", depth=1)
        say("child.start", "s1", child=f"run_{n}", kind="agent", task=f"Ask shop {n}")
    for n in range(6):
        say("run.end", run=f"run_{n}", status="ok")
        say("op.item", "s1", index=n, ok=True)
    assert shown(p)[1:] == ["▶️ 1. Ask each shop · 6/20", "   ↳ ✅ 6/20", "   ↳ 💭 _6: Thinking_", "   ↳ 💭 _7: Thinking_"]


def test_a_status_says_why_the_plan_was_rebuilt_and_never_quotes_a_tool_to_an_employees_guest() -> None:
    mine, tell = status()
    theirs, tell_them = status(whys=False)
    for p, say in ((mine, tell), (theirs, tell_them)):
        say("graph.start", ops=2, shape=plan("Read the page", "Answer"))
        say("op.start", "s1", kind="agent", name="Read the page")
        say("op.end", "s1", status="failed", error="403 for pass1")
        new = plan("Read its copy", "Answer")
        say("repair", "s1", action="replace", why="403 for pass1", shape=new)
        say("op.start", "s1", kind="agent", name="Read its copy")
        assert shown(p)[:3] == ["*Plan*", "▶️ 1. Read its copy", "▫️ 2. Answer"]  # it stands where the other stood
    assert shown(mine)[-1] == "🔁 The step is replaced: 403 for [hidden] (+1 −1)"
    assert shown(theirs)[-1] == "🔁 The step is replaced (+1 −1)"
    tell("approval.asked", "s1", tool="shell", risk="exec")
    assert shown(mine)[-1] == "⏳ _Waiting for your answer below_"
    tell("approval.answered", "s1", tool="shell", allowed=True)
    tell("person.heard", n=[1], text="only in euros", plan=True)
    assert shown(mine)[-1] == "➕ _Taking into account: only in euros_"


def test_a_status_lists_the_other_ways_tried_and_a_learned_procedures_own_steps() -> None:
    p, say = status()
    say("ways.start", steps=2, answer="No price.")
    say("ways.proposed", ways=[{"side": "method", "change": "Ask a second shop"}, {"side": "knowledge", "change": "Say lamp"}])
    say("run.start", run="run_m", kind="try", task="Get the terms", parent="run_a", depth=1)
    say("child.start", child="run_m", kind="try", task="Get the terms")
    p.take({"type": "ways.try", "run_id": "run_a", "data": {"id": "method", "run": "run_m", "change": "Ask a second shop"}})
    say("tool.call", "t1", run="run_m", tool="web_search", args={"query": "lamp"})
    assert shown(p) == ["*Other ways*", "▶️ 1. Ask a second shop", "   ↳ 🔎 _Searching the web: lamp_", "▫️ 2. Say lamp"]
    p, say = status()  # a skill learned from the tool loop is one step that runs the loop again: its calls say more
    say("skill.selected", skill="phone-prices")
    say("graph.start", ops=1, shape=plan("procedure"))
    say("op.start", "s1", kind="agent", name="procedure")
    say("run.start", run="run_p", kind="agent", task="Get the terms", parent="run_a", depth=1)
    say("child.start", "s1", child="run_p", kind="agent", task="Get the terms")
    say("loop.turn", run="run_p", n=1, ops=[{"id": "t1", "kind": "tool", "tool": "fs_read"}], after=[])
    say("loop.call", "t1", run="run_p", tool="fs_read")
    say("tool.call", "t1", run="run_p", tool="fs_read", args={"path": "a.md"})
    assert shown(p) == ["📄 _Reading a.md_", "🧩 _Using the skill «phone-prices»_"]


def test_names_that_begin_and_end_alike_are_told_by_what_differs() -> None:
    assert apart(["Find the price of apples today", "Find the price of red pears today"]) == ["apples", "red pears"]
    assert apart(["One"]) == ["One"] and apart(["a b", "a"]) == ["a b", "a"] and apart(["x y", "x y"]) == ["x y", "x y"]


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
