"""AI employees at work (NG-1304…1307, 1311, 1312, 1317, 1345): a run of one uses exactly its own instructions, model,
tools and data, for one person, and an action waits for the yes of somebody who may give it."""
from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from neuronium.company import Company, Refused
from neuronium.company.access import Person
from neuronium.company.desk import OWN, Answered
from neuronium.skills.ir import SkillGraph

from company import employee, last, person


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"tool_calls": [{"name": name, "arguments": args}]}


def then_say(req: Any) -> Any:
    """The answer after a tool: what it returned."""
    return f"Result: {req.messages[-1].content}"


def acting(name: str, **args: Any) -> Any:
    """A model that calls one tool, and then says what it returned."""
    return lambda req: then_say(req) if req.messages[-1].role == "tool" else call(name, **args)


def system(req: Any) -> str:
    return req.messages[0].content


class Watcher:
    """A surface: it sees each approval open and close, and may answer it as somebody."""

    def __init__(self, c: Company, answer: Any = None) -> None:
        self.c, self.answer, self.seen, self.errors = c, answer, [], []
        c.surfaces.append(self)

    def opened(self, row: dict[str, Any]) -> None:
        self.seen.append(("opened", row))
        if self.answer is not None:
            threading.Thread(target=self._answer, args=(row,)).start()

    def _answer(self, row: dict[str, Any]) -> None:
        try:
            self.answer(row)
        except Exception as exc:  # noqa: BLE001 - what a surface would tell the person
            self.errors.append(exc)

    def closed(self, row: dict[str, Any]) -> None:
        self.seen.append(("closed", row))

    def states(self) -> list[tuple[str, str]]:
        return [(what, row["status"]) for what, row in self.seen]


# -- a run of an employee (NG-1304) ------------------------------------------------------------------------------------------
def test_a_run_has_exactly_the_employees_instructions_and_tools(make_company) -> None:
    c, model, _ = make_company(config={"permissions": {"mode": "auto", "allow": ["*"]}})
    (c.engine.workspace.project_root / "AGENTS.md").write_text("PROJECT RULES", encoding="utf-8")
    anna = person(c)
    employee(c, instructions="Never promise a date.", tools=["files.read", "calc", "web"], deny=["http_get"])
    r = c.run(anna, "suppliers", "When do the bolts come?")
    assert r.status == "ok" and r.output == "Hello."
    req = next(x for x in model.calls if x.purpose == "loop")
    text = system(req)
    assert "You are Suppliers" in text and "Never promise a date." in text and "PROJECT RULES" not in text
    names = {t.name for t in req.tools}
    assert {"fs_read", "calc", "ask_person"} <= names  # a question to the person is no action: every employee may ask
    assert not {"http_get", "shell", "python", "fs_write", "memory_search", "remember", "company_search"} & names
    assert c.engine.runs.get(r.run_id) is None  # it is in the employee's own memory, not in the workspace's
    assert c.engine_of("suppliers").runs.get(r.run_id)["status"] == "ok"
    work = c.works()[0]
    assert (work["employee"], work["person"], work["status"], work["tokens"] > 0) == ("suppliers", anna.id, "ok", True)


def test_an_employee_works_on_its_own_model(make_engine) -> None:
    engine, _ = make_engine(config={"model": {"provider": "openai", "name": "big", "api_key_env": "BIG_KEY"},
                                    "roles": {"critic": {"name": "judge"}, "worker": {"temperature": 0.1}},
                                    "models": {"local": {"provider": "openai-compatible", "name": "qwen", "note": "ours",
                                                         "base_url": "http://127.0.0.1:9/v1"}}})
    c = Company(engine)
    employee(c, "One", model="local")
    employee(c, "Two")
    one, two = c.engine_of("one").workspace.config, c.engine_of("two").workspace.config
    assert one["model"]["name"] == "qwen" and one["model"]["base_url"] == "http://127.0.0.1:9/v1"
    assert "api_key_env" not in one["model"]  # another provider's key is not sent to it
    assert "critic" not in one["roles"] and one["roles"]["worker"] == {"temperature": 0.1}
    assert two["model"]["name"] == "big" and two["roles"]["critic"] == {"name": "judge"}
    c.close()


def test_a_models_entry_says_how_work_is_done_on_it(make_engine) -> None:
    """NG-1304: a small model asks nobody, hands nothing on and is no judge of its own answers, while the workspace and
    everybody else in it work as before."""
    engine, _ = make_engine({"*": "ok"}, {"models": {
        "tiny": {"provider": "openai-compatible", "name": "tiny", "base_url": "http://127.0.0.1:9/v1",
                 "harness": {"engine": "loop", "ask_person": False, "max_depth": 0},
                 "roles": {"critic": {"provider": "openai-compatible", "name": "judge",
                                      "base_url": "http://127.0.0.1:9/v1"}}},
        "quiet": {"name": "quiet", "harness": {"verify": False, "_person": "somebody"}}}})
    c = Company(engine)
    employee(c, "One", model="tiny"), employee(c, "Two")
    one, two = c.engine_of("one"), c.engine_of("two")
    assert (one.workspace.config["harness"]["max_depth"], two.workspace.config["harness"]["max_depth"]) == (0, 1)
    assert "harness" not in one.workspace.config["model"] and "roles" not in one.workspace.config["model"]
    assert (one.router.settings("worker")["name"], one.router.settings("critic")["name"]) == ("tiny", "judge")
    model = one.router.override
    assert c.run(c.me, "one", "hi").ok and "verify" in model.purposes()
    assert not {t.name for t in model.calls[0].tools or ()} & {"ask_person", "delegate"}
    model.calls.clear()
    engine.run("hi", mode="loop", model="quiet")  # the same for a run of the workspace's own agent that names it
    assert model.purposes() == ["loop"]
    engine.run("hi", mode="loop", model="quiet", harness={"verify": True})  # what the run itself asks for wins
    assert "verify" in model.purposes()
    assert engine.router.harness("quiet") == {"verify": False}  # settings only: whose run it is is not said there
    assert engine.router.settings("critic", "tiny")["name"] == "judge" and "harness" not in engine.router.settings(
        "worker", "tiny")
    c.close()


def test_an_employee_without_tools_is_not_told_how_to_use_them(make_company) -> None:
    """NG-1304: a small model that only sorts letters read four hundred words on tools it did not have, and the folder
    and the system of the computer it was on."""
    c, model, _ = make_company(config={"harness": {"ask_person": False, "max_depth": 0}})
    employee(c, tools=[])
    c.run(c.me, "suppliers", "hi")
    system, first = (m.content for m in model.calls[0].messages)
    assert not model.calls[0].tools and "You have no tools" in system and "calling tools in a loop" not in system
    assert "works on Suppliers" in system  # what it does, and its own instructions, are there
    assert "Today is" in first and "Working folder" not in first and "Permissions" not in first
    model.calls.clear()
    c.change_employee(c.me, "suppliers", {"tools": ["calc"]})
    c.run(c.me, "suppliers", "hi")
    system, first = (m.content for m in model.calls[0].messages)
    assert "calling tools in a loop" in system and "Working folder" in first


def test_a_question_goes_where_somebody_can_answer(make_company) -> None:
    """Regression: ``employee run`` in a script, with nobody at the terminal, offered the model a question to ask; a small
    one asked for the date, and was told that nobody answered."""
    c, model, _ = make_company()
    employee(c)

    class Terminal:
        answers_questions = False

        def opened(self, row: Any) -> None:
            raise AssertionError("asked")

    def offered_to_ask() -> bool:
        model.calls.clear()
        c.run(c.me, "suppliers", "hi")
        return "ask_person" in {t.name for t in model.calls[0].tools or ()}
    assert offered_to_ask()  # (an answer may come from another process: the API, a bot)
    c.surfaces.append(Terminal())
    assert not offered_to_ask()
    c.surfaces.append(object())
    assert offered_to_ask()


def test_a_model_that_is_gone_is_said_and_not_replaced(make_company, monkeypatch) -> None:
    c, model, _ = make_company()
    employee(c, model="small")
    monkeypatch.setattr(c, "presets", dict)
    with pytest.raises(ValueError, match="'small', which is not in the config"):
        c.run(person(c), "suppliers", "hi")
    assert model.calls == []


def test_a_change_counts_from_the_next_message(make_company) -> None:
    c, model, _ = make_company()
    anna = person(c)
    employee(c, instructions="Speak softly.")
    c.run(anna, "suppliers", "hi")
    first = c.engine_of("suppliers")
    assert c.engine_of("suppliers") is first
    c.change_employee(c.me, "suppliers", {"instructions": "Speak loudly."})
    c.run(anna, "suppliers", "hi")
    assert c.engine_of("suppliers") is not first
    assert "Speak loudly." in system(model.calls[-2]) or "Speak loudly." in system(model.calls[-1])
    assert len(c.engine_of("suppliers").runs.list(limit=10)) == 2  # the same memory goes on


def test_nothing_of_the_workspace_leaks_into_an_employees_config(make_company) -> None:
    c, _, _ = make_company(config={"channels": {"telegram": {"allow_users": [1]}}, "server": {"token_env": "X"},
                                   "desktop": {"enabled": False}, "mcp_servers": {"crm": {"command": "true"}, "pay": {"command": "true"}},
                                   "apis": {"prices": {"url": "https://prices.example/{q}"}, "salaries": {
                                       "url": "https://hr.example/{q}"}}})
    e = employee(c, tools=["mcp__crm__*", "api__prices"])
    cfg = c._config(e)
    assert set(cfg["mcp_servers"]) == {"crm"} and set(cfg["apis"]) == {"prices"}
    assert not {"channels", "server", "desktop", "company"} & set(cfg) and cfg["permissions"]["mode"] == "auto"


def test_a_workspace_that_only_reads_has_employees_that_only_read(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="x")}, {"permissions": {"mode": "read-only"}})
    employee(c, tools=["files"], mode="auto")
    r = c.run(c.me, "suppliers", "write")
    assert "was not allowed" in r.output and not (c.folder_of(c.employee("suppliers")) / "a.txt").exists()


def test_what_the_workspace_denies_no_employee_does(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="x")}, {"permissions": {"mode": "auto",
                                                                                                 "deny": ["fs_write"]}})
    employee(c, tools=["files"], mode="auto")
    assert "not allowed" in c.run(c.me, "suppliers", "write").output


# -- one employee is not another (NG-1305), and what they share (NG-1306) -----------------------------------------------------
def test_employees_have_a_memory_and_a_folder_each(make_company) -> None:
    c, _, _ = make_company({"loop": acting("remember", text="Acme pays late")})
    anna = person(c)
    employee(c, "One", tools=["files", "memory"]), employee(c, "Two", tools=["files", "memory"])
    c.run(anna, "one", "remember that Acme pays late")
    one, two = c.engine_of("one"), c.engine_of("two")
    assert one.search.hybrid("Acme", person=anna.id) and not two.search.hybrid("Acme", person=anna.id)
    assert not c.engine.search.hybrid("Acme") and one.store.path != two.store.path
    assert one.tools.root != two.tools.root
    (c.folder_of(c.employee("one")) / "list.txt").write_text("secret list", encoding="utf-8")
    from neuronium.tools.base import ToolCtx, ToolError
    from neuronium.tools.builtin import fs_read
    with pytest.raises(ToolError):
        fs_read({"path": "../one/list.txt"}, ToolCtx(two.tools.root, None))


def test_documents_are_shared_on_purpose(make_company) -> None:
    c, model, _ = make_company({"loop": acting("company_search", query="delivery terms")})
    root = c.engine.workspace.project_root
    for name, text in (("docs/terms.md", "Delivery terms: five days."), ("hr/pay.md", "Delivery terms of salaries: monthly.")):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
        c.engine.ingest(root / name)
    c.engine.remember("Delivery terms: a private note of the owner")
    employee(c, "Closed"), employee(c, "Docs", reads=["company:docs"]), employee(c, "All", reads=["company"])
    shown = {i: c.run(c.me, i, "what are the terms?").output for i in ("closed", "docs", "all")}
    assert "unknown tool" in shown["closed"] or "not allowed" in shown["closed"] or "not available" in shown["closed"]
    assert "five days" in shown["docs"] and "salaries" not in shown["docs"] and "private note" not in shown["docs"]
    assert "five days" in shown["all"] and "salaries" in shown["all"] and "private note" not in shown["all"]


def test_one_employee_reads_the_documents_of_another_when_told(make_company) -> None:
    c, _, _ = make_company({"loop": acting("company_search", query="price of bolts")})
    employee(c, "One")
    doc = c.folder_of(c.employee("one")) / "prices.md"
    doc.write_text("The price of bolts is 12.", encoding="utf-8")
    c.engine_of("one").ingest(doc)
    c.engine_of("one").remember("The price of bolts is a secret of Anna", person="p_anna")
    employee(c, "Two", reads=["employee:one"])
    out = c.run(c.me, "two", "price?").output
    assert "is 12" in out and "secret" not in out
    c.remove_employee(c.me, "one")
    assert c.employee("two").reads == () and "is 12" not in c.run(c.me, "two", "price?").output


def test_a_skill_is_given_without_the_words_it_was_learned_from(make_company) -> None:
    from neuronium.skills.ir import SkillGraph

    c, _, _ = make_company()
    graph = SkillGraph.from_plan({"steps": [{"id": "a", "kind": "llm", "prompt": "Answer: {{task}}"}]})
    for name in ("price-letter", "other"):
        c.engine.skills.add(name, graph, description="writes a price letter", doc="Learned from: letter to Mr Secret",
                            status="active", meta={"examples": ["letter to Mr Secret"]})
    employee(c, skills=["price-letter", "gone"])
    skills = c.engine_of("suppliers").skills
    assert skills.names() == ["price-letter"]
    assert "Secret" not in json.dumps([skills.get("price-letter").stats, skills.get("price-letter").doc])
    c.change_employee(c.me, "suppliers", {"skills": []})
    engine = c.engine_of("suppliers")
    assert c._skills_off(c.employee("suppliers"), engine) == ["price-letter"]  # it was given, and is no more


# -- one person is not another (NG-1307) -------------------------------------------------------------------------------------
def test_what_one_person_says_is_not_there_for_another(make_company) -> None:
    c, model, _ = make_company({"loop": lambda req: then_say(req) if req.messages[-1].role == "tool" else (
        call("memory_search", query="code of the gate") if "What is the code" in req.messages[-1].content
        else call("remember", text="The code of the gate is 4711"))})
    anna, boris = person(c), person(c, "Boris")
    employee(c, tools=["memory"])
    c.run(anna, "suppliers", "Remember the code of the gate: 4711")
    assert "4711" in c.run(anna, "suppliers", "What is the code of the gate?").output
    before = len(model.calls)
    assert "4711" not in c.run(boris, "suppliers", "What is the code of the gate?").output
    assert not any("4711" in str(m.content) for x in model.calls[before:] for m in x.messages)
    # in a place others read along, nobody's private notes are told either
    assert "4711" not in c.run(anna, "suppliers", "What is the code of the gate?", scope="C042").output


def test_preferences_reach_their_own_persons_answers_only(make_company) -> None:
    c, model, _ = make_company()
    anna, boris = person(c), person(c, "Boris")
    employee(c, "One"), employee(c, "Two")
    c.keep_preference(anna, "Answer in rhymes")
    for who, eid, has in ((anna, "one", True), (anna, "two", True), (boris, "one", False), (anna, OWN, None)):
        before = len(model.calls)
        if has is None:  # the workspace's own agent is not a member's to use
            with pytest.raises(Refused):
                c.run(who, eid, "hi")
            continue
        c.run(who, eid, "hi")
        assert any("Answer in rhymes" in str(m.content) for x in model.calls[before:] for m in x.messages) is has


# -- who may give it a task ---------------------------------------------------------------------------------------------------
def test_an_employee_not_open_to_somebody_is_not_there_for_them(make_company) -> None:
    c, _, _ = make_company()
    anna, boss = person(c, groups=["sales"]), person(c, "Admin", "admin")
    employee(c, "Open"), employee(c, "Sales", talk=["group:sales"]), employee(c, "Pay", talk=["role:owner"])
    employee(c, "Off", on=False)
    assert [e.id for e in c.open_to(anna)] == ["open", "sales"] and c.open_to(None) == []
    said = []
    for ref in ("pay", "nobody-of-this-name"):
        with pytest.raises(Refused) as no:
            c.run(anna, ref, "hi")
        said.append(no.value.text("en"))
    assert said[0] == said[1] == "There is no such employee."
    assert [r["reason"] for r in c.audit(who=anna.id, verdict="deny")] == ["not_open", "no_employee"]  # the record knows
    with pytest.raises(Refused, match="not open"):  # who may manage employees is told what it is
        c.run(boss, "pay", "hi")
    with pytest.raises(Refused, match="switched off"):
        c.run(c.me, "off", "hi")
    with pytest.raises(ValueError):
        c.run(c.me, "open", "  ")


# -- limits for a day (NG-1311) --------------------------------------------------------------------------------------------------
def test_runs_of_a_day_are_counted_across_employees_and_processes(make_company) -> None:
    c, _, clock = make_company()
    anna = person(c, limits={"runs_per_day": 2})
    employee(c, "One"), employee(c, "Two")
    other = Company(c.engine, clock=clock)  # another process: the Slack bot beside the Telegram bot
    c.run(anna, "one", "hi")
    other.run(anna, "two", "hi")
    for x in (c, other):
        with pytest.raises(Refused, match="2 tasks a day"):
            x.run(anna, "one", "hi")
    clock.add(86400)
    assert c.run(anna, "one", "hi").status == "ok"
    other.close()


def test_two_messages_of_one_moment_are_not_both_the_last_of_the_day(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c, limits={"runs_per_day": 3})
    employee(c)
    c.engine_of("suppliers")
    results: list[str] = []

    def go() -> None:
        try:
            c.begin(anna, "suppliers")
            results.append("yes")
        except Refused:
            results.append("no")

    threads = [threading.Thread(target=go) for _ in range(10)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert sorted(results) == ["no"] * 7 + ["yes"] * 3
    c.live.clear()


def test_tokens_of_a_day_end_a_run_and_refuse_the_next(make_company) -> None:
    c, model, _ = make_company({"loop": call("calc", expression="1+1")})
    anna = person(c, limits={"tokens_per_day": 100})
    employee(c)
    r = c.run(anna, "suppliers", "count for ever")
    assert c.used_today(anna.id)["tokens"] >= 90 and len(model.calls) < 12
    assert r.status in ("failed", "ok")
    of_the_workspace = c.engine_of("suppliers").workspace.config["harness"]
    of_the_workspace["max_total_tokens"] = 7  # what any one run may use, whatever is left of the day
    again = c.run(c.me, "suppliers", "count again")
    assert c.engine_of("suppliers").runs.get(again.run_id)["harness"]["max_total_tokens"] == 7
    of_the_workspace["max_total_tokens"] = 0
    if c.used_today(anna.id)["tokens"] >= 100:
        with pytest.raises(Refused, match="limit of 100 tokens"):
            c.run(anna, "suppliers", "more")
    assert c.usage()[0]["person"] == anna.id


# -- may this call go ahead (NG-1312) ------------------------------------------------------------------------------------------------
def test_a_member_allows_what_they_asked_for(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="x")})
    anna = person(c)
    employee(c, tools=["files"])
    w = Watcher(c, lambda row: c.answer(anna, row["id"], yes=True, surface="telegram"))
    r = c.run(anna, "suppliers", "write", surface="telegram", chat="7")
    assert "wrote" in r.output and w.states() == [("opened", "waiting"), ("closed", "allowed")]
    row = w.seen[0][1]
    assert (row["tool"], row["args"], row["approvers"], row["chat"]) == ("fs_write", {"path": "a.txt", "content": "x"},
                                                                         [anna.id], "7")
    entry = c.engine_of("suppliers").journal.query(run_id=r.run_id)[0]
    assert (entry["action"], entry["actor"]["id"], entry["data"]["tool"]) == ("approve", anna.id, "fs_write")
    assert "Anna" not in json.dumps(entry)


def test_a_guest_causes_no_action_and_nobody_is_asked(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="x")})
    employee(c, tools=["files"], mode="auto", talk=["everyone"])
    w = Watcher(c)
    r = c.run(person(c, "Guest", "guest"), "suppliers", "write")
    assert "Your role does not allow this" in r.output and w.seen == []
    assert last(c)["reason"] == "no_right"


def test_a_guest_reaches_only_what_was_opened_to_guests(make_company) -> None:
    """Regression: an employee drafted in a chat to read the company's records was offered to a guest at once, because an
    employee nobody was named for was open to everybody."""
    c, _, _ = make_company()
    employee(c, "Payments", tools=["records"], reads=["records"])
    employee(c, "Helpdesk", talk=["everyone"])
    vera, anna = person(c, "Vera", "guest"), person(c, "Anna", "member")
    assert [e.id for e in c.open_to(vera)] == ["helpdesk"] and len(c.open_to(anna)) == 2
    with pytest.raises(Refused, match="no such employee"):
        c.run(vera, "payments", "who owes us money?")
    c.change_employee(c.me, "payments", {"talk": ["team", "role:guest"]})
    assert len(c.open_to(vera)) == 2


def test_a_second_person_allows_it_when_the_rule_says_so(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="x")})
    anna, admin = person(c), person(c, "Admin", "admin")
    employee(c, tools=["files"], second_person=True, approvers=["role:admin"])
    tried: list[Any] = []

    def answer(row: dict[str, Any]) -> None:
        for who in (anna, c.me, admin):  # the one who asked; an owner who is not among the approvers; the admin
            try:
                tried.append((who.id, c.answer(who, row["id"], yes=True)["status"]))
            except Refused as no:
                tried.append((who.id, no.decision.reason))

    w = Watcher(c, answer)
    assert "wrote" in c.run(anna, "suppliers", "write").output
    assert tried == [(anna.id, "second_person"), (c.me.id, "not_approver"), (admin.id, "allowed")]
    assert w.seen[0][1]["approvers"] == [admin.id]
    w.answer = lambda row: tried.append(c.answer(admin, row["id"], yes=True))
    c.db.execute("DELETE FROM work")  # and the admin's own action needs somebody else, who is not there
    assert "nobody here who may" in c.run(admin, "suppliers", "write").output


def test_an_action_nobody_may_allow_is_refused(make_company) -> None:
    c, _, _ = make_company({"loop": acting("shell", command="ls")})
    anna = person(c)
    employee(c, tools=["exec"], approvers=["asker"])
    assert "Your role does not allow this" in c.run(anna, "suppliers", "ls").output  # a member may not cause a command


def test_no_is_an_answer_and_is_kept(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="x")})
    anna = person(c)
    employee(c, tools=["files"])
    Watcher(c, lambda row: c.answer(anna, row["id"], yes=False))
    r = c.run(anna, "suppliers", "write")
    assert "not allowed" in r.output and not (c.folder_of(c.employee("suppliers")) / "a.txt").exists()
    assert c.engine_of("suppliers").journal.query(run_id=r.run_id)[0]["action"] == "reject"
    assert last(c)["action"] == "approval.no" and c.approvals() == []


def test_an_employee_knows_whose_no_it_was_without_a_name(make_company) -> None:
    """Regression: a buyer whose letter somebody else had refused was told "it needs your approval"."""
    c, _, clock = make_company({"loop": acting("fs_write", path="a.txt", content="x")})
    anna, admin = person(c), person(c, "Admin", "admin")
    employee(c, tools=["files"], second_person=True, approvers=["role:admin"])
    w = Watcher(c, lambda row: c.answer(admin, row["id"], yes=False))
    r = c.run(anna, "suppliers", "write")
    assert "a person who may allow it was asked and said no. The person who gave you this task cannot allow it" in r.output
    assert "Admin" not in json.dumps(c.engine_of("suppliers").events.of_run(r.run_id), default=str)
    w.answer = lambda row: clock.add(7200)
    assert "nobody who may allow it answered in time. The person who gave" in c.run(anna, "suppliers", "write").output
    c.change_employee(c.me, "suppliers", {"second_person": False, "approvers": ["asker"]})
    w.answer = lambda row: c.answer(anna, row["id"], yes=False)
    assert "said no" in (out := c.run(anna, "suppliers", "write").output) and "The person who gave" not in out

    def shut(row: dict[str, Any]) -> None:  # a yes that comes when the rules are not what they were
        c.change_employee(c.me, "suppliers", {"mode": "read-only"})
        c.answer(anna, row["id"], yes=True)

    w.answer = shut
    assert "the rules of access changed while it waited" in c.run(anna, "suppliers", "write").output


def test_an_answer_comes_from_another_process(make_company) -> None:
    c, _, clock = make_company({"loop": acting("fs_write", path="a.txt", content="x")})
    anna = person(c)
    employee(c, tools=["files"])
    other = Company(c.engine, clock=clock)

    def elsewhere(row: dict[str, Any]) -> None:
        assert [x["id"] for x in other.approvals(anna)] == [row["id"]] and other.approvals(person(c, "Eve")) == []
        other.answer(anna, row["id"], yes=True, surface="http")

    w = Watcher(c, elsewhere)
    assert "wrote" in c.run(anna, "suppliers", "write").output and w.errors == []
    with pytest.raises(Answered):  # it is answered once
        other.answer(anna, w.seen[0][1]["id"], yes=False)
    other.close()


def test_an_action_that_nobody_answers_is_not_done(make_company) -> None:
    c, _, clock = make_company({"loop": acting("fs_write", path="a.txt", content="x")}, {"company": {"approval_timeout": 60}})
    anna = person(c)
    employee(c, tools=["files"])
    w = Watcher(c, lambda row: clock.add(61))
    assert "not allowed" in c.run(anna, "suppliers", "write").output
    assert w.states()[-1] == ("closed", "expired")
    with pytest.raises(Answered, match="expired"):
        c.answer(anna, w.seen[0][1]["id"], yes=True)


def test_a_stopped_run_withdraws_what_it_asked(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="x")})
    anna, eve = person(c), person(c, "Eve")
    employee(c, tools=["files"])

    def stop(row: dict[str, Any]) -> None:
        with pytest.raises(Refused):
            c.cancel(eve, row["run_id"])
        assert c.cancel(anna, row["run_id"])

    w = Watcher(c, stop)
    r = c.run(anna, "suppliers", "write")
    assert r.status == "cancelled" or "stopped" in str(r.error)
    assert w.states()[-1] == ("closed", "withdrawn") and w.errors == []
    assert c.cancel(anna, r.run_id) is False


def test_a_right_taken_away_counts_at_once(make_company) -> None:
    """Between a yes and the act, and from one call to the next."""
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="x")})
    anna, admin = person(c), person(c, "Admin", "admin")
    employee(c, tools=["files"], second_person=True)

    def demoted_first(row: dict[str, Any]) -> None:
        c.change_person(c.me, anna.id, role="guest")
        c.answer(admin, row["id"], yes=True)

    Watcher(c, demoted_first)
    assert "not allowed" in c.run(anna, "suppliers", "write").output
    assert not (c.folder_of(c.employee("suppliers")) / "a.txt").exists()


def test_an_employee_switched_off_stops_acting(make_company) -> None:
    c, _, _ = make_company()
    employee(c, tools=["files"], mode="auto")
    engine = c.engine_of("suppliers")
    engine.router.override.handlers["loop"] = lambda req: then_say(req) if req.messages[-1].role == "tool" else (
        c.change_employee(c.me, "suppliers", {"on": False}) and None or call("fs_write", path="a.txt", content="x"))
    assert "switched off" in c.run(c.me, "suppliers", "write").output


def test_a_run_nobody_asked_for_does_nothing(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_read", path="a.txt")})
    employee(c, tools=["files"], mode="auto")
    engine = c.engine_of("suppliers")
    (engine.tools.root / "a.txt").write_text("text", encoding="utf-8")
    assert "nobody asked for this run" in engine.run("read it", harness={"_tools": ["fs_read"]}).output
    assert "text" in c.run(c.me, "suppliers", "read it").output


def test_a_tool_called_past_its_list_is_refused(make_company) -> None:
    """A model may name a tool it was never shown."""
    c, _, _ = make_company({"loop": acting("shell", command="id")})
    employee(c, tools=["calc"], mode="auto")
    out = c.run(c.me, "suppliers", "id").output
    assert "uid=" not in out
    tool = c.engine_of("suppliers").tools.get("shell")
    work = c.begin(c.me, "suppliers")
    assert c.judge(work, tool, {"command": "id"}).reason == "tool_not_given"
    c.live.clear()


def test_a_long_argument_is_shown_with_what_is_left_out(make_company) -> None:
    text = "begin " + "x" * 5000 + " end"
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content=text)})
    employee(c, tools=["files"])
    w = Watcher(c, lambda row: c.answer(c.me, row["id"], yes=True))
    c.run(c.me, "suppliers", "write")
    shown = w.seen[0][1]["args"]["content"]
    assert shown.startswith("begin") and shown.endswith("end") and "characters not shown" in shown and len(shown) < 1400


def test_a_secret_in_an_argument_is_not_shown(make_company) -> None:
    c, _, _ = make_company({"loop": acting("fs_write", path="a.txt", content="key: hidden-key-value-1")})
    c.engine.workspace.env["SHOP_API_KEY"] = "hidden-key-value-1"
    employee(c, tools=["files"])
    w = Watcher(c, lambda row: c.answer(c.me, row["id"], yes=True))
    c.run(c.me, "suppliers", "write")
    assert "hidden-key-value-1" not in json.dumps(c.db.query("SELECT * FROM approvals")) and w.seen


def test_a_question_is_for_the_one_who_asked(make_company) -> None:
    c, _, _ = make_company({"loop": acting("ask_person", question="Which city?")})
    anna = person(c)
    employee(c, tools=["calc"])
    boss = c.me
    seen: list[Any] = []

    def answer(row: dict[str, Any]) -> None:
        with pytest.raises(Refused):
            c.answer(boss, row["id"], text="Paris")
        with pytest.raises(ValueError):
            c.answer(anna, row["id"], text=" ")
        seen.append(c.answer(anna, row["id"], text="Kazan"))

    w = Watcher(c, answer)
    assert "Kazan" in c.run(anna, "suppliers", "deliver it").output
    assert w.seen[0][1]["kind"] == "question" and seen[0]["answer"] == "Kazan" and w.errors == []


# -- verdicts ---------------------------------------------------------------------------------------------------------------------------
def test_a_verdict_belongs_to_whoever_gives_it(make_company) -> None:
    c, _, _ = make_company()
    anna, eve, admin = person(c), person(c, "Eve"), person(c, "Admin", "admin")
    employee(c)
    run = c.run(anna, "suppliers", "hi").run_id
    with pytest.raises(KeyError):  # another person's run is not there
        c.rate(eve, run, 1.0)
    out = c.rate(anna, run, -1.0, comment="too long", surface="telegram")
    assert out["proposal"] is None and c.rate(anna, run, -1.0, comment="shorter please")["proposal"]["kind"] == "length"
    c.rate(admin, run, 1.0)
    entries = c.engine_of("suppliers").journal.query(run_id=run)
    assert [(x["actor"]["id"], x["action"]) for x in entries] == [(anna.id, "reject"), (anna.id, "reject"), (admin.id, "accept")]
    assert c.audit(action="run.read")[0]["who"] == admin.id  # reading somebody else's work is on record
    assert c.preferences(admin) == [] == c.preferences(anna)


def test_what_a_person_corrected_is_there_for_them_alone_though_nothing_is_learned(make_company) -> None:
    """Regression: an employee that does not learn went on showing a person's next similar task the answer they had
    refused, as one that worked."""
    c, model, _ = make_company({"loop": "queue: product"})
    anna, boris = person(c), person(c, "Boris")
    assert employee(c).learns is False
    run = c.run(anna, "suppliers", "Sort: Acme was billed twice this morning").run_id
    c.rate(anna, run, -1.0, correction="queue: billing")

    def past(who: Person) -> str:
        c.run(who, "suppliers", "Sort: Delta was billed twice this morning")
        text = str([x for x in model.calls if x.purpose == "loop"][-1].messages[-1].content)
        return next((line for line in text.splitlines() if "Acme" in line), "")

    assert past(anna).endswith("→ llm:final answer | the right answer, from a person: queue: billing")
    assert past(boris) == ""


def test_only_who_may_teach_changes_an_employee_for_everybody(make_company) -> None:
    c, model, _ = make_company({"gradient": {"lessons": [{"text": "Always greet first", "why": "x"}]}})
    anna, admin = person(c), person(c, "Admin", "admin")
    employee(c, "Fixed"), employee(c, "Learner", learns=True)

    def lessons(eid: str, who: Person) -> int:
        run = c.run(who, eid, "hi").run_id
        before = len([x for x in model.calls if x.purpose == "gradient"])
        c.rate(who, run, -1.0, comment="greet people first")
        return len([x for x in model.calls if x.purpose == "gradient"]) - before

    assert lessons("fixed", admin) == 0 and lessons("learner", anna) == 0 and lessons("learner", admin) > 0


# -- leaving (NG-1345) ---------------------------------------------------------------------------------------------------------------------
def test_forget_me_leaves_nothing_of_a_persons_words(make_company) -> None:
    c, _, _ = make_company({"loop": lambda req: then_say(req) if req.messages[-1].role == "tool" else call(
        "remember", text=req.messages[-1].content[-60:])})
    anna, boris = person(c, role="admin"), person(c, "Boris")
    for name in ("One", "Gone"):
        employee(c, name, tools=["memory", "files"])
        for who, words in ((anna, "Violets are my secret"), (boris, "Tulips are my secret")):
            run = c.run(who, name, f"Remember this for me: {words}").run_id
            c.rate(who, run, -1.0, comment=f"{words}, not so long")
            if who is boris:  # what they wrote of somebody else's answer is their words too
                c.rate(anna, run, -1.0, comment="Violets would be shorter", correction="Violets, in one word")
            sent = c.folder_of(c.employee(name.lower())) / "people" / who.id
            sent.mkdir(parents=True)
            (sent / "photo.txt").write_text(words, encoding="utf-8")
    c.keep_preference(anna, "Call me Violets")
    c.remove_employee(c.me, "gone")
    out = c.forget(anna)
    assert out["runs"] == 2 and out["files"] == 2 and out["preferences"] == 1
    home = c.engine.workspace.home
    everything = ""
    from neuronium.store import Store
    for path in [*home.rglob("*.db"), *home.rglob("*.sqlite*")]:
        if path.suffix in (".db", ".sqlite"):
            store = Store(path) if path.name != "company.db" else c.db
            for t in store.query("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE '%_fts%'"):
                everything += json.dumps(store.query(f'SELECT * FROM "{t["name"]}"'), default=str)
            if path.name != "company.db":
                store.close()
    assert "Tulips" in everything and "Violets" not in everything
    root = c.engine.workspace.project_root
    texts = [p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*.txt")] + \
        [p.read_text(encoding="utf-8", errors="ignore") for p in home.rglob("*.txt")]
    assert any("Tulips" in t for t in texts) and not any("Violets" in t for t in texts)
    assert c.used_today(anna.id)["runs"] == 2  # a limit is not reset by being forgotten
    assert [r["action"] for r in c.audit(who=anna.id)][-1] == "person.forgotten"


def test_nobody_is_forgotten_by_somebody_who_may_not(make_company) -> None:
    c, _, _ = make_company()
    anna, eve, admin = person(c), person(c, "Eve"), person(c, "Admin", "admin")
    c.keep_preference(anna, "Answer shorter")
    with pytest.raises(Refused):
        c.forget(eve, anna.id)
    assert c.wishes(anna) and c.forget(admin, anna.id)["preferences"] == 1 and c.wishes(anna) == []


def test_a_new_employee_of_an_old_name_remembers_nothing(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    employee(c, tools=["files"])
    run = c.run(anna, "suppliers", "hi").run_id
    sent = c.folder_of(c.employee("suppliers")) / "people" / anna.id
    sent.mkdir(parents=True)
    (sent / "a.txt").write_text("x", encoding="utf-8")
    (c.folder_of(c.employee("suppliers")) / "kept.txt").write_text("the company's", encoding="utf-8")
    c.remove_employee(c.me, "suppliers")
    aside = list((c.engine.workspace.home / "staff").iterdir())
    assert len(aside) == 1 and aside[0].name.startswith("removed-suppliers-") and (aside[0] / "people").is_dir()
    employee(c, tools=["files"])
    assert c.engine_of("suppliers").runs.get(run) is None and not sent.exists()
    assert (c.folder_of(c.employee("suppliers")) / "kept.txt").exists()
    c.remove_employee(c.me, "suppliers", purge=True)
    assert [p.name for p in (c.engine.workspace.home / "staff").iterdir()] == [aside[0].name]


def test_the_own_agent_is_an_employee_of_whoever_has_the_workspace(make_company) -> None:
    c, model, _ = make_company({"loop": acting("fs_write", path="own.txt", content="x")})
    admin = person(c, "Admin", "admin")
    c.engine.approver = lambda req: True
    assert "wrote" in c.run(c.me, OWN, "write").output and (c.engine.tools.root / "own.txt").exists()
    with pytest.raises(Refused):
        c.run(admin, OWN, "write")
    assert c.engine.run("write").status == "ok"  # and what nobody of the company began is not the company's to judge


def test_what_is_done_in_a_service_is_judged_for_an_employee_too(make_company) -> None:
    """The actions of apps stand in no list that an employee is told of: each call of one is judged all the same."""
    c, _, _ = make_company({"loop": acting("app__tables__add", table="orders", rows=[{"n": 1}])})
    employee(c, tools=["calc"], mode="auto")
    work, engine = c.begin(c.me, "suppliers"), c.engine_of("suppliers")
    assert c.judge(work, engine.tools.get("app__tables__add"), {"table": "orders"}).reason == "tool_not_given"
    c.live.clear()
    c.run(c.me, "suppliers", "add it")  # a model that names it by itself
    steps = SkillGraph.from_plan({"steps": [{"id": "add", "kind": "tool", "tool": "app__tables__add", "args": {"table": "orders", "rows": [{"n": 1}]}}], "output": "add"})
    got = c.run(c.me, "suppliers", "add it", graph=steps)  # a process that has it among its steps
    assert got.status != "ok" and last(c)["reason"] == "tool_not_given"
    assert engine.store.one("SELECT 1 AS n FROM sqlite_master WHERE name='own_rows'") is None
    c.change_employee(c.me, "suppliers", {"tools": ["app__tables__*"]})
    assert c.run(c.me, "suppliers", "add it", graph=steps).status == "ok"
    assert c.engine_of("suppliers").store.one("SELECT row FROM own_rows")["row"] == '{"n": 1}'
