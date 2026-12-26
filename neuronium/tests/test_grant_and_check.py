"""Neuronium behind a service, as the business benchmarks run it (τ²-bench's customer service, Business Bench's desk
work): a caller's exact grant of tools holds for every part of the run, and the check of an answer sees what the
answer rests on — the context given with the task and what the run's steps returned."""
from __future__ import annotations

from neuronium import prompts
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 0.9, "issues": []}


def _loop_calls(model):
    return [c for c in model.calls if c.purpose == "loop"]


def _lookup(e, log: list[str]) -> None:
    """A service's own tool, the one the caller grants."""
    e.tools.add(Tool("lookup", "Look up a customer by id.", schema({"id": "string"}, ["id"]),
                     lambda args, _ctx: log.append(args["id"]) or f"customer {args['id']}: Ann, gold tier",
                     "read", source="service"))


# --- the grant -------------------------------------------------------------------------------------------------


def test_a_run_given_an_exact_set_of_tools_offers_only_those(make_engine) -> None:
    """Regression (τ²-bench): a run granted the airline's tools was also offered ``delegate`` (and the prompt said
    it could delegate), which the caller never granted."""
    e, model = make_engine({"loop": "Hello Ann.", "verify": PASS}, NO_EXPLORE)
    _lookup(e, [])
    r = e.run("greet the customer", mode="loop", harness={"_tools": ["lookup"]})
    assert r.ok
    [call] = _loop_calls(model)
    assert [t.name for t in call.tools] == ["lookup"]
    assert "delegate" not in call.messages[0].content
    e2, model2 = make_engine({"loop": "Hello.", "verify": PASS}, NO_EXPLORE)
    _lookup(e2, [])
    e2.run("greet the customer", mode="loop", harness={"_tools": ["lookup", "delegate"]})
    assert [t.name for t in _loop_calls(model2)[0].tools] == ["lookup", "delegate"]  # granted by name: offered


def test_a_tool_outside_the_grant_is_refused_even_when_the_model_names_it(make_engine) -> None:
    """Regression: the grant only chose what the model was shown; a call naming another registered tool (here
    ``fs_write``) ran."""
    write = {"tool_calls": [{"name": "fs_write", "arguments": {"path": "x.txt", "content": "pwned"}}]}
    e, model = make_engine({"loop": [write, "I could not write it."], "verify": PASS}, NO_EXPLORE)
    e.approver = lambda request: True
    _lookup(e, [])
    r = e.run("note the customer's request", mode="loop", harness={"_tools": ["lookup"]})
    assert r.ok and not (e.workspace.project_root / "x.txt").exists()
    refused = _loop_calls(model)[1].messages[-1].content
    assert refused == "ERROR: fs_write is not one of the tools this run may use"
    [denied] = e.events.of_run(r.run_id, ("tool.denied",))
    assert denied["data"]["tool"] == "fs_write" and denied["data"]["reason"] == "not granted"


def test_a_plan_under_a_grant_may_use_only_the_granted_tools(make_engine) -> None:
    """Regression: plans were checked against every registered tool, so a planned step could call one the caller
    had not granted. The planner is told, and a step that still names one is refused when it runs."""
    bad = {"steps": [{"id": "s1", "kind": "tool", "tool": "fs_list", "args": {"path": "."}}], "output": "s1"}
    good = {"steps": [{"id": "s1", "kind": "tool", "tool": "lookup", "args": {"id": "c7"}}], "output": "s1"}
    log: list[str] = []
    e, model = make_engine({"plan": [bad, good], "verify": PASS}, NO_EXPLORE)
    _lookup(e, log)
    r = e.run("find customer c7", mode="plan", harness={"_tools": ["lookup"]})
    assert r.ok and r.text() == "customer c7: Ann, gold tier" and log == ["c7"]
    retry = [c for c in model.calls if c.purpose == "plan"][1].messages[-1].content
    assert "unknown tool 'fs_list'" in retry
    e2, _ = make_engine({"repair": "not json", "verify": PASS}, NO_EXPLORE)  # a graph given as it is: no planner
    r2 = e2.run("list the files", graph=SkillGraph.from_plan(bad), harness={"_tools": ["lookup"]})
    assert r2.status == "failed" and "fs_list is not one of the tools this run may use" in r2.error


def test_a_sub_agent_keeps_its_parents_grant(make_engine) -> None:
    """Regression: a sub-agent started by ``delegate`` (or by a plan's agent step) inherited none of its parent's
    grant and was offered every registered tool, ``shell`` and ``fs_write`` included."""
    delegate = {"tool_calls": [{"name": "delegate", "arguments": {"task": "look up c7"}}]}
    e, model = make_engine({"loop": [delegate, "Done: c7 is Ann.", "Parent: c7 is Ann."], "verify": PASS},
                           NO_EXPLORE)
    _lookup(e, [])
    r = e.run("find customer c7", mode="loop", harness={"_tools": ["lookup", "delegate"], "engine": "loop"})
    assert r.ok and r.text() == "Parent: c7 is Ann."
    parent, child = _loop_calls(model)[:2]
    assert [t.name for t in parent.tools] == ["lookup", "delegate"]
    assert [t.name for t in child.tools] == ["lookup"]  # the parent's grant, and no deeper delegation
    plan = {"steps": [{"id": "a", "kind": "agent", "task": "look up c7", "tools": ["lookup", "shell"]}],
            "output": "a"}
    e2, model2 = make_engine({"plan": plan, "loop": "c7 is Ann.", "verify": PASS}, NO_EXPLORE)
    _lookup(e2, [])
    e2.run("find customer c7", mode="plan", harness={"_tools": ["lookup"], "engine": "loop"})  # the child: a loop
    sub = [c for c in model2.calls if c.purpose in ("loop", "plan")][1:]
    offered = {t.name for c in sub for t in (c.tools or [])}
    assert "shell" not in offered  # a step can narrow its parent's grant, never widen it


# --- the check -------------------------------------------------------------------------------------------------


def test_the_check_of_an_answer_sees_the_context_and_what_the_tools_returned(make_engine) -> None:
    """Regression (both benchmarks): the verifier was given only "Task:" and "Result:" — no policy, no
    conversation, no tool results — so it could not tell a figure the tools returned from an invented one, and it
    could fail a right answer that asks the customer to confirm first."""
    look = {"tool_calls": [{"name": "lookup", "arguments": {"id": "c7"}}]}
    e, model = make_engine({"loop": [look, "Ann, you are gold tier. Shall I upgrade the seat? Reply yes."],
                            "verify": PASS}, NO_EXPLORE)
    _lookup(e, [])
    policy = "Ask the customer to confirm with an explicit yes before any change."
    r = e.run("upgrade my seat, I am c7", mode="loop", context=policy, harness={"_tools": ["lookup"]})
    assert r.ok
    [check] = [c for c in model.calls if c.purpose == "verify"]
    system, user = check.messages[0].content, check.messages[-1].content
    assert policy in user and "customer c7: Ann, gold tier" in user and "lookup" in user
    assert user.index(policy) < user.index("Task:") < user.index("Result:")  # the stable part leads: cacheable
    assert "do not support is an issue" in system and "a result that asks for it is right" in system
    assert "where they forbid what was asked, a result that declines it and says why is right" in system


def test_a_refined_answer_is_written_from_the_same_evidence(make_engine) -> None:
    look = {"tool_calls": [{"name": "lookup", "arguments": {"id": "c7"}}]}
    verdicts = [{"pass": False, "score": 0.4, "issues": ["the tier is not stated"]}, PASS]
    e, model = make_engine({"loop": [look, "Found you."], "verify": verdicts,
                            "refine": "Ann, you are gold tier."}, NO_EXPLORE)
    _lookup(e, [])
    r = e.run("what tier am I, c7?", mode="loop", harness={"_tools": ["lookup"], "check_rounds": 0})
    assert r.ok and r.text() == "Ann, you are gold tier."
    [refine] = [c for c in model.calls if c.purpose == "refine"]
    asked = refine.messages[-1].content
    assert "customer c7: Ann, gold tier" in asked and "no tool is called now" in asked


def test_the_evidence_is_bounded_by_the_runs_own_budget_and_keeps_the_steps_at_both_ends(make_engine) -> None:
    """Regression (Business Bench pilot): it kept only the most recent steps, so after a long run the check never
    saw the files the answer was drawn from ("(13 earlier steps not shown)")."""
    pages = [{"tool_calls": [{"name": "page", "arguments": {"n": i}}]} for i in range(1, 13)]
    e, model = make_engine({"loop": [*pages, "Twelve pages read."], "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("page", "Read a page of the handbook.", schema({"n": "integer"}, ["n"]),
                     lambda args, _ctx: f"page {args['n']}: " + "word " * 600 + f"end of page {args['n']}", "read"))
    context = "POLICY START " + "rule. " * 2500 + " CONVERSATION END"
    e.run("read the twelve pages", mode="loop", context=context,
          harness={"_tools": ["page"], "context_tokens": 6000})
    [check] = [c for c in model.calls if c.purpose == "verify"]
    user = check.messages[-1].content
    evidence = user.split("Task:\n")[0]
    # the context as the run read it: 12,000 characters (twice context_tokens), its start and its end
    assert "POLICY START" in evidence and "CONVERSATION END" in evidence and "characters cut" in evidence
    # the steps: too many to keep 1,500 characters each in 12,000, so those at both ends that fit in 6,000, each
    # shortened past 1,500: the last, the first, the one before the last, …
    assert "end of page 12" in evidence and "page 1:" in evidence and "end of page 11" in evidence
    assert "page 6:" not in evidence and "steps in between not shown)" in evidence
    steps = evidence.split("(oldest first)\n")[1]
    assert steps.index("page 1:") < steps.index("steps in between not shown") < steps.index("end of page 12")
    assert len(evidence) < 12000 + 6000 + 1000


def test_the_check_reads_an_earlier_turn_the_middle_of_a_result_and_a_calls_last_argument(make_engine) -> None:
    """Regression: the check cut the context to 16,000 characters, a tool's result to 1,500 and a call's arguments
    to 300 (τ²-bench pilot). It missed the date of birth an answer quoted from an earlier turn, the price a search
    returned in its middle and the payment a booking named, the very facts it was there to check."""
    found = "HAT001 $500. " * 100 + "HAT190 $146 on 2024-05-24. " + "HAT002 $700. " * 100
    passengers = [{"first_name": "Kevin", "last_name": "Smith", "dob": "2001-04-12"}] * 6
    calls = [{"tool_calls": [{"name": "search", "arguments": {"date": "2024-05-24"}}]},
             {"tool_calls": [{"name": "book", "arguments": {"passengers": passengers,
                                                            "payment_id": "certificate_8045380"}}]},
             "Booked HAT190 for $146 with certificate_8045380; the date of birth on file is 1957-10-05."]
    e, model = make_engine({"loop": calls, "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("search", "Search flights.", schema({"date": "string"}, ["date"]),
                     lambda args, _ctx: found, "read"))
    e.tools.add(Tool("book", "Book a reservation.", schema({"passengers": "array", "payment_id": "string"},
                                                           ["passengers", "payment_id"]),
                     lambda args, _ctx: "booked", "read"))
    context = ("POLICY: confirm before booking.\n" + "customer: hello\nagent: hi\n" * 400
               + "result: {\"dob\": \"1957-10-05\"}\n" + "customer: ok\nagent: noted\n" * 400 + "customer: book it")
    e.run("book HAT190", mode="loop", context=context, harness={"_tools": ["search", "book"]})
    [check] = [c for c in model.calls if c.purpose == "verify"]
    evidence = check.messages[-1].content.split("Task:\n")[0]
    assert "1957-10-05" in evidence  # an earlier turn, in the middle of a 21,000-character conversation
    assert "HAT190 $146" in evidence  # the middle of a 2,700-character search result
    assert "certificate_8045380" in evidence  # the last argument of a 330-character call


def test_the_check_reads_a_long_dump_whole_beside_short_steps(make_engine) -> None:
    """Regression (Business Bench pilot): every result was cut past 6,000 characters, so a dump of the input files
    lost the notes in its middle, the very rules the answer had to follow, though the room left beside the short
    steps would have held the dump whole."""
    dump = "## export.csv\n" + "2026-09-01,refund,12.00\n" * 300 + "## notes.md\n- RULE: a refund settles in 3 days\n" \
        + "## pms.csv\n" + "2026-09-02,refund,15.00\n" * 300
    calls = [{"tool_calls": [{"name": "dump", "arguments": {}}]},
             {"tool_calls": [{"name": "count", "arguments": {}}]}, "20 rows reconciled."]
    e, model = make_engine({"loop": calls, "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("dump", "Print every input file.", schema({}), lambda args, _ctx: dump, "read"))
    e.tools.add(Tool("count", "Count the rows.", schema({}), lambda args, _ctx: "20 rows", "read"))
    e.run("reconcile the refunds", mode="loop", harness={"_tools": ["dump", "count"]})
    [check] = [c for c in model.calls if c.purpose == "verify"]
    evidence = check.messages[-1].content.split("Task:\n")[0]
    assert len(dump) > 14000 and "RULE: a refund settles in 3 days" in evidence and "characters cut" not in evidence
    assert "20 rows" in evidence


def test_a_reply_that_turns_down_what_the_rules_allow_is_rewritten(make_engine) -> None:
    """Regression (τ²-bench task 22): the agent's reply left the customer thinking a basic-economy ticket could not
    be changed, though the rules allow the changes asked for, and the customer ended the conversation. The check
    judged a refusal only where the rules forbid; one the rules do not support is now an issue, and the reply is
    rewritten before it goes out."""
    look = {"tool_calls": [{"name": "lookup", "arguments": {"id": "c7"}}]}
    no = "Ann, your ticket is basic economy, so it cannot be changed."
    fixed = "Ann, a basic economy ticket can still change cabin. Shall I upgrade it? Reply yes."
    issue = {"pass": False, "score": 0.2, "issues": ["The rules let any reservation change cabin."]}
    e, model = make_engine({"loop": [look, no], "verify": [issue, PASS], "refine": fixed}, NO_EXPLORE)
    _lookup(e, [])
    policy = "Basic economy flights cannot be changed. Any reservation, basic economy included, can change cabin."
    r = e.run("upgrade my ticket, I am c7", mode="loop", context=policy,
              harness={"_tools": ["lookup"], "check_rounds": 0})
    assert r.ok and r.output == fixed
    first, second = [c for c in model.calls if c.purpose == "verify"]
    assert no in first.messages[-1].content and fixed in second.messages[-1].content
    system = first.messages[0].content
    assert "says it cannot be done, or leaves the person thinking so, where the rules allow it, is an issue" in system
    assert "where they forbid what was asked, a result that declines it and says why is right" in system


def test_the_agent_looks_in_what_it_can_read_before_asking_the_person(make_engine) -> None:
    """Regression (τ²-bench task 35): the agent asked the customer for a date of birth that the profile it had read
    holds; the customer had none at hand, and nothing was booked. The loop's instructions now send it to what it
    can read first, and leave it the person's choices and confirmations; they stay the same for every task, so the
    prefix a provider's cache serves does not change from one turn to the next."""
    e, model = make_engine({"loop": ["Hello Ann.", "Done."], "verify": PASS}, NO_EXPLORE)
    _lookup(e, [])
    e.run("greet the customer", mode="loop", harness={"_tools": ["lookup"]})
    e.run("book a seat for c7", mode="loop", harness={"_tools": ["lookup"]})
    first, second = _loop_calls(model)
    system = first.messages[0].content
    assert system == second.messages[0].content
    assert "Before you ask the person for a fact, look for it in what you can read" in system
    assert "Ask only for what is not there, or for a choice or a confirmation that is theirs to give." in system


def test_the_verify_prompt_without_evidence_is_unchanged() -> None:
    system, user = prompts.verify("say hi", "hi")
    assert user == "Task:\nsay hi\n\nResult:\nhi\n"


def test_tools_and_skills_a_person_switched_off_are_neither_offered_nor_run(make_engine) -> None:
    """A chat's /tools and /skills (the owner, 18.12: "I pick the tools and skills I connect, as checkboxes"): what
    the person switched off for a run is not offered to the tool loop, refused if the model names it all the same,
    left out of a plan and of the skills matched; unlike a grant, it leaves the fast path and the other tools."""
    from scripts import LIST_SCRIPT, NO_EXPLORE

    calls = [{"tool_calls": [{"name": "fs_list", "arguments": {}}]}, "Done."]
    e, model = make_engine({"loop": calls, "verify": {"pass": True, "score": 0.9, "issues": []}}, NO_EXPLORE)
    r = e.run("what is in the folder?", mode="loop", harness={"_tools_off": ["fs_list", "shell"]})
    assert r.ok
    offered = [t.name for t in next(c for c in model.calls if c.purpose == "loop").tools]
    assert "fs_list" not in offered and "shell" not in offered and "fs_read" in offered
    [denied] = [ev["data"] for ev in e.events.of_run(r.run_id) if ev["type"] == "tool.denied"]
    assert denied["tool"] == "fs_list" and denied["reason"] == "switched off"
    said = next(c for c in model.calls if c.purpose == "loop" and c.messages[-1].role == "tool").messages[-1].content
    assert said == "ERROR: fs_list is not one of the tools this run may use: the person switched it off for this chat"
    ctx = e.open_run("x", harness={"_tools_off": ["fs_list"]}, record=False)
    assert "fs_list" not in e.agent.tool_names(ctx) and e.agent.fast_skip("What is 6 times 7?", {}, ctx) != "tools granted"
    e.close_run(ctx, "ok")

    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    assert e.run("apples, pears, plums").created_skill == "describe-list"
    r = e.run("apples, pears, plums", harness={"_skills_off": ["describe-list"]})
    assert r.ok and r.mode == "plan" and r.skill is None  # planned afresh: the skill is switched off
    assert e.run("apples, pears, plums").skill == "describe-list"  # and on again in a run that did not


def test_a_chats_folder_keeps_memorys_documents_to_its_files(make_engine) -> None:
    """A chat's /folder (``_within``): memory search, GraphRAG and the snippets a run sees read the documents of
    that folder's files only; notes belong to no folder and stay. Memory switched off is not read unasked."""
    e, model = make_engine({"loop": [{"tool_calls": [{"name": "memory_search", "arguments": {"query": "contract"}}]},
                                     "Done."], "verify": PASS}, NO_EXPLORE)
    e.ingest(text="The Acme contract runs to March 2027.", source="docs/clients/acme.md")
    e.ingest(text="The Zeta contract runs to May 2026.", source="docs/other/zeta.md")
    e.ingest(text="The Docs contract runs to June 2026.", source="docsx/old.md")  # a name that only starts alike
    e.remember("Every contract is renewed in writing.")
    def sources(hits):
        return sorted({h.get("source") or h["type"] for h in hits})

    assert sources(e.search.hybrid("contract", k=10, types=("chunk",))) == [
        "docs/clients/acme.md", "docs/other/zeta.md", "docsx/old.md"]
    assert sources(e.search.hybrid("contract", k=10, types=("chunk",), within="docs/clients")) == [
        "docs/clients/acme.md"]
    assert sources(e.search.hybrid("contract", k=10, types=("chunk",), within="docs")) == [
        "docs/clients/acme.md", "docs/other/zeta.md"]
    found = sources(e.rag.retrieve("When does the contract run to?", k=10, within="docs/clients"))
    assert "docs/clients/acme.md" in found and not {"docs/other/zeta.md", "docsx/old.md"} & set(found)
    snippets = e.memory_snippets("contract", k=10, within="docs/other")
    assert "Zeta" in snippets and "Acme" not in snippets and "renewed in writing" in snippets
    assert (e.graph.count_in("docs/clients"), e.graph.count_in("docs"), e.graph.count_in("doc")) == (1, 2, 0)

    r = e.run("when does the contract end?", mode="loop", harness={"_within": "docs/clients"})
    said = next(c for c in model.calls if c.purpose == "loop" and c.messages[-1].role == "tool").messages[-1].content
    assert r.ok and "docs/clients/acme.md" in said and "zeta" not in said.lower()

    ctx = e.open_run("x", harness={"_tools_off": ["memory_search", "memory_ask"]}, record=False)
    assert not e.agent.recalls(ctx) and e.agent.within(ctx) is None
    e.close_run(ctx, "ok")
    ctx = e.open_run("x", harness={"_within": "docs"}, record=False)
    assert e.agent.recalls(ctx) and e.agent.within(ctx) == "docs"
    e.close_run(ctx, "ok")
