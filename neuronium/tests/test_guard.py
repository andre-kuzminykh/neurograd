"""The check before an action (``harness.guard``): a call of a tool that changes something is judged against the
rules given with the task before it runs, and one the rules do not allow is not run. The check after a run judges
what the agent says; by then such a tool has already run."""
from __future__ import annotations

from neuronium import prompts
from neuronium.models.router import role_of
from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 0.9, "issues": []}
RULES = ("POLICY: a certificate is offered for a delayed flight only after the reservation is changed or "
         "cancelled.\ncustomer: my flight was delayed, I am upset. I will not change anything.")
LOOKUP = {"tool_calls": [{"name": "lookup", "arguments": {"id": "R1"}}]}
CERTIFICATE = {"tool_calls": [{"name": "send_certificate", "arguments": {"user_id": "u1", "amount": 50}}]}
NO = {"allow": False, "reason": "The rules give a certificate only after a change or a cancellation"}
YES = {"allow": True, "reason": "The customer asked for it and the rules allow it."}


def _tools(e, sent: list[dict]) -> None:
    """A service's tools: a read, and a write that moves money."""
    e.approver = lambda request: True
    e.tools.add(Tool("lookup", "Look up a reservation.", schema({"id": "string"}, ["id"]),
                     lambda args, _ctx: f"reservation {args['id']}: flight HAT1 delayed 3 hours", "read"))
    e.tools.add(Tool("send_certificate", "Send the customer a travel certificate.",
                     schema({"user_id": "string", "amount": "number"}, ["user_id", "amount"]),
                     lambda args, _ctx: sent.append(args) or "certificate sent", "write"))
    e.tools.add(Tool("add_note", "Add a note to the customer's file.", schema({"text": "string"}, ["text"]),
                     lambda args, _ctx: sent.append(args) or "noted", "write"))


def _run(e, **harness):
    return e.run("The customer's latest message: I am really upset about the delay.", mode="loop", context=RULES,
                 harness={"_tools": ["lookup", "send_certificate", "add_note"], **harness})


def _guard_calls(model):
    return [c for c in model.calls if c.purpose == "guard"]


def test_a_write_the_rules_do_not_allow_is_not_run(make_engine) -> None:
    """Regression (τ²-bench A/B, task 2): both agents sent a $50 certificate the airline's rules did not allow, and
    Neuronium's only check came after the turn, when the certificate had been sent and the database changed."""
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "I am sorry about the delay."], "guard": NO,
                            "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, guard=True)
    assert r.ok and sent == []  # the certificate never reached the service
    assert len(_guard_calls(model)) == 1  # the lookup is a read: not checked
    after = [c for c in model.calls if c.purpose == "loop"][2].messages[-1].content
    assert after.startswith("NOT DONE: send_certificate was not run.")
    assert "only after a change or a cancellation." in after and "Do not repeat this call" in after
    [event] = e.events.of_run(r.run_id, ("guard",))
    assert event["data"]["tool"] == "send_certificate" and event["data"]["allowed"] is False
    assert event["data"]["action"].startswith("send_certificate {")  # what was checked, for a reader of the events
    assert not e.events.of_run(r.run_id, ("tool.call",))[1:]  # one tool ran: the lookup


def test_the_check_reads_the_rules_the_steps_and_the_exact_call_and_an_allowed_call_runs(make_engine) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "Sent."], "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, guard=True)
    assert r.ok and sent == [{"user_id": "u1", "amount": 50}]
    [check] = _guard_calls(model)
    system, user = check.messages[0].content, check.messages[-1].content
    assert "GUARD" in system and "Return ONLY JSON" in system
    assert user.startswith("## Context given with the task\nPOLICY: a certificate")  # what stays leads: cacheable
    assert 'lookup {"id":"R1"} → reservation R1: flight HAT1 delayed 3 hours' in user  # the step so far
    task, action = user.split("Task:\n", 1)[1].split("\n\nAction about to run:\n")
    assert task == "The customer's latest message: I am really upset about the delay."
    assert action == ('send_certificate {"amount":50,"user_id":"u1"}\n'
                      "What the tool does: Send the customer a travel certificate.\n")
    [event] = e.events.of_run(r.run_id, ("guard",))
    assert event["data"]["allowed"] is True


def test_the_check_is_off_unless_asked_for(make_engine) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [CERTIFICATE, "Sent."], "guard": NO, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    _run(e)
    assert sent and not _guard_calls(model)


def test_a_list_checks_only_the_tools_it_names(make_engine) -> None:
    note = {"tool_calls": [{"name": "add_note", "arguments": {"text": "upset about the delay"}}]}
    sent: list[dict] = []
    e, model = make_engine({"loop": [note, CERTIFICATE, "Done."], "guard": NO, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    _run(e, guard=["send_certificate"])
    assert sent == [{"text": "upset about the delay"}]  # the note ran unchecked; the certificate was stopped
    assert [c.messages[-1].content.split("Action about to run:\n")[1].split(" ")[0]
            for c in _guard_calls(model)] == ["send_certificate"]


def test_a_check_that_gives_no_readable_answer_holds_the_call_back(make_engine) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [CERTIFICATE, "I could not send it."], "guard": "I think it is fine",
                            "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, guard=True)
    assert r.ok and sent == []
    [event] = e.events.of_run(r.run_id, ("guard",))
    assert event["data"]["allowed"] is False and event["data"]["reason"] == "no readable answer"


def test_a_condition_the_verdict_shows_unmet_holds_the_call_back_though_it_says_allow(make_engine) -> None:
    sent: list[dict] = []
    torn = {"conditions": [{"condition": "the delay is confirmed", "holds": True, "evidence": "R1: delayed"},
                           {"condition": "the customer asked to change or cancel", "holds": False,
                            "evidence": "they said they will call back"}],
            "allow": True, "reason": "a delay was complained about"}
    e, model = make_engine({"loop": [CERTIFICATE, "I cannot send it."], "guard": torn, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, guard=True)
    assert r.ok and sent == []
    [event] = e.events.of_run(r.run_id, ("guard",))
    assert event["data"]["allowed"] is False
    assert event["data"]["reason"] == ("the customer asked to change or cancel does not hold: "
                                       "they said they will call back")


def test_the_check_can_run_on_a_model_of_its_own(make_engine) -> None:
    """``roles.guard`` gives the check before an action its own model and parameters; the check of the answer
    stays in the critic's role."""
    sent: list[dict] = []
    e, model = make_engine({"loop": [CERTIFICATE, "I cannot send it."], "guard": NO, "verify": PASS},
                           {**NO_EXPLORE, "roles": {"guard": {"reasoning_effort": "low"}}})
    _tools(e, sent)
    r = _run(e, guard=True)
    assert r.ok and sent == []
    [check] = _guard_calls(model)
    assert (check.role, check.reasoning_effort) == ("guard", "low")
    assert {c.role for c in model.calls if c.purpose == "verify"} <= {"critic"}


def test_a_planned_step_is_checked_before_its_tool_runs(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "tool": "lookup", "args": {"id": "R1"}},
                      {"id": "s2", "kind": "tool", "tool": "send_certificate",
                       "args": {"user_id": "u1", "amount": 50}, "after": ["s1"]}], "output": "s2"}
    sent: list[dict] = []
    e, model = make_engine({"plan": plan, "repair": "not json", "replan": "not json", "guard": NO,
                            "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = e.run("send the customer a certificate for the delay", mode="plan", context=RULES,
              harness={"_tools": ["lookup", "send_certificate"], "guard": True, "max_replans": 0})
    assert sent == [] and r.status == "failed"
    assert "send_certificate was not run: the check before actions stopped it" in r.error
    [check] = _guard_calls(model)
    user = check.messages[-1].content
    assert "POLICY: a certificate" in user and "reservation R1: flight HAT1 delayed 3 hours" in user


def test_offline_there_is_no_check(engine) -> None:
    ctx = engine.open_run("t", kind="agent", task_type="t", harness={"guard": True}, record=False)
    assert engine.agent.guarded("fs_write", ctx) is False  # no model to judge: the permissions alone decide


def test_the_check_runs_in_the_critics_role_and_its_prompt_without_evidence_starts_with_the_task() -> None:
    assert role_of("guard") == "critic"
    _, user = prompts.guard("refund order 7", 'refund {"order": 7}')
    assert user == 'Task:\nrefund order 7\n\nAction about to run:\nrefund {"order": 7}\n'
    assert prompts.guard_blocked("refund", "no reason given").endswith(
        "stopped it: no reason given. Do not repeat this call unless that changes. Tell the person what you can do "
        "instead, or ask for what is missing.")


def test_the_check_and_the_reader_of_the_rules_count_only_calls_that_worked_and_each_action_on_its_own() -> None:
    """Regression (τ²-bench retail, tasks 36 and 42): the check held back the first change that would have worked as
    "a second change", counting a call the tool had refused, and held back a change of one kind after a change of
    another kind on the same record, reading "these actions may run once" as once between them. Both prompts say
    how to count, in words that name no domain."""
    system, _ = prompts.guard("t", "a")
    reader, _ = prompts.rules_checklist("r", [("t", "")])
    assert prompts.COUNTS in system and prompts.COUNTS in reader
    assert "changed nothing" in prompts.COUNTS and "each action it names on its own" in prompts.COUNTS
    assert not {"order", "flight", "item", "refund", "reservation"} & set(prompts.COUNTS.lower().replace(",", " ")
                                                                           .replace(".", " ").split())


# -- the rules as a checklist, a refusal with what to do instead (PolicyGuard, arXiv 2606.29225) -----------------
POLICY = "POLICY: a certificate is offered for a delayed flight only after the reservation is changed or cancelled."
CHECKLIST = {"general": ["the user id is known"],
             "tools": {"send_certificate": ["the flight is delayed or cancelled",
                                            "the reservation was changed or cancelled first"],
                       "add_note": ["the note is the customer's own words"], "unknown_tool": ["ignored"]}}
HELD = {"conditions": [{"condition": "the reservation was changed or cancelled first", "holds": False,
                        "evidence": "the customer will not change anything"}],
        "allow": False, "reason": "a certificate needs a change or a cancellation first",
        "instead": "tell the customer a certificate comes with a change or a cancellation, and ask if they want one"}


def test_the_rules_become_a_checklist_once_and_each_check_judges_the_conditions_of_its_tool(make_engine,
                                                                                           tmp_path) -> None:
    """Regression (τ²-bench tasks 5 and 0): a judge given only the rules allowed a $200 certificate for a delayed
    flight the customer did not want to change, and a cancellation the rules forbid, each under a condition with
    more than one part. The list is made once, kept, and read again by another conversation under the same rules."""
    shared = tmp_path / "checklists"
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "I cannot send a certificate yet."],
                            "guard.checklist": CHECKLIST, "guard": HELD, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, guard=True, rules=POLICY, checklist_dir=str(shared))
    assert r.ok and sent == []
    [reader] = [c for c in model.calls if c.purpose == "guard.checklist"]
    assert "RULES READER" in reader.messages[0].content
    assert reader.messages[-1].content == ("Tools:\n- add_note: Add a note to the customer's file.\n"
                                           "- send_certificate: Send the customer a travel certificate.\n\n"
                                           f"Rules:\n{POLICY}\n")  # the tools that act, not the read
    [check] = _guard_calls(model)
    assert check.messages[-1].content.endswith(
        "Conditions the rules set for this action (a checklist made from them):\n- the user id is known\n"
        "- the flight is delayed or cancelled\n- the reservation was changed or cancelled first\n")
    assert "list them in \"conditions\"" in check.messages[0].content
    after = [c for c in model.calls if c.purpose == "loop"][2].messages[-1].content
    assert after == ("NOT DONE: send_certificate was not run. The check before actions stopped it: a certificate "
                     "needs a change or a cancellation first. What to do instead: tell the customer a certificate "
                     "comes with a change or a cancellation, and ask if they want one. Do not repeat this call "
                     "unless that changes.")
    [made] = e.events.of_run(r.run_id, ("guard.checklist",))
    assert made["data"]["made"] is True and made["data"]["items"] == 4  # the unknown tool's item is dropped
    [event] = e.events.of_run(r.run_id, ("guard",))
    assert event["data"]["checklist"] == made["data"]["key"] and event["data"]["instead"].startswith("tell the")
    [kept] = list(shared.glob("*.json"))
    assert kept.stem == made["data"]["key"]

    # another conversation, another workspace: the kept list is read, not made again
    e2, model2 = make_engine({"loop": [CERTIFICATE, "I cannot send it."], "guard.checklist": "never asked",
                              "guard": HELD, "verify": PASS}, NO_EXPLORE)
    _tools(e2, [])
    r2 = _run(e2, guard=True, rules=POLICY, checklist_dir=str(shared))
    assert "guard.checklist" not in model2.purposes()
    [read] = e2.events.of_run(r2.run_id, ("guard.checklist",))
    assert read["data"] == {**read["data"], "key": made["data"]["key"], "made": False, "items": 4}
    assert _guard_calls(model2)[0].messages[-1].content.endswith("- the reservation was changed or cancelled first\n")


def test_other_rules_or_another_set_of_tools_make_another_checklist(make_engine, tmp_path) -> None:
    shared = tmp_path / "checklists"
    keys = []
    for rules, granted in ((POLICY, ["lookup", "send_certificate"]), (POLICY + " No notes.",
                                                                       ["lookup", "send_certificate"]),
                           (POLICY, ["lookup", "send_certificate", "add_note"])):
        e, model = make_engine({"loop": [CERTIFICATE, "No."], "guard.checklist": CHECKLIST, "guard": HELD,
                                "verify": PASS}, NO_EXPLORE)
        _tools(e, [])
        r = e.run("The customer's latest message: I am upset.", mode="loop", context=rules,
                  harness={"_tools": granted, "guard": True, "rules": rules, "checklist_dir": str(shared)})
        [made] = e.events.of_run(r.run_id, ("guard.checklist",))
        assert made["data"]["made"] is True
        keys.append(made["data"]["key"])
    assert len(set(keys)) == 3 and len(list(shared.glob("*.json"))) == 3


def test_without_a_readable_checklist_the_check_judges_by_the_rules_alone(make_engine) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [CERTIFICATE, "Sent."], "guard.checklist": "the rules say many things",
                            "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, guard=True, rules=POLICY)
    assert sent == [{"user_id": "u1", "amount": 50}]
    [check] = _guard_calls(model)
    assert "Conditions the rules set" not in check.messages[-1].content
    assert "list them in" not in check.messages[0].content
    [made] = e.events.of_run(r.run_id, ("guard.checklist",))
    assert made["data"]["made"] is False and made["data"]["error"] == "no checklist could be read"
    assert (e.workspace.home / "checklists").exists() is False  # nothing kept: the next run tries again
    assert "checklist" not in e.events.of_run(r.run_id, ("guard",))[0]["data"]


def _unreachable(_request):
    from neuronium.models.base import ModelError
    raise ModelError("HTTP 503 from the provider")


def test_a_checklist_whose_reader_cannot_be_reached_leaves_the_check_to_the_rules_and_says_why(make_engine) -> None:
    """Regression (τ²-bench retail, task 17): a failure inside the check before the write reached the agent as a bare
    "ERROR", left no guard event, and the agent told the customer it had a technical issue; the write never ran."""
    sent: list[dict] = []
    e, model = make_engine({"loop": [CERTIFICATE, "Sent."], "guard.checklist": _unreachable, "guard": YES,
                            "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, guard=True, rules=POLICY)
    assert sent == [{"user_id": "u1", "amount": 50}]  # the check ran by the rules alone and allowed it
    [made] = e.events.of_run(r.run_id, ("guard.checklist",))
    assert made["data"]["made"] is False and made["data"]["error"] == "ModelError: HTTP 503 from the provider"
    assert e.events.of_run(r.run_id, ("guard",))[0]["data"]["allowed"] is True


def test_a_check_whose_model_cannot_be_reached_holds_the_call_and_says_what_to_do(make_engine) -> None:
    """Regression (τ²-bench retail, task 17): the same failure in the check itself is a held call (a check that
    cannot run allows nothing) with its cause recorded and said to the agent, not an opaque error."""
    sent: list[dict] = []
    e, model = make_engine({"loop": [CERTIFICATE, "Not sent."], "guard": _unreachable, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, guard=True)
    assert sent == []
    after = [c for c in model.calls if c.purpose == "loop"][1].messages[-1].content
    assert after.startswith("NOT DONE: send_certificate was not run.") and "ERROR" not in after
    assert "could not run (ModelError: HTTP 503 from the provider)" in after
    assert "What to do instead: tell the person this step cannot be done right now." in after
    [event] = e.events.of_run(r.run_id, ("guard",))
    assert event["data"]["allowed"] is False and event["data"]["reason"] == "the check could not run"
    assert event["data"]["error"] == "ModelError: HTTP 503 from the provider"


def test_no_rules_no_checklist(make_engine) -> None:
    e, model = make_engine({"loop": [CERTIFICATE, "Sent."], "guard.checklist": CHECKLIST, "guard": YES,
                            "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    _run(e, guard=True)
    _run(e, guard=True, rules=POLICY, guard_checklist=False)
    assert "guard.checklist" not in model.purposes()


def test_the_checklist_is_made_on_the_checks_own_model(make_engine) -> None:
    e, model = make_engine({"loop": [CERTIFICATE, "No."], "guard.checklist": CHECKLIST, "guard": HELD,
                            "verify": PASS}, {**NO_EXPLORE, "roles": {"guard": {"reasoning_effort": "low"}}})
    _tools(e, [])
    _run(e, guard=True, rules=POLICY)
    [reader] = [c for c in model.calls if c.purpose == "guard.checklist"]
    assert (reader.role, reader.reasoning_effort) == ("guard", "low")


def test_a_held_back_planned_step_says_what_to_do_instead(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "tool": "send_certificate",
                       "args": {"user_id": "u1", "amount": 50}}], "output": "s1"}
    e, model = make_engine({"plan": plan, "repair": "not json", "replan": "not json", "guard": HELD,
                            "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    r = e.run("send the customer a certificate", mode="plan", context=RULES,
              harness={"_tools": ["send_certificate"], "guard": True, "max_replans": 0})
    assert r.status == "failed" and r.error.endswith(
        "Instead: tell the customer a certificate comes with a change or a cancellation, and ask if they want one")


# -- the person's yes before a write, with every detail (SABER, arXiv 2512.07850) ---------------------------------
def test_with_confirm_writes_the_loop_names_the_tools_that_act_and_asks_for_a_yes_with_every_detail(make_engine
                                                                                                    ) -> None:
    """Regression (τ²-bench task 12): the agent upgraded a cabin before saying what it would cost, after a yes to a
    summary without the price; the customer would have paid at most $650, and it cost $1,200."""
    e, model = make_engine({"loop": "How can I help?", "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    _run(e, guard=["send_certificate", "add_note"], confirm_writes=True)
    _run(e, guard=True)
    _run(e, guard=["send_certificate", "add_note"], confirm_writes=["send_certificate", "not_granted"])
    asked, plain, listed = [c.messages[0].content for c in model.calls if c.purpose == "loop"]
    assert ("Before you call a tool that changes records (add_note, send_certificate), tell the person exactly what "
            "it will do: every detail it will change and every amount it will charge or refund") in asked
    assert "explicit yes" in asked and "changes records (" not in plain
    # Regression (retail, task 40): a second request for the same yes, and the customer left before the change
    assert "One yes to exactly that is enough: then make the call, even if they also ask something else" in asked
    # a list names the tools the yes is asked for, of those granted: a guarded hand-off is checked, not confirmed
    assert "changes records (send_certificate), tell" in listed
    for system in (asked, plain):  # every loop: a person's word about their records is checked where it can be
        assert "is a claim: where a tool can read the records, check it there before you rely on it" in system
        assert "do not decline what the rules allow" in system


def test_with_a_calculator_granted_the_loop_works_out_every_figure_with_it(make_engine) -> None:
    """Regression (τ²-bench retail, task 36): asked for the cheapest option of each item to bring a total to $1131 at
    most, the agent picked a $46.85 variant where one at $46.66 was in what it had read; the total came to $1131.04.
    With ``calc`` among the run's tools the loop is told to compute every figure with it, and it computes the
    lowest of several."""
    from neuronium.tools.builtin import safe_eval_math
    e, model = make_engine({"loop": "How can I help?", "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    e.run("The customer's latest message: what is the cheapest?", mode="loop", context=RULES,
          harness={"_tools": ["lookup", "calc"]})
    _run(e)
    told, plain = [c.messages[0].content for c in model.calls if c.purpose == "loop"]
    assert "Work out every figure you give the person or put in a call" in told and "with calc, not in your " in told
    assert "Work out every figure" not in plain
    assert safe_eval_math("min(46.85, 46.66, 50.1)") == 46.66 and "min, max" in e.tools.get("calc").description


def test_the_loop_checks_a_promise_as_it_checks_a_refusal_and_takes_an_exact_request_as_the_yes(make_engine
                                                                                                ) -> None:
    """Regression (τ²-bench retail, task 33): the agent said part of a pending purchase could be cancelled, which no
    rule allows and no tool does; the customer said yes, and the conversation ended in a transfer instead of the
    change the customer wanted if it could not be done. Regression (task 18): the customer chose an option the agent
    had listed and asked for the exchange; the agent asked for a yes once more, and the customer's "Yes" ended the
    conversation before the change. The check before the action takes such a request as the confirmation too."""
    e, model = make_engine({"loop": "How can I help?", "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    _run(e, guard=["send_certificate"], confirm_writes=True)
    _run(e)
    asked, plain = [c.messages[0].content for c in model.calls if c.purpose == "loop"]
    for system in (asked, plain):
        assert ("Before you tell them that something can be done, find the rule that allows it and the tool that "
                "does it, for this exact case") in system
    assert "Ask for it once, when every detail is known" in asked
    assert "When the person's own message asks for exactly the change you described" in asked
    assert "Ask for it once" not in plain
    system, _ = prompts.guard("t", "a")
    assert "the person's own request for exactly this action, made after its details and amounts were stated" in system



def test_the_request_for_a_yes_says_nothing_changed_yet_and_answers_the_person_first(make_engine) -> None:
    """Regression (τ²-bench retail, tasks 33, 38 and 45): the agent asked for the yes, and the customer's "Yes" ended
    the conversation before the call: the customer took the change it had agreed to as made. Regression (task 45):
    the customer asked what an exchange's price difference would be, and the agent asked for the yes without it.
    Regression (task 33): the agent said a tool could remove items from an order, which its description does not
    say: it swaps an item for another variant."""
    e, model = make_engine({"loop": "How can I help?", "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    _run(e, guard=["send_certificate"], confirm_writes=True)
    _run(e)
    asked, plain = [c.messages[0].content for c in model.calls if c.purpose == "loop"]
    assert ("say that nothing has been changed yet, and that you will make the change as soon as they say yes and "
            "then tell them it is done") in asked
    assert "you have answered each question they asked, with every figure they asked for" in asked
    assert "nothing has been changed yet" not in plain
    for system in (asked, plain):
        assert "a tool does only what its description says. Do not offer what no rule allows" in system



def test_the_check_judges_what_a_call_will_do_and_the_amount_the_person_was_told(make_engine) -> None:
    """Regression (τ²-bench retail, task 33): the customer agreed to cancel two items of a pending order, and the
    check allowed the cancellation of the whole order: its arguments named no items, but the tool cancels all of
    it. Regression (task 45): the check allowed an exchange whose price difference the customer was never told."""
    system, _ = prompts.guard("t", "a")
    assert ("when what it will do, as the tool's description says, is more than or other than what the person "
            "agreed to (all of something where they agreed to a part") in system
    assert "with its details, including any amount it will charge or refund" in system


def test_the_loop_leaves_a_choice_to_the_person_and_reports_what_a_call_did(make_engine) -> None:
    """Regression (τ²-bench retail, task 45): asked for another kind of an item from the same line, the agent picked
    one itself, an item already in the order, instead of letting the customer choose among the line's options.
    Regression (task 33): the agent cancelled a whole order and told the customer only the two agreed items were,
    though the tool's result showed the whole order cancelled."""
    e, model = make_engine({"loop": "How can I help?", "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    _run(e, guard=["send_certificate"], confirm_writes=True)
    _run(e)
    for system in [c.messages[0].content for c in model.calls if c.purpose == "loop"]:
        assert "fits more than one option, read the options and let them choose; do not choose for them" in system
        assert "tell the person what its result shows, not what you meant it to do" in system


# -- the check after a turn, only where it acted -----------------------------------------------------------------
def test_verify_after_writes_checks_a_turn_that_acted_and_skips_one_that_only_read(make_engine) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, "Your flight HAT1 is delayed 3 hours.", CERTIFICATE, "Sent.",
                                     "How can I help?"], "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    read = _run(e, guard=["send_certificate"], verify_after="writes")
    wrote = _run(e, guard=["send_certificate"], verify_after="writes")
    talked = _run(e, guard=["send_certificate"], verify_after="tools")
    assert [c.purpose for c in model.calls].count("verify") == 1  # the turn that sent the certificate
    assert (read.score, wrote.score, talked.score) == (None, 0.9, None)
    [skip] = e.events.of_run(read.run_id, ("verify.skipped",))
    assert skip["data"]["reason"] == "no tool that acts was called"
    assert e.events.of_run(talked.run_id, ("verify.skipped",))[0]["data"]["reason"] == "no tool was called"


def test_verify_after_writes_checks_a_turn_whose_write_was_held_back(make_engine) -> None:
    e, model = make_engine({"loop": [CERTIFICATE, "I cannot send it."], "guard": NO, "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    r = _run(e, guard=["send_certificate"], verify_after="writes")
    assert r.score == 0.9 and "verify" in model.purposes()


def test_a_checklist_the_person_gave_is_judged_whatever_verify_after_says(make_engine) -> None:
    e, model = make_engine({"loop": "Your flight is delayed.", "checklist.judge": {"results": [
        {"id": 1, "pass": True, "evidence": "says delayed"}]}, "verify": PASS}, NO_EXPLORE)
    _tools(e, [])
    r = e.run("Is my flight delayed?", mode="loop", context=RULES, checklist=["must: says whether it is delayed"],
              harness={"_tools": ["lookup"], "verify_after": "writes"})
    assert r.checklist is not None and not e.events.of_run(r.run_id, ("verify.skipped",))


def test_checking_fewer_results_counts_as_loosening_what_done_means() -> None:
    from neuronium.security import loosens
    assert loosens({}, {"verify_after": "writes"}) == ["checks fewer results (verify_after any → writes)"]
    assert loosens({"verify_after": "writes"}, {"verify_after": "any"}) == []
    assert loosens({"verify_after": "tools"}, {"verify_after": "tools"}) == []


# -- the stronger model for the turns that change something (harness.write_model, roles.writer) ---------------------
WRITER = {"roles": {"writer": {"name": "strong-model"}}, **NO_EXPLORE}
NOTE = {"tool_calls": [{"name": "add_note", "arguments": {"text": "upset about the delay"}}]}


def _writer_calls(model):
    return [c for c in model.calls if c.purpose == "writer"]


def test_a_turn_that_changes_something_is_the_writers_answer(make_engine) -> None:
    """Regression (τ²-bench retail, one run's failures were the agent model's own, all in the turn that changed
    records: tasks 18, 27, 36, 42): that turn is asked again of the stronger model, and its answer is the one run;
    the cheaper model's call never reaches the service."""
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "A note is on your file."], "writer": NOTE,
                            "verify": PASS}, WRITER)
    _tools(e, sent)
    r = _run(e, write_model=True)
    assert r.ok and sent == [{"text": "upset about the delay"}]  # the writer's call ran; the certificate did not
    [strong] = _writer_calls(model)
    assert strong.role == "writer" and sorted(t.name for t in strong.tools) == ["add_note", "lookup", "send_certificate"]
    first = [c for c in model.calls if c.purpose == "loop"][1]
    assert [m.content for m in strong.messages] == [m.content for m in first.messages]  # the same turn, asked again
    [event] = e.events.of_run(r.run_id, ("loop.escalated",))
    assert (event["data"]["tools"], event["data"]["calls"]) == (["send_certificate"], ["add_note"])
    results = [ev["data"] for ev in e.events.of_run(r.run_id, ("llm.result",)) if ev["data"]["purpose"] == "writer"]
    assert results[0]["role"] == "writer"


def test_a_turn_that_only_reads_or_answers_stays_on_the_cheaper_model(make_engine) -> None:
    e, model = make_engine({"loop": [LOOKUP, "Your flight is delayed 3 hours."], "writer": CERTIFICATE,
                            "verify": PASS}, WRITER)
    _tools(e, [])
    r = _run(e, write_model=True)
    assert r.ok and not _writer_calls(model) and not e.events.of_run(r.run_id, ("loop.escalated",))


def test_the_writer_is_asked_only_when_turned_on_and_given_a_model(make_engine) -> None:
    off, off_model = make_engine({"loop": [CERTIFICATE, "Sent."], "writer": NOTE, "verify": PASS}, WRITER)
    _tools(off, [])
    _run(off)
    alone, alone_model = make_engine({"loop": [CERTIFICATE, "Sent."], "writer": NOTE, "verify": PASS}, NO_EXPLORE)
    sent: list[dict] = []
    _tools(alone, sent)
    _run(alone, write_model=True)  # no roles.writer: no model to ask
    assert not _writer_calls(off_model) and not _writer_calls(alone_model)
    assert sent == [{"user_id": "u1", "amount": 50}]


def test_the_check_before_the_action_judges_the_writers_call(make_engine) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [NOTE, "I cannot send it."], "writer": CERTIFICATE, "guard": NO,
                            "verify": PASS}, WRITER)
    _tools(e, sent)
    r = _run(e, guard=True, write_model=True)
    assert sent == [] and len(_guard_calls(model)) == 1  # the writer's certificate, held; the note never ran
    assert e.events.of_run(r.run_id, ("guard",))[0]["data"]["tool"] == "send_certificate"


def test_a_writer_that_cannot_be_reached_leaves_the_first_answer_and_says_why(make_engine) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [CERTIFICATE, "Sent."], "writer": _unreachable, "verify": PASS}, WRITER)
    _tools(e, sent)
    r = _run(e, write_model=True)
    assert r.ok and sent == [{"user_id": "u1", "amount": 50}]
    [event] = e.events.of_run(r.run_id, ("loop.escalated",))
    assert (event["data"]["tools"], event["data"]["error"]) == (["send_certificate"], "HTTP 503 from the provider")


def test_the_writers_answer_in_words_ends_the_turn_and_goes_on_on_its_model(make_engine) -> None:
    from neuronium.models.base import ModelResponse
    cut = ModelResponse(text="I will not send a certificate: the rules give one only after", finish="length")
    e, model = make_engine({"loop": [CERTIFICATE], "writer": [cut, " a change or a cancellation."],
                            "verify": PASS}, WRITER)
    sent: list[dict] = []
    _tools(e, sent)
    r = _run(e, write_model=True)
    assert sent == [] and str(r.output).endswith("only after a change or a cancellation.")
    assert [c.role for c in _writer_calls(model)] == ["writer", "writer"]
