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
