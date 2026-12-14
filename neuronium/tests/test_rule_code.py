"""Rules as code (``harness.guard_code``): the conditions of the rules' checklist, written once by a model as tests
over a call's arguments and what the tools returned, evaluated with no model; a test the records show false holds
the call back, one that holds or that the records cannot decide leaves it to the check by a model."""
from __future__ import annotations

import json

from neuronium.agent.rulecode import check, evaluate
from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE  # noqa: E402

RESERVATION = {"id": "R1", "flight": "HAT1", "status": "delayed", "cabin": "economy", "passengers": 2,
               "membership": "regular", "insurance": "no", "created_at": "2024-05-14T10:00:00",
               "flights": [{"number": "HAT1", "date": "2024-05-20", "price": 100},
                           {"number": "HAT2", "date": "2024-05-22", "price": 150}]}
RECORDS = [{"tool": "lookup", "args": {"id": "R1"}, "result": json.dumps(RESERVATION)}]
WHO = 'read("lookup", id=args.reservation).membership in ["silver", "gold"] or ' \
      'read("lookup", id=args.reservation).insurance == "yes" or read("lookup", id=args.reservation).cabin == "business"'
AMOUNT = 'args.amount == 50 * read("lookup", id=args.reservation).passengers'
RULES = "POLICY: a certificate goes only to a silver or gold member, one with insurance, or one flying business; " \
        "it is $50 for each passenger."
CHECKLIST = {"general": [], "tools": {"send_certificate": [
    "the customer is a silver or gold member, has insurance, or flies business",
    "the amount is $50 times the number of passengers",
    "the customer asked for a certificate"]}}
TESTS = {"tests": [{"condition": "the customer is a silver or gold member, has insurance, or flies business",
                    "test": WHO},
                   {"condition": "the amount is $50 times the number of passengers", "test": AMOUNT},
                   {"condition": "the customer asked for a certificate", "test": None}]}
LOOKUP = {"tool_calls": [{"name": "lookup", "arguments": {"id": "R1"}}]}
CERTIFICATE = {"tool_calls": [{"name": "send_certificate", "arguments": {"reservation": "R1", "amount": 100}}]}
YES = {"allow": True, "reason": "The customer asked for it."}
PASS = {"pass": True, "score": 0.9, "issues": []}


# -- the tests themselves ------------------------------------------------------------------------------------------
def test_a_test_reads_the_calls_arguments_and_the_latest_matching_result() -> None:
    args = {"reservation": "r1", "amount": 100}  # matched as the records write it, case aside
    assert evaluate(WHO, args, RECORDS) == (False, "")
    assert evaluate(AMOUNT, args, RECORDS) == (True, "")
    assert evaluate('sum(f.price for f in read("lookup").flights) == 250', args, RECORDS) == (True, "")
    assert evaluate('hours(read("lookup").created_at, "2024-05-15 15:00:00") <= 24', args, RECORDS) == (False, "")
    assert evaluate('days("2024-05-15", read("lookup").flights[0].date) > 3', args, RECORDS) == (True, "")
    later = RECORDS + [{"tool": "lookup", "args": {"id": "R1"}, "result": json.dumps({**RESERVATION, "cabin": "business"})}]
    assert evaluate(WHO, args, later) == (True, "")  # the latest result is the one read
    assert evaluate('called("lookup", id="R2")', args, RECORDS) == (False, "")
    assert evaluate('len(reads("lookup"))', args, later) == (True, "")


def test_what_the_records_do_not_have_decides_nothing_unless_another_case_does() -> None:
    args = {"reservation": "R1", "amount": 100}
    assert evaluate('read("status", flight="HAT1") == "cancelled"', args, RECORDS)[0] is None
    assert evaluate('read("lookup").insurance == "yes" or read("status") == "cancelled"', args, RECORDS)[0] is None
    assert evaluate('read("lookup").cabin == "economy" or read("status") == "cancelled"', args, RECORDS) == (True, "")
    assert evaluate('read("lookup").cabin == "business" and read("status") == "x"', args, RECORDS) == (False, "")
    assert evaluate('read("lookup").refund == "yes"', args, RECORDS)[0] is None  # a field it does not have
    assert evaluate('read("lookup").get("refund") == "yes"', args, RECORDS)[0] is None
    assert evaluate('not read("lookup").refund', args, RECORDS)[0] is None
    assert evaluate('all(f.seat == "1A" for f in read("lookup").flights)', args, RECORDS)[0] is None
    assert evaluate('any(f.price > 120 for f in read("lookup").flights)', args, RECORDS) == (True, "")
    assert evaluate('read("lookup").cabin < 3', args, RECORDS)[0] is None  # text against a number: undecided


def test_a_test_can_only_read_and_compute() -> None:
    for refused in ('__import__("os")', "args.__class__", "(lambda: 1)()", 'open("x")', "args.amount ** 99",
                    "[x := 1]", 'getattr(args, "x")', "x" * 900, "", "1 +", "1\x00"):
        assert check(refused), refused
        assert evaluate(refused, {}, [])[0] is None
    assert evaluate('"a" * 10 ** 9', {}, [])[0] is None  # no huge values either
    assert evaluate("[i for i in range(10)]", {}, [])[0] is None


# -- in the check before an action ---------------------------------------------------------------------------------
def _tools(e, sent: list[dict]) -> None:
    e.approver = lambda request: True
    e.tools.add(Tool("lookup", "Look up a reservation.", schema({"id": "string"}, ["id"]),
                     lambda args, _ctx: json.dumps(RESERVATION), "read"))
    e.tools.add(Tool("send_certificate", "Send the customer a travel certificate.",
                     schema({"reservation": "string", "amount": "number"}, ["reservation", "amount"]),
                     lambda args, _ctx: sent.append(args) or "certificate sent", "write"))


def _run(e, tmp_path, **harness):
    return e.run("The customer's latest message: my flight was delayed, I want a certificate.", mode="loop",
                 context=RULES, harness={"_tools": ["lookup", "send_certificate"], "guard": True, "rules": RULES,
                                         "checklist_dir": str(tmp_path / "lists"), **harness})


def _purpose(model, purpose):
    return [c for c in model.calls if c.purpose == purpose]


def test_a_call_the_records_show_breaks_a_rule_is_held_with_no_model(make_engine, tmp_path) -> None:
    """Regression (τ²-bench airline, tasks 2 and 5): the check by a model allowed a certificate to a regular
    member with no insurance flying economy, which the rules forbid in so many words, one run in several."""
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "I cannot send one."], "guard.checklist": CHECKLIST,
                            "guard.code": TESTS, "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, tmp_path, guard_code=True)
    assert r.ok and sent == [] and not _purpose(model, "guard")  # held by the test: the model was never asked
    [event] = e.events.of_run(r.run_id, ("guard",))
    assert event["data"]["by"] == "code" and event["data"]["allowed"] is False and event["data"]["test"] == WHO
    told = _purpose(model, "loop")[2].messages[-1].content
    assert told.startswith("NOT DONE: send_certificate was not run.")
    assert "a condition of the rules does not hold: the customer is a silver or gold member" in told
    [tests] = e.events.of_run(r.run_id, ("guard.tests",))
    assert [t["holds"] for t in tests["data"]["results"]] == [False, True]
    coder = _purpose(model, "guard.code")[0]
    assert 'lookup {"id":"R1"} → {"id": "R1"' in coder.messages[-1].content  # it writes from what was read
    assert "send_certificate" in coder.messages[-1].content and coder.role == "critic"


def test_a_call_the_tests_pass_or_cannot_decide_goes_to_the_models_check(make_engine, tmp_path) -> None:
    sent: list[dict] = []
    gold = json.dumps({**RESERVATION, "membership": "gold"})
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "Sent."], "guard.checklist": CHECKLIST,
                            "guard.code": TESTS, "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    e.tools.add(Tool("lookup", "Look up a reservation.", schema({"id": "string"}, ["id"]),
                     lambda args, _ctx: gold, "read"))
    r = _run(e, tmp_path, guard_code=True)
    assert sent == [{"reservation": "R1", "amount": 100}] and len(_purpose(model, "guard")) == 1
    undecided = [{"condition": c, "test": 'read("status") == "x"'} for c in CHECKLIST["tools"]["send_certificate"]]
    e2, model2 = make_engine({"loop": [CERTIFICATE, "Sent."], "guard.checklist": CHECKLIST,
                              "guard.code": {"tests": undecided}, "guard": YES, "verify": PASS}, NO_EXPLORE)
    sent2: list[dict] = []
    _tools(e2, sent2)
    _run(e2, tmp_path / "other", guard_code=True)
    assert sent2 and len(_purpose(model2, "guard")) == 1  # nothing read: no test decides, the model judges
    assert e.events.of_run(r.run_id, ("guard",))[0]["data"].get("by") is None


def test_the_tests_are_written_once_and_kept_beside_the_checklist(make_engine, tmp_path) -> None:
    first, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "No."], "guard.checklist": CHECKLIST,
                                "guard.code": TESTS, "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(first, [])
    _run(first, tmp_path, guard_code=True)
    [kept] = (tmp_path / "lists").glob("*.code.*.json")
    assert [t["test"] for t in json.loads(kept.read_text())["tests"]] == [WHO, AMOUNT, None]
    again, model2 = make_engine({"loop": [LOOKUP, CERTIFICATE, "No."], "guard.checklist": CHECKLIST,
                                 "guard.code": TESTS, "guard": YES, "verify": PASS}, NO_EXPLORE)
    sent: list[dict] = []
    _tools(again, sent)
    r = _run(again, tmp_path, guard_code=True)
    assert sent == [] and not _purpose(model2, "guard.code") and not _purpose(model2, "guard.checklist")
    [read] = again.events.of_run(r.run_id, ("guard.code",))
    assert read["data"]["made"] is False and read["data"]["tests"] == 2


def test_a_test_the_engine_refuses_is_kept_as_none_and_stops_nothing(make_engine, tmp_path) -> None:
    bad = {"tests": [{"condition": c, "test": '__import__("os").system("x")'}
                     for c in CHECKLIST["tools"]["send_certificate"]]}
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "Sent."], "guard.checklist": CHECKLIST,
                            "guard.code": bad, "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, tmp_path, guard_code=True)
    assert sent and len(_purpose(model, "guard")) == 1
    [made] = e.events.of_run(r.run_id, ("guard.code",))
    assert made["data"]["tests"] == 0 and "may be called" in made["data"]["refused"][0]


def test_records_of_earlier_turns_given_with_the_task_are_read(make_engine, tmp_path) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [CERTIFICATE, "I cannot send one."], "guard.checklist": CHECKLIST,
                            "guard.code": TESTS, "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, tmp_path, guard_code=True, _records=RECORDS)
    assert sent == [] and e.events.of_run(r.run_id, ("guard",))[0]["data"]["by"] == "code"


def test_a_coder_that_cannot_be_reached_leaves_the_check_to_the_model_and_says_why(make_engine, tmp_path) -> None:
    def unreachable(_request):
        from neuronium.models.base import ModelError
        raise ModelError("HTTP 503 from the provider")
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "Sent."], "guard.checklist": CHECKLIST,
                            "guard.code": unreachable, "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    r = _run(e, tmp_path, guard_code=True)
    assert sent and len(_purpose(model, "guard")) == 1
    [made] = e.events.of_run(r.run_id, ("guard.code",))
    assert made["data"]["error"] == "ModelError: HTTP 503 from the provider"
    assert not list((tmp_path / "lists").glob("*.code.*.json"))  # nothing kept: the next check asks again


def test_rules_as_code_is_off_unless_asked_for(make_engine, tmp_path) -> None:
    sent: list[dict] = []
    e, model = make_engine({"loop": [LOOKUP, CERTIFICATE, "Sent."], "guard.checklist": CHECKLIST,
                            "guard.code": TESTS, "guard": YES, "verify": PASS}, NO_EXPLORE)
    _tools(e, sent)
    ctx_reads: list = []
    real = e.tools.call

    def spy(name, args, *, ctx=None, approver=None):
        out = real(name, args, ctx=ctx, approver=approver)
        ctx_reads.append(list(ctx.reads))
        return out
    e.tools.call = spy
    _run(e, tmp_path)
    assert sent and not _purpose(model, "guard.code") and ctx_reads == [[], []]  # nothing kept either
