"""Cheap first, a stronger model on a fault (``harness.cascade``, the ``cascade`` role): the loop's model answers
every turn, and a turn whose answer code finds wrong in form, with no model, is asked again of the cascade's model,
whose answer is the turn. What counts as a fault is ``loop.faults``: an empty answer, a call written as text, a
tool not offered, arguments not a JSON object, missing, of the wrong type or outside their values."""
from __future__ import annotations

import pytest

from neuronium.agent.loop import faults
from neuronium.models.base import ModelError, ModelResponse, ToolCall, ToolSpec
from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 0.9, "issues": []}
CASCADE = {"roles": {"cascade": {"name": "strong-model"}}, **NO_EXPLORE}
BOTH = {"roles": {"cascade": {"name": "strong-model"}, "writer": {"name": "strongest-model"}}, **NO_EXPLORE}
LOOKUP = {"tool_calls": [{"name": "lookup", "arguments": {"id": "R1"}}]}
NO_ID = {"tool_calls": [{"name": "lookup", "arguments": {}}]}
WRITTEN = '<tool_call>\n{"name": "lookup", "arguments": {"id": "R1"}}\n</tool_call>'
CERTIFICATE = {"tool_calls": [{"name": "send_certificate", "arguments": {"user_id": "u1", "amount": 50}}]}
NOTE = {"tool_calls": [{"name": "add_note", "arguments": {"text": "upset about the delay"}}]}
ANSWER = "Your flight is delayed 3 hours."


def _tools(e, read: list[dict], sent: list[dict]) -> None:
    """A service's tools: a read, and two writes."""
    e.approver = lambda request: True
    e.tools.add(Tool("lookup", "Look up a reservation.", schema({"id": "string"}, ["id"]),
                     lambda args, _ctx: read.append(args) or f"reservation {args['id']}: flight HAT1 delayed 3 hours",
                     "read"))
    e.tools.add(Tool("send_certificate", "Send the customer a travel certificate.",
                     schema({"user_id": "string", "amount": "integer"}, ["user_id", "amount"]),
                     lambda args, _ctx: sent.append(args) or "certificate sent", "write"))
    e.tools.add(Tool("add_note", "Add a note to the customer's file.", schema({"text": "string"}, ["text"]),
                     lambda args, _ctx: sent.append(args) or "noted", "write"))


def _run(e, **harness):
    return e.run("The customer's latest message: where is my flight?", mode="loop",
                 harness={"_tools": ["lookup", "send_certificate", "add_note"], **harness})


def _of(model, purpose: str):
    return [c for c in model.calls if c.purpose == purpose]


def _unreachable(_request):
    raise ModelError("HTTP 503 from the provider")


# -- the loop -----------------------------------------------------------------------------------------------------
def test_a_turn_with_a_fault_of_form_is_the_cascades_answer(make_engine) -> None:
    """The cheap model's call misses a required argument: the turn is asked again, with the same messages and
    tools, of the cascade's model, and its call is the one that runs; the faulty call never reaches the tool."""
    read: list[dict] = []
    e, model = make_engine({"loop": [NO_ID, ANSWER], "cascade": LOOKUP, "verify": PASS}, CASCADE)
    _tools(e, read, [])
    r = _run(e, cascade=True)
    assert r.ok and r.output == ANSWER and read == [{"id": "R1"}]
    [strong] = _of(model, "cascade")
    first = _of(model, "loop")[0]
    assert strong.role == "cascade" and [m.content for m in strong.messages] == [m.content for m in first.messages]
    assert [t.name for t in strong.tools] == [t.name for t in first.tools]
    [event] = e.events.of_run(r.run_id, ("loop.cascade",))
    assert event["data"]["faults"] == ["lookup: missing id"] and event["data"]["calls"] == ["lookup"]
    assert "still" not in event["data"]
    results = [ev["data"] for ev in e.events.of_run(r.run_id, ("llm.result",)) if ev["data"]["purpose"] == "cascade"]
    assert results[0]["role"] == "cascade"


def test_a_well_formed_turn_stays_on_the_cheap_model(make_engine) -> None:
    e, model = make_engine({"loop": [LOOKUP, ANSWER], "cascade": NO_ID, "verify": PASS}, CASCADE)
    _tools(e, [], [])
    r = _run(e, cascade=True)
    assert r.ok and r.output == ANSWER
    assert not _of(model, "cascade") and not e.events.of_run(r.run_id, ("loop.cascade",))


@pytest.mark.parametrize("written", [WRITTEN, '```json\n{"name": "lookup", "arguments": {"id": "R1"}}\n```',
                                     '[TOOL_CALLS] [{"name": "lookup", "arguments": {"id": "R1"}}]'])
def test_a_call_written_as_text_is_made_by_the_cascades_model(make_engine, written: str) -> None:
    """Why the cascade reads the words too: a local server whose tool parser misses a call leaves it in the
    words, and without the cascade the loop takes them for the final answer (the next test)."""
    read: list[dict] = []
    e, model = make_engine({"loop": [written, ANSWER], "cascade": LOOKUP, "verify": PASS}, CASCADE)
    _tools(e, read, [])
    r = _run(e, cascade=True)
    assert r.ok and r.output == ANSWER and read == [{"id": "R1"}]
    [event] = e.events.of_run(r.run_id, ("loop.cascade",))
    assert event["data"]["faults"][0].startswith("a call written as text")


def test_without_the_cascade_a_call_written_as_text_is_the_answer(make_engine) -> None:
    """What the cascade is for: the same turn, with the setting off, ends the loop with the written call."""
    e, model = make_engine({"loop": [WRITTEN, ANSWER], "cascade": LOOKUP, "verify": PASS}, CASCADE)
    _tools(e, [], [])
    r = _run(e)
    assert r.output == WRITTEN and not _of(model, "cascade")


def test_an_empty_answer_is_the_cascades_words(make_engine) -> None:
    e, model = make_engine({"loop": [ModelResponse(text="")], "cascade": ANSWER, "verify": PASS}, CASCADE)
    _tools(e, [], [])
    r = _run(e, cascade=True)
    assert r.ok and r.output == ANSWER
    [event] = e.events.of_run(r.run_id, ("loop.cascade",))
    assert event["data"]["faults"] == ["an empty answer: no call and no words"] and event["data"]["calls"] == []


def test_the_cascades_words_cut_off_go_on_on_its_model(make_engine) -> None:
    cut = ModelResponse(text="Your flight HAT1 is", finish="length")
    e, model = make_engine({"loop": [ModelResponse(text="")], "cascade": [cut, " delayed 3 hours."],
                            "verify": PASS}, CASCADE)
    _tools(e, [], [])
    r = _run(e, cascade=True)
    assert r.output == "Your flight HAT1 is delayed 3 hours."
    assert [c.role for c in _of(model, "cascade")] == ["cascade", "cascade"]


def test_the_cascades_answer_is_the_turn_even_with_a_fault_left_and_the_event_says_so(make_engine) -> None:
    """The stronger model is asked once a turn: a fault left in its answer is the tool's to report, as it would be
    without the cascade, and the event keeps it (``still``)."""
    e, model = make_engine({"loop": [NO_ID, ANSWER], "cascade": [NO_ID], "verify": PASS}, CASCADE)
    _tools(e, [], [])
    r = _run(e, cascade=True)
    [event] = e.events.of_run(r.run_id, ("loop.cascade",))
    assert event["data"]["still"] == ["lookup: missing id"] and len(_of(model, "cascade")) == 1
    tool = [m for m in _of(model, "loop")[1].messages if m.role == "tool"]
    assert tool[0].content == "ERROR: lookup: missing argument(s) id"


def test_without_a_cascade_role_the_turns_stay_on_the_loops_model_and_the_run_says_so(make_engine) -> None:
    read: list[dict] = []
    e, model = make_engine({"loop": [NO_ID, LOOKUP, ANSWER], "cascade": LOOKUP, "verify": PASS}, NO_EXPLORE)
    _tools(e, read, [])
    r = _run(e, cascade=True)
    assert r.ok and not _of(model, "cascade") and read == [{"id": "R1"}]  # the second turn's own call
    [event] = e.events.of_run(r.run_id, ("loop.cascade",))
    assert event["data"]["off"].startswith("no cascade entry in the models' roles")


def test_a_cascade_model_that_cannot_be_reached_leaves_the_first_answer_and_says_why(make_engine) -> None:
    e, model = make_engine({"loop": [NO_ID, ANSWER], "cascade": _unreachable, "verify": PASS}, CASCADE)
    _tools(e, [], [])
    r = _run(e, cascade=True)
    assert r.ok and r.output == ANSWER
    [event] = e.events.of_run(r.run_id, ("loop.cascade",))
    assert event["data"]["error"] == "HTTP 503 from the provider" and "calls" not in event["data"]
    tool = [m for m in _of(model, "loop")[1].messages if m.role == "tool"]
    assert tool[0].content.startswith("ERROR: lookup: missing argument(s) id")  # the first answer ran, and failed


def test_a_run_with_no_model_calls_to_spare_keeps_them_for_its_answer(make_engine) -> None:
    """The loop keeps its last calls for the answer and the check after it: a fault found there is not escalated,
    and the event says why."""
    e, model = make_engine({"loop": [NO_ID, ANSWER], "cascade": LOOKUP, "verify": PASS}, CASCADE)
    _tools(e, [], [])
    r = _run(e, cascade=True, max_llm_calls=4)
    assert r.ok and not _of(model, "cascade")
    [event] = e.events.of_run(r.run_id, ("loop.cascade",))
    assert event["data"]["skipped"] == "the run's budget of model calls is nearly spent"


def test_with_the_writer_on_a_call_that_acts_is_the_writers_whoever_made_it(make_engine) -> None:
    """Both settings on: the cascade's model makes the call the cheap one wrote as text, and that call acts, so the
    writer is asked for the turn too and its call is the one that runs."""
    sent: list[dict] = []
    written = '<tool_call>{"name": "send_certificate", "arguments": {"user_id": "u1", "amount": 50}}</tool_call>'
    e, model = make_engine({"loop": [written, "A note is on your file."], "cascade": CERTIFICATE, "writer": NOTE,
                            "verify": PASS}, BOTH)
    _tools(e, [], sent)
    r = _run(e, cascade=True, write_model=True)
    assert r.ok and sent == [{"text": "upset about the delay"}]
    assert [c.purpose for c in model.calls][:3] == ["loop", "cascade", "writer"]
    [cascaded] = e.events.of_run(r.run_id, ("loop.cascade",))
    [escalated] = e.events.of_run(r.run_id, ("loop.escalated",))
    assert cascaded["data"]["calls"] == ["send_certificate"] and escalated["data"]["calls"] == ["add_note"]


def test_with_the_writer_on_a_faulty_call_that_acts_goes_to_the_writer_alone(make_engine) -> None:
    """A call that acts is the writer's to make: the cheap model's, with an amount in words, is asked of the writer
    once, not of the cascade's model first."""
    sent: list[dict] = []
    words = {"tool_calls": [{"name": "send_certificate", "arguments": {"user_id": "u1", "amount": "fifty"}}]}
    e, model = make_engine({"loop": [words, "Sent."], "cascade": NOTE, "writer": CERTIFICATE, "verify": PASS}, BOTH)
    _tools(e, [], sent)
    r = _run(e, cascade=True, write_model=True)
    assert r.ok and sent == [{"user_id": "u1", "amount": 50}]
    assert not _of(model, "cascade") and not e.events.of_run(r.run_id, ("loop.cascade",))


def test_a_writer_that_cannot_be_reached_leaves_a_faulty_turn_to_the_cascade(make_engine) -> None:
    sent: list[dict] = []
    words = {"tool_calls": [{"name": "send_certificate", "arguments": {"user_id": "u1", "amount": "fifty"}}]}
    e, model = make_engine({"loop": [words, "Sent."], "cascade": CERTIFICATE, "writer": _unreachable,
                            "verify": PASS}, BOTH)
    _tools(e, [], sent)
    r = _run(e, cascade=True, write_model=True)
    assert r.ok and sent == [{"user_id": "u1", "amount": 50}]
    assert len(_of(model, "writer")) == 1  # asked once: the cascade's call that acts is not asked of it again


# -- what counts as a fault -----------------------------------------------------------------------------------------
SPECS = [
    ToolSpec("lookup", "", schema({"id": "string"}, ["id"])),
    ToolSpec("book", "", {"type": "object", "additionalProperties": False, "required": ["cabin", "bags"],
                          "properties": {"cabin": {"type": "string", "enum": ["business", "economy"]},
                                         "bags": {"type": "integer"}, "insured": {"type": "boolean"},
                                         "price": {"type": "number"}, "flights": {"type": "array"},
                                         "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                         "who": {"anyOf": [{"$ref": "#/$defs/Passenger"}, {"type": "null"}]}}}),
]


def _calls(*calls: tuple[str, object]) -> ModelResponse:
    return ModelResponse(tool_calls=[ToolCall(f"c{i}", name, args) for i, (name, args) in  # type: ignore[misc]
                                     enumerate(calls)])


@pytest.mark.parametrize("resp, found", [
    (_calls(("lookup", {"id": "R1"})), []),
    (_calls(("book", {"cabin": "economy", "bags": 2, "insured": True, "price": 3, "flights": [],
                      "note": None, "who": {"name": "x"}})), []),
    (_calls(("book", {"cabin": "economy", "bags": 2.0})), []),  # an integer may come as 2.0
    (ModelResponse(text="Your flight is delayed."), []),
    (ModelResponse(text='{"name": "weather", "arguments": {}}'), []),  # JSON, but no call of a tool offered
    (ModelResponse(text=""), ["an empty answer: no call and no words"]),
    (ModelResponse(text="  \n"), ["an empty answer: no call and no words"]),
    (ModelResponse(text="<|python_tag|>{\"name\": \"lookup\", \"parameters\": {\"id\": \"R1\"}}"),
     ["a call written as text (<|python_tag|>), not made"]),
    (ModelResponse(text='{"name": "lookup", "parameters": {"id": "R1"}}'),
     ["a call written as text (JSON naming lookup), not made"]),
    (_calls(("lookups", {"id": "R1"})), ["lookups is not one of the tools offered"]),
    (_calls(("lookup", {"_raw": '{"id": "R1"'})), ["lookup: the arguments are not a JSON object"]),
    (_calls(("lookup", ["R1"])), ["lookup: the arguments are not a JSON object"]),
    (_calls(("lookup", {})), ["lookup: missing id"]),
    (_calls(("lookup", {"id": 7})), ["lookup: id is integer, not string"]),
    (_calls(("lookup", {"id": None})), ["lookup: id is null, not string"]),
    (_calls(("book", {"cabin": "Economy", "bags": 1})), ['book: cabin "Economy" is not one of business, economy']),
    (_calls(("book", {"cabin": "economy", "bags": True})), ["book: bags is boolean, not integer"]),
    (_calls(("book", {"cabin": "economy", "bags": 1.5})), ["book: bags is number, not integer"]),
    (_calls(("book", {"cabin": "economy", "bags": "2"})), ["book: bags is string, not integer"]),
    (_calls(("book", {"cabin": "economy", "bags": 1, "note": 3})), ["book: note is integer, not string or null"]),
    (_calls(("book", {"cabin": "economy", "bags": 1, "seat": "2A"})), ["book: seat is not one of its arguments"]),
    (_calls(("lookup", {"id": "R1", "verbose": True})), []),  # extra names pass where the schema allows them
])
def test_what_counts_as_a_fault_of_form(resp: ModelResponse, found: list[str]) -> None:
    assert faults(resp, SPECS) == found


def test_faults_are_named_at_most_five_and_each_kept_short() -> None:
    many = _calls(*[("nope" * 30, {}) for _ in range(8)])
    found = faults(many, SPECS)
    assert len(found) == 5 and all(len(f) <= 200 for f in found)
