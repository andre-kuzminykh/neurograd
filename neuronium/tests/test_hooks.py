"""Subscriptions to the agent's events (DeepSeek Harness backlog NG-101): code between the model and the tools that
may refuse a call, ask a person, change its arguments or what the model reads of its result, send the loop on for
another turn, add a reminder to one request, and look at the transcript before it is compacted; in the tool loop
and in a plan's tool steps alike."""
from __future__ import annotations

import textwrap

from neuronium.agent.hooks import Result, ask, deny, rewrite
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}


def _calls(model, purpose: str = "loop"):
    return [c for c in model.calls if c.purpose == purpose]


def _shell(command: str = "ls") -> dict:
    return {"tool_calls": [{"name": "shell", "arguments": {"command": command}}]}


def _calc(expression: str) -> dict:
    return {"tool_calls": [{"name": "calc", "arguments": {"expression": expression}}]}


class NoShell:
    def before_tool(self, call, ctx):
        return deny("no commands in this workspace") if call.name == "shell" else None


def test_a_subscription_that_refuses_shell_tells_the_model_why_and_records_it(make_engine) -> None:
    e, model = make_engine({"loop": [_shell("rm -rf build"), "I could not run it."], "verify": PASS}, NO_EXPLORE)
    e.approver = lambda request: True
    e.loop_hooks.add(NoShell(), name="no-shell")
    r = e.run("Clean the build folder", mode="loop")
    assert r.ok and r.output == "I could not run it."
    told = _calls(model)[1].messages[-1]
    assert told.role == "tool" and told.content.startswith(
        "ERROR: shell was refused by the subscription no-shell: no commands in this workspace.")
    [event] = [ev["data"] for ev in e.events.of_run(r.run_id, ("hook.denied",))]
    assert event["hook"] == "no-shell" and event["tool"] == "shell"
    assert not e.events.of_run(r.run_id, ("tool.call",))  # the command was never run


def test_the_first_refusal_wins_and_later_subscriptions_see_rewritten_arguments(make_engine) -> None:
    seen = []

    class Double:
        def before_tool(self, call, ctx):
            return rewrite({"expression": f"({call.args['expression']})*2"}) if call.name == "calc" else None

    class Look:
        def before_tool(self, call, ctx):
            seen.append(call.args["expression"])

    e, model = make_engine({"loop": [_calc("20+1"), "The answer is 42."], "verify": PASS}, NO_EXPLORE)
    e.loop_hooks.add(Double(), name="double")
    e.loop_hooks.add(Look(), name="look")
    r = e.run("What is 20+1?", mode="loop")
    assert r.ok and seen == ["(20+1)*2"] and _calls(model)[1].messages[-1].content == "42"
    assert [ev["data"]["hook"] for ev in e.events.of_run(r.run_id, ("hook.rewrote",))] == ["double"]
    e, model = make_engine({"loop": [_shell(), "Stopped."], "verify": PASS}, NO_EXPLORE)
    e.loop_hooks.add(NoShell(), name="first")
    e.loop_hooks.add(type("Allow", (), {"before_tool": lambda self, call, ctx: "allow"})(), name="second")
    r = e.run("List the files", mode="loop")
    assert [ev["data"]["hook"] for ev in e.events.of_run(r.run_id, ("hook.denied",))] == ["first"]


def test_ask_puts_a_call_the_permissions_allow_before_a_person(make_engine) -> None:
    class AskCalc:
        def before_tool(self, call, ctx):
            return ask("figures are checked by a person") if call.name == "calc" else None

    e, model = make_engine({"loop": [_calc("6*7"), _calc("6*7"), "Done."], "verify": PASS}, NO_EXPLORE)
    e.loop_hooks.add(AskCalc(), name="ask-calc")
    answers = iter([False, True])
    asked = []
    e.approver = lambda request: asked.append(request["tool"]) or next(answers)
    r = e.run("What is 6*7?", mode="loop")
    assert r.ok and asked == ["calc", "calc"]  # calc only reads: the permissions alone would never ask
    first, second = (_calls(model)[i].messages[-1].content for i in (1, 2))
    assert first.startswith("ERROR: calc was not allowed") and second == "42"


def test_after_tool_shortens_what_the_model_reads(make_engine) -> None:
    class Short:
        def after_tool(self, call, result, ctx):
            return result.text[:40] + " [shortened]" if len(result.text) > 100 else None

    e, model = make_engine({"loop": [{"tool_calls": [{"name": "dump", "arguments": {}}]}, "Done."], "verify": PASS},
                           NO_EXPLORE)
    e.tools.add(Tool("dump", "Dump the log.", schema({}), lambda args, ctx: "line\n" * 2000, "read"))
    e.loop_hooks.add(Short(), name="short")
    r = e.run("Show the log", mode="loop")
    assert r.ok and _calls(model)[1].messages[-1].content == ("line\n" * 8) + " [shortened]"
    [event] = [ev["data"] for ev in e.events.of_run(r.run_id, ("hook.changed",))]
    assert event["hook"] == "short" and event["chars_before"] == 10_000 and event["chars_after"] == 52


def test_on_stop_sends_the_loop_on_once_a_time_and_no_more_than_hook_continues(make_engine) -> None:
    class Tests:
        def on_stop(self, answer, ctx):
            return "Run the tests before you finish."

    e, model = make_engine({"loop": ["first", "second", "third", "fourth"], "verify": PASS}, NO_EXPLORE)
    e.loop_hooks.add(Tests(), name="tests")
    r = e.run("Fix the bug", mode="loop", harness={"hook_continues": 2})
    assert r.ok and r.output == "third" and len(_calls(model)) == 3
    second = _calls(model)[1].messages
    assert [(m.role, m.content) for m in second[-2:]] == [("assistant", "first"),
                                                          ("user", "Run the tests before you finish.")]
    assert [ev["data"]["n"] for ev in e.events.of_run(r.run_id, ("hook.continued",))] == [1, 2]


def test_a_reminder_goes_with_one_request_and_is_not_kept(make_engine) -> None:
    turns = []

    class Remind:
        def before_request(self, messages, tools, ctx):
            turns.append(len(messages))
            messages.clear()  # a copy: the transcript is not the subscription's to change
            return f"Reminder {len(turns)}: answer in English."

    e, model = make_engine({"loop": [_calc("1+1"), "Two."], "verify": PASS}, NO_EXPLORE)
    e.loop_hooks.add(Remind(), name="remind")
    assert e.run("What is 1+1?", mode="loop").ok
    first, second = (c.messages for c in _calls(model))
    assert first[-1].content == "Reminder 1: answer in English." and len(first) == 3
    assert second[-1].content == "Reminder 2: answer in English." and second[-2].role == "tool"
    assert "Reminder 1" not in " ".join(m.content for m in second)  # sent once, not kept
    assert first[:2] == second[:2]  # the prefix is the same


def test_a_failing_subscription_is_passed_over_unless_it_is_required(make_engine) -> None:
    class Broken:
        def before_tool(self, call, ctx):
            raise RuntimeError("the audit service is down")

        def after_tool(self, call, result, ctx):
            raise RuntimeError("the audit service is down")

    e, model = make_engine({"loop": [_calc("2+2"), "Four."], "verify": PASS}, NO_EXPLORE)
    e.loop_hooks.add(Broken(), name="audit")
    r = e.run("What is 2+2?", mode="loop")
    assert r.ok and _calls(model)[1].messages[-1].content == "4"
    assert {ev["data"]["point"] for ev in e.events.of_run(r.run_id, ("hook.error",))} == {"before_tool",
                                                                                           "after_tool"}
    e, model = make_engine({"loop": [_calc("2+2"), "I could not compute it."], "verify": PASS}, NO_EXPLORE)
    e.loop_hooks.add(Broken(), name="audit", required=True)
    r = e.run("What is 2+2?", mode="loop")
    assert "refused by the subscription audit: it failed and it is required" in _calls(model)[1].messages[-1].content


def test_the_configs_subscriptions_load_in_order_and_a_required_one_that_cannot_load_refuses_every_call(
        make_engine, tmp_path, monkeypatch) -> None:
    (tmp_path / "my_hooks.py").write_text(textwrap.dedent('''
        from neuronium.agent.hooks import deny

        class NoShell:
            def __init__(self, reason="not here"):
                self.reason = reason

            def before_tool(self, call, ctx):
                return deny(self.reason) if call.name == "shell" else None
        '''), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    hooks = [{"name": "no-shell", "use": "my_hooks:NoShell", "options": {"reason": "ask the team"}}]
    e, model = make_engine({"loop": [_shell(), "No."], "verify": PASS}, {**NO_EXPLORE, "loop_hooks": hooks})
    assert [s.name for s in e.loop_hooks.subs] == ["no-shell"]
    e.run("List the files", mode="loop")
    assert "refused by the subscription no-shell: ask the team" in _calls(model)[1].messages[-1].content
    broken = hooks + [{"name": "audit", "use": "no_such_module:Audit", "required": True}]
    e, model = make_engine({"loop": [_calc("1+2"), "No."], "verify": PASS}, {**NO_EXPLORE, "loop_hooks": broken})
    assert "ModuleNotFoundError" in e.loop_hooks.errors["audit"]
    e.run("What is 1+2?", mode="loop")
    assert "refused by the subscription audit: it is required and could not be loaded" in \
        _calls(model)[1].messages[-1].content


def test_a_plans_tool_steps_meet_the_same_subscriptions(make_engine) -> None:
    class NoCalc:
        def before_tool(self, call, ctx):
            return deny("figures come from the ledger") if call.name == "calc" and call.mode == "plan" else None

    class Rounded:
        def after_tool(self, call, result, ctx):
            return Result(f"about {result.text}", result.ok) if call.mode == "plan" else None

    step = {"steps": [{"id": "s1", "kind": "tool", "tool": "calc", "args": {"expression": "10/4"}}], "output": "s1"}
    e, _ = make_engine({"verify": PASS}, NO_EXPLORE)
    e.loop_hooks.add(Rounded(), name="rounded")
    r = e.run("ten by four", graph=SkillGraph.from_plan(step))
    assert r.ok and r.output == "about 2.5"
    e.loop_hooks.add(NoCalc(), name="no-calc")
    r = e.run("ten by four", graph=SkillGraph.from_plan(step))
    assert not r.ok and "calc was refused by the subscription no-calc: figures come from the ledger" in r.error


def test_a_subscription_looks_at_the_transcript_before_it_is_compacted(make_engine) -> None:
    looked = []

    class Archive:
        def on_compact(self, messages, ctx):
            looked.append(len(messages))
            messages.clear()  # a copy: the compaction goes on with the transcript as it is

    lookups = [{"tool_calls": [{"name": "lookup", "arguments": {"id": f"R{i}"}}]} for i in range(1, 13)]
    e, _ = make_engine({"loop": lookups + ["Done: every record was read."], "compact": "R1 to R12 read.",
                        "verify": PASS}, {"model": {"context_window": 8000, "max_tokens": 1000}, **NO_EXPLORE})
    e.approver = lambda request: True
    e.tools.add(Tool("lookup", "Look up a record.", schema({"id": "string"}, ["id"]),
                     lambda args, _ctx: f"record {args['id']}: " + "detail " * 1100, "read"))
    e.loop_hooks.add(Archive(), name="archive")
    r = e.run("Read records R1 to R12 and say when every one is read.", mode="loop", harness={"_tools": ["lookup"]})
    compactions = e.events.of_run(r.run_id, ("loop.compacted",))
    assert r.ok and compactions and len(looked) == len(compactions) and all(n >= 8 for n in looked)
