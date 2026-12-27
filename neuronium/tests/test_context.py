"""The loop's context (DeepSeek Harness backlog NG-401…408): a prefix that stays the same from call to call, a
compaction the prompt cache serves, a threshold from the model's window, one hard compaction after the provider
refuses a request as too long, long outputs spilled to a file of the run, the transcript counted from the
provider's own count of the last prompt, the project's instruction files in the system message, and the
environment's lines in the first user turn."""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

import pytest

from neuronium import prompts
from neuronium.agent import project
from neuronium.agent.loop import TokenMeter, context_threshold, message_tokens
from neuronium.models.base import ContextOverflow, Message, ModelError, ModelResponse, ToolCall, Usage, post_json
from neuronium.tools.base import SPILL_DIR, Tool, ToolCtx, ToolError, schema
from neuronium.tools.builtin import builtin_tools

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 0.9, "issues": []}
ANSWER = "Done: every record was read."
BIG = 8000  # characters of each lookup's answer: six of them are over a small window


def _lookup(i: int) -> dict:
    return {"tool_calls": [{"name": "lookup", "arguments": {"id": f"R{i}"}}]}


def _tools(e) -> None:
    e.approver = lambda request: True
    e.tools.add(Tool("lookup", "Look up a record.", schema({"id": "string"}, ["id"]),
                     lambda args, _ctx: f"record {args['id']}: " + "detail " * (BIG // 7), "read"))


def _run(e, **harness):
    return e.run("Read records R1 to R12 and say when every one is read.", mode="loop",
                 harness={"_tools": ["lookup"], **harness})


def _of(model, purpose: str):
    return [c for c in model.calls if c.purpose == purpose]


# -- NG-403: the threshold from the model's window ----------------------------------------------------------------
@pytest.mark.parametrize("window, out, want", [(128_000, 8192, 102_400), (32_000, 4096, 24_704),
                                               (1_000_000, 32_768, 800_000)])
def test_the_threshold_follows_the_window(window: int, out: int, want: int) -> None:
    assert context_threshold(window, out) == want


def test_the_threshold_is_never_negative() -> None:
    """An output limit that takes the whole window would make ``W − max_output − margin`` negative: the loop would
    compact on every turn, or never answer. It is a quarter of the window then."""
    assert context_threshold(4096, 8192) == 1024 and context_threshold(0, 0) == 0


def test_the_loop_compacts_at_the_windows_threshold_and_an_explicit_limit_wins(make_engine) -> None:
    window = {"model": {"context_window": 8000, "max_tokens": 1000}, **NO_EXPLORE}
    script = {"loop": [_lookup(i) for i in range(1, 13)] + [ANSWER], "compact": "R1 to R12 read.", "verify": PASS}
    e, _ = make_engine(script, window)
    _tools(e)
    r = _run(e)
    assert r.ok and r.output == ANSWER
    events = [ev["data"] for ev in e.events.of_run(r.run_id, ("loop.compacted",))]
    assert events and all(d["limit"] == 6200 and d["limit_from"] == "context_window" for d in events)
    assert all(d["tokens_after"] < d["tokens_before"] for d in events)
    e, _ = make_engine(script, window)
    _tools(e)
    r = _run(e, context_tokens=50_000)
    assert r.ok and not e.events.of_run(r.run_id, ("loop.compacted",))


# -- NG-401: the same prefix from call to call --------------------------------------------------------------------
def test_the_prefix_stays_the_same_from_turn_to_turn(make_engine) -> None:
    """Five turns with no compaction: the first two messages of every request are the same, byte for byte, and
    every ``llm.call`` of the loop carries the same ``prefix_hash``; what changes (a reminder) is added at the end."""
    e, model = make_engine({"loop": [_lookup(1), _lookup(2), _lookup(3), _lookup(4), ANSWER], "verify": PASS},
                           NO_EXPLORE)
    _tools(e)
    r = _run(e)
    assert r.ok
    loops = _of(model, "loop")
    assert len(loops) == 5
    lead = [(m.role, m.content) for m in loops[0].messages[:2]]
    assert all([(m.role, m.content) for m in req.messages[:2]] == lead for req in loops)
    hashes = {ev["data"]["prefix_hash"] for ev in e.events.of_run(r.run_id, ("llm.call",))
              if ev["data"]["purpose"] == "loop"}
    assert len(hashes) == 1 and re.fullmatch(r"[0-9a-f]{12}", hashes.pop())


# -- NG-402: the summary is asked with the same messages and tools ------------------------------------------------
def test_the_summary_is_asked_of_the_loops_model_with_the_same_messages_and_tools(make_engine) -> None:
    e, model = make_engine({"loop": [_lookup(i) for i in range(1, 13)] + [ANSWER], "compact": "R1 to R6 read.",
                            "verify": PASS}, NO_EXPLORE)
    _tools(e)
    r = _run(e, context_tokens=6000)
    assert r.ok
    [first, *_] = _of(model, "compact")
    asked = first.messages
    before = [req for req in _of(model, "loop") if len(req.messages) >= len(asked) - 1][0]
    assert [(m.role, m.content) for m in asked[:-1]] == [(m.role, m.content) for m in before.messages[:len(asked) - 1]]
    assert [t.name for t in first.tools] == [t.name for t in before.tools] and first.role == before.role
    assert "Do not call a tool" in asked[-1].content
    after = _of(model, "loop")[-1].messages
    assert any(m.content.startswith("Summary of the earlier work") and "R1 to R6 read." in m.content for m in after)
    [event, *_] = [ev["data"] for ev in e.events.of_run(r.run_id, ("loop.compacted",))]
    assert event["how"] == "cache" and event["removed"] > 0


def test_a_summary_answered_with_a_tool_call_falls_back_to_the_transcript(make_engine) -> None:
    e, model = make_engine({"loop": [_lookup(i) for i in range(1, 13)] + [ANSWER], "compact": [_lookup(99),
                            "From the transcript: R1 to R6 read."], "verify": PASS}, NO_EXPLORE)
    _tools(e)
    r = _run(e, context_tokens=6000)
    assert r.ok
    asked = _of(model, "compact")
    assert asked[0].tools and not asked[1].tools
    assert "Summarise this agent transcript" in asked[1].messages[-1].content
    [event, *_] = [ev["data"] for ev in e.events.of_run(r.run_id, ("loop.compacted",))]
    assert event["how"] == "transcript"


# -- NG-404: one hard compaction after the provider says the prompt is too long --------------------------------------
def _too_long(_request):
    raise ContextOverflow("api.example.com answered 400: This model's maximum context length is 32768 tokens")


def test_a_request_over_the_window_is_compacted_hard_and_asked_again(make_engine) -> None:
    e, model = make_engine({"loop": [_lookup(1), _lookup(2), _lookup(3), _too_long, ANSWER],
                            "compact": "R1 to R2 read.", "verify": PASS}, NO_EXPLORE)
    _tools(e)
    r = _run(e)
    assert r.ok and r.output == ANSWER
    [event] = [ev["data"] for ev in e.events.of_run(r.run_id, ("loop.overflow",))]
    assert "maximum context length" in event["error"] and event["tokens_after"] < event["tokens_before"]
    last = _of(model, "loop")[-1].messages
    assert all(m.content.endswith("[elided]") for m in last if m.role == "tool")


def test_a_second_refusal_stops_the_run_with_context_overflow(make_engine) -> None:
    e, _ = make_engine({"loop": [_lookup(1), _too_long, _too_long, ANSWER], "compact": "R1 read.", "verify": PASS},
                       NO_EXPLORE)
    _tools(e)
    r = _run(e)
    assert not r.ok and "context_overflow" in (r.error or "")


@pytest.mark.parametrize("status, body", [
    (400, {"error": {"message": "This model's maximum context length is 32768 tokens. However, you requested 40000 "
                                "tokens", "code": "context_length_exceeded"}}),
    (400, {"error": {"message": "the request exceeds the available context size, try increasing it"}}),
    (400, {"type": "error", "error": {"type": "invalid_request_error",
                                      "message": "prompt is too long: 210000 tokens > 200000 maximum"}}),
    (413, {"error": "Too many tokens in the input"})])
def test_a_provider_refusal_as_too_long_is_recognized(status: int, body: dict) -> None:
    send = lambda url, headers, data, timeout: (status, json.dumps(body).encode(), {})  # noqa: E731
    with pytest.raises(ContextOverflow):
        post_json("https://api.example.com/v1/chat/completions", {}, {}, transport=send)


def test_another_bad_request_is_not_an_overflow() -> None:
    send = lambda url, headers, data, timeout: (400, b'{"error": {"message": "unknown field tools"}}', {})  # noqa
    with pytest.raises(ModelError) as caught:
        post_json("https://api.example.com/v1/chat/completions", {}, {}, transport=send)
    assert not isinstance(caught.value, ContextOverflow)


# -- NG-405: a long output goes to a file of the run ----------------------------------------------------------------
def test_a_long_shell_output_is_spilled_and_its_middle_found_with_fs_grep(make_engine) -> None:
    """200,000 characters of a command's output: the model reads its head and tail and the file's path, finds a
    line from the middle with ``fs_grep`` in that file, and the file goes when the run ends."""
    command = f"{sys.executable} -c \"[print(f'line {{i:05d}} ' + 'x' * 30) for i in range(5000)]\""

    def grep(request):
        said = request.messages[-1].content
        path = re.search(r"is in (\S+\.txt):", said).group(1)
        return {"tool_calls": [{"name": "fs_grep", "arguments": {"pattern": "line 02500", "path": path}}]}

    e, model = make_engine({"loop": [{"tool_calls": [{"name": "shell", "arguments": {"command": command}}]}, grep,
                                     ANSWER], "verify": PASS}, NO_EXPLORE)
    e.approver = lambda request: True
    r = e.run("Run the command and find line 2500.", mode="loop", harness={"_tools": ["shell", "fs_grep"]})
    assert r.ok
    shown, found = [m.content for m in _of(model, "loop")[-1].messages if m.role == "tool"]
    assert len(shown) < 21_000 and "line 00000" in shown and "line 04999" in shown and "line 02500" not in shown
    assert re.search(r"\.txt:\d+: line 02500", found)
    assert not (e.tools.root / SPILL_DIR / r.run_id).exists()


def test_a_tool_with_no_limit_of_its_own_is_spilled_past_fifty_thousand_characters(make_engine) -> None:
    e, model = make_engine({"loop": [{"tool_calls": [{"name": "dump", "arguments": {}}]}, ANSWER], "verify": PASS},
                           NO_EXPLORE)
    e.tools.add(Tool("dump", "Dump everything.", schema({}), lambda args, _ctx: "y" * 120_000, "read"))
    r = e.run("Dump it.", mode="loop", harness={"_tools": ["dump"]})
    assert r.ok
    [shown] = [m.content for m in _of(model, "loop")[-1].messages if m.role == "tool"]
    assert len(shown) < 26_000 and SPILL_DIR in shown


def test_without_a_run_a_long_output_is_only_cut() -> None:
    from neuronium.tools.base import spill

    assert spill("z" * 100, ToolCtx(__import__("pathlib").Path("."), None), "t", 1000) == "z" * 100
    out = spill("z" * 5000, ToolCtx(__import__("pathlib").Path("."), None), "t", 1000)
    assert len(out) < 1100 and "characters cut" in out and SPILL_DIR not in out


# -- Neuronium's own folder is out of the tools' reach ---------------------------------------------------------------
def test_tools_neither_read_nor_change_neuroniums_own_folder(tmp_path) -> None:
    """Regression: found while adding the spill folder (NG-405). ``fs_read`` read ``.neuronium/secrets.env`` and
    ``fs_write`` could rewrite the config's permissions: a prompt injection had the keys and a way to allow itself
    anything. Only the run's spilled outputs are readable there."""
    tools = {t.name: t for t in builtin_tools()}
    (tmp_path / ".neuronium" / "spill" / "r1").mkdir(parents=True)
    (tmp_path / ".neuronium" / "secrets.env").write_text("OPENAI_API_KEY=sk-test-not-a-key\n")
    (tmp_path / ".neuronium" / "spill" / "r1" / "0001-shell.txt").write_text("spilled line\n")
    t = ToolCtx(tmp_path, None)
    for name, args in [("fs_read", {"path": ".neuronium/secrets.env"}),
                       ("fs_read", {"path": "notes/../.neuronium/secrets.env"}),
                       ("fs_write", {"path": ".neuronium/config.json", "content": "{}"}),
                       ("fs_list", {"path": ".neuronium"})]:
        with pytest.raises(ToolError, match="Neuronium's own folder"):
            tools[name].fn(args, t)
    assert tools["fs_read"].fn({"path": ".neuronium/spill/r1/0001-shell.txt"}, t) == "spilled line"
    assert "secrets.env" not in tools["fs_grep"].fn({"pattern": "OPENAI"}, t)


# -- NG-406: the transcript counted from the provider's own count --------------------------------------------------
def test_the_meter_counts_from_the_last_prompts_usage() -> None:
    """A provider whose tokenizer counts a third more than the estimate by characters, and 900 tokens of tools the
    estimate never sees: over a conversation of 20 messages the meter is within 5% of the provider's count, the
    estimate of the whole is not."""
    def true(messages: list[Message]) -> int:
        return 900 + round(1.33 * sum(message_tokens(m) for m in messages))

    meter, messages = TokenMeter(), [Message("system", "You are an agent. " * 40), Message("user", "A task. " * 30)]
    for i in range(9):
        meter.anchor(messages, true(messages))  # the provider's usage for the request just sent
        messages.append(Message("assistant", "", tool_calls=[ToolCall(id=f"c{i}", name="lookup", arguments={"id": f"R{i}"})]))
        messages.append(Message("tool", f"record R{i}: " + "detail " * (60 + 40 * i), tool_call_id=f"c{i}"))
    assert len(messages) == 20
    assert abs(meter.count(messages) - true(messages)) / true(messages) < 0.05
    assert abs(sum(message_tokens(m) for m in messages) - true(messages)) / true(messages) > 0.05
    meter.reset()
    assert meter.count(messages) == sum(message_tokens(m) for m in messages)


def test_a_response_with_no_usage_leaves_the_estimate() -> None:
    meter, messages = TokenMeter(), [Message("user", "hello " * 100)]
    meter.anchor(messages, ModelResponse(text="hi", usage=Usage()).usage.input_tokens)
    assert meter.count(messages) == message_tokens(messages[0])


def test_a_count_of_only_the_uncached_part_is_no_count_of_the_prompt() -> None:
    """Regression: a server that reports only what its cache did not hold made a long transcript look short, and
    nothing shortened it before the provider refused it."""
    meter, messages = TokenMeter(), [Message("user", "hello " * 4000), Message("assistant", "hi")]
    whole = sum(message_tokens(m) for m in messages)
    meter.anchor(messages, 40)
    assert meter.count(messages) == whole
    meter.anchor(messages, whole * 3 // 4)  # a tokenizer kinder than the estimate is believed
    assert meter.count(messages) == whole * 3 // 4


# -- NG-407: the project's instructions, from the repository's root down -------------------------------------------
def test_the_projects_instruction_files_reach_the_system_message_the_roots_first(make_engine) -> None:
    e, model = make_engine({"loop": ["Done.", "Done."], "verify": PASS}, NO_EXPLORE)
    root = e.tools.root
    top = root.parent
    (top / ".git").mkdir()
    (top / "AGENTS.md").write_text("ROOT RULE: run the tests before you push.\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("SUB RULE: answer in short sentences.\n", encoding="utf-8")
    (root / "NEURONIUM.md").write_text("SUB NEURONIUM: the invoices live in data/.\n", encoding="utf-8")
    r = e.run("Say hello", mode="loop")
    r2 = e.run("Say goodbye", mode="loop")
    assert r.ok and r2.ok
    first, second = _of(model, "loop")
    system = first.messages[0].content
    assert second.messages[0].content == system  # the same for every task of the project: the cached prefix
    shown = ["### AGENTS.md\nROOT RULE", f"### {root.name}/AGENTS.md\nSUB RULE",
             f"### {root.name}/NEURONIUM.md\nSUB NEURONIUM"]
    at = [system.index(s) for s in shown]
    assert at == sorted(at)  # the general first, the nearest last
    assert str(top) not in system  # paths relative to the repository's root: no folder above it is shown
    [event] = [ev["data"] for ev in e.events.of_run(r.run_id, ("context.instructions",))]
    assert event["files"] == ["AGENTS.md", f"{root.name}/AGENTS.md", f"{root.name}/NEURONIUM.md"]


def test_without_a_repository_only_the_projects_own_folder_is_read(make_engine) -> None:
    e, model = make_engine({"loop": "Done.", "verify": PASS}, NO_EXPLORE)
    root = e.tools.root
    (root.parent / "AGENTS.md").write_text("PARENT RULE\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("OWN RULE\n", encoding="utf-8")
    assert e.run("Say hello", mode="loop").ok
    system = _of(model, "loop")[0].messages[0].content
    assert "### AGENTS.md\nOWN RULE" in system and "PARENT RULE" not in system


def test_no_instruction_files_and_the_setting_off_leave_the_system_message_as_it_was(make_engine) -> None:
    e, model = make_engine({"loop": ["Done.", "Done."], "verify": PASS}, NO_EXPLORE)
    r = e.run("Say hello", mode="loop")
    plain = _of(model, "loop")[0].messages[0].content
    assert "The project's instructions" not in plain and not e.events.of_run(r.run_id, ("context.instructions",))
    (e.tools.root / "AGENTS.md").write_text("A RULE\n", encoding="utf-8")
    assert e.run("Say hello", mode="loop", harness={"instructions": []}).ok
    assert _of(model, "loop")[1].messages[0].content == plain


def test_over_the_limit_the_nearest_file_is_kept_whole_and_the_root_is_cut(tmp_path) -> None:
    (tmp_path / ".git").mkdir()
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "AGENTS.md").write_text("".join(f"root line {i}\n" for i in range(100)), encoding="utf-8")
    (sub / "AGENTS.md").write_text("near " * 60, encoding="utf-8")
    near = len(("near " * 60).strip())
    found = project.read_instructions(sub, limit=near + 200)
    assert [s for s, _ in found.files] == ["AGENTS.md", "sub/AGENTS.md"]
    assert found.files[1][1] == ("near " * 60).strip() and found.cut == ["AGENTS.md"]
    assert 0 < len(found.files[0][1]) <= 200 and found.files[0][1].endswith(("0", "1", "2", "3", "4", "5", "6",
                                                                             "7", "8", "9"))  # cut at a line
    found = project.read_instructions(sub, limit=near)
    assert [s for s, _ in found.files] == ["sub/AGENTS.md"] and found.left_out == ["AGENTS.md"]
    text = prompts.project_instructions(found.files, found.cut, found.left_out)
    assert "Left out for want of room: AGENTS.md." in text


# -- NG-408: the environment's lines, in the first user turn -------------------------------------------------------
def test_the_first_user_turn_states_the_date_the_folder_the_system_and_the_mode(make_engine) -> None:
    e, model = make_engine({"loop": ["Done.", "Done.", "Done."], "verify": PASS}, NO_EXPLORE)
    assert e.run("Say hello", mode="loop").ok
    [call] = _of(model, "loop")
    system, first = call.messages[0].content, call.messages[1].content
    lines = first.split("## Environment\n", 1)[1].split("\n\nTask:\n", 1)[0].splitlines()
    assert re.fullmatch(r"Today: [A-Z][a-z]+day, \d{4}-\d{2}-\d{2} \(time zone UTC[+-]\d\d:\d\d.*\)", lines[0])
    assert lines[1].startswith(f"Working folder: {e.tools.root.resolve()} ")
    assert lines[2].startswith("System: ") and lines[3].startswith("Permissions: ask (")
    assert first.endswith("Task:\nSay hello")  # the task closes the turn
    assert not re.search(r"\d{4}-\d{2}-\d{2}", system)  # the system message does not change from day to day
    assert e.run("Say hello", mode="loop", harness={"environment": False}).ok
    assert "## Environment" not in _of(model, "loop")[1].messages[1].content
    assert e.run("Say hello", mode="loop", harness={"_permission_mode": "read-only"}).ok
    assert "Permissions: read-only (only tools that read run" in _of(model, "loop")[2].messages[1].content


def test_a_long_run_is_told_the_time_at_the_end_once_an_hour(make_engine, monkeypatch) -> None:
    """NG-408: the first turn states only the date; an hour into a run, the time comes as a message at the end, once
    an hour, never by changing an earlier message (the cached prefix stays the same)."""
    from neuronium.agent import loop

    clock = [1000.0]
    monkeypatch.setattr(loop, "monotonic", lambda: clock[0])
    tick = {"tool_calls": [{"name": "tick", "arguments": {}}]}
    e, model = make_engine({"loop": [tick, tick, tick, "Done."], "verify": PASS}, NO_EXPLORE)
    steps = iter([3601.0, 10.0, 3600.0])  # an hour passes, then ten seconds, then another hour
    e.tools.add(Tool("tick", "Work a while.", schema({}), lambda a, t: clock.__setitem__(0, clock[0] + next(steps))
                     or "worked"))
    r = e.run("Work through the night", mode="loop")
    assert r.ok
    calls = _of(model, "loop")
    told = [[m.content for m in c.messages if m.content.startswith("The time now: ")] for c in calls]
    assert [len(t) for t in told] == [0, 1, 1, 2]
    assert re.fullmatch(r"The time now: [A-Z][a-z]+day, \d{4}-\d{2}-\d{2}, \d\d:\d\d \(time zone UTC.+\)\.",
                        told[1][0])
    assert calls[1].messages[-1].content == told[1][0]  # at the end, after the tool's result
    assert [m.content for m in calls[3].messages[:2]] == [m.content for m in calls[0].messages[:2]]
    assert len(e.events.of_run(r.run_id, ("context.time",))) == 2
    clock[0] += 7200
    assert e.run("Say hello", mode="loop", harness={"environment": False}).ok
    assert not any(m.content.startswith("The time now: ") for m in _of(model, "loop")[-1].messages)


def test_the_environment_keeps_a_moments_own_zone() -> None:
    moment = dt.datetime(2026, 12, 17, 9, 30, tzinfo=dt.timezone(dt.timedelta(hours=3), "MSK"))
    facts = project.environment(Path("."), "auto", now=moment)
    assert (facts["date"], facts["weekday"], facts["zone"]) == ("2026-12-17", "Thursday", "UTC+03:00 (MSK)")
    assert facts["time"] == "09:30"
    utc = project.environment(Path("."), "ask", now=dt.datetime(2026, 1, 5, tzinfo=dt.timezone.utc))
    assert (utc["weekday"], utc["zone"]) == ("Monday", "UTC+00:00")
