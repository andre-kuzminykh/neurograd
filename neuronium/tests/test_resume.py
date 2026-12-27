"""A run that goes on after its process died (DeepSeek Harness backlog NG-501…504): the transcript is what the
model saw, a call that acts is written as started before it runs, a continuation answers every call of the last
turn, a dead run is found and continued, and one that dies at every continuation is continued by itself once."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from neuronium import Engine, ScriptedModel
from neuronium.models.base import Message, ToolCall
from neuronium.tools.base import Tool, schema
from neuronium.transcript import (CARRIED, ResumeRefused, Transcript, as_dicts, owner_alive, sweep, unanswered)
from neuronium.util import canonical_json

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}
SRC = str(Path(__file__).resolve().parents[1] / "src")
CONFIG = {"model": {"provider": "openai", "name": "test-model"}, "harness": {"fast_path": False},
          "learn": {"explore": False}}

# a process that runs a task of three turns and dies in the third, in the call that acts
CHILD = r'''
import os, sys
from neuronium import Engine, ScriptedModel
from neuronium.tools.base import Tool, schema

root, what = sys.argv[1], sys.argv[2]
CONFIG = {"model": {"provider": "openai", "name": "test-model"}, "harness": {"fast_path": False},
          "learn": {"explore": False}}

def call(name, n):
    return {"tool_calls": [{"id": f"c{n}", "name": name, "arguments": {"n": n}}]}

def boom(args, t):
    os._exit(3)  # the process dies inside the call: no except, no finally, nothing closed

loop = [call("look", 1), call("look", 2), call("boom", 3)] if what == "run" else [call("boom", 9)]
e = Engine(root, config=CONFIG, model=ScriptedModel({"loop": loop}), env={})
e.tools.add(Tool("look", "Look at the shelf.", schema({"n": "integer"}), lambda a, t: f"3 jars ({a.get('n')})"))
e.tools.add(Tool("boom", "Press the button.", schema({"n": "integer"}), boom, risk="write"))
e.approver = lambda request: True
if what == "run":
    e.run("Count the jars, then press the button", mode="loop")
else:  # what a server does when it starts, with resume.auto on
    plan = e.recover(auto=True)
    for rid in plan["resume"]:
        e.resume(rid, auto=True)
print("survived")
'''


def _child(root: Path, what: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")}
    return subprocess.run([sys.executable, "-c", CHILD, str(root), what], env=env, capture_output=True, text=True,
                          timeout=120)


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _call(name: str, i: int, **args: Any) -> dict:
    return {"tool_calls": [{"id": f"c{i}", "name": name, "arguments": args}]}


def _loop(model: ScriptedModel) -> list:
    return [c for c in model.calls if c.purpose == "loop"]


def _tools(e: Engine) -> list[str]:
    stamped: list[str] = []
    e.tools.add(Tool("look", "Look at the shelf.", schema({"n": "integer"}), lambda a, t: f"3 jars ({a.get('n')})"))
    e.tools.add(Tool("stamp", "Stamp the form.", schema({"n": "integer"}),
                     lambda a, t: stamped.append(str(a.get("n"))) or f"stamped {a.get('n')}", risk="write"))
    e.approver = lambda request: True
    return stamped


def test_the_transcript_is_what_the_fourth_request_sent(make_engine) -> None:
    """NG-501: after three turns, the transcript is the list of messages the fourth request sent, byte for byte;
    the call that acts is written started, then finished with its result."""
    e, model = make_engine({"loop": [_call("look", 1, n=1), _call("stamp", 2, n=2), _call("look", 3, n=3),
                                     "Three jars, form stamped."], "verify": PASS}, NO_EXPLORE)
    _tools(e)
    r = e.run("Count the jars and stamp the form", mode="loop")
    assert r.ok and r.output == "Three jars, form stamped."
    fourth = _loop(model)[3].messages
    _, written = Transcript.load(e.store, r.run_id)
    assert canonical_json(as_dicts(written)) == canonical_json(as_dicts(fourth))
    assert [m.role for m in written] == ["system", "user"] + ["assistant", "tool"] * 3
    [row] = e.store.query("SELECT * FROM tool_calls WHERE run_id=?", [r.run_id])
    assert (row["tool"], row["risk"], row["status"], row["result"], row["ok"]) == \
        ("stamp", "write", "finished", "stamped 2", 1)
    assert row["seq"] == 4 and row["n"] == 0 and row["started"] and row["ended"]


def test_no_transcript_where_it_is_off_or_the_run_keeps_no_records(make_engine) -> None:
    for harness in ({"transcript": False}, {"_shadow": True}):
        e, _ = make_engine({"loop": [_call("look", 1, n=1), "Done."], "verify": PASS}, NO_EXPLORE)
        _tools(e)
        r = e.run("Count the jars", mode="loop", harness=harness)
        assert r.ok and not e.store.query("SELECT * FROM transcript WHERE run_id=?", [r.run_id])


def test_a_process_that_dies_in_a_call_that_acts_leaves_it_started_and_is_continued(tmp_path) -> None:
    """NG-502 and NG-504: the process dies inside the third turn's call (``os._exit``): the call is written as
    started and not finished, the run is still "running" under a process that is gone; at the next start it is
    interrupted, and its continuation answers the call as of unknown outcome and finishes the task."""
    done = _child(tmp_path, "run")
    assert done.returncode == 3 and "survived" not in done.stdout, done.stderr
    model = ScriptedModel({"loop": ["I checked: the button was pressed once. Three jars."], "verify": PASS})
    e = Engine(tmp_path, config=CONFIG, model=model, env={})
    try:
        [run] = e.runs.list(5)
        rid = run["id"]
        assert run["status"] == "running" and owner_alive(e.runs.get(rid)) is False
        [row] = e.store.query("SELECT * FROM tool_calls WHERE run_id=?", [rid])
        assert (row["tool"], row["status"], row["ended"], row["result"]) == ("boom", "started", None, None)
        _, written = Transcript.load(e.store, rid)
        assert [m.role for m in written] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
        assert written[-1].tool_calls[0].name == "boom"

        assert e.recover() == {"interrupted": [rid], "resume": [], "skipped": []}
        assert e.runs.get(rid)["status"] == "interrupted"
        e.tools.add(Tool("boom", "Press the button.", schema({"n": "integer"}), lambda a, t: "pressed",
                         risk="write"))
        r = e.resume(rid)
        assert r.ok and r.run_id == rid and r.output == "I checked: the button was pressed once. Three jars."
        sent = _loop(model)[0].messages
        assert [m.role for m in sent[6:]] == ["assistant", "tool", "user"]
        assert sent[7].tool_call_id == "c3" and sent[7].content.startswith("TOOL_OUTCOME_UNKNOWN")
        assert sent[8].content.startswith("The time now:")  # it may go on a day later: it is told the time
        assert unanswered(sent) == []
        run = e.runs.get(rid)
        assert (run["status"], run["resumes"], run["settled"]) == ("ok", 1, 1)
        types = [ev["type"] for ev in e.events.of_run(rid)]
        assert types.count("run.start") == 1 and "run.interrupted" in types and "run.resumed" in types
    finally:
        e.close()


def test_a_run_that_dies_at_every_continuation_is_continued_by_itself_once(tmp_path) -> None:
    """NG-504: with resume.auto, the server's start continues an interrupted run; the continuation dies before its
    first turn ends (it presses the button again), and the next start does not continue it by itself again."""
    assert _child(tmp_path, "run").returncode == 3
    again = _child(tmp_path, "again")  # the start: interrupted, continued, and dead again in the same call
    assert again.returncode == 3 and "survived" not in again.stdout, again.stderr
    e = Engine(tmp_path, config=CONFIG, model=ScriptedModel({}), env={})
    try:
        [run] = e.runs.list(5)
        rid = run["id"]
        assert (run["status"], run["resumes"], run["settled"]) == ("running", 1, 0)
        plan = e.recover(auto=True)
        assert plan["interrupted"] == [rid] and plan["resume"] == []
        assert plan["skipped"] == [{"run_id": rid, "reason": "its last continuation stopped before it finished a "
                                                              "turn"}]
        assert e.runs.get(rid)["resumes"] == 1  # continued by itself exactly once
        assert [ev["type"] for ev in e.events.of_run(rid)].count("run.resumed") == 1
    finally:
        e.close()


def _stopped(e: Engine, calls: list[ToolCall], started: dict[int, str | None]) -> str:
    """A run of the loop whose process died after its model asked for ``calls``: the conversation written, and,
    for the calls that act, the index → None (started) or the result written when it finished."""
    ctx = e.open_run("Count the jars and stamp the forms")
    t = Transcript(e.store, ctx.run_id)
    t.sync([Message("system", "You work with tools."), Message("user", "Count the jars and stamp the forms"),
            Message("assistant", "", tool_calls=calls)])
    t.acting(2, calls)
    for n, result in started.items():
        t.started(calls[n], "write")
        if result is not None:
            t.finished(calls[n], result, True)
    e.live.pop(ctx.run_id, None)
    e.runs.set(ctx.run_id, status="interrupted")
    return ctx.run_id


def test_a_continuation_answers_every_call_of_the_last_turn(make_engine) -> None:
    """NG-503: a call that only reads is made again, one that acts and finished gets the result written, one that
    started and did not finish is of unknown outcome, one never begun was not started; the request after passes
    the check of pairs."""
    e, model = make_engine({"loop": ["Done, with care."], "verify": PASS}, NO_EXPLORE)
    stamped = _tools(e)
    calls = [ToolCall("a", "look", {"n": 1}), ToolCall("b", "stamp", {"n": 2}), ToolCall("c", "stamp", {"n": 3}),
             ToolCall("d", "stamp", {"n": 4})]
    rid = _stopped(e, calls, {1: "stamped 2", 2: None})
    r = e.resume(rid)
    assert r.ok and stamped == []  # nothing that acts was done again
    sent = _loop(model)[0].messages
    assert unanswered(sent) == []
    answers = {m.tool_call_id: m.content for m in sent if m.role == "tool"}
    assert answers["a"] == "3 jars (1)" and answers["b"] == "stamped 2"
    assert answers["c"].startswith("TOOL_OUTCOME_UNKNOWN") and answers["d"].startswith("TOOL_NOT_STARTED")
    [ev] = e.events.of_run(rid, ("loop.resumed",))
    assert {k: ev["data"][k] for k in ("restored", "again", "unknown", "not_started")} == \
        {"restored": 1, "again": 1, "unknown": 1, "not_started": 1}
    graph = e.runs.graph(rid)
    assert [s["status"] for s in graph["states"].values()][:4] == ["done", "done", "failed", "failed"]


def test_a_continuation_keeps_what_the_caller_granted(make_engine) -> None:
    """The private settings a continuation needs go with the run (``carried``): a grant of tools stays a grant."""
    class Crash(BaseException):
        pass

    def crash(args: dict, t: Any) -> str:
        raise Crash()

    e, model = make_engine({"loop": [_call("crash", 1), "Done."], "verify": PASS}, NO_EXPLORE)
    _tools(e)
    e.tools.add(Tool("crash", "Crash.", schema({}), crash, risk="write"))
    with pytest.raises(Crash):
        e.run("Count the jars", mode="loop", harness={"_tools": ["look", "crash"]},
              checklist=["must: says how many jars"])
    [run] = e.runs.list(5)
    rid = run["id"]
    carried = e.runs.get(rid)["carried"]
    assert '"_tools": ["look", "crash"]' in carried and "_checklist" in carried
    assert set(CARRIED) >= {"_tools", "_checklist", "_context"}
    e.live.pop(rid)
    e.runs.set(rid, owner=f"{socket.gethostname()}:{_dead_pid()}")
    r = e.resume(rid)
    offered = {t.name for t in _loop(model)[1].tools}
    assert "look" in offered and "stamp" not in offered and "fs_write" not in offered
    assert r.run_id == rid


def test_what_cannot_be_continued_is_refused(make_engine) -> None:
    e, _ = make_engine({"loop": [_call("look", 1, n=1), "Done."], "plan": {"steps": [
        {"id": "s", "kind": "llm", "prompt": "Answer: {{task}}"}], "output": "s"}, "*": "fine", "verify": PASS},
        NO_EXPLORE)
    _tools(e)
    with pytest.raises(LookupError):
        e.resume("run_nothing")
    done = e.run("Count the jars", mode="loop")
    with pytest.raises(ResumeRefused, match="finished"):
        e.resume(done.run_id)
    unkept = e.run("Say hello", mode="plan", harness={"transcript": False})  # it writes down nothing as it goes
    e.runs.set(unkept.run_id, status="failed")
    with pytest.raises(ResumeRefused, match="kept nothing to go on from"):
        e.resume(unkept.run_id)
    assert not e.resumable(unkept.run_id)
    ctx = e.open_run("still going")  # its process is this one, and it runs
    with pytest.raises(ResumeRefused, match="still running"):
        e.resume(ctx.run_id)
    child = e.open_run("a part", parent=ctx)
    with pytest.raises(ResumeRefused, match="sub-run"):
        e.resume(child.run_id)


def test_the_sweep_marks_only_runs_whose_owner_is_gone(engine) -> None:
    e = engine
    here = socket.gethostname()
    mine = e.open_run("mine")  # this process: alive
    dead = e.open_run("dead")
    e.runs.set(dead.run_id, owner=f"{here}:{_dead_pid()}")
    sub = e.open_run("its part", parent=dead)
    late = e.open_run("past its lease")
    e.runs.set(late.run_id, owner="elsewhere:1", lease_until="2000-01-01T00:00:00+00:00")
    away = e.open_run("on another machine")
    e.runs.set(away.run_id, owner="elsewhere:1")
    old = e.open_run("from before the owner")
    e.runs.set(old.run_id, owner=None, lease_until=None)
    long = e.open_run("a long call past its lease, its process alive")  # this process: a tool outlasting the budget
    e.runs.set(long.run_id, lease_until=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat())
    reused = e.open_run("a day past its lease: the process id is another program's")
    e.runs.set(reused.run_id, lease_until=(datetime.now(timezone.utc) - timedelta(days=2)).isoformat())
    e.live.clear()
    marked = sweep(e.store, e.events)
    assert sorted(marked) == sorted([dead.run_id, late.run_id, reused.run_id])
    status = {rid: e.runs.get(rid)["status"] for rid in (mine.run_id, dead.run_id, sub.run_id, late.run_id,
                                                         away.run_id, old.run_id, long.run_id)}
    assert status == {mine.run_id: "running", dead.run_id: "interrupted", sub.run_id: "interrupted",
                      late.run_id: "interrupted", away.run_id: "running", old.run_id: "running",
                      long.run_id: "running"}
    assert "lease" in e.runs.get(late.run_id)["error"] and "process" in e.runs.get(dead.run_id)["error"]
    assert "another program" in e.runs.get(reused.run_id)["error"]


def test_auto_continues_a_run_whose_last_continuation_did_a_turn(engine) -> None:
    e = engine
    rids = []
    for resumes, settled in ((0, 0), (1, 1), (1, 0), (3, 1)):
        ctx = e.open_run(f"run {resumes}/{settled}")
        Transcript(e.store, ctx.run_id).sync([Message("system", "s"), Message("user", "u")])
        e.runs.set(ctx.run_id, owner=f"{socket.gethostname()}:{_dead_pid()}", resumes=resumes, settled=settled)
        rids.append(ctx.run_id)
    e.live.clear()
    plan = e.recover(auto=True)
    assert plan["resume"] == rids[:2]
    assert {s["run_id"]: s["reason"] for s in plan["skipped"]} == {
        rids[2]: "its last continuation stopped before it finished a turn",
        rids[3]: "it was continued 3 times (resume.max_auto)"}
    assert e.recover(auto=True) == {"interrupted": [], "resume": [], "skipped": []}  # found once
