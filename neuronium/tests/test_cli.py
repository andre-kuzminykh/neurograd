"""The command line: every command, offline, through main() — the answer on stdout, the trace on stderr."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from neuronium.cli import Printer, Prompter, Style, build_parser, main


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    assert main(["init", str(tmp_path)]) == 0
    return tmp_path


def cli(capsys, *args: str) -> tuple[int, str, str]:
    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def test_init_and_info(ws, capsys) -> None:
    capsys.readouterr()
    code, out, _ = cli(capsys, "-w", str(ws), "info")
    info = json.loads(out)
    assert code == 0 and info["workspace"].endswith(".neuronium") and info["model"]["offline"] is True


def test_global_options_work_before_and_after_the_command(ws, capsys) -> None:
    a = build_parser().parse_args(["-w", "X", "-v", "run", "t"])
    b = build_parser().parse_args(["run", "t", "-w", "X", "-v"])
    assert (a.workspace, a.verbose) == (b.workspace, b.verbose) == ("X", 1)


def test_run_prints_the_answer_and_a_trace(ws, capsys) -> None:
    code, out, err = cli(capsys, "-w", str(ws), "run", "List", "three", "uses", "of", "graphs")
    assert code == 0 and out.strip() == "[offline model] List three uses of graphs"
    assert "plan (offline)" in err and "offline mode" in err and "neuronium good" in err


def test_run_quiet_json_and_stdin(ws, capsys, monkeypatch) -> None:
    code, out, err = cli(capsys, "-w", str(ws), "-q", "run", "hello")
    assert code == 0 and err == "" and out.strip() == "[offline model] hello"
    code, out, _ = cli(capsys, "-w", str(ws), "run", "--json", "hello")
    data = json.loads(out)
    assert data["status"] == "ok" and data["usage"]["calls"] == 1
    monkeypatch.setattr("sys.stdin", io.StringIO("a task from a pipe\n"))
    code, out, _ = cli(capsys, "-w", str(ws), "-q", "run")
    assert "a task from a pipe" in out


def test_feedback_learn_runs_trace(ws, capsys) -> None:
    cli(capsys, "-w", str(ws), "run", "Summarize the plan")
    code, out, err = cli(capsys, "-w", str(ws), "bad", "-m", "always end with next steps")
    assert code == 0 and out.startswith("feedback fb_") and "playbook_add" in err
    code, out, _ = cli(capsys, "-w", str(ws), "learn", "--list")
    assert "eval_add" in out and "playbook_add" in out
    code, out, _ = cli(capsys, "-w", str(ws), "playbook")
    assert "always end with next steps" in out
    code, out, _ = cli(capsys, "-w", str(ws), "runs")
    assert "Summarize the plan" in out
    code, out, _ = cli(capsys, "-w", str(ws), "trace")
    assert "s1 (llm)" in out and "feedback 0.00: always end with next steps" in out
    code, out, _ = cli(capsys, "-w", str(ws), "trace", "--events")
    assert "run.start" in out and "run.end" in out
    code, out, _ = cli(capsys, "-w", str(ws), "good", "--no-learn")
    assert code == 0
    code, out, _ = cli(capsys, "-w", str(ws), "learn")
    assert "1 feedback item(s)" in out


def test_ingest_ask_remember_graph(ws, capsys) -> None:
    docs = ws / "docs"
    docs.mkdir()
    (docs / "acme.md").write_text("Acme Corp was founded by Jane Roe in 1999. Acme Corp is based in Lisbon.")
    code, out, err = cli(capsys, "-w", str(ws), "ingest", str(docs))
    assert code == 0 and "1 file(s), 1 chunk(s)" in out
    code, out, err = cli(capsys, "-w", str(ws), "ask", "Who", "founded", "Acme", "Corp?")
    assert code == 0 and "Jane Roe" in out and "[1] docs/acme.md" in err
    assert cli(capsys, "-w", str(ws), "remember", "The deploy window is Tuesday.")[0] == 0
    code, out, _ = cli(capsys, "-w", str(ws), "graph")
    assert "documents: 1" in out
    code, out, _ = cli(capsys, "-w", str(ws), "graph", "show", "Jane", "Roe")
    assert "Jane Roe" in out and "mentions" in out
    code, out, _ = cli(capsys, "-w", str(ws), "graph", "export", "--format", "mermaid")
    assert out.startswith("graph")
    code, out, _ = cli(capsys, "-w", str(ws), "graph", "search", "deploy")
    assert "note" in out


def test_flow_and_skills(ws, capsys) -> None:
    flow = ws / "flow.json"
    flow.write_text(json.dumps({"steps": [
        {"id": "split", "kind": "code", "code": "text.split", "args": {"text": "{{task}}", "sep": ","}},
        {"id": "count", "kind": "code", "code": "list.count", "args": {"items": "{{split}}"}}], "output": "count"}))
    code, out, _ = cli(capsys, "-w", str(ws), "flow", "show", str(flow))
    assert code == 0 and "split (code)" in out
    code, out, _ = cli(capsys, "-w", str(ws), "-q", "flow", "run", str(flow), "a, b, c")
    assert code == 0 and out.strip() == "3"
    code, out, _ = cli(capsys, "-w", str(ws), "skills", "add", str(flow), "--name", "count-items",
                       "--description", "count comma separated items")
    assert code == 0 and "count-items v1 (confirmed)" in out
    code, out, _ = cli(capsys, "-w", str(ws), "-q", "skills", "run", "count-items", "x, y")
    assert out.strip() == "2"
    code, out, _ = cli(capsys, "-w", str(ws), "skills")
    assert "count-items" in out and "confirmed" in out
    code, out, _ = cli(capsys, "-w", str(ws), "skills", "show", "count-items")
    assert "versions: v1:confirmed" in out
    code, out, _ = cli(capsys, "-w", str(ws), "skills", "export", "count-items", "--dir", str(ws / "exported"))
    assert Path(out.strip()).exists()
    assert cli(capsys, "-w", str(ws), "skills", "retire", "count-items")[1].strip().endswith("retired")
    bad = ws / "bad.json"
    bad.write_text(json.dumps({"steps": [{"id": "x", "kind": "tool", "tool": "nope"}], "output": "x"}))
    code, _, err = cli(capsys, "-w", str(ws), "flow", "run", str(bad))
    assert code == 1 and "unknown tool" in err


def test_a_skill_given_its_inputs_runs_without_a_task_text(ws, capsys, monkeypatch) -> None:
    """Regression (live run): `skills run digest --input notes=@notes.txt` stopped with the usage line "skills run
    NAME TASK", though the inputs were all the skill reads. With inputs and no task, the skill's own description
    is the task; with neither, the usage line still says what is missing."""
    flow = ws / "count-notes.json"
    flow.write_text(json.dumps({"steps": [
        {"id": "split", "kind": "code", "code": "text.split", "args": {"text": "{{notes}}"}},
        {"id": "count", "kind": "code", "code": "list.count", "args": {"items": "{{split}}"}}], "output": "count"}))
    w = ["-w", str(ws)]
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # nothing piped in
    assert main(w + ["skills", "add", str(flow), "--name", "count-notes", "--description", "count the notes"]) == 0
    capsys.readouterr()
    code, out, _ = cli(capsys, *w, "-q", "skills", "run", "count-notes", "--input", "notes=a\nb\nc")
    assert code == 0 and out.strip() == "3"
    with pytest.raises(SystemExit, match="skills run NAME TASK"):
        main(w + ["skills", "run", "count-notes"])

def test_the_folder_skills_export_writes_imports_back(ws, capsys) -> None:
    """Regression: `skills import` of the folder `skills export --dir` had written failed ("No such file or
    directory: …/SKILL.md"): that folder holds one folder per skill, and import read only a skill's own folder."""
    flow = ws / "count.json"
    flow.write_text(json.dumps({"steps": [
        {"id": "split", "kind": "code", "code": "text.split", "args": {"text": "{{task}}", "sep": ","}},
        {"id": "count", "kind": "code", "code": "list.count", "args": {"items": "{{split}}"}}], "output": "count"}))
    assert cli(capsys, "-w", str(ws), "skills", "add", str(flow), "--name", "count-items")[0] == 0
    assert cli(capsys, "-w", str(ws), "skills", "export", "count-items", "--dir", str(ws / "exported"))[0] == 0
    code, out, _ = cli(capsys, "-w", str(ws), "skills", "import", str(ws / "exported"))
    assert code == 0 and "imported count-items v2" in out
    code, _, err = cli(capsys, "-w", str(ws), "skills", "import", str(ws / ".neuronium" / "evals"))
    assert code == 1 and "no SKILL.md" in err


def test_shipped_examples_are_valid(ws, capsys) -> None:
    """Every example in examples/ parses and validates, and runs offline as the docs say."""
    examples = Path(__file__).resolve().parent.parent / "examples"
    for flow in sorted((examples / "flows").glob("*.json")):
        code, out, err = cli(capsys, "-w", str(ws), "flow", "show", str(flow))
        assert code == 0, (flow.name, err)
    notes = ws / "notes.txt"
    notes.write_text("Q3 revenue grew 12 percent\nThe Berlin office opens in May\n", encoding="utf-8")
    code, out, _ = cli(capsys, "-w", str(ws), "-q", "flow", "run", str(examples / "flows" / "digest.json"),
                       "--input", f"notes=@{notes}")
    assert code == 0 and out.count("[offline model]") == 2
    # offline, the classifier gives no label: the run fails and says so instead of answering with the router
    code, out, err = cli(capsys, "-w", str(ws), "flow", "run", str(examples / "flows" / "triage.json"), "export fails")
    assert code == 1 and "no branch matched (kind gave no route label)" in err and out == ""
    cfg = json.loads((examples / "config.json").read_text(encoding="utf-8"))
    from neuronium.workspace import Workspace

    w = Workspace(ws / "cfgcheck", ws, cfg, env={})
    assert w.config["mcp_servers"]["files"]["command"] == "npx" and "${CRM_TOKEN}" in json.dumps(cfg)
    for line in (examples / "evals" / "capitals.jsonl").read_text(encoding="utf-8").splitlines():
        assert json.loads(line)["checks"]


def test_eval_commands(ws, capsys) -> None:
    code, out, _ = cli(capsys, "-w", str(ws), "eval", "add", "smoke", "--task", "Say hi", "--check", "contains=offline",
                       "--check", "min_len=3")
    assert code == 0 and "added" in out
    code, out, _ = cli(capsys, "-w", str(ws), "eval")
    assert "smoke" in out and "1 case(s)" in out
    code, out, _ = cli(capsys, "-w", str(ws), "eval", "run", "smoke")
    assert "mean 1.000" in out


def test_config_rejects_secrets_and_sets_values(ws, capsys) -> None:
    code, out, _ = cli(capsys, "-w", str(ws), "config", "set", "harness.max_depth", "2")
    assert code == 0
    assert cli(capsys, "-w", str(ws), "config", "get", "harness.max_depth")[1].strip() == "2"
    with pytest.raises(SystemExit, match="environment"):
        main(["-w", str(ws), "config", "set", "model.api_key", "sk-123"])
    assert cli(capsys, "-w", str(ws), "config", "set", "model.api_key_env", "MY_KEY")[0] == 0
    for held in ("channels.telegram.token", "mcp_servers.git.env.GITHUB_TOKEN", "apis.crm.password"):
        with pytest.raises(SystemExit, match="secrets stay in environment variables"):
            main(["-w", str(ws), "config", "set", held, "abc-123"])


@pytest.mark.parametrize("key, value, kept", [
    ("model.max_tokens", "1500", 1500), ("harness.context_tokens", "24000", 24000),
    ("harness.max_tokens_cap", "8192", 8192), ("mcp_servers.git.env.GITHUB_TOKEN", "${GITHUB_TOKEN}", "${GITHUB_TOKEN}"),
    ("apis.crm.headers.token", "Bearer ${CRM_KEY}", "Bearer ${CRM_KEY}")])
def test_config_sets_what_only_counts_tokens_or_names_a_variable(ws, capsys, key, value, kept) -> None:
    """Regression: `neuronium config set model.max_tokens 1500` was refused as a secret, since "tokens" has "token" in
    it; and so was the name of the variable a token is in."""
    assert cli(capsys, "-w", str(ws), "config", "set", key, value)[0] == 0
    code, out, _ = cli(capsys, "-w", str(ws), "config", "get", key)
    assert code == 0 and (json.loads(out) if isinstance(kept, int) else out.strip()) == kept


def test_doctor_tools_harness_export(ws, capsys) -> None:
    code, out, _ = cli(capsys, "-w", str(ws), "doctor")
    assert code == 0 and "offline" in out
    code, out, _ = cli(capsys, "-w", str(ws), "tools")
    assert "fs_write" in out and "ask" in out and "memory_ask" in out
    cli(capsys, "-w", str(ws), "run", "hello")
    cli(capsys, "-w", str(ws), "good")
    code, out, _ = cli(capsys, "-w", str(ws), "harness")
    assert "arm_general" in out
    code, out, err = cli(capsys, "-w", str(ws), "export", "trajectories")
    line = json.loads(out.splitlines()[0])
    assert line["task"] == "hello" and line["calls"] and "1 trajectory" in err


def test_unknown_run_is_an_error_not_a_crash(ws, capsys) -> None:
    code, _, err = cli(capsys, "-w", str(ws), "feedback", "run_nope", "+")
    assert code == 1 and "no run" in err


def test_printer_shows_a_tree() -> None:
    buf = io.StringIO()
    p = Printer(buf, style=Style(buf, color=False))
    p({"type": "run.start", "run_id": "r1", "data": {"task": "root task", "kind": "agent"}})
    p({"type": "plan", "run_id": "r1", "data": {"source": "model", "ops": 1, "graph": {
        "ops": [{"id": "a", "kind": "agent", "task": "sub"}], "edges": [], "output": "a"}}})
    p({"type": "run.start", "run_id": "r2", "data": {"task": "sub task", "kind": "agent", "parent": "r1"}})
    p({"type": "op.end", "run_id": "r2", "node": "c1", "data": {"kind": "llm", "status": "done", "seconds": 0.1}})
    p({"type": "verify", "run_id": "r1", "data": {"passed": True, "score": 0.9}})
    lines = buf.getvalue().splitlines()
    assert lines[0].startswith(">") or lines[0].startswith("▶")
    sub = next(l for l in lines if "sub task" in l)
    done = next(l for l in lines if "c1" in l)
    assert len(sub) - len(sub.lstrip()) == 2 and len(done) - len(done.lstrip()) == 4


def test_printer_shows_a_call_that_failed_outside_its_tool() -> None:
    buf = io.StringIO()
    p = Printer(buf, style=Style(buf, color=False))
    p({"type": "tool.error", "run_id": "r1", "data": {"tool": "send", "error": "ModelError: HTTP 503"}})
    assert "send: ModelError: HTTP 503" in buf.getvalue()


def test_printer_says_when_a_plan_changes_while_it_runs() -> None:
    """Regression: a plan rebuilt after the person's words, or sent back by the check, changed without a word in the
    terminal: the next steps just appeared."""
    buf = io.StringIO()
    p = Printer(buf, style=Style(buf, color=False))
    p({"type": "person.heard", "run_id": "r1", "data": {"text": "add the delivery"}})
    p({"type": "plan.revised", "run_id": "r1", "data": {"dropped": ["s3"], "steps": [
        {"id": "s4", "kind": "tool", "name": "price of delivery"}, {"id": "s5", "kind": "llm", "name": "letter"}]}})
    p({"type": "plan.sent_back", "run_id": "r1", "data": {"n": 1, "of": 2, "issues": ["no delivery date"]}})
    p({"type": "output.empty", "run_id": "r1", "data": {"purpose": "plan"}})
    out = buf.getvalue()
    assert "you: add the delivery" in out
    assert "plan rebuilt after your words: −1 +2 price of delivery, letter" in out
    assert "the check sends the work back (1 of 2): no delivery date" in out
    assert "plan: an empty object came back" in out


def test_printer_says_at_which_step_of_its_list_the_work_is() -> None:
    buf = io.StringIO()
    p = Printer(buf, style=Style(buf, color=False))

    def say(*states: str, **more: Any) -> str:
        names = ("Find the news", "Read them", "Write the summary", "Check the dates")
        buf.seek(0)
        buf.truncate()
        p({"type": "loop.steps", "run_id": "r1", "data": {"steps": [
            {"id": f"step{n}", "what": what, "state": s} for n, (what, s) in enumerate(zip(names, states), 1)], **more}})
        return buf.getvalue()
    assert "step 1 of 3: Find the news  then: Read them, Write the summary" in say("now", "next", "next", n=1, of=3)
    assert say("done", "now", "next", n=2, of=3).strip().endswith("step 2 of 3: Read them")  # what is ahead is said once
    out = say("done", "now", "dropped", "next", n=2, of=3, add=["step4"], drop=["step3"], why="The dates differ")
    assert "steps changed: + Check the dates, − Write the summary — The dates differ" in out and "then: Check the dates" in out
    assert say("done", "done", "done", n=3, of=3) == ""
    assert "steps not marked done: Write the summary" in say("done", "done", "next", n=2, of=3, over=True)


def test_learning_lines_name_the_step_and_count_the_gradients(engine) -> None:
    """Regression: the printer read fields the backward pass never wrote, so every `feedback` and `accept` printed
    "diagnosis: step s1 — null" and "None textual gradient(s)"."""
    seen: list[dict] = []
    engine.events.listeners.append(seen.append)
    r = engine.run("List three uses of graphs in retrieval")
    engine.feedback(r.run_id, "-", comment="too vague", correction="1. multi-hop QA 2. entity linking 3. expansion")
    learned = [ev for ev in seen if ev["type"] in ("learn.diagnosis", "learn.gradients")]
    assert {ev["type"] for ev in learned} == {"learn.diagnosis", "learn.gradients"}
    assert next(ev for ev in learned if ev["type"] == "learn.diagnosis")["data"]["argument"]
    buf = io.StringIO()
    p = Printer(buf, style=Style(buf, color=False))
    for ev in learned:
        p(ev)
    out = buf.getvalue()
    assert "null" not in out and "None" not in out, out
    assert "diagnosis: step " in out and " textual gradient(s)" in out


def test_prompter_answers() -> None:
    answers = iter(["y", "a", "n", "eu-west"])
    p = Prompter(interactive=True, reader=lambda: next(answers), stream=io.StringIO(), style=Style(color=False))
    assert p({"kind": "tool", "tool": "fs_write", "risk": "write", "args": {}}) is True
    assert p({"kind": "tool", "tool": "fs_write", "risk": "write", "args": {}}) == "always"
    assert p({"kind": "tool", "tool": "shell", "risk": "exec", "args": {}}) is False
    assert p({"kind": "question", "prompt": "Region?"}) == "eu-west"
    silent = Prompter(interactive=False)
    assert silent({"kind": "tool"}) is False and silent({"kind": "question"}) is None
    assert Prompter(yes=True, interactive=False)({"kind": "tool"}) is True


def test_printer_says_how_a_run_goes_on() -> None:
    """NG-1501: where the work goes on from, a sub-agent's under its parent, and what became of an action cut short."""
    buf = io.StringIO()
    p = Printer(buf, style=Style(buf, color=False))

    def tell(t: str, run: str = "run_1", node: str | None = None, **d) -> None:
        p({"type": t, "run_id": run, "node": node, "data": d})
    tell("run.resumed", was="interrupted", kept="graph", kind="agent", task="Stamp the forms")
    tell("graph.resumed", ops=5, done=2, begun=["s3"])
    tell("op.unfinished", node="s3", tool="mail", said="answered")
    tell("op.unfinished", node="s3", tool="mail", said="done")
    tell("op.unfinished", node="s3", tool="mail", said="again")
    tell("op.unfinished", node="s3", tool="mail", said="stop")
    tell("op.unfinished", node="s3", tool="mail", said="nobody")
    tell("run.resumed", "run_2", was="interrupted", kept="conversation", kind="agent", task="Floor two", parent="run_1")
    tell("loop.resumed", "run_2", messages=6, restored=1, sub_runs=0, again=2, unknown=0, not_started=0)
    tell("run.resumed", "run_3", was="interrupted", kept="", kind="skill", skill="stamping", task="x", parent="run_1")
    lines = buf.getvalue().splitlines()
    assert "Stamp the forms" in lines[0] and not lines[0].startswith(" ")
    assert "going on: 2 of 5 op(s) were done · under way when it stopped: s3" in lines[1]
    assert [part in line for part, line in zip(("asking again", "mail was done before the stop", "is done now",
                                                "a person stopped here", "nobody said whether mail was done"), lines[2:7])] == [
        True] * 5
    assert lines[7].startswith("  ") and "agent: Floor two" in lines[7]
    assert "going on from 6 message(s) · of its last calls 1 had ended, 2 made again" in lines[8]
    assert "stamping: x" in lines[9] and "from the beginning" in lines[10]


def test_resume_goes_on_with_a_run_whose_process_died(ws, capsys) -> None:
    """``neuronium resume`` (NG-504): the run is found interrupted, goes on from its transcript and answers; a run
    that finished is refused in words."""
    import socket
    import subprocess
    import sys

    from neuronium import Engine
    from neuronium.models.base import Message
    from neuronium.transcript import Transcript
    from neuronium.workspace import Workspace

    e = Engine(workspace=Workspace.find(None, str(ws)))
    ctx = e.open_run("Say hello")
    Transcript(e.store, ctx.run_id).sync([Message("system", "You work with tools."), Message("user", "Say hello")])
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    e.runs.set(ctx.run_id, owner=f"{socket.gethostname()}:{gone.pid}")
    e.close()
    code, out, err = cli(capsys, "-w", str(ws), "resume", ctx.run_id)
    assert code == 0 and out.strip() and f"interrupted when their process died: {ctx.run_id}" in err
    code, out, err = cli(capsys, "-w", str(ws), "runs")
    assert ctx.run_id in out and " ok " in out
    code, out, err = cli(capsys, "-w", str(ws), "resume", ctx.run_id)
    assert code == 1 and "finished" in err and not out
    assert cli(capsys, "-w", str(ws), "resume", "run_nothing")[0] == 1
