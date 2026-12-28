"""A process put together by hand from operations (NG-1701, NG-1702), run by the whole engine: what it costs, what it shows,
what it does with an answer in another form, and how it goes on after a stop."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import pytest

from neuronium.cli import Printer, Style, main
from neuronium.learn.backward import _ancestors
from neuronium.processes import LIMITS
from neuronium.skills.ir import Op, SkillGraph
from neuronium.skills.ops import HERE
from neuronium.skills.rows import ASKS
from neuronium.tools.base import Tool, ToolError, schema
from neuronium.web import outline

from scripts import NO_EXPLORE
from stopped import Died, buried
from test_opgraph import drawn
from test_cli import ws  # noqa: F401  (a workspace of a person's own)
from test_rows import START, code

ORDERS = [{"id": 1, "city": "Paris", "total": 30}, {"id": 2, "city": "Rome", "total": 200}, {"id": 3, "city": "Oslo", "total": 5}]
LETTER = {"subject": "Your order", "text": "Thank you", "gift": True}
ORDERS_IN = [START, code("sort", "rows.split", exits=[{"name": "big", "where": "= $json.total >= 30"}], **{"else": "small"}),
             {"id": "write", "kind": "llm", "name": "Write a letter", "strategy": "direct", "form": LETTER, "foreach": "$input",
              "prompt": "A letter to {{= $json.city }} about order {{= $json.id }}", "after": "sort.big"},
             {"id": "send", "kind": "tool", "tool": "send", "foreach": "$input", "gives": "rows", "after": "write",
              "args": {"to": "{{= $('start').item.json.city }}", "text": "{{= $json.subject + ': ' + $json.text }}"}},
             code("others", "rows.gather", "sort.small", into="small"),
             code("all", "rows.merge", ["send", "others"], inputs=["{{send}}", "{{others}}"])]


def by_hand(e: Any, name: str, steps: list[dict[str, Any]], checklist: Any = None) -> Any:
    """A process whose steps a person laid out."""
    e.skills.add(name, SkillGraph.from_plan({"steps": steps}), description=name, source="hand")
    if checklist:
        e.skills.set_acceptance(name, checklist)
    return e.processes.create(name, name)


def sender(e: Any, sent: list[tuple[str, str]], fail: str = "", die: int = 0) -> None:
    def send(args: dict[str, Any], _t: Any) -> Any:
        if args["to"] == fail:
            raise ToolError("no such address")
        sent.append((args["to"], args["text"]))
        if len(sent) == die:
            raise Died()
        return {"sent_to": args["to"]}
    e.tools.add(Tool("send", "Send a letter.", schema({"to": "string", "text": "string"}), send, "write"))
    e.approver = lambda request: True


def test_a_process_put_together_by_hand_costs_the_models_its_steps_name_and_no_more(make_engine) -> None:
    """Three orders: a letter to each big one, the others gathered. Two letters are two model calls: nothing plans it,
    and nothing judges an answer nobody asked to be checked."""
    sent: list[tuple[str, str]] = []
    e, model = make_engine({"thought": json.dumps(LETTER)}, NO_EXPLORE)
    sender(e, sent)
    by_hand(e, "orders", ORDERS_IN)
    out = e.processes.run("orders", "orders", {"rows": ORDERS})["result"]
    assert out["ok"] and out["output"] == [{"sent_to": "Paris"}, {"sent_to": "Rome"}, {"small": [ORDERS[2]]}]
    assert sorted(sent) == [("Paris", "Your order: Thank you"), ("Rome", "Your order: Thank you")]  # sent side by side
    assert [c.purpose.split(".")[0] for c in model.calls] == ["thought"] * 2
    asked = sorted(c.messages[-1].content for c in model.calls)
    assert [a.partition("\n")[0] for a in asked] == ["A letter to Paris about order 1", "A letter to Rome about order 2"]
    assert all("JSON Schema" in a for a in asked)
    skipped = e.events.of_run(out["run_id"], ("verify.skipped",))
    assert "by hand" in skipped[0]["data"]["reason"]


def test_a_checklist_of_a_process_put_together_by_hand_is_checked(make_engine) -> None:
    e, model = make_engine({"thought": "one line"}, NO_EXPLORE)
    by_hand(e, "lines", [{"id": "s", "kind": "llm", "strategy": "direct", "prompt": "Write"}],
            checklist=[{"text": "It thanks them", "check": {"type": "contains", "value": "thank"}}])
    out = e.processes.run("lines", "write", {})["result"]
    assert not out["ok"] and not e.events.of_run(out["run_id"], ("verify.skipped",))


def test_what_goes_on_is_seen_on_the_page_and_in_the_terminal(make_engine) -> None:
    """The exits stand on the lines, a step's note says what of it failed, a step that is only read hangs by a line of its
    own, and an answer in another form is told of."""
    sent: list[tuple[str, str]] = []
    answers = iter(["Dear customer", json.dumps(LETTER), json.dumps(LETTER)])
    e, _ = make_engine({"thought": lambda _r: next(answers)}, {**NO_EXPLORE, "harness": {"fast_path": False, "parallel": 1}})
    sender(e, sent, fail="Rome")
    steps = [dict(s) for s in ORDERS_IN]
    steps[3]["on_error"] = "pass"
    steps[5]["args"] = {**steps[5]["args"], "inputs": ["{{send}}", "{{others}}", "{{= [{n: $('start').all().length}] }}"]}
    steps.append(code("n", "rows.set", "all", fields={"of": "{{= $('sort').isExecuted }}"}, keep="none"))
    by_hand(e, "orders", steps)
    told = io.StringIO()
    e.events.subscribe(Printer(told, style=Style(told, color=False)))
    out = e.processes.run("orders", "orders", {"rows": ORDERS})["result"]
    g = drawn(e, out["run_id"])
    assert g.nodes["r1.send"]["note"] == "1 of 2 items failed: no such address" and "note" not in g.nodes["r1.write"]
    lines = {(x["src"].split(".")[-1], x["dst"].split(".")[-1]): (x["kind"], x.get("label")) for x in g.edges.values()}
    assert lines["sort", "write"][1] == "big" and lines["sort", "others"][1] == "small"
    assert "1 of 2 items failed: no such address" in "\n".join(outline(g))
    assert "reformed" in [x["code"] for x in g.nodes["r1.write"]["log"]]
    assert "not in the form asked for, asking again: there is no JSON in it" in told.getvalue()
    assert "1 of 2 items failed: no such address" in told.getvalue()


def test_an_answer_in_another_form_twice_fails_the_step(make_engine) -> None:
    e, model = make_engine({"thought": "Dear customer"}, NO_EXPLORE)
    by_hand(e, "letter", [{"id": "write", "kind": "llm", "strategy": "direct", "form": LETTER, "prompt": "Write"}])
    out = e.processes.run("letter", "a letter")["result"]
    assert out["status"] == "failed" and "not in the form asked for" in out["error"] and len(model.calls) == 2
    asked = model.calls[1].messages[-1].content
    assert "Dear customer" in asked and "there is no JSON in it" in asked


def test_a_sub_agent_that_answered_in_another_form_is_not_sent_to_work_again(make_engine) -> None:
    looked: list[int] = []

    def look(_args: dict[str, Any], _t: Any) -> str:
        looked.append(1)
        return "3 jars"
    turns = iter([{"tool_calls": [{"name": "look", "arguments": {}}]}, "There are three jars"])
    e, model = make_engine({"loop": lambda _r: next(turns), "thought": '{"jars": "3"}', "verify": {"pass": True, "score": 1, "issues": []}},
                           {**NO_EXPLORE, "harness": {"fast_path": False, "engine": "loop"}})
    e.tools.add(Tool("look", "Look.", schema({}), look, "read"))
    by_hand(e, "count", [{"id": "a", "kind": "agent", "task": "Count the jars in the cellar", "form": {"jars": 3}}])
    out = e.processes.run("count", "jars")["result"]
    assert out["ok"] and out["output"] == {"jars": 3} and looked == [1]


def test_a_step_whose_result_is_read_as_rows_gets_all_the_tool_gave(make_engine) -> None:
    """What a tool gave stands in a prompt as text, and a long one is cut there; the next step of a process reads the
    rows themselves, all of them. Its limits are a process's own: a task's 60 operations and 20 items are too few."""
    e, model = make_engine({}, NO_EXPLORE)
    rows = [{"n": n, "text": "x" * 200} for n in range(600)]
    e.tools.add(Tool("orders", "Read orders.", schema({}), lambda _a, _t: rows, "read"))
    e.tools.add(Tool("mark", "Mark one.", schema({"n": "integer"}), lambda a, _t: {"n": a["n"]}, "read"))
    by_hand(e, "many", [
        {"id": "read", "kind": "tool", "tool": "orders", "args": {}, "gives": "rows"},
        {"id": "mark", "kind": "tool", "tool": "mark", "args": {"n": "{{= $json.n }}"}, "foreach": "$input", "gives": "rows", "after": "read"},
        code("sum", "rows.group", "mark", count=[{"how": "count", "as": "n"}, {"how": "sum", "field": "n", "as": "sum"}])])
    out = e.processes.run("many", "count them")["result"]
    assert out["ok"] and out["output"] == [{"n": 600, "sum": 179700}] and not model.calls
    assert e.processes.limits()["max_foreach"] == 500
    e.workspace.config["harness"]["max_seconds"] = 90_000
    assert e.processes.limits()["max_seconds"] == 90_000  # a larger limit of the harness stands


@pytest.mark.parametrize("die", [1, 3])
def test_it_goes_on_after_a_stop_and_still_knows_where_its_rows_are_from(make_engine, die: int) -> None:
    """The process died in the first or the last of three sends: what was sent is not sent again, and a row spread from an
    order before the stop still finds its order after it."""
    sent: list[tuple[str, str]] = []
    e, _ = make_engine({}, {**NO_EXPLORE, "harness": {"fast_path": False, "parallel": 1}})
    sender(e, sent, die=die)
    by_hand(e, "lines", [
        START, code("line", "rows.spread", field="lines"),
        {"id": "send", "kind": "tool", "tool": "send", "foreach": "$input", "gives": "rows", "after": "line",
         "args": {"to": "{{= $('start').item.json.city }}", "text": "{{= $json.sku }}"}},
        code("end", "rows.set", "send", fields={"id": "{{= $('start').item.json.id }}"})])
    rows = [{"id": 1, "city": "Paris", "lines": [{"sku": "a"}, {"sku": "b"}]}, {"id": 2, "city": "Rome", "lines": [{"sku": "c"}]}]
    with pytest.raises(Died):
        e.processes.run("lines", "lines", {"rows": rows})
    [run] = e.runs.list(5)
    buried(e, run["id"])
    asked: list[str] = []
    e.ask_person = lambda q, *a, **k: asked.append(q) or type("Asked", (), {"state": "answered", "answer": "Yes, it was done"})()
    r = e.resume(run["id"])
    assert r.status == "ok", r.error
    assert sent == [("Paris", "a"), ("Paris", "b"), ("Rome", "c")] and len(asked) == 1
    assert [x["id"] for x in r.output] == [1, 1, 2]


def test_the_steps_a_failure_may_come_from_include_the_ones_only_read() -> None:
    g = SkillGraph.from_plan({"steps": [START, code("a", "rows.same"), code("b", "rows.same"),
                                        code("c", "rows.set", "a", fields={"n": "{{= $('b').all().length }}"})]})
    assert _ancestors(g, "c") == {"start", "a", "b", "c"}


# -- laid out in a file ---------------------------------------------------------------------------------------------------
DOCS, EXAMPLES = Path(__file__).parent.parent / "docs" / "BY-HAND.md", Path(__file__).parent.parent / "examples"


def test_the_document_on_it_is_true(make_engine) -> None:
    """The process written out there runs, and every operation, setting and question a condition may ask stands in it."""
    text = DOCS.read_text(encoding="utf-8")
    plan = json.loads(re.search(r"```json\n(.+?)```", text, re.S).group(1))
    e, model = make_engine({"thought": '{"subject": "Hello", "text": "Dear Ann"}'}, NO_EXPLORE)
    sent: list[dict[str, Any]] = []
    e.tools.add(Tool("mail_send", "Send.", schema({"to": "string", "text": "string"}), lambda a, _t: sent.append(a) or {"ok": True}, "write"))
    e.approver = lambda request: True
    e.processes.lay_out("letters", plan)
    rows = [{"id": 1, "customer": "Ann", "email": "ann@example.com", "total": 300}, {"id": 2, "customer": "Bo", "email": "bo@example.com", "total": 3}]
    out = e.processes.run("letters", "", {"rows": rows})["result"]
    assert out["ok"] and out["output"] == [{"ok": True}] and len(model.calls) == 1
    assert sent == [{"to": "ann@example.com", "text": "Dear Ann"}]
    table = text.split("## Operations on rows")[1].split("## The form")[0]
    assert not [op.name for op in HERE if f"| `{op.name}` |" not in table]
    assert not [ask for ask in ASKS if not ask.endswith(" not") and f"`{ask}`" not in table] and "with `not`" in table
    assert not [k for k in LIMITS if f"`{k}` (" not in text.replace("processes.", "")]
    limits = e.workspace.config["processes"]
    assert all(f"`{k}` ({limits[k]}" in text.replace("processes.", "") for k in LIMITS)
    # the steps shown one by one are steps, and every setting a step has is named
    whole = [json.loads(b) for b in re.findall(r"```json\n(.+?)```", text, re.S)[1:]]
    assert len([b for b in whole if "steps" in b]) == 2  # (they are run in test_papers.py and test_http_step.py)
    for step in whole:
        if "steps" in step:
            g = SkillGraph.from_plan(step)
            assert not g.doubts + g.validate(tools=e.tools.names(), code=e.ops.names())
            continue
        g = SkillGraph.from_plan({"steps": [{**START, "id": i} for i in ("start", "orders", "ask")] + [step]})
        assert not g.doubts + g.validate(code=e.ops.names()), step["id"]
        assert all(op.inside().ops[0].code == "start" for op in g.every() if op.graph)
    own = {"id", "name", "meta"}
    assert not [f for f in Op.__dataclass_fields__ if f not in own and f"`{f}`" not in text and f'"{f}"' not in text]


def test_a_process_is_laid_out_from_a_file_and_its_next_version_too(ws, capsys, tmp_path) -> None:
    w, flow, rows = ["-w", str(ws)], str(EXAMPLES / "flows" / "orders.json"), f"rows=@{EXAMPLES / 'orders.json'}"
    assert main([*w, "process", "new", "orders", "--from", flow]) == 0
    capsys.readouterr()
    assert main([*w, "-q", "process", "run", "orders", "--input", rows]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["orders"] == 4 and out["sales"] == 472 and out["text"].startswith("- Call Rome: order 101 for 110.00\n")
    changed = json.loads(Path(flow).read_text(encoding="utf-8"))
    changed["steps"][4]["args"]["exits"][0]["where"] = "= $json.total >= 200"
    (tmp_path / "changed.json").write_text(json.dumps(changed), encoding="utf-8")
    assert main([*w, "process", "propose", "orders", "--from", str(tmp_path / "changed.json")]) == 0
    assert "orders v2: shadow on orders v2" in capsys.readouterr().out
    assert main([*w, "process", "run", "orders", "--input", rows]) == 0
    told = capsys.readouterr()
    assert json.loads(told.out)["text"].count("Call") == 2 and "shadow v2" in told.err  # the active one answers
    for wrong, why in (({"steps": [{"id": "a", "kind": "code", "code": "rows.set", "args": {"fields": {"x": "{{= $json. }}"}}}]}, "a formula cannot be read"),
                       ({"steps": [{"id": "a", "kind": "tool", "tool": "no_such"}]}, "unknown tool 'no_such'"), ({"steps": []}, "no operations")):
        (tmp_path / "wrong.json").write_text(json.dumps(wrong), encoding="utf-8")
        assert main([*w, "process", "new", "other", "--from", str(tmp_path / "wrong.json")]) != 0
        assert why in capsys.readouterr().err
    with pytest.raises(SystemExit, match="No such file"):
        main([*w, "process", "new", "other", "--from", str(tmp_path / "nowhere.json")])


def test_steps_laid_out_by_hand_do_not_become_a_version_of_another_skill(engine) -> None:
    engine.skills.add("digest", SkillGraph.from_plan([{"id": "s", "kind": "llm", "prompt": "Sum up"}]), description="d")
    with pytest.raises(ValueError, match="a skill named 'digest' is there already"):
        engine.processes.lay_out("digest", {"steps": [START]})


def test_a_process_begun_without_a_word_begins_with_its_sample(make_engine, ws, capsys, tmp_path) -> None:
    """Regression: its own name stood for the words nobody said, and went in as the first row in place of the sample."""
    steps = [{**START, "args": {"sample": [{"id": 1}, {"id": 2}]}}, code("n", "rows.set", fields={"n": "{{= $json.id + 1 }}"})]
    e, _ = make_engine({}, NO_EXPLORE)
    by_hand(e, "count", steps)
    assert e.processes.run("count", "")["result"]["output"] == [{"id": 1, "n": 2}, {"id": 2, "n": 3}]
    assert e.processes.run("count", "", {"id": 7})["result"]["output"] == [{"id": 7, "n": 8}]
    by_hand(e, "say", [{**START, "args": {"sample": [{"task": "nobody spoke"}]}}])
    assert e.processes.run("say", "hello")["result"]["output"] == [{"task": "hello"}]  # words are what it begins with
    assert e.processes.run("say", "")["result"]["output"] == [{"task": "nobody spoke"}]
    flow = tmp_path / "count.json"
    flow.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    assert main(["-w", str(ws), "-q", "flow", "run", str(flow)]) == 0
    assert json.loads(capsys.readouterr().out) == [{"id": 1, "n": 2}, {"id": 2, "n": 3}]


@pytest.mark.parametrize("args, why", [
    ({"path": "a.txt", "texts": "x"}, "fs_save takes no texts; it takes path, file, text, append"), ({"text": "x"}, "fs_save is not given path")])
def test_what_a_tool_does_not_take_is_said_when_the_process_is_laid_out(make_engine, args: dict[str, Any], why: str) -> None:
    """Regression: a step that asked a tool for what it has not, or left out what it needs, was found out in the middle of
    the first run, after the steps before it had done their work."""
    e, _ = make_engine({}, NO_EXPLORE)
    with pytest.raises(ValueError, match=re.escape(why)):
        e.processes.lay_out("p", {"steps": [START, {"id": "save", "kind": "tool", "tool": "fs_save", "args": args, "after": "start"}]})
    inside = {"id": "g", "kind": "skill", "graph": {"steps": [START, {"id": "save", "kind": "tool", "tool": "fs_save", "args": args, "after": "start"}]}, "after": "start"}
    with pytest.raises(ValueError, match=re.escape(why)):
        e.processes.lay_out("p", {"steps": [START, inside]})
