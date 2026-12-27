"""The skill graph: templates and conditions, the graph IR, the runtime's semantics, code ops, the library."""
from __future__ import annotations

import pytest

from neuronium.skills.expr import ExprError, evaluate, render, route, truthy
from neuronium.skills.ir import Edge, Op, SkillGraph
from neuronium.skills.library import SkillLibrary, instruction, same_instruction
from neuronium.skills.ops import CodeOpError, CodeOps
from neuronium.skills.runtime import OpError, Runtime
from neuronium.store import Store


# == expressions ===============================================================================================

def test_render_whole_reference_keeps_type_and_paths() -> None:
    env = {"s1": {"items": [1, 2, 3], "name": "x"}, "task": "t"}
    assert render("{{s1.items}}", env) == [1, 2, 3]
    assert render("{{ s1.name }}-{{task}}", env) == "x-t"
    assert render({"a": "{{s1.items.0}}", "b": ["{{task}}"]}, env) == {"a": 1, "b": ["t"]}


def test_route_reads_labels() -> None:
    assert route({"route": "Yes"}) == "yes"
    assert route("thinking...\nROUTE: billing") == "billing"
    assert route("no") == "no"


def test_expressions_are_safe_and_useful() -> None:
    env = {"s1": [1, 2, 3], "text": "Hello"}
    assert evaluate("len(s1) == 3 and contains(lower(text), 'ell')", env) is True
    assert truthy("sum(s1) > 5", env)
    for bad in ("__import__('os')", "s1.__class__", "open('f')", "(lambda: 1)()"):
        with pytest.raises(ExprError):
            evaluate(bad, env)


# == the IR ====================================================================================================

PLAN = {"steps": [
    {"id": "a", "kind": "code", "code": "text.split", "args": {"text": "{{task}}", "sep": ","}},
    {"id": "b", "kind": "llm", "prompt": "Describe {{item}}", "foreach": "{{a}}"},
    {"id": "c", "kind": "llm", "prompt": "Join {{b}}", "after": ["b"]},
    {"id": "h", "kind": "llm", "prompt": "recover: {{error}}", "on_error": ["c"]},
    {"id": "d", "kind": "agent", "task": "check {{c}}", "context": "only c", "tools": ["calc"], "check": "a number"},
], "output": "c"}


def test_from_plan_builds_edges_and_spec() -> None:
    g = SkillGraph.from_plan(PLAN)
    kinds = {(e.src, e.dst, e.kind) for e in g.edges}
    assert ("a", "b", "data") in kinds  # implied by the {{a}} reference
    assert ("b", "c", "data") in kinds and ("c", "h", "error") in kinds
    assert g.op("d").meta == {"context": "only c", "tools": ["calc"], "check": "a number"}
    assert g.dormant("h") and not g.dormant("c")
    assert SkillGraph.from_dict(g.to_dict()).to_dict() == g.to_dict()
    assert "graph TD" in g.mermaid() and "error" in g.mermaid()


STRAY = {"steps": [{"id": "s1", "kind": "tool", "name": "read a", "tool": "fs_read", "args": {"path": "a.txt"}}, "after"],
         "s2": {"id": "s2", "kind": "tool", "name": "read b", "tool": "fs_read", "args": {"path": "b.txt"}},
         "s3": {"kind": "llm", "name": "compare", "prompt": "Compare {{s1}} and {{s2}}"},
         "s4": {"id": "s4", "kind": "tool", "name": "save", "tool": "fs_write", "args": {"path": "c.txt", "content": "ok"}},
         "after": ["s3"], "output": "s4", "more": False}


def test_steps_written_beside_the_list_are_not_lost() -> None:
    """Regression (Qwen3-4B, a live run): a planner closed "steps" after the first step and wrote the other five beside
    it. The plan ran as that one step, and nothing said that five were lost."""
    g = SkillGraph.from_plan(STRAY)
    assert g.ids() == ["s1", "s2", "s3", "s4"] and g.output == "s4"
    edges = {(e.src, e.dst) for e in g.edges}
    assert ("s1", "s2") in edges and ("s3", "s4") in edges  # what each waited for was lost: it follows the one before
    assert ("s1", "s3") in edges and ("s2", "s3") in edges  # and what it reads says the rest
    assert any("s2, s3, s4: written beside" in d for d in g.doubts) and any("'after'" in d for d in g.doubts)
    keyed = SkillGraph.from_plan({"steps": {"a": {"kind": "llm", "prompt": "p"}, "b": {"kind": "llm", "prompt": "{{a}}"}}})
    assert keyed.ids() == ["a", "b"] and keyed.doubts == []
    assert "doubts" not in g.to_dict() and SkillGraph.from_plan(PLAN).doubts == []


def test_a_plan_that_names_steps_it_does_not_have_is_doubted() -> None:
    g = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": "p", "after": ["none", "task", "s0"]}],
                              "output": "s9"})
    assert g.output == "s1" and g.edges == []
    assert g.doubts == ["s1 waits for 's0', which is not a step", "\"output\" names 's9', which is not a step"]
    assert SkillGraph.from_plan({"steps": [{"id": "s5", "kind": "llm", "prompt": "q", "after": ["s2"]}]},
                                known=["s2"]).doubts == []


def test_the_shape_of_a_graph_says_each_operation_in_a_line() -> None:
    shape = SkillGraph.from_plan(PLAN).shape()
    ops = {o["id"]: o for o in shape["ops"]}
    assert shape["output"] == "c" and ["a", "b"] in shape["edges"]
    assert [e for e in shape["edges"] if len(e) > 2] == [["c", "h", "error", ""]]
    assert ops["d"]["kind"] == "agent" and ops["d"]["what"] == "check {{c}}"
    assert all("\n" not in str(v) for o in shape["ops"] for v in o.values())


def test_validate_names_every_problem() -> None:
    g = SkillGraph.from_plan(PLAN)
    assert g.validate(tools=["calc"], skills=[], code=["text.split"]) == []
    problems = g.validate(tools=[], code=[], can_delegate=False, max_ops=3)
    text = " | ".join(problems)
    assert "5 operations" in text and "unknown code op" in text and "delegation" in text
    cyc = SkillGraph([Op("x", "llm", prompt="{{y}}"), Op("y", "llm", prompt="{{x}}")], [], "x").normalize()
    assert any("cycle" in p for p in cyc.validate())
    assert SkillGraph().validate() == ["the graph has no operations"]
    assert any("reserved" in p for p in SkillGraph([Op("task", "llm", prompt="p")], [], "task").validate())


# == the runtime ===============================================================================================

class Exec:
    """A scripted executor: llm ops render their prompt; tool ops behave as their name says."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    def __call__(self, op: Op, env: dict, ctx) -> object:
        n = self.calls[op.id] = self.calls.get(op.id, 0) + 1
        if op.kind == "llm":
            return render(op.prompt, env)
        if op.tool == "fail":
            raise OpError("boom")
        if op.tool == "flaky" and n <= int(op.args.get("fails", 1)):
            raise OpError(f"flaky {n}")
        if op.tool == "count":
            return (env.get("prev") or 0) + 1
        return render(op.args, env)


def run(graph: SkillGraph, fake_ctx, repair=None, **inputs):
    ctx = fake_ctx()
    out = Runtime(Exec(), repair).run(graph, ctx, inputs={"task": "t", **inputs})
    return out, ctx


def test_waves_parallel_and_deterministic(fake_ctx) -> None:
    g = SkillGraph([Op("a", "llm", prompt="A"), Op("b", "llm", prompt="B"), Op("c", "llm", prompt="{{a}}+{{b}}")],
                   [], "c")
    out, _ = run(g, fake_ctx)
    assert out.status == "ok" and out.output == "A+B"


def test_foreach_and_until(fake_ctx) -> None:
    g = SkillGraph([Op("s", "tool", tool="echo", args={"v": ["x", "y"]}),
                    Op("m", "llm", prompt="<{{item}}>", foreach="{{s.v}}"),
                    Op("n", "tool", tool="count", until="output >= 3", max_iter=5)], [Edge("m", "n")], "m")
    out, ctx = run(g, fake_ctx)
    assert out.output == ["<x>", "<y>"]
    assert out.states["n"].output == 3 and ctx.types().count("op.iterate") == 2


@pytest.mark.parametrize("written", [["А", "Б"], '["А", "Б"]', "['А', 'Б']", "А\nБ", ["{{s.v}}"], ["{{s.v.0}}", "Б"]])
def test_a_list_written_out_in_a_step_is_gone_over_item_by_item(fake_ctx, written) -> None:
    """Regression: a plan with ``"foreach": ["А", "Б"]`` became the text ``['А', 'Б']``, so one sub-agent got the whole list.
    A live run with a small local model showed it: the parts of the work ran as one, and only the first was done."""
    g = SkillGraph.from_dict({"name": "each", "ops": [
        {"id": "s", "kind": "tool", "tool": "echo", "args": {"v": ["А", "Б"]}},
        {"id": "m", "kind": "llm", "prompt": "<{{item}}>", "foreach": written}], "edges": [{"src": "s", "dst": "m"}], "output": "m"})
    out, _ = run(SkillGraph.from_dict(g.to_dict()), fake_ctx)  # and it is the same after it was kept as a skill
    assert out.output == ["<А>", "<Б>"]


def test_lines_of_a_prompt_written_as_a_list_stay_lines() -> None:
    op = SkillGraph.from_dict({"ops": [{"id": "a", "kind": "llm", "prompt": ["Compare:", "{{x}}"], "when": True}], "edges": []}).ops[0]
    assert op.prompt == "Compare:\n{{x}}" and op.when == "True"


def test_retries(fake_ctx) -> None:
    g = SkillGraph([Op("f", "tool", tool="flaky", args={"fails": 2}, retries=2)], [], "f")
    out, ctx = run(g, fake_ctx)
    assert out.status == "ok" and out.states["f"].attempts == 3 and ctx.types().count("op.retry") == 2


def test_fallback_completes_the_source(fake_ctx) -> None:
    g = SkillGraph([Op("a", "tool", tool="fail"), Op("b", "llm", prompt="B"), Op("c", "llm", prompt="got {{a}}")],
                   [Edge("a", "b", "fallback"), Edge("a", "c")], "c")
    out, _ = run(g, fake_ctx)
    assert out.output == "got B" and out.states["a"].note == "via fallback b"


def test_error_handler_receives_the_error(fake_ctx) -> None:
    g = SkillGraph([Op("a", "tool", tool="fail"), Op("h", "llm", prompt="handled: {{error}}")],
                   [Edge("a", "h", "error")], "h")
    out, _ = run(g, fake_ctx)
    assert out.status == "ok" and out.output == "handled: boom"


def test_error_handler_dismissed_on_success(fake_ctx) -> None:
    g = SkillGraph([Op("a", "llm", prompt="fine"), Op("h", "llm", prompt="x")], [Edge("a", "h", "error")], "a")
    out, _ = run(g, fake_ctx)
    assert out.status == "ok" and out.states["h"].status == "skipped"


def test_routes_and_conditions(fake_ctx) -> None:
    g = SkillGraph([Op("r", "llm", prompt="ROUTE: yes"), Op("y", "llm", prompt="Y"), Op("n", "llm", prompt="N"),
                    Op("w", "llm", prompt="W", when="len(task) > 100")],
                   [Edge("r", "y", "cond", "yes"), Edge("r", "n", "cond", "no")], "n")
    out, _ = run(g, fake_ctx)
    assert out.states["n"].status == "skipped" and out.states["w"].status == "skipped"
    assert out.status == "ok" and out.output == "Y"  # the branch not taken: the last completed result stands in


def test_no_matching_branch_fails_instead_of_returning_the_router(fake_ctx) -> None:
    """Regression: when no route matched, the router's own output was returned as the answer, status ok."""
    g = SkillGraph([Op("r", "llm", prompt="ROUTE: maybe"), Op("y", "llm", prompt="Y"), Op("n", "llm", prompt="N")],
                   [Edge("r", "y", "cond", "yes"), Edge("r", "n", "cond", "no")], "n")
    out, ctx = run(g, fake_ctx)
    assert out.status == "failed" and out.output is None
    assert "no branch matched" in out.error and "'maybe'" in out.error
    assert ctx.types()[-1] == "graph.end"


def test_failure_propagates_and_is_reported(fake_ctx) -> None:
    g = SkillGraph([Op("a", "tool", tool="fail"), Op("b", "llm", prompt="{{a}}")], [], "b").normalize()
    out, _ = run(g, fake_ctx)
    assert out.status == "failed" and "a: boom" in out.error
    assert out.states["b"].status == "skipped" and out.states["b"].note == "upstream failed"


def test_repair_retry_replace_replan(fake_ctx) -> None:
    def retry(g, op, error, states, ctx, edits, replans):
        return {"action": "retry", "why": "transient"}
    g = SkillGraph([Op("f", "tool", tool="flaky", args={"fails": 1})], [], "f")
    out, _ = run(g, fake_ctx, retry)
    assert out.status == "ok" and out.edits[0]["action"] == "retry"

    def replace(g, op, error, states, ctx, edits, replans):
        return {"action": "replace", "op": Op(op.id, "llm", prompt="fixed"), "why": "wrong tool"}
    out, _ = run(SkillGraph([Op("f", "tool", tool="fail")], [], "f"), fake_ctx, replace)
    assert out.output == "fixed" and out.graph.op("f").kind == "llm"

    def replan(g, op, error, states, ctx, edits, replans):
        sub = SkillGraph([Op("x", "llm", prompt="new {{a}}"), Op("y", "llm", prompt="{{x}}!")], [], "y").normalize()
        return {"action": "replan", "graph": sub, "why": "another way"}
    g = SkillGraph([Op("a", "llm", prompt="A"), Op("b", "tool", tool="fail"), Op("c", "llm", prompt="{{b}}")],
                   [], "c").normalize()
    out, _ = run(g, fake_ctx, replan)
    assert out.status == "ok" and out.output == "new A!"
    assert out.states["c"].note == "superseded by a re-plan" and "r1_y" in out.graph.ids()


def test_realized_graph_is_serializable(fake_ctx) -> None:
    out, _ = run(SkillGraph.single("hi"), fake_ctx)
    real = out.realized()
    assert real["status"] == "ok" and real["states"]["s1"]["status"] == "done"
    assert "[done]" in SkillGraph.from_dict(real["graph"]).summary(real["states"])


# == code ops ==================================================================================================

def test_code_ops() -> None:
    ops = CodeOps()
    assert ops.run("text.split", {"text": "a, b,,c", "sep": ","}) == ["a", "b", "c"]
    assert ops.run("json.get", {"data": 'model said {"a": {"b": [5, 6]}}', "path": "a.b.1"}) == 6
    assert ops.run("math.eval", {"expression": "2*21"}) == 42
    assert ops.run("list.unique", {"items": ["x", "x", "y"]}) == ["x", "y"]
    with pytest.raises(CodeOpError):
        ops.run("nope", {})
    ops.register("twice", lambda args: args["x"] * 2, "double x")
    assert ops.run("twice", {"x": 4}) == 8


# == the library ===============================================================================================

def graph() -> SkillGraph:
    return SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": "Summarize {{task}}"},
                                           {"id": "s2", "kind": "llm", "prompt": "Polish {{s1}}"}], "output": "s2"})


def test_library_select_by_description_and_examples(tmp_path) -> None:
    lib = SkillLibrary(Store(tmp_path / "s.db"), promote_after=2, retire_after=2)
    lib.add("summarize-report", graph(), description="Summarize a quarterly report", meta={"examples": []})
    lib.add("translate", graph(), description="Translate text to French")
    best, score = lib.select("summarize this quarterly report please")[0]
    assert best.name == "summarize-report" and score > 0.3
    assert lib.select("apples, pears, plums") == []
    lib.record("translate", 1, ok=True, task="apples, pears, plums")
    assert lib.select("apples, pears, plums")[0][0].name == "translate"  # matched by a task it solved


def test_library_lifecycle_promote_retire_restore(tmp_path) -> None:
    lib = SkillLibrary(Store(tmp_path / "s.db"), promote_after=2, retire_after=2)
    lib.add("s", graph(), description="d")
    assert lib.record("s", 1, ok=True) is None
    assert lib.record("s", 1, ok=True) == "confirmed"
    lib.add("s", graph(), description="d v2", refines=True)
    assert lib.get("s").version == 2 and lib.get("s").status == "provisional"
    assert {"src": "s", "dst": "s", "type": "refines"} in lib.edges()
    lib.record("s", 2, ok=False)
    assert lib.record("s", 2, ok=False) == "retired"
    cur = lib.get("s")
    assert cur.version == 1 and cur.status == "confirmed"  # the failing version gave way to the good one
    assert lib.get("s", 2).status == "retired"


def test_library_rollback_and_human_verdict_replaces_count(tmp_path) -> None:
    lib = SkillLibrary(Store(tmp_path / "s.db"), promote_after=5, retire_after=5)
    lib.add("s", graph(), description="d")
    lib.add("s", graph(), description="d2", refines=True)
    assert lib.rollback("s").version == 1
    lib.record("s", 1, ok=True, score=0.9, model="m")
    lib.record("s", 1, ok=False, score=0.0, model="m", was=(True, 0.9))  # a person said: it was wrong
    st = lib.get("s", 1).stats
    assert (st["runs"], st["ok"], st["fail"]) == (1, 0, 1)
    assert st["by_model"]["m"] == {"runs": 1, "ok": 0}
    assert st["avg_score"] == 0.0


def test_a_new_version_keeps_the_tasks_the_skill_solved(tmp_path) -> None:
    """Regression: a version made by a feedback edit lost the tasks the skill had solved and matched only its
    description, so the next similar task planned from scratch and crystallized a duplicate skill."""
    lib = SkillLibrary(Store(tmp_path / "s.db"))
    lib.add("s", graph(), description="Summarize meeting notes")
    lib.record("s", 1, ok=True, task="Summarize the meeting notes about Acme")
    v2 = lib.add("s", graph(), description="Summarize meeting notes", refines=True)
    assert v2.stats["examples"] == ["Summarize the meeting notes about Acme"]
    assert (v2.stats["runs"], v2.stats["ok"], v2.status) == (0, 0, "provisional")  # its record starts afresh
    assert lib.select("Summarize the meeting notes about Gamma")[0][0].version == 2
    v3 = lib.add("s", graph(), description="Summarize meeting notes", meta={"examples": ["own"]})
    assert v3.stats["examples"] == ["own"]  # an explicit list wins


def test_the_instruction_of_a_task_with_inline_input() -> None:
    assert instruction("Summarize these meeting notes: Beta Ltd - signed two suppliers.") == "Summarize these meeting notes"
    assert instruction("Translate to French:\nhello there") == "Translate to French"
    for whole in ("Book a meeting at 14:00 with Bob", "Who founded Acme Corp?", "Answer this: 2+2",
                  "Summarize these meeting notes:"):
        assert instruction(whole) == ""  # a clock, no colon, a one-word instruction, nothing after the colon
    assert same_instruction("Summarize these meeting notes", "Summarize the meeting notes") == 1.0
    assert same_instruction("Translate these meeting notes", "Summarize these meeting notes") == 0.0


def test_a_proposed_skill_name_keeps_its_words(tmp_path) -> None:
    """Regression (live run): the model proposed "count-file-lines-and-calc" and the slug dropped "and"."""
    lib = SkillLibrary(Store(tmp_path / "s.db"))
    assert lib.unique_name("count-file-lines-and-calc") == "count-file-lines-and-calc"
    assert lib.unique_name("Count-Lines") == "count-lines"
    assert lib.unique_name("Summarize the notes about Acme, please") == "summarize-notes-acme"  # a task: slugged
    lib.add("count-lines", graph(), description="d")
    assert lib.unique_name("count-lines") == "count-lines-2"


def test_reliability_is_per_model(tmp_path) -> None:
    lib = SkillLibrary(Store(tmp_path / "s.db"))
    lib.add("s", graph(), description="d")
    for _ in range(4):
        lib.record("s", 1, ok=True, model="strong")
    sk = lib.get("s")
    assert sk.reliability("strong") > sk.reliability("weak")


def test_skill_md_roundtrip(tmp_path) -> None:
    lib = SkillLibrary(Store(tmp_path / "s.db"))
    lib.add("summarize", graph(), description="Summarize things", doc="Use short sentences.")
    path = lib.export_md("summarize", tmp_path / "out")
    assert path.read_text().startswith("---")
    other = SkillLibrary(Store(tmp_path / "t.db"))
    sk = other.import_md(path)
    assert sk.name == "summarize" and sk.skill_graph().to_dict() == lib.get("summarize").skill_graph().to_dict()
    plain = tmp_path / "plain" / "SKILL.md"
    plain.parent.mkdir()
    plain.write_text("---\nname: plain-skill\ndescription: Do the plain thing\n---\nStep 1. Think.\n")
    imported = other.import_md(plain)
    assert imported.name == "plain-skill" and [o.kind for o in imported.skill_graph().ops] == ["llm"]


# == plans made in parts ======================================================================================

def _parts(*windows):
    """An extender that hands out the given parts in order, then nothing (and records what it saw)."""
    seen: list[tuple[int, list[str]]] = []
    todo = list(windows)

    def extend(g, states, ctx, part):
        seen.append((part, [i for i, s in states.items() if s.status == "done"]))
        return todo.pop(0) if todo else None
    return extend, seen


def test_a_plan_made_in_parts_grows_while_it_runs_and_later_parts_read_earlier_steps(fake_ctx) -> None:
    first = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": "A"},
                                            {"id": "s2", "kind": "llm", "prompt": "B"}],
                                  "output": "s2", "more": True, "remaining": "join them, then shout"})
    assert first.more and first.remaining == "join them, then shout"
    # the next part reads an earlier step, and reuses a taken id for a new step of its own (which then wins
    # inside the part, the way the planner wrote it)
    second = SkillGraph.from_plan({"steps": [{"id": "s3", "kind": "llm", "prompt": "{{s1}}+x"},
                                             {"id": "s2", "kind": "llm", "prompt": "({{s3}})"}],
                                   "output": "s2", "more": True, "remaining": "shout"}, known=["s1", "s2"])
    third = SkillGraph.from_plan({"steps": [{"id": "s4", "kind": "llm", "prompt": "{{w2_s2}}!",
                                             "after": ["s2"]}], "output": "s4", "more": False},
                                 known=["s1", "s2", "s3", "w2_s2"])
    extend, seen = _parts(second, third)
    ctx = fake_ctx()
    out = Runtime(Exec(), extend=extend).run(first, ctx, inputs={"task": "t"})
    assert out.status == "ok" and out.output == "(A+x)!"
    assert [p for p, _ in seen] == [2, 3] and seen[1][1] == ["s1", "s2", "s3", "w2_s2"]
    assert out.graph.ids() == ["s1", "s2", "s3", "w2_s2", "s4"] and not out.graph.more
    edges = {(e.src, e.dst) for e in out.graph.edges}
    assert ("s1", "s3") in edges and ("s3", "w2_s2") in edges  # a later part reads an earlier step
    assert ("s2", "s4") in edges  # and may wait for one ("after")
    extended = [d for _, t, d in ctx.events if t == "plan.extended"]
    assert [(d["part"], d["ops"], d["more"]) for d in extended] == [(2, ["s3", "w2_s2"], True), (3, ["s4"], False)]
    # the steps added, with their names, so a chat's status lists the next part (research is planned in parts)
    assert [[o["id"] for o in d["steps"]] for d in extended] == [["s3", "w2_s2"], ["s4"]]
    assert all(o["name"] for d in extended for o in d["steps"])
    assert [d for _, t, d in ctx.events if t == "graph.end"][-1]["parts"] == 3


def test_an_open_plan_never_reports_its_first_part_as_the_answer(fake_ctx) -> None:
    """Regression: a planner that stops after the first part of a long task (it says more is left) had its
    first part's output reported as the finished answer."""
    first = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": "chapter one"}],
                                  "more": True, "remaining": "chapters two to nine"})
    for runtime in (Runtime(Exec()), Runtime(Exec(), extend=_parts()[0])):  # no extender / none planned
        ctx = fake_ctx()
        out = runtime.run(first, ctx, inputs={"task": "t"})
        assert out.status == "failed" and out.output is None
        assert out.error == "the plan was not finished after 1 part; still to do: chapters two to nine"
        assert "plan.unfinished" in ctx.types() and ctx.types()[-1] == "graph.end"


def test_the_parts_of_a_plan_are_capped_and_an_empty_part_ends_or_fails_it(fake_ctx) -> None:
    def forever(g, states, ctx, part):
        return SkillGraph.from_plan({"steps": [{"id": f"s{part}", "kind": "llm", "prompt": "more"}], "more": True})
    ctx = fake_ctx(max_windows=3)
    first = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": "go"}], "more": True})
    out = Runtime(Exec(), extend=forever).run(first, ctx, inputs={"task": "t"})
    assert out.status == "failed" and len(out.graph.ops) == 3
    assert any(t == "plan.extend_failed" and "limit of 3 parts" in d["error"] for _, t, d in ctx.events)

    done = SkillGraph.from_plan({"steps": [], "more": False})
    out = Runtime(Exec(), extend=_parts(done)[0]).run(first, fake_ctx(), inputs={"task": "t"})
    assert out.status == "ok" and out.output == "go"  # nothing was left: the last part's result is the answer

    stuck = SkillGraph.from_plan({"steps": [], "more": True})
    ctx = fake_ctx()
    out = Runtime(Exec(), extend=_parts(stuck)[0]).run(first, ctx, inputs={"task": "t"})
    assert out.status == "failed" and any(t == "plan.extend_failed" for _, t, _ in ctx.events)


def test_a_part_that_failed_is_not_extended(fake_ctx) -> None:
    first = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "tool", "tool": "fail"}], "more": True,
                                  "remaining": "the rest"})
    extend, seen = _parts(SkillGraph.from_plan({"steps": [{"id": "s2", "kind": "llm", "prompt": "x"}]}))
    out = Runtime(Exec(), extend=extend).run(first, fake_ctx(), inputs={"task": "t"})
    assert out.status == "failed" and "s1: boom" in out.error and seen == []


def test_a_replan_may_itself_plan_only_the_next_part(fake_ctx) -> None:
    def replan(g, op, error, states, ctx, edits, replans):
        sub = SkillGraph.from_plan({"steps": [{"id": "x", "kind": "llm", "prompt": "new {{a}}"}], "more": True,
                                    "remaining": "finish"})
        return {"action": "replan", "graph": sub, "why": "another way"}
    g = SkillGraph([Op("a", "llm", prompt="A"), Op("b", "tool", tool="fail")], [], "b").normalize()
    extend, seen = _parts(SkillGraph.from_plan({"steps": [{"id": "z", "kind": "llm", "prompt": "{{r1_x}}."}]}))
    out = Runtime(Exec(), replan, extend).run(g, fake_ctx(), inputs={"task": "t"})
    assert out.status == "ok" and out.output == "new A." and [p for p, _ in seen] == [2]


def test_an_open_plan_round_trips_through_its_dict() -> None:
    g = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": "p"}], "more": "true",
                              "remaining": "the rest"})
    assert g.to_dict()["more"] is True and g.to_dict()["remaining"] == "the rest"
    closed = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": "p"}], "remaining": "x"})
    assert "more" not in closed.to_dict() and closed.remaining == ""  # remaining means nothing on a closed plan
    # an edge from a step of an earlier part is kept only when that step is known
    part = SkillGraph.from_plan({"steps": [{"id": "s5", "kind": "llm", "prompt": "q", "after": ["s2", "zz"]}]},
                                known=["s2"])
    assert [(e.src, e.dst) for e in part.edges] == [("s2", "s5")]
