"""The Work Models' loop without a model: metrics → plan → verified synthetic tasks → data → recipe → manifest."""
from __future__ import annotations

import http.server
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from business_families import FAMILIES, allowed, amount  # noqa: E402
from syntropy import build, evaluate, needs, real, recipes, roles, synth, verify  # noqa: E402
from syntropy.artifacts import manifest  # noqa: E402
from syntropy.cli import main  # noqa: E402
from syntropy.contracts import ARTIFACT, validate  # noqa: E402


# == roles ============================================================================================================
def test_every_host_purpose_goes_to_one_work_model_or_none() -> None:
    assert roles.work_model("plan") == roles.work_model("replan") == "cortex"
    assert roles.work_model("answer") == roles.work_model("direct") == roles.work_model("writer") == "reflex"
    assert roles.work_model("extract") == roles.work_model("compact") == roles.work_model("route.x") == "reflex"
    for learner in ("gradient", "update", "reflect", "distill", "diagnose"):  # it improves the system: no model
        assert roles.work_model(learner) is None
    for yardstick in ("guard", "checklist.judge", "verify", "eval", "security", "rag.judge", "thought.score",
                      "skill.judge"):  # the critic checks the work: a model that does the work must not grade it
        assert roles.work_model(yardstick) is None
    assert roles.ROLES == ("cortex", "reflex")  # a decision is a step without an action: reflex's


# == needs ============================================================================================================
def test_wilson_interval() -> None:
    low, high = needs.wilson(8, 10)
    assert 0.49 < low < 0.5 and 0.94 < high < 0.95
    assert needs.wilson(0, 0) == (0.0, 1.0)


def test_the_plan_spends_the_budget_where_the_gap_is() -> None:
    p = needs.plan([needs.metric("reflex", "refunds", 30, 60), needs.metric("reflex", "greetings", 59, 60),
                    needs.metric("reflex", "decisions", 3, 5), needs.metric("cortex", "refunds", 50, 60)],
                   budget=100, target=0.9)
    by = {(it["role"], it["slice"]): it for it in p["items"]}
    assert by[("reflex", "greetings")]["status"] == "met" and by[("reflex", "greetings")]["examples"] == 0
    assert by[("reflex", "decisions")]["status"] == "unclear" and by[("reflex", "decisions")]["measure"] == 15
    assert by[("reflex", "refunds")]["status"] == "weak"
    assert by[("reflex", "refunds")]["examples"] > by[("cortex", "refunds")]["examples"] > 0  # bigger gap, more
    assert sum(it["examples"] for it in p["items"]) == 100 == sum(p["by_role"].values())
    assert p == needs.plan([needs.metric("reflex", "refunds", 30, 60), needs.metric("reflex", "greetings", 59, 60),
                            needs.metric("reflex", "decisions", 3, 5), needs.metric("cortex", "refunds", 50, 60)],
                           budget=100, target=0.9)  # the same rows give the same plan


def test_a_bad_metric_is_refused() -> None:
    for not_a_work_model in ("brain", "instinct", "critic"):
        with pytest.raises(ValueError, match="role"):
            needs.metric(not_a_work_model, "x", 1, 2)
    with pytest.raises(ValueError, match="within 0 and total"):
        needs.plan([{"role": "reflex", "slice": "x", "passed": 5, "total": 2}])


def test_metrics_from_peoples_verdicts(entry: Any) -> None:
    rows = needs.from_journal([entry("accept", task="a", output="x", task_type="refunds"),
                               entry("reject", task="b", output="y", task_type="refunds"),
                               entry("edit", task="c", output="z", correction="w", task_type="refunds"),
                               entry("accept", task="d", output="q", task_type="greetings", origin="simulated"),
                               entry("rate", task="e", output="r", rating=0.5, task_type="refunds")])
    assert rows == [needs.metric("reflex", "refunds", 1, 3, source="people's verdicts")]  # simulated not counted


# == verify ===========================================================================================================
def test_no_model_is_a_verifier() -> None:
    for kind in ("judge", "llm", "model"):
        assert "not a verifier" in verify.check_spec({"kind": kind})[0]
        with pytest.raises(ValueError):
            verify.check({"kind": kind}, "yes")


@pytest.mark.parametrize("spec,answer,ok", [
    ({"kind": "exact", "expect": "Paris"}, "  paris ", True),
    ({"kind": "numeric", "expect": 1017.77}, "Refund: 1 017,77 ₽", True),
    ({"kind": "numeric", "expect": 1017.77}, "Refund: 1,017.76", False),
    ({"kind": "numeric", "expect": 5, "field": "n"}, '```json\n{"n": 5}\n```', True),
    ({"kind": "choice", "options": ["allow", "hold"], "expect": "hold"}, "**Hold** — past 30 days", True),
    ({"kind": "choice", "options": ["allow", "hold"], "expect": "hold"}, "Decision: allow", False),
    ({"kind": "choice", "options": ["allow", "hold"], "expect": "hold"}, "maybe", False),
    ({"kind": "contains", "expect": ["refund", "30 days"], "not": ["sorry"]}, "Refund within 30 days.", True),
    ({"kind": "regex", "expect": r"\bA\d+\b"}, "order A17", True),
    ({"kind": "json", "require": ["a"], "equals": {"b": 2.0}}, '{"a": 1, "b": 2}', True),
    ({"kind": "json", "require": ["a"]}, "not json", False),
    ({"kind": "all", "checks": [{"kind": "contains", "expect": "A"}, {"kind": "numeric", "expect": 3}]}, "A 3", True),
])
def test_verifiers(spec: dict, answer: Any, ok: bool) -> None:
    assert verify.check(spec, answer)["ok"] is ok


def test_tool_calls_from_a_message_and_from_a_raw_completion() -> None:
    spec = {"kind": "tool_calls", "expect": [{"name": "refund", "arguments": {"order": "A7", "amount": 12.5}}]}
    msg = {"tool_calls": [{"type": "function", "function": {"name": "refund",
                                                            "arguments": '{"order": "A7", "amount": 12.50}'}}]}
    raw = ('<think>the policy allows it</think>\n<tool_call>\n{"name": "refund", "arguments": '
           '{"order": "A7", "amount": 12.5, "note": "ok"}}\n</tool_call>')
    assert verify.check(spec, msg)["ok"] and verify.check(spec, raw)["ok"]  # extra arguments are allowed
    assert not verify.check(spec, raw.replace("12.5", "13"))["ok"]
    assert not verify.check(spec, raw + raw)["ok"]  # one call more than expected
    assert verify.check({**spec, "extra": True}, raw + raw)["ok"]
    assert verify.check({"kind": "tool_calls", "expect": []}, "I cannot do that.")["ok"]
    unordered = {"kind": "tool_calls", "ordered": False, "expect": [{"name": "b", "arguments": None},
                                                                    {"name": "a", "arguments": None}]}
    assert verify.check(unordered, {"tool_calls": [{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]})["ok"]


def test_tool_calls_in_the_xml_format_of_newer_qwen_templates() -> None:
    """Qwen3.5 (and Qwen3-Coder) templates write a call as XML, one ``<parameter>`` per argument, values as text."""
    spec = {"kind": "tool_calls", "expect": [{"name": "refund", "arguments": {"order": "123", "amount": 129.5}}]}
    raw = ("Within 30 days and delivered.\n</think>\n\n<tool_call>\n<function=refund>\n<parameter=order>\n123\n"
           "</parameter>\n<parameter=amount>\n129.50\n</parameter>\n<parameter=note>\nfull refund, damaged\n"
           "</parameter>\n</function>\n</tool_call>")
    msg = verify.as_message(raw)
    assert msg["content"] == ""
    assert msg["tool_calls"] == [{"name": "refund", "arguments": {"order": 123, "amount": 129.5,
                                                                  "note": "full refund, damaged"}}]
    assert verify.check(spec, raw)["ok"]  # the order id read as a number still matches the expected text
    wrong = verify.check(spec, raw.replace("129.50", "130"))
    assert not wrong["ok"] and "amount=130" in wrong["why"]
    assert not verify.check(spec, raw.replace("129.50", "abc"))["ok"]  # text against a number, no recursion
    assert verify.reward({"kind": "json", "equals": {"n": 5}}, '{"n": "5.0"}') == 1.0
    assert verify.reward({"kind": "json", "equals": {"n": 5}}, '{"n": "nan"}') == 0.0


def test_a_python_verifier_is_registered_in_code_never_carried_in_data() -> None:
    assert "no verifier function" in verify.check_spec({"kind": "python", "fn": "even"})[0]
    verify.register("even", lambda spec, msg: int(msg["content"]) % 2 == 0)
    assert verify.check({"kind": "python", "fn": "even"}, "4")["ok"]
    assert verify.reward({"kind": "python", "fn": "even"}, "3") == 0.0


# == synth ============================================================================================================
def _plan(**counts: int) -> dict:
    return {"items": [{"role": role, "slice": s, "examples": n} for (role, s), n in
                      {("reflex", "refunds.decide"): counts.get("decide", 0),
                       ("reflex", "refunds.execute"): counts.get("execute", 0),
                       ("cortex", "refunds.compute"): counts.get("cortex", 0)}.items()]}


def test_tasks_are_drawn_where_the_plan_says_and_know_their_answer() -> None:
    s = synth.synthesize(_plan(decide=10, execute=5), FAMILIES, seed=3)
    by = {(r["role"], r["slice"]): r for r in s["report"]}
    assert by[("reflex", "refunds.decide")]["made"] == 10 and by[("reflex", "refunds.execute")]["made"] == 5
    assert not any(role == "cortex" for role, _ in by)
    for rec in s["records"]:
        inst = rec["instance"]
        assert inst["origin"] == "synthetic" and inst["id"].startswith("syn_" + inst["family"])
        if inst["family"] == "refund_decision":  # an answer by construction, verified like any other
            assert rec["answers"][0]["by"] == "reference" and rec["answers"][0]["ok"]
            assert inst["verify"]["expect"] == ("allow" if allowed(inst["slots"]) else "hold")
        else:
            assert rec["answers"] == [] and rec["teacher_pass"] is None  # no teacher: nothing to verify yet
    assert len({r["instance"]["id"] for r in s["records"]}) == 15  # distinct tasks
    assert s == synth.synthesize(_plan(decide=10, execute=5), FAMILIES, seed=3)  # deterministic
    assert s["records"] != synth.synthesize(_plan(decide=10, execute=5), FAMILIES, seed=4)["records"]


def test_the_teacher_proposes_and_the_verifier_decides() -> None:
    def answer(messages: list[dict], i: int) -> Any:  # right on even samples, wrong on odd
        slots = messages[-1]["content"]
        order = slots.split(":")[0].split()[-1]
        return {"content": "", "tool_calls": [{"name": "refund" if i % 2 == 0 else "hold",
                                               "arguments": {"order": order, "amount": 0}}]}

    teacher = synth.ScriptedTeacher(answer)
    s = synth.synthesize(_plan(execute=6), FAMILIES, teacher=teacher, samples=2)
    assert teacher.calls == [2] * 6
    for rec in s["records"]:
        verdicts = [a["ok"] for a in rec["answers"]]
        assert all(a["by"] == "teacher:scripted" and a["why"] for a in rec["answers"])
        if not allowed(rec["instance"]["slots"]):
            assert verdicts == [False, True]  # a hold is right where the rule says hold
        assert rec["teacher_pass"] == sum(verdicts) / 2


def test_a_failing_teacher_is_reported_on_the_task() -> None:
    def broken(messages: list[dict], i: int) -> Any:
        raise ConnectionError("refused")

    s = synth.synthesize(_plan(cortex=2), FAMILIES, teacher=synth.ScriptedTeacher(broken))
    assert all("ConnectionError" in r["instance"]["teacher_error"] for r in s["records"])
    assert s["families"]["refund_amount"]["teacher_errors"] == 2


def test_a_slice_with_no_family_says_so_and_falls_back_to_the_roles() -> None:
    plan = {"items": [{"role": "reflex", "slice": "orders.cancel", "examples": 3},
                      {"role": "cortex", "slice": "anything", "examples": 2}]}
    s = synth.synthesize(plan, [f for f in FAMILIES if f.id == "refund_decision"])
    by = {r["role"]: r for r in s["report"]}
    assert by["reflex"]["made"] == 3 and by["reflex"]["fallback"]
    assert by["cortex"]["made"] == 0 and by["cortex"]["why_short"] == "no family or case for this role"


def test_fixed_cases_come_first_and_a_case_without_a_verifier_is_refused() -> None:
    c = {"id": "c1", "role": "cortex", "task_type": "refunds.compute", "task": "29.99 less 10%?",
         "verify": {"kind": "numeric", "expect": 26.99}, "reference": "26.99"}
    s = synth.synthesize(_plan(cortex=1), [], cases=[c])
    assert s["records"][0]["instance"]["id"] == "c1" and s["records"][0]["answers"][0]["ok"]
    with pytest.raises(ValueError, match="not a verifier"):
        synth.synthesize(_plan(cortex=1), [], cases=[{**c, "verify": {"kind": "judge"}}])


def test_the_openai_compatible_teacher(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"body": body, "auth": self.headers.get("Authorization")})
            out = {"choices": [{"message": {"content": "hold", "reasoning_content": "r"}}] * body["n"]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a: Any) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        monkeypatch.setenv("TEACHER_TEST_KEY", "k-test")
        t = synth.OpenAICompatTeacher("big", url, api_key_env="TEACHER_TEST_KEY", extra={"reasoning_effort": "high"})
        out = t.sample([{"role": "user", "content": "x"}], n=3, seed=7)
        assert [o["content"] for o in out] == ["hold"] * 3 and out[0]["reasoning_content"] == "r"
        assert seen[0]["auth"] == "Bearer k-test" and seen[0]["body"]["reasoning_effort"] == "high"
        monkeypatch.delenv("TEACHER_TEST_KEY")
        with pytest.raises(RuntimeError, match="not set"):
            t.sample([{"role": "user", "content": "x"}])
    finally:
        server.shutdown()


def test_eval_from_the_command_line_compares_and_keeps_each_verdict(tmp_path: Path) -> None:
    class Handler(http.server.BaseHTTPRequestHandler):  # "base" always holds; "trained" reads the rule's label
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked = body["messages"][-1]["content"]
            text = "hold" if body["model"] == "base" else asked.split()[0]
            data = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a: Any) -> None:
            pass

    held = tmp_path / "held.jsonl"
    held.write_text("".join(json.dumps({"id": f"h{i}", "messages": [
        {"role": "user", "content": f"{label} case {i}"}, {"role": "assistant", "content": label}]}) + "\n"
        for i, label in enumerate(["allow"] * 8 + ["hold"] * 2)))
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        assert main(["eval", "--data", str(held), "--url", url, "--model", "trained", "--base-model", "base",
                     "-o", str(tmp_path / "e.json")]) == 0
    finally:
        server.shutdown()
    e = json.loads((tmp_path / "e.json").read_text())
    assert (e["wins"], e["losses"], e["verdict"]) == (8, 0, "better") and e["base"]["passed"] == 2
    assert e["examples"][0] == {"i": 0, "id": "h0", "trained": True, "why": "'allow'", "base": False,
                                "base_why": "'hold', expected 'allow'"}


# == real =============================================================================================================
def test_peoples_data_per_work_model(entry: Any) -> None:
    item = {"id": "c1", "text": "names the amount", "must": True, "verdict": "no", "by": "person",
            "note": "no amount"}
    judged = {**item, "id": "c2", "by": "judge", "verdict": "yes"}
    entries = [entry("edit", task="Refund A7", output="Done", correction="Refunded 12.50 to A7",
                     checklist={"items": [item, judged]}),
               entry("accept", task="Refund B2", output="Refunded 9.00 to B2", rating=0.9),
               entry("reject", task="Refund C3", output="Refunded everything"),
               entry("accept", task="Refund D4", output="ok", origin="simulated")]
    j = real.from_journal(entries)
    assert [x["messages"][-1]["content"] for x in j["sft"]] == ["Refunded 12.50 to A7", "Refunded 9.00 to B2"]
    assert {x["role"] for k in j for x in j[k]} == {"reflex"}  # checklist verdicts are the critic's: no examples
    assert j["pairs"][0]["chosen"][0]["content"] == "Refunded 12.50 to A7"
    assert [b["label"] for b in j["binary"]] == [True, False]
    assert all(x["origin"] == "human" for k in j for x in j[k])


def test_trajectories_count_only_runs_people_accepted(entry: Any) -> None:
    def traj(run: str) -> dict:
        return {"id": run, "task": "t", "task_type": "refunds", "score": 1.0, "calls": [
            {"purpose": "plan", "messages": [{"role": "user", "content": "plan it"}], "response": '{"steps": []}'},
            {"purpose": "answer", "messages": [{"role": "user", "content": "do it"}], "response": "",
             "tool_calls": [{"name": "refund", "arguments": {"order": "A7"}}]},
            {"purpose": "verify", "messages": [{"role": "user", "content": "check"}], "response": "score 0.9"},
            {"purpose": "reflect", "messages": [{"role": "user", "content": "lesson"}], "response": "x"}]}

    entries = [entry("accept", run_id="r1", task="t", output="done"), entry("reject", run_id="r2", task="t",
                                                                            output="bad")]
    t = real.from_trajectories([traj("r1"), traj("r2"), traj("r3")], entries)
    assert [x["source"]["run"] for x in t["cortex"]] == ["r1"] and [x["source"]["run"] for x in t["reflex"]] == ["r1"]
    assert t["reflex"][0]["messages"][-1]["tool_calls"][0]["name"] == "refund"
    assert set(t) == {"cortex", "reflex"}  # the critic's and the learner's calls are never labels
    assert all(x["messages"][-1].get("content") != "score 0.9" for x in t["reflex"])


def _run(rid: str, *calls: tuple[str, str]) -> dict:
    return {"id": rid, "task": f"Sort {rid}", "score": 0.4, "calls": [
        {"purpose": purpose, "messages": [{"role": "system", "content": "Say a queue."},
                                          {"role": "user", "content": f"Sort {rid} ({purpose})"}], "response": said}
        for purpose, said in calls]}


def test_a_correction_is_learned_in_the_context_the_answer_was_given_in(entry: Any) -> None:
    """Regression: of a corrected run only its bare task and the correction reached training, never the instructions the
    model works under."""
    entries = [entry("edit", run_id="r1", task="Sort r1", output="queue:  sales\n", correction="queue: billing"),
               entry("edit", run_id="r2", task="Sort r2", output="put together", correction="queue: access")]
    runs = [_run("r1", ("loop", "queue: product"), ("refine", "queue: sales"), ("verify", "queue: sales")),
            _run("r2", ("loop", "queue: product"))]
    pair, example = real.from_trajectories(runs, entries)["reflex"]
    assert [m["content"] for m in example["messages"]] == ["Say a queue.", "Sort r1 (refine)", "queue: billing"]
    assert (pair["chosen"][0]["content"], pair["rejected"][0]["content"]) == ("queue: billing", "queue: sales")
    assert pair["prompt"] == example["messages"][:-1] and pair["source"] == example["source"]
    tasks = [r["messages"][-2]["content"] for r in real.records(entries, runs) if "messages" in r]
    assert tasks == ["Sort r2", "Sort r1 (refine)"]  # the bare task only where no call is the answer's
    assert [r["messages"][-2]["content"] for r in real.records(entries) if "messages" in r] == ["Sort r1", "Sort r2"]


def test_a_call_keeps_the_schemas_of_the_tools_it_was_offered(entry: Any) -> None:
    """Regression: a trajectory names the tools of a call and describes them once, beside the calls; the names alone
    reached the chat template, which takes schemas only, and training stopped."""
    refund = {"description": "Refund an order.", "parameters": {"type": "object", "properties": {
        "order": {"type": "string"}}, "required": ["order"]}}
    run = {"id": "r1", "task": "t", "score": 1.0, "tools": {"refund": refund}, "calls": [
        {"purpose": "loop", "messages": [{"role": "user", "content": "do it"}], "tools": ["refund", "gone"],
         "response": "", "tool_calls": [{"name": "refund", "arguments": {"order": "A7"}}]},
        {"purpose": "answer", "messages": [{"role": "user", "content": "say it"}], "tools": [], "response": "done"}]}
    first, second = real.from_trajectories([run], [entry("accept", run_id="r1", task="t", output="done")])["reflex"]
    assert first["tools"] == [{"type": "function", "function": {"name": "refund", **refund}}]
    assert "tools" not in second
    given = {"type": "function", "function": {"name": "x", "parameters": {}}}
    assert real.tool_specs([given], None) == [given]  # a source that already gives schemas is left as it is


# == build ============================================================================================================
def _synthesis() -> dict:
    def answer(messages: list[dict], i: int) -> str:
        return "allow\nfine" if i % 2 else "hold\nno"

    return synth.synthesize(_plan(decide=20), FAMILIES, teacher=synth.ScriptedTeacher(answer), samples=2)


def _people(n: int) -> list[dict]:
    return [{"role": "reflex", "messages": [{"role": "user", "content": f"Case {i}"},
                                              {"role": "assistant", "content": "hold\nx"}],
             "source": {"entry": f"jr_{i}"}} for i in range(n)]


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_build_writes_every_file_and_keeps_peoples_share(tmp_path: Path) -> None:
    summary = build.build("reflex", tmp_path, real=_people(10), synthesis=_synthesis(), min_real=0.5,
                          eval_share=0.3)
    for name in ("sft", "pairs", "binary", "rl", "eval"):
        assert (tmp_path / f"{name}.jsonl").exists()
    sft = _lines(tmp_path / "sft.jsonl")
    humans = sum(1 for r in sft if r["origin"] == "human")
    assert sum(1 for r in sft if r["origin"] == "synthetic") <= humans  # min_real 0.5: at most one for one
    assert summary["real_share"]["sft"] >= 0.5 and summary["dropped_synthetic"]["sft"] > 0
    assert all(r["origin"] == "human" for r in _lines(tmp_path / "eval.jsonl")) and summary["counts"]["eval"]
    rl = _lines(tmp_path / "rl.jsonl")
    assert len(rl) == 20 and all(r["verify"]["kind"] == "choice" for r in rl)  # rl is not capped
    pairs = _lines(tmp_path / "pairs.jsonl")
    assert all(verify.check(p_["verify"] if "verify" in p_ else {"kind": "choice", "options": ["allow", "hold"],
                                                                  "expect": p_["chosen"][0]["content"].split()[0]},
                            p_["chosen"][0])["ok"] for p_ in pairs)
    again = build.build("reflex", tmp_path / "again", real=_people(10), synthesis=_synthesis(), min_real=0.5,
                        eval_share=0.3)
    assert (tmp_path / "sft.jsonl").read_text() == (tmp_path / "again" / "sft.jsonl").read_text()  # deterministic
    assert summary["counts"] == again["counts"]


def test_no_peoples_data_means_no_synthetic_training_unless_asked(tmp_path: Path) -> None:
    summary = build.build("reflex", tmp_path / "a", synthesis=_synthesis())
    assert summary["counts"]["sft"] == {} and summary["dropped_synthetic"]["sft"] == 20
    assert any("set min_real to 0" in w for w in summary["warnings"])
    assert any("nothing to measure" in w for w in summary["warnings"])
    only = build.build("reflex", tmp_path / "b", synthesis=_synthesis(), min_real=0.0)
    assert only["synthetic_only"] is True and only["counts"]["sft"] == {"synthetic": 20}


def test_reference_data_counts_as_real(tmp_path: Path) -> None:
    ref = [{"messages": [{"role": "user", "content": f"Ref {i}"}, {"role": "assistant", "content": "allow\ny"}]}
           for i in range(5)]
    summary = build.build("reflex", tmp_path, reference=ref, synthesis=_synthesis(), min_real=0.2)
    assert summary["counts"]["sft"] == {"reference": 5, "synthetic": 20}
    assert summary["counts"]["eval"] == {}  # reference data is trained on; only people's is held out


def test_nothing_with_a_held_out_prompt_is_trained_on(tmp_path: Path) -> None:
    s = _synthesis()
    probe = s["records"][0]["instance"]  # a team's benchmark happens to hold a task the synthesis drew again
    bench = [{"messages": [{**m, "content": "  " + m["content"].upper()} for m in probe["messages"]]
              + [{"role": "assistant", "content": ""}]}]
    people = _people(10)
    twice = {**people[3], "source": {"entry": "jr_again"}}  # the same question asked twice by people
    held = build.build("reflex", tmp_path / "probe", real=people + [twice], synthesis=s, min_real=0.0,
                       eval_share=0.3, held_out=bench)
    trained = [r for k in ("sft", "pairs", "binary", "rl") for r in _lines(tmp_path / "probe" / f"{k}.jsonl")]
    held_keys = {build.prompt_key(r) for r in _lines(tmp_path / "probe" / "eval.jsonl") + bench}
    assert held_keys and not any(build.prompt_key(r) in held_keys for r in trained)
    assert held["held_out_overlap"]["rl"] >= 1 and held["held_out_overlap"]["sft"] >= 1
    assert any("same prompt as a held-out example" in w for w in held["warnings"])
    plain = build.build("reflex", tmp_path / "plain", synthesis=s, min_real=0.0)
    assert plain["held_out_overlap"] == {"sft": 0, "pairs": 0, "binary": 0, "rl": 0}
    assert plain["counts"]["rl"] == {"synthetic": 20}


def test_all_that_came_of_a_run_is_held_out_with_it(entry: Any, tmp_path: Path) -> None:
    """Regression: a run's calls were split one by one: one was measured on while the next, which holds its answer, was
    trained on."""
    entries = [entry("accept" if i % 2 else "edit", run_id=f"r{i}", task=f"Sort r{i}", output=f"queue {i}",
                     correction=None if i % 2 else f"Queue {i}") for i in range(20)]
    runs = [_run(f"r{i}", ("answer", "let me see"), ("loop", f"queue {i}")) for i in range(20)]
    summary = build.build("reflex", tmp_path, real=real.records(entries, runs), eval_share=0.4, seed=1)
    rows = {k: [r["source"]["run"] for r in _lines(tmp_path / f"{k}.jsonl")] for k in ("sft", "pairs", "binary", "eval")}
    assert rows["eval"] and not set(rows["eval"]) & {*rows["sft"], *rows["pairs"], *rows["binary"]}
    assert set(rows["eval"]) | set(rows["sft"]) == {f"r{i}" for i in range(20)}
    assert summary["held_out_overlap"]["pairs"] and any("of the same run" in w for w in summary["warnings"])


# == evaluate =========================================================================================================
def test_held_out_scoring_needs_no_judge() -> None:
    rows = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": lab}]}
            for i, lab in enumerate(["yes", "no", "yes", "no"])]
    rows.append({"messages": [{"role": "user", "content": "write"}, {"role": "assistant", "content": "A poem."}]})
    rows.append({"messages": [{"role": "user", "content": "sum"}, {"role": "assistant", "content": "42"}]})
    always_yes = synth.ScriptedTeacher(lambda m, i: "42" if m[-1]["content"] == "sum" else "yes")
    res = evaluate.score(always_yes, rows)
    assert (res["scored"], res["passed"], res["unscored"]) == (5, 3, 1)
    perfect = synth.ScriptedTeacher(lambda m, i: rows[int(m[-1]["content"][1:])]["messages"][-1]["content"]
                                    if m[-1]["content"].startswith("q") else "42")
    cmp_ = evaluate.compare(res, evaluate.score(perfect, rows))
    assert (cmp_["wins"], cmp_["losses"]) == (2, 0) and cmp_["verdict"].startswith("cannot tell")
    # Regression: held-out answers that are all free text were reported as "no difference", though nothing was measured
    prose = evaluate.score(always_yes, rows[4:5])
    assert evaluate.compare(prose, prose)["verdict"].startswith("nothing was scored")
    assert evaluate.compare(res, res)["verdict"] == "no difference on the scored examples"
    assert evaluate.sign_test(10, 0) < 0.01 and evaluate.sign_test(3, 3) == 1.0


# == recipes and the manifest =========================================================================================
def test_recipes_per_work_model() -> None:
    c, r = (recipes.recipe(x, "sft", data=f"data/{x}") for x in ("cortex", "reflex"))
    assert c["template"]["enable_thinking"] is True and r["template"]["enable_thinking"] is False
    assert c["base"] == r["base"]  # one base: one server, two adapters
    with pytest.raises(ValueError, match="role"):
        recipes.recipe("instinct", "sft")  # decisions are reflex's
    small = recipes.recipe("reflex", "sft", base="Qwen/Qwen3.5-4B", adapter={"kind": "qlora"},
                           serve={"engine": "llama.cpp", "quantization": "gguf-q4_k_m", "merge": True})
    assert "llama-quantize" in " ".join(recipes.serve_commands(small))  # a cheap reflex is a way to serve it
    g = recipes.recipe("cortex", "grpo", data="data/cortex", start="runs/cortex-sft/adapter")
    assert g["data"]["train"].endswith("rl.jsonl") and g["start"] and g["train"]["generations"] >= 2
    with pytest.raises(ValueError, match="generations"):
        recipes.recipe("cortex", "grpo", generations=1)
    with pytest.raises(ValueError, match="merge"):
        recipes.recipe("reflex", serve={"quantization": "gguf-q4_k_m", "merge": False})
    with pytest.raises(ValueError, match="unknown train key.*batch_size"):
        recipes.recipe("reflex", batch_size=4)  # the key is "batch": a misspelt one is refused, not ignored
    both = recipes.serve_commands(c, adapters={"cortex": "runs/c/adapter", "reflex": "runs/r/adapter"})
    assert "--lora-modules cortex=runs/c/adapter reflex=runs/r/adapter" in both[0] and "--quantization fp8" in both[0]
    cfg = recipes.neuronium_roles()
    assert cfg["planner"]["name"] == "cortex" and cfg["worker"]["name"] == cfg["extractor"]["name"] == "reflex"
    assert not {"critic", "guard", "checklist", "verify", "learner"} & set(cfg)  # the yardstick keeps its own model


def test_a_work_model_is_served_as_it_was_trained() -> None:
    """Regression: a reflex is trained with its template's reasoning off, and ``serve.sh`` started a server with the
    template's own default: Qwen3's is on, so the model was asked in a way it had never seen."""
    gguf = {"engine": "llama.cpp", "quantization": "gguf-q8_0", "merge": True}
    assert recipes.serve_commands(recipes.recipe("reflex", serve=gguf))[-1].endswith(" --jinja --reasoning off")
    assert recipes.serve_commands(recipes.recipe("cortex", serve=gguf))[-1].endswith(" --jinja --reasoning on")
    alone, = recipes.serve_commands(recipes.recipe("reflex"))
    told = alone.split("--default-chat-template-kwargs ")[1].split("'")[1]
    assert json.loads(told) == recipes.DEFAULTS["reflex"]["template"] and json.loads(told)["enable_thinking"] is False
    # two Work Models in one server want different things: there each request says it
    both, = recipes.serve_commands(recipes.recipe("cortex"), adapters={"cortex": "a", "reflex": "b"})
    assert "--default-chat-template-kwargs" not in both
    asked = {k: v["extra"]["chat_template_kwargs"]["enable_thinking"] for k, v in recipes.neuronium_roles().items()}
    assert asked.pop("planner") is True and set(asked.values()) == {False}
    old = {k: v for k, v in recipes.recipe("reflex", serve=gguf).items() if k != "template"}
    assert recipes.serve_commands(old)[-1].endswith(" --jinja")  # a recipe that says nothing of it


def test_the_manifest_of_a_trained_model(entry: Any, tmp_path: Path) -> None:
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_config.json").write_text("{}")
    r = recipes.recipe("reflex", "sft", data="d", out=str(tmp_path))
    report = {"recipe": r, "adapter": str(tmp_path / "adapter"), "merged": None, "data": {}, "loss": {},
              "eval": {"wins": 3, "losses": 0}}
    used = [entry("accept", task="t", output="o")]
    m = manifest(report, entries=used)
    assert validate(m, ARTIFACT) == [] and m["kind"] == "lora" and m["journal"]["ids"] == ["jr_0001"]
    assert m["applies_to"]["purposes"] == list(roles.get("reflex").purposes)
    assert m["payload"]["adapter"]["sha256"] and m["metrics"]["held_out"]["wins"] == 3


# == the command line =================================================================================================
def test_the_whole_loop_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    metrics = tmp_path / "m.jsonl"
    metrics.write_text("\n".join(json.dumps(needs.metric(r, s, p, 40)) for r, s, p in
                                 [("reflex", "refunds.decide", 20), ("reflex", "refunds.execute", 25),
                                  ("cortex", "refunds.compute", 10)]) + "\n")
    fams = str(Path(__file__).resolve().parents[1] / "examples" / "business_families.py") + ":FAMILIES"
    assert main(["plan", "--metrics", str(metrics), "--budget", "30", "-o", str(tmp_path / "plan.json")]) == 0
    assert main(["synth", "--plan", str(tmp_path / "plan.json"), "--families", fams, "-o",
                 str(tmp_path / "s.json")]) == 0
    assert main(["build", "--role", "reflex", "--synthesis", str(tmp_path / "s.json"), "--min-real", "0",
                 "-o", str(tmp_path / "data" / "reflex")]) == 0
    assert main(["recipe", "--role", "reflex", "--data", str(tmp_path / "data" / "reflex"), "--set",
                 '{"epochs": 3}', "--adapter", "lora", "--rank", "8", "-o", str(tmp_path / "recipe.json")]) == 0
    r = recipes.load(tmp_path / "recipe.json")
    assert r["train"]["epochs"] == 3 and _lines(tmp_path / "data" / "reflex" / "sft.jsonl")
    assert r["adapter"]["kind"] == "lora" and (r["adapter"]["r"], r["adapter"]["alpha"]) == (8, 16)
    assert r["serve"]["quantization"] == "fp8" and r["serve"]["merge"] is False  # beside the base, by default
    assert main(["recipe", "--role", "reflex", "--data", str(tmp_path / "data" / "reflex"), "--base", "a-small-base",
                 "--serve", "gguf-q4_k_m", "-o", str(tmp_path / "small.json")]) == 0
    small = recipes.load(tmp_path / "small.json")  # a small reflex, merged and quantized for llama.cpp
    assert small["serve"] == {"engine": "llama.cpp", "quantization": "gguf-q4_k_m", "merge": True, "name": "reflex"}
    err = capsys.readouterr().err
    assert "weak" in err and "made" in err and "warning: no people's examples held out" in err
    assert main(["build", "--role", "reflex", "--trajectories", "t.jsonl", "-o", str(tmp_path / "x")]) != 0


def test_a_reasoning_model_is_warned_about_answers_without_reasoning() -> None:
    from syntropy import train  # its heavy libraries load only when a recipe runs

    ask = [{"role": "user", "content": "How much is refunded?"}]
    rows = [{"messages": ask + [{"role": "assistant", "content": "44.55", "reasoning_content": "49.5 less 10%"}]},
            {"messages": ask + [{"role": "assistant", "content": "44.55"}]}]
    assert train.without_reasoning(recipes.recipe("cortex", "sft"), rows) == 1  # an empty think block would be learnt
    assert train.without_reasoning(recipes.recipe("reflex", "sft"), rows) == 0  # thinking off: nothing to warn of
    assert train.without_reasoning(recipes.recipe("cortex", "grpo"), [{"prompt": ask, "verify": {}}]) == 0
    kto = [{"prompt": ask, "completion": rows[1]["messages"][-1:], "label": False}]
    assert train.without_reasoning(recipes.recipe("cortex", "kto"), kto) == 0  # a bad answer is not learnt as is
