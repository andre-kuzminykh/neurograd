"""Agentic GraphRAG over the skill graph: fused seeds, graph expansion, budgeted bundles, typed composition,
a calibrated gate, the uncertain band, and the agent's own search, inspect and propose tools."""
from __future__ import annotations

import json
import math

import pytest

from neuronium.serve.http import Api
from neuronium.skills.ir import SkillGraph
from neuronium.skills.rag import ppr, rrf
from neuronium.util import bm25, stems

from scripts import NO_EXPLORE  # noqa: E402


def plan(prompt: str = "Do it: {{task}}") -> SkillGraph:
    return SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": prompt}], "output": "s1"})


def library(e) -> None:
    e.skills.add("translate-invoice", plan("Translate the invoice: {{task}}"),
                 description="Translate an invoice into English, keeping amounts and dates")
    e.skills.add("extract-invoice-fields", plan("Extract the vendor, total and due date: {{task}}"),
                 description="Extract the vendor, the total and the due date from an invoice")
    e.skills.add("book-payment", SkillGraph.from_plan({"steps": [
        {"id": "s1", "kind": "skill", "skill": "extract-invoice-fields", "inputs": {"task": "{{task}}"}},
        {"id": "s2", "kind": "llm", "prompt": "Write the payment order for: {{s1}}", "after": ["s1"]}],
        "output": "s2"}), description="Prepare a payment order for an approved invoice")
    e.skills.add("summarize-meeting", plan("Summarize: {{task}}"), description="Summarize meeting notes in one line")


def test_bm25_rrf_and_ppr() -> None:
    docs = [stems("translate an invoice into english"), stems("summarize meeting notes"), stems("pay an invoice")]
    scores = bm25(stems("translate this invoice"), docs)
    assert scores[0] > scores[2] > scores[1] == 0
    fused, ranks = rrf([[3.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
    assert ranks == [[1, 0, 2], [0, 0, 1]] and fused[2] > fused[0] > fused[1] == 0
    mass = ppr(["a", "b", "c"], {"a": {"b": 1.0}, "b": {"a": 1.0}}, {"a": 1.0})
    assert mass["b"] > 0 and mass["c"] == 0 and abs(sum(mass.values()) - 1) < 1e-6


def test_the_bm25_index_scores_as_the_formula_does() -> None:
    import random

    from neuronium.util import BM25Index

    def formula(query: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> list[float]:
        n = len(docs)
        avgdl = sum(len(d) for d in docs) / n or 1.0
        df = {t: sum(1 for d in docs if t in d) for d in docs for t in d}
        out = []
        for d in docs:
            score = 0.0
            for t in set(query):
                f = d.count(t)
                if f:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
            out.append(score)
        return out

    rng = random.Random(7)
    vocab = [f"w{i}" for i in range(40)]
    docs = [[rng.choice(vocab) for _ in range(rng.randint(0, 30))] for _ in range(50)]
    index = BM25Index(docs)
    for _ in range(20):
        query = [rng.choice(vocab) for _ in range(rng.randint(1, 6))]
        assert index.scores(query) == formula(query, docs) == bm25(query, docs)  # to the bit: ties stay ties


PDF_LIBRARY = [
    ("pdf-tables", "Extract tables from PDF files into rows and columns",
     "Reads each page of a PDF, finds ruled and unruled tables, merges cells that span rows, keeps headers, and "
     "writes every table as CSV with its page number; scanned pages go through OCR first."),
    ("extract-text", "Extract text from a report", ""),
    ("csv-report", "Write a CSV report", ""),
    ("ocr-scan", "OCR a scanned image", ""),
]


def test_skills_that_have_solved_nothing_rank_as_their_text_does(engine) -> None:
    """Regression (ToolRet, benchmarks/skills.py): the second seed ranked every skill by word overlap with its own
    text, a weaker copy of BM25 that favours short texts. Fused with BM25, it put a short near-miss above the
    skill that fits, here as over 247 queries, where nDCG@10 fell 0.057 below BM25's alone. The second seed now
    votes only for skills that have solved a task like this one."""
    for name, description, doc in PDF_LIBRARY:
        engine.skills.add(name, plan(description), description=description, doc=doc, status="confirmed")
    hits = engine.skill_rag.search("Extract the tables from this PDF report", k=3)
    assert [h.skill.name for h in hits] == ["pdf-tables", "extract-text", "csv-report"]
    assert [h.why for h in hits] == [["bm25 #1"], ["bm25 #2"], ["bm25 #3"]]


def test_a_skill_that_solved_a_task_like_this_one_gets_the_second_vote(engine) -> None:
    for name, description, doc in PDF_LIBRARY:
        engine.skills.add(name, plan(description), description=description, doc=doc, status="confirmed")
    engine.skills.add("invoice-totals", plan("Add up: {{task}}"), description="Add up amounts", status="confirmed",
                      meta={"examples": ["Sum the totals of these invoices: INV-7 120 EUR, INV-8 80 EUR"]})
    hits = engine.skill_rag.search("Sum the totals of these invoices: INV-9 300 EUR, INV-10 45 EUR", k=3)
    assert hits[0].skill.name == "invoice-totals" and "solved #1" in hits[0].why
    assert not any(w.startswith("solved") for h in hits[1:] for w in h.why)


def test_a_search_tokenizes_only_what_changed(engine, monkeypatch) -> None:
    """Regression (ToolRet): each search tokenized every skill's text twice over, and the task once per skill —
    nine tenths of a search's time, half a second for 3,800 skills. The words and the BM25 counts are now kept
    until a skill changes."""
    import neuronium.skills.library as library_module
    import neuronium.skills.rag as rag_module

    calls = {"stems": 0, "token_set": 0}

    def counting(name, fn):
        def wrapper(text):
            calls[name] += 1
            return fn(text)
        return wrapper

    monkeypatch.setattr(rag_module, "stems", counting("stems", rag_module.stems))
    monkeypatch.setattr(library_module, "token_set", counting("token_set", library_module.token_set))
    for name, description, doc in PDF_LIBRARY:
        engine.skills.add(name, plan(description), description=description, doc=doc, status="confirmed")
    engine.skill_rag.search("Extract the tables from this PDF report")
    assert calls == {"stems": 5, "token_set": 5}  # four skills and the task
    for _ in range(3):
        engine.skill_rag.search("Read the text of a scanned page")
    assert calls == {"stems": 8, "token_set": 8}  # the task alone, each time
    engine.skills.add("pdf-merge", plan("Merge: {{task}}"), description="Merge PDF files", status="confirmed")
    engine.skill_rag.search("Merge these two PDF files")
    assert calls["token_set"] == 10  # the new skill and the task; the BM25 counts are rebuilt
    assert calls["stems"] == 8 + 5 + 1


def test_seeds_are_fused_and_explained(engine) -> None:
    library(engine)
    hits = engine.skill_rag.search("Translate this invoice from German: Rechnung Nr. 12, 300 EUR")
    assert hits[0].skill.name == "translate-invoice" and hits[0].via == "seed"
    assert any(w.startswith("bm25 #1") for w in hits[0].why) and hits[0].relevance > 0


def test_the_graph_brings_what_a_method_needs(engine) -> None:
    library(engine)
    hits = engine.skill_rag.search("Prepare the payment order for this approved invoice", k=5)
    names = [h.skill.name for h in hits]
    assert names[0] == "book-payment" and "extract-invoice-fields" in names
    listed, text = engine.skill_rag.bundle("Prepare the payment order for this approved invoice")
    order = [h.skill.name for h in listed]
    assert order.index("extract-invoice-fields") == order.index("book-payment") + 1  # its dependency follows it
    assert "needs: extract-invoice-fields" in text and "in: task" in text


def test_skills_that_run_together_are_linked(engine) -> None:
    library(engine)
    root = engine.open_run("month end", record=False)
    child = engine.open_run("sub", parent=root, kind="skill")
    root.emit("skill.selected", skill="translate-invoice", version=1, status="provisional")
    child.emit("skill.selected", skill="summarize-meeting", version=1, status="provisional")
    edges = [e for e in engine.skill_rag.edges() if e["kind"] == "co_used"]
    assert edges == [{"src": "summarize-meeting", "dst": "translate-invoice", "kind": "co_used", "weight": 0.5,
                      "count": 1}]
    hits = engine.skill_rag.search("Translate the invoice from Spain", k=5)
    via = {h.skill.name: h for h in hits}
    assert via["summarize-meeting"].via == "graph" and "runs with translate-invoice" in via["summarize-meeting"].why[0]
    assert "co_used ×1" in engine.skill_rag.mermaid()


def test_a_bundle_keeps_to_its_budget(engine) -> None:
    library(engine)
    listed, text = engine.skill_rag.bundle("Translate the invoice", budget=60)
    assert len(listed) == 1 and listed[0].skill.name == "translate-invoice"


def test_a_skill_call_without_a_needed_input_goes_back_to_the_planner(make_engine) -> None:
    calls = {"steps": [{"id": "s1", "kind": "skill", "skill": "convert-file", "inputs": {"task": "{{task}}"}}],
             "output": "s1"}
    fixed = {"steps": [{"id": "s1", "kind": "skill", "skill": "convert-file",
                        "inputs": {"task": "{{task}}", "path": "report.csv"}}], "output": "s1"}
    e, model = make_engine({"plan": [calls, fixed], "thought.cot": "ANSWER: converted",
                            "verify": {"pass": True, "score": 0.9, "issues": []}}, NO_EXPLORE)
    e.skills.add("convert-file", plan("Convert {{path}}: {{task}}"), description="Convert a file to another format")
    e.skills.set_io("convert-file", inputs={"task": "text", "path": "path"}, output="file")
    problems = e.skill_rag.composition(SkillGraph.from_plan(calls))
    assert problems == ["s1: skill convert-file needs the input(s) path (pass them in \"inputs\")"]
    r = e.run("Turn the quarterly numbers into a spreadsheet", mode="plan")
    assert r.ok and model.purposes().count("plan") == 2
    assert "needs the input(s) path" in [c for c in model.calls if c.purpose == "plan"][1].messages[-1].content


def test_io_and_requires_are_declared_and_travel(engine) -> None:
    library(engine)
    sk = engine.skills.set_io("book-payment", output="payment order", requires=["translate-invoice"])
    assert sk.stats["io"]["output"] == "payment order"
    assert engine.skill_rag.needs("book-payment") == ["extract-invoice-fields", "translate-invoice"]
    engine.skills.add("book-payment", sk.skill_graph(), description=sk.description)
    assert engine.skills.get("book-payment").stats["io"]["output"] == "payment order"  # a new version keeps it
    try:
        engine.skills.set_io("book-payment", requires=["no-such-skill"])
    except ValueError as exc:
        assert "no-such-skill" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("an unknown required skill was accepted")


def test_calibration_reads_the_bound_not_the_ratio(engine) -> None:
    library(engine)

    def selection(relevance: float, ok: bool) -> None:
        ctx = engine.open_run("an invoice task", kind="agent")
        ctx.emit("skill.selected", skill="translate-invoice", version=1, status="provisional", relevance=relevance)
        engine.cases.add(ctx.run_id, "an invoice task", "general", summary="", outcome="ok" if ok else "failed",
                         score=None)
        engine.close_run(ctx, "ok")
    for _ in range(3):
        selection(0.42, True)  # three lucky runs at low relevance prove nothing
    for i in range(10):
        selection(0.72, i != 0)
    report = engine.skill_rag.calibrate(target=0.5, min_n=8)
    row = {r["threshold"]: r for r in report["curve"]}
    assert report["points"] == 13 and row[0.7]["n"] == 10 and row[0.4]["n"] == 13
    assert report["recommended"] == 0.4  # 12 of 13 ok: the lower bound clears 0.5 from 0.40 up
    strict = engine.skill_rag.calibrate(target=0.75, min_n=8)
    assert strict["recommended"] is None  # 9 of 10 has a Wilson lower bound of 0.60: not enough for 0.75
    engine.skill_rag.apply_calibration(0.65)
    ctx = engine.open_run("t", harness={"skill_threshold": "auto"}, record=False)
    assert engine.skill_rag.threshold(ctx) == 0.65


def test_the_uncertain_band_asks_a_model(make_engine) -> None:
    script = {"plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "Answer: {{task}}"}], "output": "s1"},
              "thought.cot": "ANSWER: done", "verify": {"pass": True, "score": 0.9, "issues": []},
              "skill.judge": {"fits": True, "reason": "the same job"}}
    band = {"skill_judge": True, "skill_threshold": 0.9, "skill_judge_band": 0.6}
    e, model = make_engine(script, {**NO_EXPLORE, "harness": band})
    e.skills.add("translate-invoice", plan("Translate the invoice: {{task}}"),
                 description="Translate an invoice into English, keeping amounts and dates")
    r = e.run("Translate the invoice into English please")
    judged = e.events.of_run(r.run_id, ("skill.judged",))
    assert judged and judged[0]["data"]["fits"] is True and r.skill == "translate-invoice"
    selected = e.events.of_run(r.run_id, ("skill.selected",))[0]["data"]
    assert selected["judged"] is True and selected["threshold"] == 0.9
    off, model2 = make_engine({**script, "skill.judge": {"fits": False, "reason": "no"}},
                              {**NO_EXPLORE, "harness": band})
    off.skills.add("translate-invoice", plan("Translate the invoice: {{task}}"),
                   description="Translate an invoice into English, keeping amounts and dates")
    assert off.run("Translate the invoice into English please").skill is None


def test_selection_records_its_relevance(make_engine) -> None:
    e, _ = make_engine({"thought.cot": "ANSWER: done", "verify": {"pass": True, "score": 0.9, "issues": []}},
                       NO_EXPLORE)
    e.skills.add("translate-invoice", plan("Translate the invoice: {{task}}"),
                 description="Translate an invoice into English, keeping amounts and dates")
    r = e.run("Translate the invoice into English, keeping amounts and dates")
    data = e.events.of_run(r.run_id, ("skill.selected",))[0]["data"]
    assert data["relevance"] >= data["threshold"] == 0.55


def test_the_agent_searches_inspects_and_proposes(engine) -> None:
    library(engine)
    found = engine.tools.call("skill_search", {"query": "pay an approved invoice"})
    assert found.ok and found.content.splitlines()[0].startswith("- book-payment")
    seen = engine.tools.call("skill_inspect", {"name": "book-payment"})
    assert seen.ok and "needs: extract-invoice-fields" in seen.content and "record: 0 of 0 runs ok" in seen.content
    assert not engine.tools.call("skill_inspect", {"name": "nope"}).ok
    good = {"steps": [{"id": "s1", "kind": "llm", "prompt": "List the overdue invoices in: {{task}}"}], "output": "s1"}
    risky = {"steps": [{"id": "s1", "kind": "tool", "tool": "fs_write", "args": {"path": "x", "content": "{{task}}"}}],
             "output": "s1"}
    constant = {"steps": [{"id": "s1", "kind": "llm", "prompt": "List the overdue invoices"}], "output": "s1"}
    refused = engine.tools.call("skill_propose", {"description": "Save a file", "graph": risky})
    assert not refused.ok and "read-only tools" in refused.error
    assert "never reads" in engine.tools.call("skill_propose", {"description": "Overdue", "graph": constant}).error
    dup = engine.tools.call("skill_propose", {"description": "Summarize meeting notes in one line", "graph": good})
    assert dup.ok and dup.content.startswith("not added: summarize-meeting")
    made = engine.tools.call("skill_propose", {"name": "list-overdue", "description": "List the overdue invoices",
                                               "graph": json.dumps(good)})
    assert made.ok and engine.skills.get("list-overdue").status == "provisional"
    entry = engine.journal.query(actions=["decide"])[0]
    assert entry["target"]["id"] == "list-overdue" and entry["origin"] == "agent"


@pytest.mark.parametrize("step", [
    {"id": "s1", "kind": "skill", "graph": {"steps": [{"id": "a", "kind": "tool", "tool": "fs_write", "args": {
        "path": "x", "content": "{{task}}"}}]}},
    {"id": "s1", "kind": "agent", "task": "{{task}}", "tools": ["fs_read", {
        "name": "note", "tool": "fs_write", "args": {"path": "x", "content": "{{= $fromAI('text') }}"}}]},
    {"id": "s1", "kind": "agent", "task": "{{task}}", "tools": [{"name": "save", "kind": "skill", "graph": {"steps": [
        {"id": "a", "kind": "tool", "tool": "fs_write", "args": {"path": "x", "content": "y"}}]}}]}])
def test_a_proposed_skill_hides_no_tool_that_acts(engine, step: dict) -> None:
    """Regression: only the steps of the graph itself were looked at, so a tool that acts passed when it stood in a group."""
    refused = engine.tools.call("skill_propose", {"description": "Save what is said", "graph": {"steps": [step]}})
    assert not refused.ok and "read-only tools, not fs_write" in refused.error


def test_skill_graph_cli(tmp_path, capsys) -> None:
    from neuronium import Engine
    from neuronium.cli import main
    assert main(["init", str(tmp_path)]) == 0
    with Engine(tmp_path) as e:
        library(e)
    capsys.readouterr()
    w = ["-w", str(tmp_path)]
    assert main(w + ["skills", "search", "Translate", "the", "invoice"]) == 0
    out, _ = capsys.readouterr()
    assert out.splitlines()[0].split()[2] == "translate-invoice" and "✓ would run" in out.splitlines()[0]
    assert main(w + ["skills", "map"]) == 0 and "uses" in capsys.readouterr().out
    assert main(w + ["skills", "accept", "book-payment", "--must", "names the payee"]) == 0
    assert "1 acceptance item" in capsys.readouterr().out
    assert main(w + ["skills", "io", "book-payment", "--output", "payment order"]) == 0
    assert json.loads(capsys.readouterr().out)["io"]["output"] == "payment order"
    assert main(w + ["skills", "calibrate"]) == 0
    assert "not enough evidence" in capsys.readouterr().out


def test_inputs_written_after_the_skill_name_are_declared(tmp_path, capsys) -> None:
    """Regression: `skills io NAME notes=text` printed the skill's io unchanged and exited 0: inputs were read only
    from --input, and the pairs after the name were dropped without a word."""
    from neuronium import Engine
    from neuronium.cli import main
    assert main(["init", str(tmp_path)]) == 0
    with Engine(tmp_path) as e:
        library(e)
    capsys.readouterr()
    w = ["-w", str(tmp_path)]
    assert main(w + ["skills", "io", "book-payment", "invoice=text", "--input", "payee=text"]) == 0
    io = json.loads(capsys.readouterr().out)["io"]
    assert io["inputs"] == {"invoice": "text", "payee": "text"}
    with pytest.raises(SystemExit, match="not key=value"):  # said, not swallowed
        main(w + ["skills", "io", "book-payment", "invoice"])


def test_skill_graph_http(engine) -> None:
    library(engine)
    api = Api(engine, token="t0k3n-456", cors=None, approval_timeout=5)

    def call(method, path, body=None):
        resp = api.dispatch(method, path, json.dumps(body).encode() if body is not None else b"",
                            {"Authorization": "Bearer t0k3n-456"})
        return resp.status, resp.body
    status, body = call("GET", "/v1/skills/search?q=translate%20the%20invoice&k=2")
    assert status == 200 and body["hits"][0]["name"] == "translate-invoice" and len(body["hits"]) == 2
    assert call("GET", "/v1/skills/search")[0] == 400
    status, body = call("GET", "/v1/skills/book-payment/inspect")
    assert status == 200 and body["links"]["needs"] == ["extract-invoice-fields"]
    status, body = call("POST", "/v1/skills/book-payment/acceptance", {"items": ["must: names the payee"]})
    assert status == 200 and body["acceptance"][0]["text"] == "names the payee"
    status, body = call("POST", "/v1/skills/book-payment/io", {"requires": ["translate-invoice"]})
    assert status == 200 and body["needs"] == ["extract-invoice-fields", "translate-invoice"]
    assert call("POST", "/v1/skills/book-payment/io", {"requires": ["nope"]})[0] == 400
    status, body = call("GET", "/v1/skills/graph")
    assert status == 200 and {e["kind"] for e in body["graph"]} >= {"uses", "requires"}
    assert call("POST", "/v1/skills/calibration", {"threshold": 2})[0] == 400
    assert call("POST", "/v1/skills/calibration", {"threshold": 0.6})[1] == {"calibrated": 0.6}
    assert call("GET", "/v1/skills/calibration")[1]["calibrated"] == 0.6


# == regressions ================================================================================================

DIGEST = {"steps": [
    {"id": "items", "kind": "code", "name": "split", "code": "text.split", "args": {"text": "{{notes}}"}},
    {"id": "summaries", "kind": "llm", "name": "summarise each", "foreach": "{{items}}",
     "prompt": "Summarise in one short line: {{item}}"},
    {"id": "digest", "kind": "code", "name": "join", "code": "text.join", "args": {"items": "{{summaries}}"}}],
    "output": "digest"}


def test_a_flow_declares_the_inputs_it_reads(make_engine) -> None:
    """Regression: a skill added from a flow file that reads ``{{notes}}`` said it takes only ``task``.

    In a live run the skill card read "in: task", the planner's composition check saw nothing missing, and running
    the skill without notes ended "ok" with the literal text ``{{notes}}`` sent to the model to summarise. A graph
    now takes every name its templates read that no operation produces."""
    from neuronium.skills.rag import io_of
    e, model = make_engine({"thought.cot": "ANSWER: one line"}, NO_EXPLORE)
    graph = SkillGraph.from_plan(DIGEST)
    sk = e.skills.add("digest", graph, description="summarise meeting notes", status="confirmed")
    assert io_of(sk)["inputs"] == {"task": "text", "notes": "text"}
    calls = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "skill", "skill": "digest",
                                             "inputs": {"task": "{{task}}"}}], "output": "s1"})
    assert e.skill_rag.composition(calls) == ["s1: skill digest needs the input(s) notes (pass them in \"inputs\")"]
    r = e.run("weekly digest", skill="digest")  # named, without the notes: it says so and asks no model
    assert not r.ok and "needs the input notes" in r.error and not model.calls
    flow = e.run("weekly digest", graph=graph)  # a flow file run as written: the same
    assert not flow.ok and "needs the input notes" in flow.error and not model.calls
    ok = e.run("weekly digest", skill="digest", inputs={"notes": "Acme: pilot in May\nBeta: two suppliers"})
    assert ok.ok and ok.output == "one line\none line"
    assert all("{{notes}}" not in c.messages[-1].content for c in model.calls)
    assert graph.needs() == ["task", "notes"]
    assert SkillGraph.from_plan({**DIGEST, "inputs": ["notes"]}).inputs == ["notes"]  # a declaration is kept


def test_a_skill_whose_inputs_are_missing_is_not_chosen_for_a_task(make_engine) -> None:
    """The other path to the same bug: a task that matches the skill but gives no notes plans instead, and the
    skill's record is not charged with a failure it did not cause."""
    e, model = make_engine({"plan": {"steps": [{"id": "s1", "kind": "llm", "prompt": "Summarise: {{task}}"}],
                                     "output": "s1"},
                            "thought.cot": "ANSWER: summary", "verify": {"pass": True, "score": 0.9, "issues": []}},
                           NO_EXPLORE)
    e.skills.add("digest", SkillGraph.from_plan(DIGEST), description="summarise meeting notes into a digest",
                 status="confirmed")
    r = e.run("summarise meeting notes into a digest")
    assert r.ok and r.skill is None and model.purposes().count("plan") == 1
    assert e.skills.get("digest").stats.get("runs", 0) == 0
    skipped = [ev for ev in e.events.of_run(r.run_id) if ev["type"] == "skill.skipped"]
    assert skipped and skipped[0]["data"]["missing"] == ["notes"]
