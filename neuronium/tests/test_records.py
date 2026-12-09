"""Typed records over an ER schema, kept on two time axes: the schema and its checks, bi-temporal writes and
reads, links with their cardinality, the audit and its alarms with measured precision, the projection into the
data graph, the records GraphRAG with its evidence gate, the checklist items a result built on records gets,
and the surfaces (engine tools, command line, HTTP)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuronium import Engine
from neuronium.cli import main
from neuronium.records import Schema, answer_alarms, instant
from neuronium.records.schema import check_schema, parse_number
from neuronium.serve.http import Api

DEMO = Path(__file__).resolve().parents[1] / "examples" / "records-demo.jsonl"


def demo_lines() -> list[dict]:
    return [json.loads(line) for line in DEMO.read_text(encoding="utf-8").splitlines() if line.strip()]


def fixed(ts: str):
    """A transaction clock stopped at one moment."""
    moment = instant(ts)
    return lambda: moment


@pytest.fixture
def rec(engine):
    """The engine with the demo schema and the demo company's history loaded."""
    engine.set_schema("demo")
    engine.records.load(demo_lines())
    return engine


# -- the schema --------------------------------------------------------------------------------------------------------
def test_the_schema_is_checked_and_values_are_coerced() -> None:
    s = Schema.load("demo")
    assert s.id == "demo-company/1" and check_schema(s.to_dict()) == []
    assert s.entity_name("invoices") == "INVOICE" and s.entity_name("Invoice") == "INVOICE"
    with pytest.raises(KeyError):
        s.entity_name("spaceship")
    values, problems = s.coerce("INVOICE", {"amount": "1 200,50", "issued": "2026-02-01T10:00:00Z",
                                            "status": "lost", "colour": "red"})
    assert values["amount"] == 1200.5 and values["issued"] == "2026-02-01"
    assert any("is not one of" in p for p in problems) and any("not an attribute" in p for p in problems)
    assert s.missing("INVOICE", {"amount": 1}) == ["INVOICE.number: required", "INVOICE.issued: required"]
    assert s.broken_rules("CONTRACT", {"signed": "2026-02-01", "ends": "2026-01-01"})[0][0] == "after:CONTRACT.ends"
    assert (parse_number("1,200.50"), parse_number("1.200,50"), parse_number("1,5"), parse_number("6,000")) == \
        (1200.5, 1200.5, 1.5, 6000.0)
    ids = {c["id"] for c in s.checks()}
    assert {"required:INVOICE.amount", "enum:INVOICE.status", "after:CONTRACT.ends", "link-required:BILLS",
            "total:INVOICE.SETTLES"} <= ids
    bad = check_schema({"format": "x", "entities": {"lower": {"attributes": {"a": {"type": "blob"}}}},
                        "relations": {"R": {"from": "lower", "to": "NOPE", "cardinality": "3:1"}}})
    assert any("format" in p for p in bad) and any("UPPER_CASE" in p for p in bad) and \
        any("type is one of" in p for p in bad) and any("cardinality" in p for p in bad)
    with pytest.raises(ValueError):
        Schema.load({"format": "neuronium.er/1", "entities": {}})


def test_a_schema_that_cannot_be_loaded_leaves_the_engine_working(tmp_path) -> None:
    """Regression: a broken records.schema setting must not stop the engine from starting."""
    e = Engine(tmp_path, config={"records": {"schema": "missing-schema.json"}}, env={})
    try:
        assert e.records.schema is None and e.records.error and not e.has_records()
        with pytest.raises(ValueError, match="could not be loaded"):
            e.records.put("INVOICE", {"number": "X"})
        assert e.run("hello").status in ("ok", "failed")
        assert e.check_run(e.runs.list(limit=1)[0]["id"], ["says hello"])["summary"]["of"] == 1
    finally:
        e.close()


# -- two time axes -----------------------------------------------------------------------------------------------------
def test_two_time_axes_answer_what_held_and_what_was_known(engine) -> None:
    engine.set_schema("demo")
    R = engine.records
    R.clock = fixed("2026-01-05")
    R.put("INVOICE", {"number": "INV-1", "amount": 100, "issued": "2026-01-05", "status": "sent"},
          valid_from="2026-01-05")
    R.clock = fixed("2026-02-10")
    R.update("INV-1", {"status": "overdue"}, valid_from="2026-02-05")
    R.clock = fixed("2026-02-20")  # a correction of what was always true
    R.update("INV-1", {"amount": 120}, valid_from="2026-01-05", note="typing error")
    assert R.get("INV-1", at="2026-01-20")["attrs"]["status"] == "sent"
    assert R.get("INV-1", at="2026-02-07")["attrs"]["status"] == "overdue"
    assert R.get("INV-1", at="2026-01-20")["attrs"]["amount"] == 120  # what held, as known now
    assert R.get("INV-1", at="2026-01-20", known="2026-02-15")["attrs"]["amount"] == 100  # as believed then
    assert R.get("INV-1", at="2026-02-07", known="2026-02-01")["attrs"]["status"] == "sent"  # not learned yet
    assert R.get("INV-1", at="2025-12-31") is None
    hist = R.history("INV-1")
    assert len(hist) == 5 and sum(1 for v in hist if v["superseded"] is None) == 2
    with pytest.raises(ValueError, match="names the record"):
        R.update("INV-1", {"number": "INV-2"})
    with pytest.raises(ValueError, match="is not one of"):
        R.update("INV-1", {"status": "lost"})
    with pytest.raises(ValueError, match="not after"):
        R.put("INVOICE", {"number": "INV-3", "amount": 1, "issued": "2026-01-01"}, valid_from="2026-02-01",
              valid_to="2026-01-01")

    R.clock = fixed("2026-03-02")  # it ends: a period is cut, nothing is deleted
    assert R.end("INV-1", "2026-03-01") == 1
    assert R.get("INV-1", at="2026-03-05") is None and R.get("INV-1", at="2026-02-27")["attrs"]["amount"] == 120
    assert R.get("INV-1", at="2026-03-05", known="2026-03-01")["attrs"]["status"] == "overdue"

    # freshness is measured from when someone last confirmed the values, not from when they were re-recorded
    v = R.get("INV-1", at="2026-02-27")
    assert v["confirmed"].startswith("2026-02-20") and "stay current for 30 days" in R.stale(v, "2026-04-15")
    R.clock = fixed("2026-04-10")
    R.confirm("INV-1", at="2026-02-27", source="call with the customer")
    assert R.stale(R.get("INV-1", at="2026-02-27"), "2026-04-15") is None

    R.clock = fixed("2026-04-11")  # it was never true
    assert R.retract("INV-1", note="a duplicate") == 2
    assert R.get("INV-1", at="2026-02-27") is None
    assert R.get("INV-1", at="2026-02-27", known="2026-04-10")["attrs"]["amount"] == 120
    assert any("retracted: a duplicate" in v["note"] for v in R.history("INV-1"))
    assert any(v["note"] == "typing error; retracted: a duplicate" for v in R.history("INV-1"))

    R.clock = fixed("2026-01-01")  # the transaction axis never goes back
    with pytest.raises(ValueError, match="cannot go back"):
        R.put("INVOICE", {"number": "INV-9", "amount": 1, "issued": "2026-01-01"})
    R.clock = instant


def test_the_demo_history_loads_and_answers_as_of_any_date(rec) -> None:
    R = rec.records
    st = R.stats()
    assert st["schema"] == "demo-company/1" and st["records"] == 16 and st["by_type"]["PAYMENT"] == 3
    assert R.get("INV-8", at="2026-03-02", known="2026-03-02")["attrs"]["amount"] == 6500  # the typing error
    assert R.get("INV-8", at="2026-03-02")["attrs"]["amount"] == 6000  # as corrected on 6 March
    assert R.get("product:LW-ANALYTICS", at="2025-06-01")["attrs"]["price"] == 90
    assert R.get("product:LW-ANALYTICS", at="2026-02-01")["attrs"]["price"] == 99
    assert [r["key"] for r in R.find("invoices", where={"status": "overdue"}, at="2026-03-15")] == ["INV-7"]
    assert [r["key"] for r in R.find("INVOICE", where={"status": "overdue"}, at="2026-02-15")] == []
    with pytest.raises(ValueError, match="line 1 \\(put\\)"):
        R.load([{"op": "put", "type": "INVOICE", "attrs": {"number": "BAD"}}])
    with pytest.raises(ValueError, match="unknown op"):
        R.load([{"op": "explode", "id": "INV-7"}])


# -- links ---------------------------------------------------------------------------------------------------------
def test_links_hold_one_target_at_a_time_where_the_schema_says_so(rec) -> None:
    R = rec.records
    works = lambda at, known=None: [x["dst"] for x in R.links("employee:rowan", rel="WORKS_IN", at=at, known=known)]
    assert works("2026-02-15") == ["department:Sales"]
    assert works("2026-03-15") == ["department:Engineering"]  # N:1: the new link ended the old one
    assert works("2026-03-15", "2026-02-10") == ["department:Sales"]  # before the move was recorded
    with pytest.raises(ValueError, match="links a EMPLOYEE to a DEPARTMENT"):
        R.link("WORKS_IN", "invoice:INV-7", "department:Sales")
    with pytest.raises(KeyError):
        R.link("FRIENDS_WITH", "employee:rowan", "employee:sasha")
    R.link("OWNS", "employee:sasha", "project:P-ACME-1", valid_from="2026-05-01")  # 1:N: one owner per project
    assert [x["src"] for x in R.links("project:P-ACME-1", rel="OWNS", at="2026-06-01")] == ["employee:sasha"]
    assert [x["src"] for x in R.links("project:P-ACME-1", rel="OWNS", at="2026-04-01")] == ["employee:rowan"]
    assert R.unlink("OWNS", "employee:sasha", "project:P-ACME-1", valid_to="2026-06-15") == 1
    assert R.links("project:P-ACME-1", rel="OWNS", at="2026-07-01") == []
    assert len(R.link_history("OWNS", "employee:sasha", "project:P-ACME-1")) == 2
    with pytest.raises(ValueError, match="no OWNS link"):
        R.unlink("OWNS", "employee:sasha", "project:P-ACME-1", valid_to="2026-08-01")


# -- the audit and its alarms ----------------------------------------------------------------------------------------
def test_the_audit_finds_what_only_shows_across_records(rec) -> None:
    problems = rec.records_audit()
    assert [p["check"] for p in problems] == ["total:INVOICE.SETTLES"]  # PAY-5 pays INV-7 past its amount
    assert problems[0]["record"] == "invoice:INV-7" and problems[0]["alarm"].startswith("al")
    assert rec.records.audit(at="2026-03-30") == []  # before the third payment nothing was wrong
    R = rec.records
    R.put("PAYMENT", {"number": "PAY-9", "amount": 10, "paid": "2026-05-01"}, valid_from="2026-05-01")
    R.end("department:Engineering", "2026-06-01")  # a department closed while someone still works in it
    checks = {p["check"] for p in R.audit(at="2026-06-02")}
    assert {"total:INVOICE.SETTLES", "link-required:SETTLES", "link-ref:WORKS_IN", "link-ref:PART_OF"} <= checks
    # a schema change shows in the audit: COVERS becomes N:1 while a contract covers two products
    R.put("PRODUCT", {"sku": "LW-SUPPORT", "name": "Support plan", "price": 10}, valid_from="2026-01-01")
    R.link("COVERS", "contract:C-2026-01", "product:LW-SUPPORT", valid_from="2026-01-10")
    data = Schema.load("demo").to_dict()
    data["relations"]["COVERS"]["cardinality"] = "N:1"
    rec.set_schema(data, reason="one product per contract")
    assert any(p["check"] == "cardinality:COVERS" for p in R.audit(at="2026-03-01"))
    decided = rec.journal.query(actions=["decide"], limit=50)
    assert any(x["target"]["kind"] == "record" and "one product per contract" in x["reason"] for x in decided)


def test_alarms_are_settled_by_people_and_their_precision_measured(rec) -> None:
    A = rec.alarms
    first = A.raise_alarm("answer-enum:INVOICE.status", kind="answer", record="invoice:INV-7", run_id="r1",
                          detail="x")
    assert A.raise_alarm("answer-enum:INVOICE.status", kind="answer", record="invoice:INV-7", run_id="r1",
                         detail="x")["id"] == first["id"]  # an open alarm is not raised twice
    assert A.precision("answer-enum")["label"] == "untested"
    assert rec.records_rag.items([{"as_of": "2026-03-15"}])[1]["must"] is True
    for i in range(10):  # people dismiss what the enum check raises: a noisy check
        a = A.raise_alarm("answer-enum:INVOICE.status", kind="answer", record="invoice:INV-7", run_id=f"n{i}",
                          detail=f"n{i}")
        A.settle(a["id"], "dismissed")
    A.settle(first["id"], "dismissed")
    p = A.precision("answer-enum")
    assert p["dismissed"] == 11 and p["precision"] == 0.0 and p["label"] == "noisy" and A.noisy("answer-enum")
    assert p["false_alarm_rate"] == 1.0 and p["false_alarm_ci"][0] > 0.7
    items = rec.records_rag.items([{"as_of": "2026-03-15"}])
    assert items[0]["must"] is True and items[1]["must"] is False  # a noisy check makes agreement a want
    for i in range(10):
        a = A.raise_alarm("total:INVOICE.SETTLES", kind="audit", record="invoice:INV-7", detail=f"t{i}")
        A.settle(a["id"], "confirmed")
    assert A.precision("total:INVOICE.SETTLES")["label"] == "trusted"
    with pytest.raises(ValueError):
        A.settle(first["id"], "maybe")
    with pytest.raises(KeyError):
        A.settle("al_missing", "confirmed")
    assert {c["check"] for c in A.stats()} == {"answer-enum:INVOICE.status", "total:INVOICE.SETTLES"}


def test_answer_checks_catch_contradictions_and_skip_other_records() -> None:
    s = Schema.load("demo")
    inv7 = {"id": "invoice:INV-7", "type": "INVOICE", "key": "INV-7", "valid_from": "2026-03-04T00:00:00",
            "attrs": {"number": "INV-7", "amount": 6000.0, "status": "overdue"}}
    inv8 = {"id": "invoice:INV-8", "type": "INVOICE", "key": "INV-8", "valid_from": "2026-03-25T00:00:00",
            "attrs": {"number": "INV-8", "amount": 6000.0, "status": "paid"}}
    assert answer_alarms(s, "INV-7 is overdue [1].", [inv7]) == []
    wrong = answer_alarms(s, "As of 15 March, INV-7 is paid [1].", [inv7])
    assert [a["check"] for a in wrong] == ["answer-enum:INVOICE.status"] and "the record says status overdue" in \
        wrong[0]["detail"]
    assert answer_alarms(s, "INV-7 is overdue, while INV-8 is paid [1][2].", [inv7, inv8]) == []
    assert answer_alarms(s, "INV-7 and INV-8 are paid [1][2].", [inv7, inv8]) == []  # paid belongs to INV-8
    assert [a["check"] for a in answer_alarms(s, "INV-7 is for 6500 EUR [1].", [inv7])] == \
        ["answer-number:INVOICE.amount"]
    assert answer_alarms(s, "INV-7 is for EUR 6,000 [1].", [inv7]) == []
    assert answer_alarms(s, "INV-7 costs 6000 EUR [5].", [inv7]) == []  # a citation marker is not a figure
    assert answer_alarms(s, "Someone else is paid 99 EUR [1].", [inv7]) == []  # names no record
    # a negation is a known false alarm of the enum check: its alarms are measured, not trusted
    assert answer_alarms(s, "INV-7 is not paid yet [1].", [inv7])[0]["check"] == "answer-enum:INVOICE.status"


# -- the projection into the data graph ------------------------------------------------------------------------------
def test_records_are_projected_into_the_data_graph(rec) -> None:
    g = rec.graph
    node = g.by_key("rec:invoice:INV-7")
    assert node and node["type"] == "invoice" and "status overdue" in node["text"]
    edges = g.stats()["edges"]
    assert edges["bills"] == 2 and edges["settles"] == 3 and edges["works_in"] == 2
    rec.records.end("payment:PAY-5", "2026-04-05")  # no longer holds now: out of the graph
    assert g.by_key("rec:payment:PAY-5") is None and g.stats()["edges"]["settles"] == 2
    rec.remember("Acme Logistics is a logistics company based in Rotterdam.")  # documents name the customer
    assert rec.records.project_all() == 16
    about = rec.store.query("SELECT e.* FROM kg_edges e JOIN kg_nodes n ON n.id=e.src WHERE e.type='about' AND "
                            "n.key='rec:customer:Acme Logistics'")
    assert len(about) == 1


# -- the records GraphRAG ------------------------------------------------------------------------------------------
def test_records_rag_answers_as_of_a_date_with_its_evidence(rec) -> None:
    res = rec.records_ask("Which invoices were overdue on 2026-03-15?")
    assert res["as_of"].startswith("2026-03-15") and res["mode"] == "extractive" and res["run_id"]
    ev = {x["id"]: x for x in res["evidence"]}
    assert "invoice:INV-7" in ev and "status overdue" in res["answer"] and res["grounded"] == 1.0
    named = rec.records_ask("What does contract C-2026-01 cover?", at="2026-03-15")
    assert named["evidence"][0]["id"] == "contract:C-2026-01" and named["evidence"][0]["via"] == "named"
    assert any(x["via"] == "graph" for x in named["evidence"])  # the walk reaches linked records
    assert {"rel": "SIGNED_WITH", "src": "contract:C-2026-01", "dst": "customer:Acme Logistics"} in named["links"]
    late = rec.records_ask("What is the status of INV-7?", at="2026-09-01")  # past the 30 days of an invoice
    assert not late["gate"]["passed"] and any("out of date" in r for r in late["gate"]["reasons"])
    believed = rec.records_ask("What is the amount of INV-8?", at="2026-03-02", known="2026-03-02")
    inv8 = next(x for x in believed["evidence"] if x["id"] == "invoice:INV-8")
    assert "6500" in inv8["line"] and "changed on 2026-03-06" in inv8["changed"]  # the decision saw the typo
    assert not believed["gate"]["passed"]
    nothing = rec.records_ask("Which spaceships do we own?", at="2024-01-01")
    assert not nothing["found"] and not nothing["gate"]["passed"]
    events = rec.store.query("SELECT data FROM events WHERE run_id=? AND type='records.answer'", [res["run_id"]])
    assert len(events) == 1 and json.loads(events[0]["data"])["as_of"].startswith("2026-03-15")


def test_a_model_answer_that_contradicts_the_records_raises_alarms_a_verdict_settles(make_engine) -> None:
    e, model = make_engine({"records.answer": ["As of 2026-03-15, INV-7 is paid [1].",
                                               "As of 2026-03-15, INV-7 is overdue [1]."]})
    e.set_schema("demo")
    e.records.load(demo_lines())
    res = e.records_ask("Is INV-7 paid?", at="2026-03-15")
    assert res["mode"] == "model" and "records.answer" in model.purposes()
    assert [a["check"] for a in res["alarms"]] == ["answer-enum:INVOICE.status"]
    assert not res["gate"]["passed"] and "contradicts the records" in res["gate"]["reasons"][-1]
    assert [a["status"] for a in e.alarms.list(run_id=res["run_id"])] == ["open"]
    e.feedback(res["run_id"], "-", comment="it is overdue")  # the person agrees with the check
    assert [a["status"] for a in e.alarms.list(run_id=res["run_id"])] == ["confirmed"]
    ok = e.records_ask("Is INV-7 paid?", at="2026-03-15")
    assert ok["alarms"] == [] and e.alarms.list(run_id=ok["run_id"]) == []
    assert e.alarms.precision("answer-enum")["confirmed"] == 1


def test_a_result_built_on_records_is_checked_for_fresh_and_agreeing_evidence(make_engine) -> None:
    e, _ = make_engine({"records.answer": ["As of 2026-04-20, INV-7 is paid [1]."],
                        "checklist.judge": {"verdict": "yes", "reason": "it answers"}})
    e.set_schema("demo")
    e.records.load(demo_lines())
    res = e.records_ask("Is INV-7 paid?", at="2026-04-20")
    out = e.check_run(res["run_id"], ["The answer says whether INV-7 is paid"])
    items = {it["check"]["type"] if it.get("check") else "person": it for it in out["checklist"]["items"]}
    assert set(items) == {"person", "fresh", "records"} and items["fresh"]["source"] == "records"
    verdicts = {v["id"]: v for v in out["summary"]["items"]}
    assert verdicts[items["fresh"]["id"]]["verdict"] == "no"  # INV-7 was confirmed 4 March, 47 days before
    assert verdicts[items["records"]["id"]]["verdict"] == "no" and out["summary"]["status"] == "failed"
    # a person overrules the agreement item: the run's open answer alarms are dismissed as false
    e.check_run(res["run_id"], verdicts={items["records"]["id"]: "yes"})
    assert {a["status"] for a in e.alarms.list(run_id=res["run_id"])} == {"dismissed"}


def test_evidence_rules_are_guards_and_cannot_be_the_only_musts(rec) -> None:
    """Regression: a checklist of evidence rules alone passed an empty answer."""
    from neuronium.checklist import ANSWERS, Item

    cl = rec.checker.prepare([Item("x1", "fresh", True, {"type": "fresh"}, "records"),
                              Item("x2", "agrees", True, {"type": "records"}, "records")], "task", None, key="k")
    assert cl.items[0].text == ANSWERS and len(cl.items) == 3 and not cl.dropped


# -- the surfaces -------------------------------------------------------------------------------------------------------
def test_the_agent_reads_records_through_its_tools(rec) -> None:
    found = rec.tools.call("records_find", {"type": "invoice", "where": {"status": "overdue"}, "as_of": "2026-03-15"})
    assert found.ok and "INV-7" in found.content and "INV-8" not in found.content
    got = rec.tools.call("records_get", {"id": "INV-8", "as_of": "2026-03-02", "known": "2026-03-02"})
    assert got.ok and "amount 6500" in got.content and "BILLS" in got.content
    assert not rec.tools.call("records_get", {"id": "INV-404"}).ok
    asked = rec.tools.call("records_ask", {"question": "Which invoices are overdue?", "as_of": "2026-03-15"})
    assert asked.ok and "As of 2026-03-15" in asked.content and "[1]" in asked.content
    hist = rec.tools.call("records_history", {"id": "INV-8"})
    assert hist.ok and hist.content.count("INV-8") == 4
    put = {"type": "CUSTOMER", "attrs": {"name": "Cobalt Labs", "segment": "smb"}}
    assert "not allowed (write)" in rec.tools.call("records_put", put).error  # a write needs a person's approval
    rec.tools.policy.allow.append("records_put")
    assert rec.tools.call("records_put", put).ok and rec.records.get("customer:Cobalt Labs")["source"] == "agent"
    assert rec.tools.get("records_put").risk == "write" and rec.tools.get("records_find").risk == "read"


def test_records_on_the_command_line(tmp_path, capsys) -> None:
    w = ["-w", str(tmp_path)]
    assert main(["init", str(tmp_path)]) == 0
    assert main(w + ["records"]) == 0 and "no ER schema" in capsys.readouterr()[0]
    assert main(w + ["records", "schema", "--use", "demo"]) == 0 and "demo-company/1" in capsys.readouterr()[0]
    assert main(w + ["records", "import", str(DEMO)]) == 0 and "16 put" in capsys.readouterr()[0]
    assert main(w + ["records", "get", "INV-8", "--at", "2026-03-02", "--known", "2026-03-02"]) == 0
    assert "amount 6500" in capsys.readouterr()[0]
    assert main(w + ["records", "find", "invoice", "status=overdue", "--at", "2026-03-15"]) == 0
    out = capsys.readouterr()[0]
    assert "INV-7" in out and "INV-8" not in out
    assert main(w + ["records", "history", "INV-8"]) == 0 and "superseded 2026-03-06" in capsys.readouterr()[0]
    assert main(w + ["records", "audit"]) == 1
    out = capsys.readouterr()[0]
    assert "total:INVOICE.SETTLES" in out
    alarm = out.split()[0]
    assert main(w + ["records", "settle", alarm, "confirmed"]) == 0 and "confirmed" in capsys.readouterr()[0]
    assert main(w + ["records", "alarms", "--check", "total"]) == 0 and "confirmed 1" in capsys.readouterr()[0]
    assert main(w + ["records", "put", "CUSTOMER", "name=Cobalt Labs", "segment=smb", "--from", "2026-05-01"]) == 0
    assert "CUSTOMER Cobalt Labs" in capsys.readouterr()[0]
    assert main(w + ["records", "update", "customer:Cobalt Labs", "segment=mid", "--from", "2026-06-01"]) == 0
    assert main(w + ["records", "link", "FOR_CUSTOMER", "P-ACME-1", "Cobalt Labs", "--from", "2026-06-01"]) == 0
    assert "FOR_CUSTOMER" in capsys.readouterr()[0]
    assert main(w + ["--json", "records", "get", "Cobalt Labs", "--at", "2026-06-02"]) == 0
    assert json.loads(capsys.readouterr()[0])["attrs"]["segment"] == "mid"
    assert main(w + ["records", "ask", "Which", "invoices", "were", "overdue", "on", "2026-03-15?"]) in (0, 1)
    out, err = capsys.readouterr()
    assert "INV-7" in out and "as of 2026-03-15" in err
    assert main(w + ["records", "put", "INVOICE", "number=X-1"]) == 1  # the CLI reports, it does not crash
    assert "required" in capsys.readouterr()[1]
    assert main(w + ["records", "stats"]) == 0 and "schema demo-company/1" in capsys.readouterr()[0]


def test_listing_the_alarms_on_the_command_line(tmp_path, capsys) -> None:
    """Regression: `neuronium records alarms` crashed with a TypeError. It passed the status filter by position to
    a method that takes it by keyword, and the only test named a check, which takes another path."""
    w = ["-w", str(tmp_path)]
    assert main(["init", str(tmp_path)]) == 0
    assert main(w + ["records", "schema", "--use", "demo"]) == 0
    assert main(w + ["records", "import", str(DEMO)]) == 0
    assert main(w + ["records", "audit"]) == 1
    capsys.readouterr()
    assert main(w + ["records", "alarms"]) == 0
    out = capsys.readouterr()[0]
    assert "open" in out and "total:INVOICE.SETTLES" in out
    assert main(w + ["records", "alarms", "--status", "dismissed"]) == 0 and "no alarms" in capsys.readouterr()[0]
    assert main(w + ["--json", "records", "alarms", "--status", "open"]) == 0
    assert json.loads(capsys.readouterr()[0])["alarms"][0]["status"] == "open"


def test_records_over_http(engine) -> None:
    api = Api(engine, token="t0k3n-123", cors=None, approval_timeout=5)

    def call(method, path, body=None):
        resp = api.dispatch(method, path, json.dumps(body).encode() if body is not None else b"",
                            {"Authorization": "Bearer t0k3n-123"})
        return resp.status, resp.body
    assert call("GET", "/v1/records/schema")[1]["schema"] is None
    assert call("POST", "/v1/records/schema", {"schema": "/etc/passwd"})[0] == 400  # no file paths over HTTP
    status, body = call("POST", "/v1/records/schema", {"schema": "demo"})
    assert status == 200 and body["schema"] == "demo-company/1" and body["checks"] > 50
    status, body = call("POST", "/v1/records/import", {"lines": demo_lines()})
    assert status == 200 and body["done"]["put"] == 16
    assert call("POST", "/v1/records/import", {"lines": "nope"})[0] == 400
    status, body = call("GET", "/v1/records?type=invoice&status=overdue&at=2026-03-15")
    assert status == 200 and [r["key"] for r in body["records"]] == ["INV-7"]
    status, body = call("GET", "/v1/records/INV-8?at=2026-03-02&known=2026-03-02")
    assert status == 200 and body["record"]["attrs"]["amount"] == 6500 and body["links"]
    assert call("GET", "/v1/records/invoice%3AINV-8/history")[1]["versions"][0]["superseded"]
    assert call("GET", "/v1/records/INV-404")[0] == 404
    status, body = call("POST", "/v1/records", {"type": "CUSTOMER", "attrs": {"name": "Cobalt Labs"},
                                                "valid_from": "2026-05-01"})
    assert status == 200 and body["source"] == "http"
    assert call("POST", "/v1/records", {"type": "CUSTOMER", "attrs": {"segment": "huge"}})[0] == 400
    assert call("POST", "/v1/records/Cobalt%20Labs/update", {"changes": {"segment": "mid"}})[1]["attrs"]["segment"] \
        == "mid"
    status, body = call("POST", "/v1/records/links", {"rel": "FOR_CUSTOMER", "src": "P-ACME-1", "dst": "Cobalt Labs"})
    assert status == 200 and body["dst"] == "customer:Cobalt Labs"
    assert call("POST", "/v1/records/links/end", {"rel": "FOR_CUSTOMER", "src": "P-ACME-1",
                                                  "dst": "Cobalt Labs"})[1]["cut"] == 1
    assert call("POST", "/v1/records/Cobalt%20Labs/confirm", {})[0] == 200
    assert call("POST", "/v1/records/Cobalt%20Labs/end", {})[1]["cut"] == 1
    assert call("POST", "/v1/records/PAY-5/retract", {"note": "a bank import error"})[1]["retracted"] == 1
    status, body = call("POST", "/v1/records/ask", {"question": "Which invoices are overdue?", "at": "2026-03-15"})
    assert status == 200 and body["run_id"] and body["evidence"]
    assert call("POST", "/v1/records/ask", {})[0] == 400
    assert call("GET", "/v1/records/audit")[1]["problems"] == []  # PAY-5 is gone, so is the overpayment
    status, body = call("GET", "/v1/records/audit?at=2026-04-04&known=2026-04-04")
    alarm = body["problems"][0]["alarm"]
    assert call("POST", f"/v1/records/alarms/{alarm}", {"verdict": "dismissed"})[1]["status"] == "dismissed"
    assert call("POST", f"/v1/records/alarms/{alarm}", {"verdict": "perhaps"})[0] == 400
    status, body = call("GET", "/v1/records/alarms?check=total")
    assert status == 200 and body["precision"]["dismissed"] == 1 and body["checks"]
    status, body = call("GET", "/v1/records/stats")
    assert status == 200 and body["records"] == 15 and body["error"] is None  # +Cobalt, −Cobalt, −PAY-5


def test_a_settled_finding_is_not_raised_again(rec) -> None:
    """Regression: only an open alarm stopped a repeat, so once a person settled a finding every later audit raised
    it again: a dismissed false alarm came back each time, and each repeat counted as a new firing."""
    first = rec.records_audit()[0]
    rec.alarms.settle(first["alarm"], "dismissed")
    again = rec.records_audit()[0]
    assert (again["alarm"], again["alarm_status"]) == (first["alarm"], "dismissed")
    assert rec.alarms.list(status="open") == [] and rec.alarms.precision("total:INVOICE.SETTLES")["fired"] == 1
    changed = rec.alarms.raise_alarm("total:INVOICE.SETTLES", kind="audit", record="invoice:INV-7",
                                     detail="the amount linked by SETTLES is 7000, above invoice:INV-7's amount 6000")
    assert changed["id"] != first["alarm"] and changed["status"] == "open"  # new facts: a new finding
