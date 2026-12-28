"""A workflow of n8n brought over (NG-1703): every kind of node here is laid out as steps and run, and gives what it gives
there. The workflows are made up for these tests; what a node does there was read in its description, nothing is copied."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from neuronium.cli import main
from neuronium.n8n import NotThis, bring, is_workflow
from neuronium.n8n.lay import MAKERS
from neuronium.serve.http import Api

from n8n_board import HAND, NO_EXPLORE, board, brought, graph, node, runs, said, step
from test_by_hand_model import loops, says, told
from test_cli import ws  # noqa: F401  (a fixture)
from test_http_step import shop  # noqa: F401  (a fixture)
from test_pictures import png

ORDERS = [{"id": 1, "city": "Paris", "price": 10, "lines": [{"sku": "a"}, {"sku": "b"}]},
          {"id": 2, "city": "Rome", "price": 50, "lines": []},
          {"id": 3, "city": "paris", "price": 7.5, "lines": [{"sku": "c"}]}]


@pytest.fixture
def went(make_engine) -> Callable[..., Any]:
    """``went(node, …, rows=…)``: the nodes after one that is begun by hand, brought over and run (``n8n_board.runs``)."""
    def run(*nodes: dict[str, Any], rows: Any = ORDERS, handlers: dict[str, Any] | None = None, config: dict[str, Any] | None = None, **more: Any) -> Any:
        if run.engine is None or handlers is not None:
            run.engine, run.model = make_engine(handlers or {}, {**NO_EXPLORE, **(config or {})})
        run.count += 1
        return runs(run.engine, node("Go", HAND), *nodes, rows=rows, name=more.pop("name", f"board {run.count}"), **more)
    run.engine, run.model, run.count = None, None, 0
    return run


def values(*fields: tuple[str, Any, str]) -> dict[str, Any]:
    """The settings of a node that sets fields: ``(name, value, type)``."""
    return {"assignments": {"assignments": [{"id": str(i), "name": k, "value": v, "type": t} for i, (k, v, t) in enumerate(fields)]}}


def asks(left: Any, what: str, right: Any = "", kind: str = "string", *, case: bool = True, any_: bool = False, also: tuple[Any, ...] = ()) -> dict[str, Any]:
    """A condition as the nodes there have it since their second version."""
    each = [(left, what, right, kind), *also]
    return {"options": {"caseSensitive": case}, "combinator": "or" if any_ else "and",
            "conditions": [{"leftValue": a, "rightValue": c, "operator": {"type": k, "operation": b}} for a, b, c, k in each]}


# == what a file is ============================================================================================================
def test_a_file_is_read_however_it_was_exported_and_another_one_is_refused() -> None:
    data = board(node("Go", HAND), node("Next", after="Go"))
    for form in (data, [data], {"workflow": data, "name": "Sold"}, {"data": data}, {k: data[k] for k in ("nodes", "connections")}):
        assert [s["name"] for s in bring(form).plan["steps"]] == ["Go", "Next"]
    assert bring({"workflow": {**data, "name": ""}, "name": "Sold"}).name == "Sold"
    assert is_workflow(data) and not is_workflow({"steps": []})
    for other in ({"steps": []}, [], "text", {"nodes": []}):
        with pytest.raises(NotThis, match="no workflow of n8n"):
            bring(other)
    with pytest.raises(NotThis, match="holds 2 workflows, and one is taken at a time: A board, B"):
        bring([data, {**data, "name": "B"}])


def test_what_stands_on_the_board_beside_the_steps_is_kept() -> None:
    b = brought({**node("Go", HAND), "position": [10, 20], "notes": "by hand"}, node("Next", after="Go"),
                {**node("Sticky", "stickyNote", {"content": "## How it works", "width": 300}), "position": [5, 6]})
    assert b.plan["notes"] == [{"text": "## How it works", "at": [5, 6], "size": [300, 160]}]
    assert step(b, "Go")["meta"] == {"trigger": {"kind": "hand"}, "at": [10, 20], "note": "by hand"}
    assert b.count() == {"ready": 2} and b.done and b.to_dict()["count"] == {"ready": 2}
    assert graph(b).validate() == []


def test_a_node_there_is_no_step_for_stays_in_its_place_and_stops_the_run(went) -> None:
    out = went(node("Odd", "someService", {"resource": "thing"}, "Go"), node("After", after="Odd"))
    assert not out.ok and "Odd: this step is to be finished by hand. There is no step for the node 'someService' yet." in out.error
    assert said(out.brought, "Odd") == ("finish", "there is no step for the node 'someService' yet") and not out.brought.done
    assert step(out.brought, "Odd")["meta"]["was"] == {"type": "someService", "settings": {"resource": "thing"}}


def test_a_node_nothing_leads_to_is_left_out_and_it_is_said() -> None:
    b = brought(node("Go", HAND), node("Next", after="Go"), node("Alone"))
    assert said(b, "Alone") == ("left out", "nothing leads to it, so it is never run there either")
    assert [s["name"] for s in b.plan["steps"]] == ["Go", "Next"]


def test_a_workflow_that_nothing_begins_is_begun_where_nothing_leads_to(went) -> None:
    b = brought(node("First", "set", values(("a", 1, "number")), version=3.4), node("Second", after="First"))
    assert [s["name"] for s in b.plan["steps"]] == ["First", "Second"] and b.count() == {"ready": 2}


def test_a_template_that_is_sold_shows_none_of_its_settings_and_the_report_says_so() -> None:
    b = brought(node("Go", HAND), *(node(f"S{i}", "set", after="Go" if i == 0 else f"S{i - 1}") for i in range(4)))
    assert any("none of the settings" in w for w in b.notes)


# == what begins it ==============================================================================================================
@pytest.mark.parametrize("kind, has, how", [
    ("scheduleTrigger", {"rule": {"interval": [{"field": "hours", "hoursInterval": 2, "triggerAtMinute": 5}]}},
     {"kind": "schedule", "every": [{"unit": "hours", "each": 2, "minute": 5}]}),
    ("scheduleTrigger", {"rule": {"interval": [{"field": "cronExpression", "expression": "0 9 * * 1"}]}}, {"kind": "schedule", "every": [{"cron": "0 9 * * 1"}]}),
    ("scheduleTrigger", {"rule": {"interval": [{"field": "weeks", "triggerAtDay": [1, 5], "triggerAtHour": 9}]}},
     {"kind": "schedule", "every": [{"unit": "weeks", "each": 1, "at": "09:00", "days": [1, 5]}]}),
    ("scheduleTrigger", {}, {"kind": "schedule", "every": [{"unit": "days", "each": 1, "at": "00:00"}]}),
    ("webhook", {"path": "orders", "httpMethod": "POST", "responseMode": "responseNode", "authentication": "headerAuth"},
     {"kind": "web", "path": "orders", "method": "POST", "answer": "by a step", "sign": "headerAuth"}),
    ("formTrigger", {"formTitle": "Order", "formFields": {"values": [{"fieldLabel": "Name", "requiredField": True}, {
        "fieldLabel": "Size", "fieldType": "dropdown", "fieldOptions": {"values": [{"option": "S"}, {"option": "L"}]}}]}},
     {"kind": "form", "title": "Order", "about": "", "path": "", "answer": "at once", "fields": [
         {"name": "Name", "label": "Name", "kind": "text", "needed": True}, {"name": "Size", "label": "Size", "kind": "choice", "choices": ["S", "L"]}]}),
    ("chatTrigger", {"public": True, "initialMessages": "Hello!"}, {"kind": "chat", "open": True, "hello": "Hello!"}),
    ("errorTrigger", {}, {"kind": "failure"})])
def test_what_begins_a_workflow_is_a_start_that_says_what_is_to_begin_it(kind, has, how) -> None:
    b = brought(node("Begin", kind, has), node("Next", after="Begin"), settings={"timezone": "Europe/Paris"})
    begin = step(b, "Begin")
    assert begin["code"] == "start" and begin["meta"]["trigger"] == how and begin["args"]["zone"] == "Europe/Paris"
    assert said(b, "Begin")[0] == "ready" and ("NG-1602" in said(b, "Begin")[1]) is (kind != "errorTrigger")


def test_the_rows_pinned_to_what_begins_it_are_the_sample_that_a_process_begins_with(went) -> None:
    twice = node("Twice", "set", {**values(("b", "={{ $json.a * 2 }}", "number")), "includeOtherFields": True}, "Go", 3.4)
    assert went(twice, rows=None, pinData={"Go": [{"json": {"a": 21}}]}).output == [{"a": 21, "b": 42}]
    assert went(twice, rows=None, pinData={"Go": [{"json": {"a": 1}}, {"a": 2}]}).output == [{"a": 1, "b": 2}, {"a": 2, "b": 4}]


# == fields and ways =================================================================================================================
def test_fields_are_set_as_each_version_of_the_node_sets_them(went) -> None:
    out = went(node("Now", "set", {**values(("who.name", "=Mr {{ $json.city }}", "string"), ("n", "={{ $json.price }}", "string"),
                                            ("on", "true", "boolean"), ("list", "[1, 2]", "array")), "options": {}}, "Go", 3.4),
               node("Raw", "set", {"mode": "raw", "jsonOutput": '={\n "city": {{ JSON.stringify($json.city) }}, "n": {{ $json.id + 1 }}\n}'}, "Go", 3.4),
               node("Some", "set", {**values(("n", 1, "number")), "includeOtherFields": True, "include": "selected", "includeFields": "city, price"}, "Go", 3.4),
               node("But", "set", {**values(("n", 1, "number")), "includeOtherFields": True, "include": "except", "excludeFields": "lines"}, "Go", 3.4),
               node("Old", "set", {"values": {"string": [{"name": "who", "value": "={{ $json.city }}"}], "number": [{"name": "n", "value": 3}]},
                                   "keepOnlySet": True}, "Go", 1),
               node("Dots", "set", {**values(("a.b", 1, "number")), "options": {"dotNotation": False}}, "Go", 3.4), rows=ORDERS[:1])
    assert out.ok, out.error
    assert out.of("Now") == [{"who": {"name": "Mr Paris"}, "n": "10", "on": True, "list": [1, 2]}]
    assert out.of("Raw") == [{"city": "Paris", "n": 2}]
    assert out.of("Some") == [{"city": "Paris", "price": 10, "n": 1}]
    assert out.of("But") == [{"id": 1, "city": "Paris", "price": 10, "n": 1}]
    assert out.of("Old") == [{"n": 3, "who": "Paris"}]
    assert out.of("Dots") == [{"a.b": 1}]


def test_a_condition_sends_rows_by_two_ways_in_every_version_of_the_node(went) -> None:
    out = went(node("New", "if", {"conditions": asks("={{ $json.price }}", "gt", 9, "number", also=(("={{ $json.city }}", "startsWith", "P", "string"),))}, "Go", 2.2),
               node("Any", "if", {"conditions": asks("={{ $json.city }}", "equals", "PARIS", case=False, any_=True, also=(("={{ $json.lines }}", "empty", "", "array"),))}, "Go", 2),
               node("Old", "if", {"conditions": {"number": [{"value1": "={{ $json.price }}", "operation": "larger", "value2": 9}],
                                                 "string": [{"value1": "={{ $json.city }}", "operation": "contains", "value2": "aris"}]}, "combineOperation": "any"}, "Go"),
               node("Keep", "filter", {"conditions": asks("={{ $json.lines.length }}", "gte", 1, "number")}, "Go", 2.2))
    assert out.ok, out.error
    ids = {name: {k: [r["id"] for r in v] for k, v in out.of(name).items()} for name in ("New", "Any", "Old")}
    assert ids == {"New": {"yes": [1], "no": [2, 3]}, "Any": {"yes": [1, 2, 3], "no": []}, "Old": {"yes": [1, 2, 3], "no": []}}
    assert [r["id"] for r in out.of("Keep")] == [1, 3]


def test_rows_are_sorted_by_rules_by_a_number_and_as_the_first_versions_did(went) -> None:
    rule = lambda name, what, right: {"conditions": asks("={{ $json.city }}", what, right, case=False), "renameOutput": bool(name), "outputKey": name}  # noqa: E731
    out = went(node("Rules", "switch", {"rules": {"values": [rule("France", "equals", "paris"), rule("", "equals", "Rome")]},
                                        "options": {"fallbackOutput": "extra", "renameFallbackOutput": "Rest"}}, "Go", 3.2),
               node("All", "switch", {"rules": {"values": [rule("a", "contains", "r"), rule("b", "contains", "paris")]}, "options": {"allMatchingOutputs": True}}, "Go", 3.2),
               node("Number", "switch", {"mode": "expression", "numberOutputs": 3, "output": "={{ $json.id - 1 }}"}, "Go", 3.2),
               node("Old", "switch", {"value1": "={{ $json.price }}", "rules": {"rules": [{"operation": "largerEqual", "value2": 10, "output": 1}]}, "fallbackOutput": 3}, "Go"),
               node("Third", after="Number:2"), node("Rest", after=["Rules:2", "Old:3"]))
    assert out.ok, out.error
    ids = lambda name: {k: [r["id"] for r in v] for k, v in out.of(name).items()}  # noqa: E731
    assert ids("Rules") == {"France": [1, 3], "1": [2], "Rest": []} and ids("All") == {"a": [1, 2, 3], "b": [1, 3]}
    assert ids("Number") == {"0": [1], "1": [2], "2": [3]} and ids("Old") == {"1": [1, 2], "3": [3]}
    assert [r["id"] for r in out.of("Third")] == [3] and [r["id"] for r in out.of("Rest")] == [3]


def test_a_switch_that_says_nothing_is_left_to_a_person() -> None:
    b = brought(node("Go", HAND), node("Ways", "switch", {}, "Go", 3.2), node("A", after="Ways"), node("B", after="Ways:1"))
    assert said(b, "Ways") == ("finish", "it does not say by what it sorts the rows") and said(b, "B")[0] == "ready"


# == lists =========================================================================================================================
PRICES = [{"city": "Paris", "tax": 1}, {"city": "Rome", "tax": 2}, {"city": "Oslo", "tax": 3}]


@pytest.fixture
def two(went) -> Callable[..., Any]:
    """``two(settings, version)``: what a node gives that joins two lists: some orders and what cities take."""
    def run(kind: str, has: dict[str, Any], version: float = 3) -> Any:
        first = [{"id": r["id"], "city": r["city"]} for r in ORDERS]
        out = went(node("A", "code", {"jsCode": f"return {json.dumps(first)}.map(json => ({{json}}));"}, "Go", 2),
                   node("B", "code", {"jsCode": f"return {json.dumps(PRICES)}.map(json => ({{json}}));"}, "Go", 2),
                   node("Join", kind, has, ["A", "B:0>1"], version), rows=[{}])
        assert out.ok, out.error
        return out.of("Join")
    return run


def test_two_lists_are_joined_in_every_way_the_node_knows(two) -> None:
    by_city = {"mode": "combine", "fieldsToMatchString": "city"}
    assert len(two("merge", {})) == 6
    assert two("merge", {"mode": "combine", "combineBy": "combineByPosition"}) == [{"id": 1, "city": "Paris", "tax": 1}, {"id": 2, "city": "Rome", "tax": 2},
                                                                               {"id": 3, "city": "Oslo", "tax": 3}]
    assert len(two("merge", {"mode": "combine", "combineBy": "combineAll"})) == 9
    assert two("merge", by_city) == [{"id": 1, "city": "Paris", "tax": 1}, {"id": 2, "city": "Rome", "tax": 2}]
    assert two("merge", {**by_city, "joinMode": "enrichInput1"}) == [{"id": 1, "city": "Paris", "tax": 1}, {"id": 2, "city": "Rome", "tax": 2}, {"id": 3, "city": "paris"}]
    assert two("merge", {**by_city, "joinMode": "keepNonMatches"}) == [{"id": 3, "city": "paris"}, {"city": "Oslo", "tax": 3}]
    assert two("merge", {**by_city, "joinMode": "keepMatches", "outputDataFrom": "input1"}) == [{"id": 1, "city": "Paris"}, {"id": 2, "city": "Rome"}]
    assert two("merge", {"mode": "chooseBranch", "useDataOfInput": 2}) == PRICES
    assert two("merge", {"mode": "combineBySql", "query": "SELECT input1.id, input2.tax FROM input1 LEFT JOIN input2 ON input1.city = input2.city"}) == [
        {"id": 1, "tax": 1}, {"id": 2, "tax": 2}, {"id": 3, "tax": None}]
    assert two("merge", {"mode": "combine", "advanced": True, "mergeByFields": {"values": [{"field1": "id", "field2": "tax"}]}}, 3.2)[2] == {"id": 3, "city": "Oslo", "tax": 3}


def test_the_first_version_of_that_node_is_read_too(two) -> None:
    key = {"propertyName1": "city", "propertyName2": "city"}
    assert len(two("merge", {}, 1)) == 6
    assert two("merge", {"mode": "mergeByKey", **key}, 1)[0] == {"id": 1, "city": "Paris", "tax": 1}
    assert two("merge", {"mode": "keepKeyMatches", **key}, 1) == [{"id": 1, "city": "Paris"}, {"id": 2, "city": "Rome"}]
    assert two("merge", {"mode": "removeKeyMatches", **key}, 1) == [{"id": 3, "city": "paris"}]
    assert two("merge", {"mode": "passThrough", "output": "input2"}, 1) == PRICES


def test_two_lists_are_compared_by_four_ways_out(two) -> None:
    out = two("compareDatasets", {"mergeByFields": {"values": [{"field1": "city", "field2": "city"}]}}, 2.3)
    assert {k: len(v) for k, v in out.items()} == {"first": 1, "same": 0, "different": 2, "second": 1}


def test_what_is_done_to_a_list(went) -> None:
    out = went(node("Together", "aggregate", {"fieldsToAggregate": {"fieldToAggregate": [{"fieldToAggregate": "city"}, {
                   "fieldToAggregate": "price", "renameField": True, "outputFieldName": "all"}]}}, "Go"),
               node("Whole", "aggregate", {"aggregate": "aggregateAllItemData", "destinationFieldName": "orders", "include": "specifiedFields", "fieldsToInclude": "id"}, "Go"),
               node("Out", "splitOut", {"fieldToSplitOut": "lines", "include": "selectedOtherFields", "fieldsToInclude": "id"}, "Go"),
               node("Sorted", "sort", {"sortFieldsUi": {"sortField": [{"fieldName": "price", "order": "descending"}]}}, "Go"),
               node("Own", "sort", {"type": "code", "code": "return a.json.price - b.json.price;"}, "Go"),
               node("Two", "limit", {"maxItems": 2, "keep": "lastItems"}, "Go"),
               node("Sums", "summarize", {"fieldsToSummarize": {"values": [{"aggregation": "sum", "field": "price"}, {"aggregation": "concatenate", "field": "city", "separateBy": ", "}]}}, "Go"),
               node("Renamed", "renameKeys", {"keys": {"key": [{"currentKey": "city", "newKey": "town"}]}}, "Go"),
               node("Old list", "itemLists", {"operation": "splitOutItems", "fieldToSplitOut": "lines"}, "Go", 1))
    assert out.ok, out.error
    assert out.of("Together") == [{"city": ["Paris", "Rome", "paris"], "all": [10, 50, 7.5]}]
    assert out.of("Whole") == [{"orders": [{"id": 1}, {"id": 2}, {"id": 3}]}]
    assert out.of("Out") == [{"id": 1, "lines": {"sku": "a"}}, {"id": 1, "lines": {"sku": "b"}}, {"id": 3, "lines": {"sku": "c"}}]
    assert [r["id"] for r in out.of("Sorted")] == [2, 1, 3] and [r["id"] for r in out.of("Own")] == [3, 1, 2]
    assert [r["id"] for r in out.of("Two")] == [2, 3]
    assert out.of("Sums") == [{"sum_price": 67.5, "concatenated_city": "Paris, Rome, paris"}]
    assert out.of("Renamed")[0]["town"] == "Paris" and out.of("Old list") == [{"sku": "a"}, {"sku": "b"}, {"sku": "c"}]


def test_repeats_are_dropped_in_one_run_and_across_the_runs(went) -> None:
    def seen(rows: Any) -> Any:
        out = went(node("Once", "removeDuplicates", {"compare": "selectedFields", "fieldsToCompare": "city"}, "Go", 2),
                   node("New", "removeDuplicates", {"operation": "removeItemsSeenInPreviousExecutions", "dedupeValue": "={{ $json.id }}"}, "Go", 2), rows=rows, name="seen")
        assert out.ok, out.error
        return [r["id"] for r in out.of("Once")], [r["id"] for r in out.of("New")] if out.state("New") == "done" else []
    assert seen([{"id": 1, "city": "a"}, {"id": 2, "city": "a"}]) == ([1], [1, 2])
    assert seen([{"id": 2, "city": "b"}, {"id": 3, "city": "c"}]) == ([2, 3], [3])


def test_nodes_that_remember_together_have_one_memory_and_others_their_own() -> None:
    has = {"operation": "removeItemsSeenInPreviousExecutions", "dedupeValue": "={{ $json.id }}"}
    b = brought(node("Go", HAND), node("Mine", "removeDuplicates", has, "Go", 2), node("Ours", "removeDuplicates", {**has, "options": {"scope": "workflow", "historySize": 50}}, "Go", 2),
                node("Forget", "removeDuplicates", {"operation": "clearDeduplicationHistory", "options": {"scope": "workflow"}}, "Go", 2))
    assert "name" not in step(b, "Mine")["args"] and step(b, "Mine")["args"]["most"] == 10000
    assert step(b, "Ours")["args"] == {"by": "{{=? $json.id }}", "most": 50, "name": "workflow"} and step(b, "Forget")["args"] == {"forget": True, "name": "workflow"}


# == programs, texts, dates, files =================================================================================================
def test_programs_of_every_node_for_them_are_run_here(went) -> None:
    out = went(node("All", "code", {"jsCode": "const all = $input.all();\nreturn [{json: {n: all.length, first: $('Go').first().json.city}}];"}, "Go", 2),
               node("Each", "code", {"mode": "runOnceForEachItem", "jsCode": "return {json: {double: $json.price * 2}};"}, "Go", 2),
               node("Old", "function", {"functionCode": "return items.map(i => ({json: {c: i.json.city.toUpperCase()}}));"}, "Go"),
               node("Item", "functionItem", {"functionCode": "item.seen = true;\nreturn item;"}, "Go"))
    assert out.ok, out.error
    assert out.of("All") == [{"n": 3, "first": "Paris"}] and out.of("Each") == [{"double": 20}, {"double": 100}, {"double": 15}]
    assert out.of("Old") == [{"c": "PARIS"}, {"c": "ROME"}, {"c": "PARIS"}] and out.of("Item")[2]["seen"] is True


@pytest.mark.parametrize("has, why", [
    ({"jsCode": "const r = await this.helpers.httpRequest({url: 'https://a.example'});\nreturn r;"}, "it sends requests itself: put a step http_request before it"),
    ({"jsCode": "return [{json: {key: $env.KEY}}];"}, "it reads the environment"), ({"jsCode": "const x = require('lodash');\nreturn [];"}, "it loads a module"),
    ({"language": "python", "pythonCode": "return []"}, "its program is in Python"), ({"jsCode": " "}, "its program is empty"),
    ({"jsCode": "class A {}\nreturn [];"}, "its program cannot be read here")])
def test_a_program_that_cannot_be_run_here_says_why(has, why) -> None:
    b = brought(node("Go", HAND), node("P", "code", has, "Go", 2))
    assert said(b, "P")[0] == "finish" and why in said(b, "P")[1]


def test_texts_are_made_and_taken_apart(went) -> None:
    page = '<html><h1>Shop</h1><a href="/a">A</a><a href="/b">B</a></html>'
    out = went(node("Page", "set", values(("data", page, "string"), ("xml", "<o><id>7</id></o>", "string")), "Go", 3.4),
               node("Pick", "html", {"operation": "extractHtmlContent", "extractionValues": {"values": [
                   {"key": "title", "cssSelector": "h1"}, {"key": "links", "cssSelector": "a", "returnValue": "attribute", "attribute": "href", "returnArray": True}]}}, "Page", 1.2),
               node("Template", "html", {"html": "<b>{{ $json.data.length }}</b>"}, "Page", 1.2),
               node("Table", "html", {"operation": "convertToHtmlTable"}, "Go", 1.2),
               node("Down", "markdown", {"html": "=<h2>{{ 1 + 1 }}</h2>", "destinationKey": "md"}, "Page"),
               node("Up", "markdown", {"mode": "markdownToHtml", "markdown": "# Hi", "destinationKey": "page"}, "Page"),
               node("Xml", "xml", {"dataPropertyName": "xml"}, "Page"), rows=ORDERS[:1])
    assert out.ok, out.error
    assert out.of("Pick") == [{"title": "Shop", "links": ["/a", "/b"]}] and out.of("Template") == [{"html": f"<b>{len(page)}</b>"}]
    assert "<table" in out.of("Table")[0]["table"] and out.of("Down")[0]["md"].startswith("## 2") and "<h1" in out.of("Up")[0]["page"]
    assert out.of("Xml") == [{"o": {"id": "7"}}]


def test_hashes_and_dates_are_counted_as_there(went) -> None:
    import hashlib
    import hmac
    day = "2026-03-05T10:20:00.000Z"
    out = went(node("Md5", "crypto", {"value": "={{ $json.city }}", "dataPropertyName": "sum"}, "Go"),
               node("Signed", "crypto", {"action": "hmac", "type": "SHA256", "value": "a", "secret": "k", "encoding": "base64"}, "Go"),
               node("Plus", "dateTime", {"operation": "addToDate", "magnitude": day, "duration": 2, "timeUnit": "weeks"}, "Go", 2),
               node("Form", "dateTime", {"operation": "formatDate", "date": day, "format": "custom", "customFormat": "dd.MM.yyyy", "options": {"timezone": "UTC"}}, "Go", 2),
               node("Between", "dateTime", {"operation": "getTimeBetweenDates", "startDate": day, "endDate": "2026-03-08T10:20:00.000Z", "units": ["day"]}, "Go", 2),
               node("Part", "dateTime", {"operation": "extractDate", "date": day, "part": "year", "outputFieldName": "y", "options": {"includeInputFields": True}}, "Go", 2),
               node("Old", "dateTime", {"value": day, "toFormat": "YYYY-MM-DD", "dataPropertyName": "d"}, "Go", 1), rows=ORDERS[:1], settings={"timezone": "UTC"})
    assert out.ok, out.error
    assert out.of("Md5")[0]["sum"] == hashlib.md5(b"Paris").hexdigest() and out.of("Md5")[0]["city"] == "Paris"
    import base64
    assert out.of("Signed")[0]["data"] == base64.b64encode(hmac.new(b"k", b"a", "sha256").digest()).decode()
    assert out.of("Plus")[0]["newDate"].startswith("2026-03-19T10:20:00") and out.of("Form") == [{"formattedDate": "05.03.2026"}]
    assert out.of("Between") == [{"timeDifference": {"days": 3}}] and out.of("Part")[0]["y"] == 2026 and out.of("Old")[0]["d"] == "2026-03-05"


def test_files_are_made_read_written_and_opened(went) -> None:
    out = went(node("Csv", "convertToFile", {"options": {"fileName": "orders.csv"}}, "Plain", 1.1), node("Back", "extractFromFile", {}, "Csv"),
               node("Plain", "set", {**values(), "includeOtherFields": True, "include": "except", "excludeFields": "lines"}, "Go", 3.4),
               node("Json", "convertToFile", {"operation": "toJson"}, "Plain", 1.1), node("Read", "extractFromFile", {"operation": "fromJson"}, "Json"),
               node("Save", "readWriteFile", {"operation": "write", "fileName": "/tmp/out/orders.csv"}, "Csv"),
               node("Open", "readWriteFile", {"fileSelector": "/tmp/out/*.csv"}, "Save"),
               node("Moved", "moveBinaryData", {"mode": "jsonToBinary", "convertAllData": True}, "Plain"),
               node("Again", "moveBinaryData", {}, "Moved"))
    assert not out.ok and "fs_save was not allowed (write)" in out.error  # nobody is there to say that a file may be written
    went.engine.approver = lambda request: True
    again = went.engine.processes.run("board 1", "", {"rows": ORDERS})["result"]
    assert again["ok"], again["error"]
    rows = [{k: v for k, v in r.items() if k != "lines"} for r in ORDERS]
    ids, states = {s["name"]: s["id"] for s in out.brought.plan["steps"]}, went.engine.runs.graph(again["run_id"])["states"]
    of = lambda name: json.loads(states[ids[name]]["output"])  # noqa: E731
    assert [{k: str(v) for k, v in r.items()} for r in of("Back")] == [{k: str(v) for k, v in r.items()} for r in rows]
    assert of("Read") == [{"data": rows}] and of("Again") == rows
    assert (went.engine.tools.root / "tmp/out/orders.csv").is_file() and of("Open")[0]["data"]["name"] == "orders.csv"
    assert "here in the project's folder, at tmp/out/orders.csv" in said(out.brought, "Save")[1]


def test_a_wait_an_end_and_an_answer(went) -> None:
    out = went(node("Rest", "wait", {"amount": 0, "unit": "minutes"}, "Go", 1.1),
               node("Answer", "respondToWebhook", {"respondWith": "json", "responseBody": '={"n": {{ $input.all().length }}}', "options": {"responseCode": 201}}, "Rest", 1.4))
    assert out.ok and out.output == {"n": 3} and out.of("Answer") == ORDERS, out.error  # (its rows go on)
    b = brought(node("Go", HAND), node("Long", "wait", {"amount": 2, "unit": "days"}, "Go", 1.1), node("Ask", "wait", {"resume": "webhook"}, "Go", 1.1))
    assert "an hour at most" in said(b, "Long")[1] and "NG-1502" in said(b, "Ask")[1]
    stopped = went(node("Stop", "stopAndError", {"errorMessage": "=No {{ $json.city }}"}, "Go"))
    assert not stopped.ok and "No Paris" in stopped.error


# == what a node does with a failure, a repeat, an empty result =========================================================================
def test_a_failure_goes_on_by_its_own_way_or_along_with_the_rest(went) -> None:
    pick = {"mode": "runOnceForEachItem", "jsCode": "if ($json.id === 2) throw new Error('no ' + $json.city);\nreturn {json: {id: $json.id}};"}
    out = went(node("Own way", "code", pick, "Go", 2, onError="continueErrorOutput"), node("Good", after="Own way"),
               node("Bad", "set", values(("why", "={{ $json.error }}", "string"), ("city", "={{ $json.city }}", "string")), "Own way:1", 3.4),
               node("Along", "code", pick, "Go", 2, onError="continueRegularOutput"), node("Next", after="Along"))
    assert out.ok, out.error
    assert out.of("Good") == [{"id": 1}, {"id": 3}] and out.of("Bad")[0]["city"] == "Rome" and "no Rome" in out.of("Bad")[0]["why"]
    assert [r.get("id") for r in out.of("Next")] == [1, 2, 3] and "no Rome" in out.of("Next")[1]["error"]


def test_a_program_for_all_the_rows_fails_once_and_not_once_for_each_of_them(went) -> None:
    """There one alarm is sent when a program over fifty rows fails, not fifty."""
    fails = {"jsCode": "throw new Error('no ' + $input.all().length);"}
    out = went(node("Own way", "code", fails, "Go", 2, onError="continueErrorOutput"), node("Bad", after="Own way:1"),
               node("Along", "code", fails, "Go", 2, onError="continueRegularOutput"), node("Next", after="Along"))
    assert out.ok, out.error
    assert len(out.of("Bad")) == 1 and "no 3" in out.of("Bad")[0]["error"] and out.of("Next") == [{"error": out.of("Next")[0]["error"]}]


def test_repeats_one_for_all_never_empty_and_switched_off(went) -> None:
    asked: list[Any] = []
    b = brought(node("Go", HAND), node("Call", "httpRequest", {"url": "https://shop.example/a"}, "Go", 4.2, retryOnFail=True, maxTries=4, waitBetweenTries=2000),
                node("Plain", "set", {}, "Go", 3.4, retryOnFail=True))
    assert (step(b, "Call")["retries"], step(b, "Call")["pause"]) == (3, 2) and "retries" not in step(b, "Plain") and not asked
    out = went(node("One", "set", values(("n", "={{ $json.id }}", "number")), "Go", 3.4, executeOnce=True),
               node("None", "filter", {"conditions": asks("={{ $json.id }}", "gt", 9, "number")}, "Go", 2.2, alwaysOutputData=True), node("After", after="None"),
               node("Off", "set", values(("n", 1, "number")), "Go", 3.4, disabled=True), node("Then", after="Off"))
    assert out.ok, out.error
    assert out.of("One") == [{"n": 1}] and out.of("After") == [{}] and out.of("Then") == ORDERS


# == ways round ======================================================================================================================
def test_a_loop_becomes_a_group_that_goes_over_the_rows_in_parts(went) -> None:
    out = went(node("Loop", "splitInBatches", {"batchSize": 2}, ["Go", "Mark"], 3),
               node("Mark", "code", {"jsCode": "return $input.all().map(i => ({json: {id: i.json.id, of: $input.all().length}}));"}, "Loop:1", 2),
               node("Done", "aggregate", {"aggregate": "aggregateAllItemData"}, "Loop:0"))
    assert out.ok, out.error
    assert out.of("Done") == [{"data": [{"id": 1, "of": 2}, {"id": 2, "of": 2}, {"id": 3, "of": 1}]}]
    group = step(out.brought, "Loop")
    assert (group["kind"], group["batch"], group["at_once"]) == ("skill", 2, 1) and [s["name"] for s in group["graph"]["steps"]][:2] == ["Loop", "Mark"]
    assert said(out.brought, "Loop") == ("ready", "")


def test_a_way_back_by_a_condition_is_a_group_that_goes_round_until_it_is_done(went) -> None:
    out = went(node("Count", "code", {"jsCode": "return $input.all().map(i => ({json: {id: i.json.id, n: (i.json.n || 0) + 1}}));"}, ["Go", "Enough?:1"], 2),
               node("Enough?", "if", {"conditions": asks("={{ $json.n }}", "gte", "={{ $json.id }}", "number")}, "Count", 2.2), node("Out", after="Enough?"))
    assert out.ok, out.error
    assert sorted(out.of("Out"), key=lambda r: r["id"]) == [{"id": 1, "n": 1}, {"id": 2, "n": 2}, {"id": 3, "n": 3}]
    assert any(s["name"] == "Count …" and s["again"] == "again" for s in out.brought.plan["steps"])


def test_a_part_that_the_workflow_calls_of_itself_stands_where_it_is_called(went) -> None:
    out = went(node("Called", "executeWorkflowTrigger", {}, (), 1.1), node("Double", "set", values(("d", "={{ $json.id * 2 }}", "number")), "Called", 3.4),
               node("Call", "executeWorkflow", {"workflowId": {"__rl": True, "value": "={{ $workflow.id }}"}}, "Go", 1.2), node("End", after="Call"))
    assert out.ok, out.error
    assert out.of("End") == [{"d": 2}, {"d": 4}, {"d": 6}] and out.brought.count() == {"ready": 5}
    b = brought(node("Go", HAND), node("Other", "executeWorkflow", {"workflowId": {"__rl": True, "value": "abc", "cachedResultName": "Send bills"}}, "Go", 1.2))
    assert "it runs another workflow (Send bills): bring that one over too" in said(b, "Other")[1]


# == requests ===========================================================================================================================
def test_a_request_keeps_all_that_was_said_of_it_and_names_the_connection_it_needs() -> None:
    b = brought(node("Go", HAND), node("Ask", "httpRequest", {
        "method": "POST", "url": "=https://api.shop.example/orders/{{ $json.id }}", "authentication": "genericCredentialType", "genericAuthType": "httpHeaderAuth",
        "sendQuery": True, "queryParameters": {"parameters": [{"name": "full", "value": "1"}]}, "sendHeaders": True,
        "headerParameters": {"parameters": [{"name": "Accept", "value": "application/json"}]}, "sendBody": True, "specifyBody": "json",
        "jsonBody": '={"who": "{{ $json.who }}"}', "options": {"timeout": 2500, "batching": {"batch": {"batchSize": 5, "batchInterval": 1000}},
                                                               "response": {"response": {"neverError": True, "fullResponse": True}}}}, "Go", 4.2,
        credentials={"httpHeaderAuth": {"id": "1", "name": "Header Auth account"}}))
    ask = step(b, "Ask")
    assert ask["tool"] == "http_request" and ask["foreach"] == "$input" and (ask["at_once"], ask["pace"]) == (5, 0.2)
    assert ask["args"] == {"method": "POST", "url": "https://api.shop.example/orders/{{=? $json.id }}", "query": {"full": "1"}, "headers": {"Accept": "application/json"},
                           "json": '{"who": "{{=? $json.who }}"}', "whole": True, "any_status": True, "timeout": 2.5, "connection": "shop"}
    assert said(b, "Ask")[0] == "connect" and [n.to_dict() for n in b.needs] == [
        {"name": "shop", "how": "header", "hosts": ["api.shop.example"], "nodes": ["Ask"], "said": "Header Auth account"}]


def test_pages_are_asked_for_until_there_are_no_more() -> None:
    page = {"paginationMode": "updateAParameterInEachRequest", "parameters": {"parameters": [{"name": "page", "value": "={{ $pageCount + 1 }}"}]},
            "paginationCompleteWhen": "other", "completeExpression": "={{ !$response.body.more }}", "limitPagesFetched": True, "maxRequests": 7, "requestInterval": 500}
    b = brought(node("Go", HAND), node("Ask", "httpRequest", {"url": "https://shop.example/a", "options": {"pagination": {"pagination": page}}}, "Go", 4.2))
    assert step(b, "Ask")["args"]["pages"] == {"query": {"page": "= $pageCount + 1"}, "until": "= !$response.body.more", "most": 7, "pause": 0.5}


def test_a_key_that_stands_in_a_step_is_pointed_at() -> None:
    b = brought(node("Go", HAND), node("Ask", "httpRequest", {"url": "https://shop.example/a", "sendHeaders": True, "headerParameters": {
        "parameters": [{"name": "X-Api-Key", "value": "abc"}]}}, "Go", 4.2))
    assert "its key stands in the step itself (the header X-Api-Key)" in said(b, "Ask")[1]


def test_a_request_goes_out_of_a_process_that_was_brought_over(went, shop) -> None:
    out = went(node("Ask", "httpRequest", {"url": f"={shop}/echo?n={{{{ $json.id }}}}"}, "Go", 4.2), node("After", "set", values(("q", "={{ $json.query }}", "string")), "Ask", 3.4),
               handlers={})
    assert not out.ok and "http_request was not allowed (network)" in out.error  # the rules ask a person, and nobody is there
    went.engine.approver = lambda request: True
    out = went(node("Ask", "httpRequest", {"url": f"={shop}/echo?n={{{{ $json.id }}}}"}, "Go", 4.2), node("After", "set", values(("q", "={{ $json.query }}", "string")), "Ask", 3.4))
    assert out.ok, out.error
    assert out.of("After") == [{"q": "n=1"}, {"q": "n=2"}, {"q": "n=3"}]


# == nodes that ask a model ================================================================================================================
MODEL = lambda of: node("Model", "lmChatOpenAi", {"model": {"__rl": True, "value": "some-model"}, "options": {"temperature": 0.2}}, of=[f"{of}.languageModel"])  # noqa: E731
ASKED = [{"chatInput": "Where is my order 17?", "sessionId": "ann"}]


def test_an_agent_brings_its_model_memory_tools_and_the_form_of_its_answer(went) -> None:
    """The model is the one of the settings; every tool of its own is a step that it fills in and calls."""
    turns = [[("find_order", {"number": "17"}), ("Half", {"query": "8"}), ("calc", {"expression": "2+2"})], '{"state": "sent", "days": 2}']
    out = went(node("Help", "agent", {"promptType": "define", "text": "={{ $json.chatInput }}", "hasOutputParser": True, "options": {
                   "systemMessage": "=You help {{ $json.sessionId }}.", "maxIterations": 7}}, "Go", 1.7), MODEL("Help"),
               node("Memory", "memoryBufferWindow", {"contextWindowLength": 8}, version=1.3, of="Help.memory"),
               node("Form", "outputParserStructured", {"jsonSchemaExample": '{"state": "sent", "days": 1}'}, version=1.2, of="Help.outputParser"),
               node("find_order", "toolCode", {"name": "find_order", "description": "Finds an order", "specifyInputSchema": True, "jsonSchemaExample": '{"number": "1"}',
                                               "jsCode": "return `order ${query.number} was sent`;"}, version=1.1, of="Help.tool"),
               node("Half", "toolCode", {"description": "Half of a number", "jsCode": "return String(Number(query) / 2);"}, version=1.3, of="Help.tool"),
               node("Calculator", "toolCalculator", of="Help.tool"), node("Think", "toolThink", of="Help.tool"),
               node("Say", "set", values(("words", "=It was {{ $json.output.state }}", "string")), "Help", 3.4), rows=ASKED, handlers={"loop": says(*turns)})
    assert out.ok, out.error
    assert out.of("Help") == [{"output": {"state": "sent", "days": 2}}] and out.of("Say") == [{"words": "It was sent"}]
    help_, b = step(out.brought, "Help"), out.brought
    assert (help_["kind"], help_["turns"], help_["at_once"], help_["talk"]) == ("agent", 7, 1, {"key": "{{=? $json.sessionId }}", "last": 8})
    first, last = loops(went.model)
    assert "You help ann." in told(first) and "Where is my order 17?" in told(first)
    assert {t.name for t in first.tools} == {"find_order", "Half", "calc"}
    assert "order 17 was sent" in told(last) and "4" in told(last)
    assert said(b, "Think") == ("left out", "an agent here thinks before it calls a tool; it needs none for that")
    assert {said(b, n)[0] for n in ("Help", "Model", "Memory", "Form", "find_order", "Half", "Calculator")} == {"ready"}
    assert any("the models of your settings; there they asked some-model. How a model was set there" in w for w in b.notes)


def test_a_part_of_the_workflow_a_request_and_an_agent_are_tools_of_an_agent(went, shop) -> None:
    turns = [[("Prices", {"what": "tea"}), ("ask_shop", {"id": "7"}), ("Writer", {"about": "tea"})], "All is well"]
    out = went(node("Help", "agent", {}, "Go", 2), MODEL("Help"),
               node("Prices", "toolWorkflow", {"description": "The price of a thing", "workflowId": {"__rl": True, "value": "={{ $workflow.id }}"}, "workflowInputs": {
                   "value": {"thing": "={{ $fromAI('what', 'the thing') }}", "who": "={{ $json.sessionId }}"}, "schema": [{"id": "thing"}, {"id": "who"}]}}, version=2.2, of="Help.tool"),
               node("Called", "executeWorkflowTrigger", {}, (), 1.1), node("Price", "set", values(("price", "={{ $json.thing.length }} for {{ $json.who }}", "string")), "Called", 3.4),
               node("ask_shop", "httpRequestTool", {"url": f"={shop}/echo?id={{{{ $fromAI('id', 'the number') }}}}", "toolDescription": "Asks the shop"}, version=4.2, of="Help.tool"),
               node("Writer", "agentTool", {"text": "=Write about {{ $fromAI('about') }}", "toolDescription": "Writes", "options": {"systemMessage": "You write."}}, version=2.2, of="Help.tool"),
               MODEL("Writer") | {"name": "Second"}, rows=ASKED, handlers={"loop": says(*turns), "thought": "A poem"})
    assert not out.ok or "not allowed" in told(loops(went.model)[1])  # nobody is there to allow the request
    went.engine.approver = lambda request: True
    went.model.calls.clear()
    went.model.handlers["loop"] = says(*turns)
    again = went.engine.processes.run("board 1", "", {"rows": ASKED})["result"]
    assert again["ok"] and again["output"] == [{"output": "All is well"}], again["error"]
    heard = told(loops(went.model)[1])
    assert "3 for ann" in heard and "id=7" in heard and "A poem" in heard
    tools = {t["name"]: t for t in step(out.brought, "Help")["tools"]}
    assert tools["ask_shop"]["about"] == "Asks the shop" and tools["Prices"]["inputs"]["who"] == "{{=? $json.sessionId }}"
    assert out.brought.done, [t.to_dict() for t in out.brought.nodes if t.state == "finish"]


def test_a_tool_that_is_not_there_yet_says_so_when_it_is_called_and_the_agent_works_on(went) -> None:
    out = went(node("Help", "agent", {}, "Go", 2), MODEL("Help"), node("Odd", "someServiceTool", {"resource": "thing"}, of="Help.tool"),
               rows=ASKED, handlers={"loop": says([("Odd", {})], "I could not look")})
    assert out.ok and out.of("Help") == [{"output": "I could not look"}] and "Odd is not finished yet" in told(loops(went.model)[1])
    assert said(out.brought, "Odd") == ("finish", "there is no step for the node 'someServiceTool' yet") and said(out.brought, "Help")[0] == "ready"


def test_the_tools_of_a_server_are_named_by_a_pattern_and_the_server_is_asked_for() -> None:
    b = brought(node("Go", HAND), node("Help", "agent", {}, "Go", 2), MODEL("Help"),
                node("My CRM", "mcpClientTool", {"endpointUrl": "https://crm.example/mcp"}, version=1.2, of="Help.tool"),
                node("Files", "mcpClientTool", {"sseEndpoint": "https://files.example/sse", "include": "selected", "includeTools": ["read", "find it"]}, of="Help.tool"),
                node("Call", "mcpClient", {"endpointUrl": "https://crm.example/mcp", "tool": {"__rl": True, "value": "add"}, "parameters": {"value": {"name": "={{ $json.who }}"}}}, "Go"))
    assert step(b, "Help")["tools"] == ["mcp__my_crm__*", "mcp__files__read", "mcp__files__find_it"]
    assert step(b, "Call")["tool"] == "mcp__call__add" and step(b, "Call")["args"] == {"name": "{{=? $json.who }}"}
    assert [(n.name, n.how, n.hosts) for n in b.needs] == [("my_crm", "mcp", ["crm.example"]), ("files", "mcp", ["files.example"]), ("call", "mcp", ["crm.example"])]
    assert said(b, "My CRM") == ("connect", "add the server 'my_crm' to the settings (mcp_servers)")
    assert graph(b).validate(tools=[]) == [] or graph(b).by_hand is False


def test_one_question_is_asked_with_its_messages_and_its_form(went) -> None:
    chain = {"promptType": "define", "text": "=Write to {{ $json.city }}", "messages": {"messageValues": [
        {"message": "You write short letters."}, {"type": "HumanMessagePromptTemplate", "message": "Hello"}, {"type": "AIMessagePromptTemplate", "message": "Hi!"}]}}
    out = went(node("Write", "chainLlm", chain, "Go", 1.6), MODEL("Write"), node("Plain", "chainLlm", {"promptType": "define", "text": "=One {{ $json.id }}"}, "Go", 1.6),
               node("List", "chainLlm", {"promptType": "define", "text": "Three tags", "hasOutputParser": True}, "Go", 1.6),
               node("Items", "outputParserItemList", of="List.outputParser"), rows=ORDERS[:1],
               handlers={"thought": lambda r: '["a", "b"]' if "Three tags" in r.messages[-1].content else "Dear " + r.messages[-1].content[-5:]})
    assert out.ok, out.error
    assert out.of("Write") == [{"text": "Dear Paris"}] and out.of("Plain") == [{"text": "Dear One 1"}] and out.of("List") == [{"text": "a"}, {"text": "b"}]
    asked_ = next(c for c in went.model.calls if "Write to Paris" in told(c))
    assert "You write short letters." in asked_.messages[0].content and "They: Hello\nYou: Hi!" in asked_.messages[-1].content


def test_pictures_are_shown_to_the_model_by_their_field_and_by_their_address(went, shop) -> None:
    look = {"resource": "image", "operation": "analyze", "text": "What is it?"}
    went(rows=[{}], handlers={"thought": "A shop"}, config={"model": {"provider": "openai", "name": "test-model", "vision": True}})
    went.engine.approver = lambda request: True
    (went.engine.tools.root / "in").mkdir()
    (went.engine.tools.root / "in/p.png").write_bytes(png(40, 30))
    out = went(node("Open", "readWriteFile", {"fileSelector": "/in/p.png"}, "Go"),
               node("Field", "openAi", {**look, "inputType": "base64", "binaryPropertyName": "data"}, "Open", 1.8),
               node("Address", "openAi", {**look, "imageUrls": f"={shop}/png?n={{{{ $json.id }}}}"}, "Go", 1.8), rows=[{"id": 5}])
    assert out.ok, out.error
    assert out.of("Field") == [{"content": "A shop"}] and out.of("Address") == [{"content": "A shop"}]
    assert [len(c.messages[-1].images) for c in went.model.calls] == [1, 1]


@pytest.mark.parametrize("kind, version, has, gave", [
    ("openAi", 1.8, {"messages": {"values": [{"content": "={{ $json.city }}"}]}}, {"message": {"content": "yes"}}),
    ("openAi", 2, {"responses": {"values": [{"role": "system", "content": "Be short"}, {"content": "={{ $json.city }}"}]}}, {"output": [{"content": [{"text": "yes"}]}]}),
    ("openAi", 1.8, {"messages": {"values": [{"content": "={{ $json.city }}"}]}, "simplify": False}, {"choices": [{"message": {"content": "yes"}}]}),
    ("googleGemini", 1, {"messages": {"values": [{"content": "={{ $json.city }}"}]}}, {"content": {"parts": [{"text": "yes"}]}}),
    ("anthropic", 1, {"messages": {"values": [{"content": "={{ $json.city }}"}]}, "options": {"system": "Be short"}}, {"content": [{"text": "yes"}]})])
def test_the_nodes_of_those_who_make_models_give_their_answers_where_they_give_them_there(went, kind, version, has, gave) -> None:
    out = went(node("Ask", kind, has, "Go", version), rows=ORDERS[:1], handlers={"thought": "yes"})
    assert out.ok and out.of("Ask") == [gave], out.error
    assert "Paris" in went.model.calls[0].messages[-1].content and ("Be short" in told(went.model.calls[0])) is ("Be short" in json.dumps(has))


def test_things_are_taken_from_a_text_and_a_text_is_sorted_by_its_kind(went) -> None:
    def answers(r: Any) -> str:
        text = told(r)
        if "Say how the text sounds" in text:
            return '{"category": "Negative"}' if "is late" in r.messages[-1].content else '{"category": "Positive"}'
        if "Say of which" in text:
            return '{"kind": "Complaint: late"}' if "is late" in r.messages[-1].content else '{"kind": "none of these"}'
        return '{"number": 17}'
    letters = [{"id": 1, "text": "My order 17 is late"}, {"id": 2, "text": "Thank you"}]
    out = went(node("Find", "informationExtractor", {"text": "={{ $json.text }}", "attributes": {"attributes": [{"name": "number", "type": "number", "description": "of the order", "required": True}]}}, "Go", 1.2),
               node("Kind", "textClassifier", {"inputText": "={{ $json.text }}", "categories": {"categories": [{"category": "Complaint: late", "description": "it came late"}, {"category": "Other v1.0"}]},
                                               "options": {"fallback": "other"}}, "Go", 1.1),
               node("Late", after="Kind"), node("Rest", after="Kind:2"),
               node("Mood", "sentimentAnalysis", {"inputText": "={{ $json.text }}"}, "Go", 1.1), node("Bad", after="Mood:2"), rows=letters, handlers={"thought": answers})
    assert out.ok, out.error
    assert out.of("Find") == [{"output": {"number": 17}}] * 2
    assert [r["id"] for r in out.of("Late")] == [1] and [r["id"] for r in out.of("Rest")] == [2]
    assert out.of("Bad") == [{**letters[0], "sentimentAnalysis": {"category": "Negative"}}]
    assert list(out.of("Kind")) == ["Complaint: late", "Other v1 0", "other"]


def test_a_text_is_summed_up_and_a_recording_is_written_down(went) -> None:
    out = went(node("Sum", "chainSummarization", {}, "Go", 2.1), rows=[{"text": "A long story"}], handlers={"thought": "Short"})
    assert out.ok and out.of("Sum") == [{"output": {"text": "Short"}}] and "A long story" in told(went.model.calls[0])
    b = brought(node("Go", HAND), node("Hear", "openAi", {"resource": "audio", "operation": "transcribe", "options": {"language": "en"}}, "Go", 1.8),
                node("Draw", "openAi", {"resource": "image", "prompt": "a cat"}, "Go", 1.8))
    assert (step(b, "Hear")["tool"], step(b, "Hear")["args"], step(b, "Hear")["gives"]) == ("listen", {"file": "{{= $binary.data }}", "language": "en"}, "text")
    assert said(b, "Draw") == ("finish", "there is no step yet for what it does (image: generate)")


def test_what_is_a_part_of_a_node_that_is_to_be_finished_is_not_said_to_be_ready() -> None:
    b = brought(node("Go", HAND), node("Odd", "chainRetrievalQa", {}, "Go"), MODEL("Odd"), node("Alone", "agent", {}), MODEL("Alone") | {"name": "Second"})
    assert said(b, "Odd")[0] == said(b, "Model")[0] == "finish" and "it is a part of 'Odd', which is to be finished" in said(b, "Model")[1]
    assert said(b, "Alone")[0] == said(b, "Second")[0] == "left out"


# == from the command line and over HTTP ========================================================================================================
BIG = [node("Go", HAND), node("Keep", "filter", {"conditions": asks("={{ $json.price }}", "gt", 9, "number")}, "Go", 2),
       node("Ask", "httpRequest", {"url": "https://api.shop.example/x", "authentication": "genericCredentialType", "genericAuthType": "httpHeaderAuth"}, "Keep", 4.2,
            credentials={"httpHeaderAuth": {"id": "1", "name": "The shop"}}, disabled=True)]


def test_a_workflow_becomes_a_process_from_the_command_line(ws, capsys, tmp_path) -> None:
    file, w = tmp_path / "orders.json", ["-w", str(ws)]
    file.write_text(json.dumps(board(*BIG, node("Tell", "someService", {}, "Ask"), node("Alone"), name="Big orders")), encoding="utf-8")
    assert main([*w, "flow", "show", str(file)]) == 0
    out = capsys.readouterr().out
    assert "keep (code) Keep: rows.keep" in out and "brought over from n8n: 5 nodes: 2 ready, 1 to connect, 1 to finish by hand, 1 left out" in out
    assert "  to finish by hand:\n    Tell (someService): there is no step for the node 'someService' yet\n  to connect:\n" in out
    assert "the_shop: signs with a header, at api.shop.example, for 'Ask'\n" in out and "Alone: nothing leads to it" in out
    assert main([*w, "process", "new", "big", "--from", str(file)]) == 0
    out = capsys.readouterr().out
    assert "run it with `neuronium process run big`\nbrought over from n8n: 5 nodes" in out
    rows = ["--input", "rows=" + json.dumps(ORDERS)]
    assert main([*w, "-q", "process", "run", "big", *rows, "--json"]) == 1  # (it was 0, and a script took it for done)
    assert "Tell: this step is to be finished by hand" in json.loads(capsys.readouterr().out)["result"]["error"]
    file.write_text(json.dumps(board(*BIG, name="Big orders")), encoding="utf-8")
    assert main([*w, "process", "propose", "big", "--from", str(file)]) == 0
    assert "big v2: shadow on big v2" in capsys.readouterr().out
    assert main([*w, "-q", "flow", "run", str(file), *rows]) == 0
    assert [r["id"] for r in json.loads(capsys.readouterr().out)] == [1, 2]
    with pytest.raises(SystemExit, match="a workflow of n8n becomes a process: neuronium process new big --from"):
        main([*w, "skills", "add", str(file), "--name", "big"])


def test_a_connection_that_is_in_the_settings_is_not_asked_for_again(make_engine) -> None:
    e, _ = make_engine({}, {**NO_EXPLORE, "connections": {"the_shop": {"hosts": ["api.shop.example"], "headers": {"X-Key": "${K}"}}}})
    made = e.processes.lay_out("big", board(*BIG, name="Big orders"))
    assert "for 'Ask' (it is in your settings)" in made["brought"]["report"] and made["description"] == "Big orders"
    assert e.skills.get("big").source == "hand:n8n" and e.skills.get("big").by_hand and e.processes.by_hand("big")
    assert made["versions"][0]["reason"] == "brought over from n8n: 3 nodes: 2 ready, 1 to connect"


def test_steps_and_workflows_are_laid_out_over_http(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    api = Api(e)

    def post(path: str, body: Any) -> Any:
        got = api.dispatch("POST", f"/v1/processes{path}", json.dumps(body).encode(), {})
        return got.status, got.body
    flow = board(*BIG[:2])
    status, seen = post("/check", {"plan": flow})
    assert status == 200 and seen["ok"] and seen["brought"]["count"] == {"ready": 2} and [s["id"] for s in seen["plan"]["steps"]] == ["go", "keep"]
    assert e.processes.list() == [] and "plan" not in seen["brought"] and [o["id"] for o in seen["graph"]["ops"]] == ["go", "keep"]
    status, seen = post("/check", {"plan": {"steps": [{"id": "a", "kind": "tool", "tool": "no_such"}]}})
    assert status == 200 and not seen["ok"] and "no_such" in seen["problems"][0] and "brought" not in seen
    status, made = post("", {"name": "big", "plan": flow, "description": "Orders"})
    assert status == 201 and made["active"] == 1 and made["description"] == "Orders" and made["brought"]["count"] == {"ready": 2}
    assert post("", {"name": "big", "plan": flow})[0] == 409 and post("", {"name": "x", "plan": "text"})[0] == 400
    status, told_ = post("", {"name": "x", "plan": {"steps": [{"id": "a", "kind": "code", "code": "no.such"}]}})
    assert status == 400 and "no.such" in told_["error"] and e.processes.get("x") is None
    status, out = post("/big/run", {"inputs": {"rows": ORDERS}})  # (no words are needed)
    assert status == 200 and [r["id"] for r in out["result"]["output"]] == [1, 2]
    status, version = post("/big/propose", {"plan": {"steps": [{"id": "start", "kind": "code", "code": "start"}]}})
    assert status == 200 and (version["version"], version["status"]) == (2, "shadow") and "brought" not in version
    assert post("/big/propose", {"plan": flow, "shadow": False})[1]["status"] == "draft"
    assert post("/none/propose", {"plan": flow})[0] == 404 and post("/none/run", {})[0] == 404


def test_the_document_names_every_kind_of_node_that_is_brought_over() -> None:
    text = (Path(__file__).parent.parent / "docs" / "N8N.md").read_text(encoding="utf-8")
    assert not [k for k in MAKERS if f"`{k}`" not in text and k != "codeNode"]
