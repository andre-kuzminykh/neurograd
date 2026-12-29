"""What the everyday nodes of n8n become: conditions, fields, lists, programs, files, texts, waiting, answers."""
from __future__ import annotations

import json
import re
from typing import Any

from .. import script
from . import texts
from .canvas import LOOP, Node, loop_outputs
from .lay import CannotBe, Laying, calls_itself, maker, part_called
from .texts import as_code, condition, field, group, is_counted, names, text


# -- where a process begins --------------------------------------------------------------------------------------------------
@maker("manualTrigger", "executeWorkflowTrigger", "errorTrigger", "scheduleTrigger", "cron", "interval", "webhook", "formTrigger",
       "chatTrigger", "manualChatTrigger", "start", "workflowTrigger", "n8nTrigger", "evaluationTrigger", "localFileTrigger",
       "emailReadImap", "rssFeedReadTrigger", "mcpTrigger", "sseTrigger")
def begin(n: Node, b: Laying) -> None:
    """A trigger is a place where the process may begin (``start``); what is to begin it is kept beside it."""
    how = _HOW.get(n.type, lambda n: {"kind": "hand"})(n)
    shown = how.pop("sample", None)
    pinned = [r for r in b.book.board.pinned.get(n.name) or [] if isinstance(r, dict)]
    sample = pinned if len(pinned) > 1 else pinned[0] if pinned else shown
    b.step(n, "code", code="start", args={**({"zone": b.book.zone} if b.book.zone else {}), **({"sample": sample} if sample else {})},
           meta={"trigger": how})
    if n.off:
        b.say(n, "it is switched off there: here the process can still be begun by hand from it")
    if how["kind"] not in ("hand", "call", "failure"):
        b.say(n, "started by hand for now, with the data that would come: starting by itself is on the way (NG-1602)")


def _schedule(n: Node) -> dict[str, Any]:
    if n.type == "interval":
        return {"kind": "schedule", "every": [{"unit": n.has.get("unit") or "seconds", "each": n.has.get("interval") or 1}]}
    old = group(n.has.get("triggerTimes"), "item")
    if n.type == "cron" and old:
        return {"kind": "schedule", "every": [text(i) for i in old]}
    out = []
    for i in group(n.has.get("rule"), "interval") or [{}]:
        unit = str(i.get("field") or "days")
        if unit == "cronExpression":
            out.append({"cron": str(i.get("expression") or "").removeprefix("=")})
            continue
        each = {"seconds": "secondsInterval", "minutes": "minutesInterval", "hours": "hoursInterval", "days": "daysInterval",
                "weeks": "weeksInterval", "months": "monthsInterval"}.get(unit, "")
        usual = {"seconds": 30, "minutes": 5}.get(unit, 1)
        made: dict[str, Any] = {"unit": unit, "each": i.get(each) or usual}
        if unit in ("days", "weeks", "months"):
            made["at"] = f"{int(_number(i.get('triggerAtHour'), 0)):02}:{int(_number(i.get('triggerAtMinute'), 0)):02}"
        elif unit == "hours":
            made["minute"] = int(_number(i.get("triggerAtMinute"), 0))
        if unit == "weeks":
            made["days"] = i.get("triggerAtDay") if isinstance(i.get("triggerAtDay"), list) else [0]
        if unit == "months":
            made["day"] = int(_number(i.get("triggerAtDayOfMonth"), 1))
        out.append(made)
    return {"kind": "schedule", "every": out}


def _web(n: Node) -> dict[str, Any]:
    has, options = n.has, n.has.get("options") or {}
    answer = {"onReceived": "at once", "lastNode": "at the end", "responseNode": "by a step", "streaming": "by a step"}
    return {"kind": "web", "path": str(has.get("path") or ""), "method": has.get("httpMethod") or "GET",
            "answer": answer.get(str(has.get("responseMode") or "onReceived"), "at once"),
            **({"sign": has["authentication"]} if has.get("authentication") not in (None, "none") else {}),
            **({"raw": True} if options.get("rawBody") else {})}


FORM = {"text": "text", "textarea": "long text", "number": "number", "email": "email", "password": "password", "date": "date",
        "dropdown": "choice", "checkbox": "choices", "radio": "choice", "file": "file", "html": "words", "hiddenField": "hidden"}


def form_fields(value: Any) -> list[dict[str, Any]]:
    """The fields of a form that a person fills in."""
    out = []
    for f in group(value, "values"):
        choices = [str(o.get("option") or "") for o in group(f.get("fieldOptions"), "values")]
        label = text(f.get("fieldLabel") or f.get("fieldName") or f.get("elementName") or "")
        out.append({"name": text(f.get("fieldName") or "") or label, "label": label, "kind": FORM.get(str(f.get("fieldType") or "text"), "text"),
                    **({"needed": True} if f.get("requiredField") else {}), **({"choices": choices} if choices else {}),
                    **({"many": True} if f.get("multiselect") else {}), **({"hint": text(f["placeholder"])} if f.get("placeholder") else {}),
                    **({"words": text(f["html"])} if f.get("html") else {})})
    return out


def _form(n: Node) -> dict[str, Any]:
    has, options = n.has, n.has.get("options") or {}
    return {"kind": "form", "title": text(has.get("formTitle") or ""), "about": text(has.get("formDescription") or ""),
            "path": str(options.get("path") or has.get("path") or ""), "fields": form_fields(has.get("formFields")),
            "answer": "at the end" if has.get("responseMode") == "lastNode" else "at once"}


def _call(n: Node) -> dict[str, Any]:
    fields = [{"name": str(f.get("name") or ""), "type": texts.TYPES.get(str(f.get("type") or ""), "")}
              for f in group(n.has.get("workflowInputs"), "values")]
    sample = None
    try:
        sample = json.loads(str(n.has.get("jsonExample") or "null").removeprefix("="))
    except ValueError:
        pass
    return {"kind": "call", **({"fields": fields} if fields else {}), **({"sample": sample} if isinstance(sample, dict) else {})}


_HOW: dict[str, Any] = {
    "scheduleTrigger": _schedule, "cron": _schedule, "interval": _schedule, "webhook": _web, "formTrigger": _form,
    "executeWorkflowTrigger": _call, "errorTrigger": lambda n: {"kind": "failure"},
    "chatTrigger": lambda n: {"kind": "chat", **({"open": True} if n.has.get("public") else {}),
                              **({"hello": text(n.has["initialMessages"])} if n.has.get("initialMessages") else {})},
    "manualChatTrigger": lambda n: {"kind": "chat"},
    "emailReadImap": lambda n: {"kind": "mail", "box": n.has.get("mailbox") or "INBOX"},
    "rssFeedReadTrigger": lambda n: {"kind": "feed", "url": text(n.has.get("feedUrl") or "")},
    "localFileTrigger": lambda n: {"kind": "files", "path": text(n.has.get("path") or "")},
    "mcpTrigger": lambda n: {"kind": "tool", "path": str(n.has.get("path") or "")},
}


# -- rows as they are -----------------------------------------------------------------------------------------------------------
@maker("noOp", "executionData", "debugHelper")
def same(n: Node, b: Laying) -> None:
    b.rows(n, "rows.same")
    if n.type != "noOp":
        b.say(n, "it only leaves marks in the history of runs there, and lets the rows go on")


@maker("set")
def set_(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    args: dict[str, Any] = {}
    if n.version < 3:
        kinds = {"string": "text", "number": "number", "boolean": "yesno"}
        args["fields"] = [{"name": field(f.get("name")), "value": text(f.get("value")), "type": kinds.get(kind, "")}
                          for kind in ("boolean", "number", "string") for f in group(has.get("values"), kind)]
        args["keep"] = "none" if has.get("keepOnlySet") else "all"
    else:
        if n.version >= 3.3:
            keep = (has.get("include") or "all") if has.get("includeOtherFields", options.get("includeOtherFields")) else "none"
        else:
            keep = has.get("include") or "all"
        if keep == "selected":
            args["keep"] = names(has.get("includeFields")) or "none"
        elif keep == "except":
            args["keep"], args["drop"] = "all", names(has.get("excludeFields"))
        else:
            args["keep"] = str(keep)
        if has.get("mode") == "raw":
            args["json"] = text(has.get("jsonOutput") or "{}")
        else:
            args["fields"] = _assigned(n)
    if options.get("dotNotation") is False:
        args["paths"] = False
    if options.get("ignoreConversionErrors"):
        args["loose"] = True
    b.rows(n, "rows.set", args)


def _assigned(n: Node) -> list[dict[str, Any]]:
    out = []
    for f in group(n.has.get("assignments"), "assignments"):
        out.append({"name": field(f.get("name")), "value": text(f.get("value")), "type": texts.TYPES.get(str(f.get("type") or ""), "")})
    for f in group(n.has.get("fields"), "values"):
        kind = str(f.get("type") or "stringValue")
        out.append({"name": field(f.get("name")), "value": text(f.get(kind)), "type": texts.TYPES.get(kind, "")})
    return [{k: v for k, v in f.items() if k != "type" or v} for f in out]


# -- which way ---------------------------------------------------------------------------------------------------------------------
def _condition(n: Node, value: Any, any_: bool = False) -> Any:
    """A condition of a node, whichever version wrote it."""
    try:
        made = condition(value) if isinstance(value, dict) and isinstance(value.get("conditions"), list) else texts.old_condition(value, any_)
    except ValueError as exc:
        raise CannotBe(str(exc)) from None
    return made


@maker("if")
def if_(n: Node, b: Laying) -> None:
    any_ = n.has.get("combineOperation") == "any" or (n.has.get("conditions") or {}).get("combineOperation") == "any"
    b.rows(n, "rows.split", {"exits": [{"name": "yes", "where": _condition(n, n.has.get("conditions"), any_)}], "else": "no"})
    b.leaves(n, ["yes", "no"])


@maker("filter")
def filter_(n: Node, b: Laying) -> None:
    b.rows(n, "rows.keep", {"where": _condition(n, n.has.get("conditions"), n.has.get("combineConditions") == "OR")})


@maker("switch")
def switch(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    if has.get("mode") == "expression":
        amount = int(_number(has.get("numberOutputs") or has.get("outputsAmount"), 4))
        exits = [str(i) for i in range(amount)]
        b.rows(n, "rows.split", {"exits": exits, "by": text(has.get("output"))})
        b.leaves(n, exits)
        return
    if n.version < 3:
        _old_switch(n, b)
        return
    rules = group(has.get("rules"), "values")
    if not rules:
        raise CannotBe("it does not say by what it sorts the rows")
    exits, given = [], []
    for i, r in enumerate(rules):
        name = _unlike(str(r.get("outputKey") or "").removeprefix("=").strip() if r.get("renameOutput") or r.get("outputKey") else "", exits, i)
        exits.append(name)
        given.append({"name": name, "where": _condition(n, r.get("conditions"))})
    args: dict[str, Any] = {"exits": given}
    rest = options.get("fallbackOutput", "none")
    if rest == "extra":
        exits.append(_unlike(str(options.get("renameFallbackOutput") or "other"), exits, len(exits)))
        args["else"] = exits[-1]
    elif isinstance(rest, int) and 0 <= rest < len(exits):
        args["else"] = exits[rest]
    if options.get("allMatchingOutputs"):
        args["every"] = True
    b.rows(n, "rows.split", args)
    b.leaves(n, exits)


def _old_switch(n: Node, b: Laying) -> None:
    """``{"rules": {"rules": [{"operation", "value2", "output"}]}, "value1": …}``: the outputs are numbers."""
    has = n.has
    kind = {"string": "string", "number": "number", "dateTime": "dateTime", "boolean": "boolean"}.get(str(has.get("dataType") or "number"), "string")
    usual = {"string": "equal", "number": "smaller", "dateTime": "after", "boolean": "equal"}[kind]
    rules, args = group(has.get("rules"), "rules"), {"exits": []}
    if not rules:
        raise CannotBe("it does not say by what it sorts the rows")
    keys = [str(r.get("outputKey") or "") for r in rules]
    amount = 4
    names_: list[str] = []
    for i in range(amount):
        names_.append(_unlike(keys[i] if i < len(keys) and "output" not in rules[i] else "", names_, i))
    asked: dict[int, list[Any]] = {}
    for i, r in enumerate(rules):
        what = str(r.get("operation") or usual)
        out = int(_number(r.get("output"), i if n.version >= 2 else 0))
        asked.setdefault(out, []).append(texts.one(kind, what, has.get("value1"), r.get("value2")))
    for out, questions in sorted(asked.items()):
        if out >= len(names_):
            raise CannotBe(f"a rule sends to the output {out}, which it does not have")
        args["exits"].append({"name": names_[out], "where": questions[0] if len(questions) == 1 else {"any": questions}})
    rest = has.get("fallbackOutput", -1)
    if isinstance(rest, int) and 0 <= rest < amount:
        args["else"] = names_[rest]
    b.rows(n, "rows.split", args)
    b.leaves(n, names_)


def _unlike(name: str, had: list[str], i: int) -> str:
    """The name of an exit, unlike the ones there are."""
    name = name if name else str(i)
    return name if name not in had else next(m for k in range(2, 99) if (m := f"{name} {k}") not in had)


@maker(LOOP)
def first_part(n: Node, b: Laying) -> None:
    """A loop to which nothing leads back: there only its first part is ever worked on."""
    size = int(_number(n.has.get("batchSize"), 1 if n.version >= 3 else 10))
    b.rows(n, "rows.split", {"exits": [{"name": "loop", "where": f"= $itemIndex < {size}"}, {"name": "done", "where": "= false"}]})
    loop, done = loop_outputs(n)
    last = b.mine[n.name][-1]["id"]
    b.exits[n.name, loop] = f"{last}.loop"
    if done is not None:
        b.exits[n.name, done] = f"{last}.done"
    b.say(n, f"nothing leads back to this loop, so there it works on its first {size} and never goes on from \"done\"; here it does the same")


@maker("merge")
def merge(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    mode = str(has.get("mode") or "append")
    amount = max(int(_number(has.get("numberInputs"), 2)), 2, *(l.into + 1 for l in b.board.into(n.name)))
    if n.version < 2:
        return _old_merge(n, b, mode)
    if mode == "chooseBranch":
        taken = int(_number(has.get("useDataOfInput"), 1)) - 1
        if has.get("output") == "empty":
            b.rows(n, "rows.set", {"keep": "none"})
            b.mine[n.name][-1]["once"] = True
        else:
            b.rows(n, "rows.same", {"rows": b.input(n, taken)})
        return
    inputs = [r for i in range(amount) if (r := b.input(n, i, f"input {i + 1}"))]
    if len(inputs) == 1:
        b.rows(n, "rows.same")
        b.say(n, "only one of its inputs is connected: it lets the rows go on")
        return
    if mode == "append":
        b.rows(n, "rows.merge", {"inputs": inputs}, after=[])
        return
    if mode == "combineBySql":
        b.rows(n, "rows.merge", {"inputs": inputs, "how": "sql", "query": text(has.get("query") or "SELECT * FROM input1")}, after=[])
        return
    by = str(has.get("combineBy") or {"mergeByPosition": "combineByPosition", "multiplex": "combineAll"}.get(
        str(has.get("combinationMode") or ""), "combineByFields"))
    args: dict[str, Any] = {"inputs": inputs, **_clash(options)}
    if by == "combineByPosition":
        args.update({"how": "place"}, **({"keep": "all"} if options.get("includeUnpaired") else {}))
    elif by == "combineAll":
        args["how"] = "all"
    else:
        join = str(has.get("joinMode") or "keepMatches")
        args.update({"how": "key", "on": _pairs(n), "keep": {"keepMatches": "both", "keepNonMatches": "rest", "keepEverything": "all",
                                                             "enrichInput1": "first", "enrichInput2": "second"}.get(join, "both")})
        given = has.get("outputDataFrom")
        if given in ("input1", "input2"):
            args["give"] = "first" if given == "input1" else "second"
        if join == "keepNonMatches" and given in ("input1", "input2"):
            b.say(n, "of the rows that match nothing it gives the ones of one input")
        if options.get("multipleMatches") == "first":
            args["matches"] = "first"
        if options.get("fuzzyCompare"):
            args["loose"] = True
        if join == "enrichInput2" and "clash" not in args:
            args["clash"] = "first"
    b.rows(n, "rows.merge", args, after=[])


def _pairs(n: Node) -> list[Any]:
    pairs = [[field(p.get("field1")), field(p.get("field2"))] for p in group(n.has.get("mergeByFields"), "values")]
    if not pairs:
        said = n.has.get("fieldsToMatchString") or n.has.get("fieldsToMatch")
        if isinstance(said, str) and said.strip().startswith("["):  # a list written as a text
            try:
                said = json.loads(said)
            except ValueError:
                pass
        pairs = [[f, f] for f in names(said)]
    if not pairs:
        raise CannotBe("it does not say by which fields the rows are joined")
    return [p[0] if p[0] == p[1] else p for p in pairs]


def _clash(options: dict[str, Any]) -> dict[str, Any]:
    """What a joined row has where both have a field."""
    said = (options.get("clashHandling") or {}).get("values") or {}
    out: dict[str, Any] = {}
    clash = str(said.get("resolveClash") or "")
    if clash == "addSuffix":
        out["clash"] = "both"
    elif clash == "preferInput1":
        out["clash"] = "first"
    if said.get("mergeMode") == "shallowMerge":
        out["deep"] = False
    if said.get("overrideEmpty"):
        out["fill"] = True
    return out


def _old_merge(n: Node, b: Laying, mode: str) -> None:
    has = n.has
    one, two = b.input(n, 0), b.input(n, 1)
    if mode in ("passThrough", "wait") or not (one and two):
        b.rows(n, "rows.same", {"rows": two if has.get("output") == "input2" else one} if mode == "passThrough" else {})
        return
    if mode == "append":
        b.rows(n, "rows.merge", {"inputs": [one, two]}, after=[])
        return
    how = {"mergeByIndex": "place", "multiplex": "all"}.get(mode, "key")
    args: dict[str, Any] = {"inputs": [one, two], "how": how}
    if how == "key":
        args["on"] = [[field(has.get("propertyName1")), field(has.get("propertyName2"))]]
        if not all(args["on"][0]):
            raise CannotBe("it does not say by which fields the rows are joined")
        args.update({"keepKeyMatches": {"keep": "both", "give": "first"}, "removeKeyMatches": {"keep": "rest", "give": "first"}}.get(mode, {"keep": "first"}))
    elif has.get("join") == "outer":
        args["keep"] = "all"
    b.rows(n, "rows.merge", args, after=[])


@maker("compareDatasets")
def compare(n: Node, b: Laying) -> None:
    options = n.has.get("options") or {}
    args = {"inputs": [b.input(n, 0), b.input(n, 1)], "on": _pairs(n), "without": names(options.get("skipFields")),
            "loose": bool(n.has.get("fuzzyCompare")), "matches": "first" if options.get("multipleMatches", "first") == "first" else ""}
    if not all(args["inputs"]):
        raise CannotBe("two lists are compared, and only one leads to it")
    b.rows(n, "rows.compare", args, after=[])
    b.leaves(n, ["first", "same", "different", "second"])


# -- lists -------------------------------------------------------------------------------------------------------------------------------
@maker("aggregate")
def aggregate(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    if has.get("aggregate") == "aggregateAllItemData":
        args: dict[str, Any] = {"into": field(has.get("destinationFieldName") or "data")}
        if has.get("include") == "specifiedFields":
            args["fields"] = names(has.get("fieldsToInclude"))
        elif has.get("include") == "allFieldsExcept":
            args["without"] = names(has.get("fieldsToExclude"))
    else:
        found = group(has.get("fieldsToAggregate"), "fieldToAggregate")
        wanted = {(field(f.get("outputFieldName")) if f.get("renameField") else "") or name.split(".")[-1]: name
                  for f in found if (name := field(f.get("fieldToAggregate")))}
        if not wanted:
            raise CannotBe("it does not say which fields are put together")
        args = {"fields": wanted, "flat": bool(options.get("mergeLists")), "missing": bool(options.get("keepMissing"))}
    b.rows(n, "rows.gather", args, when="$input")


@maker("splitOut")
def split_out(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    fields = has.get("fieldToSplitOut")
    if not fields:
        raise CannotBe("it does not say which field is a list")
    if isinstance(fields, str) and "$binary" in fields:
        raise CannotBe("it makes a row of every file of a row")
    include = has.get("include") or options.get("include") or "noOtherFields"
    keep = {"allOtherFields": "all", "selectedOtherFields": names(has.get("fieldsToInclude"))}.get(str(include), "none")
    b.rows(n, "rows.spread", {"field": text(fields) if is_counted(fields) else names(fields), "as": names(options.get("destinationFieldName")),
                              "keep": keep})


@maker("sort")
def sort(n: Node, b: Laying) -> None:
    kind = n.has.get("type") or "simple"
    if kind == "random":
        b.rows(n, "rows.sort", {"shuffle": True})
    elif kind == "code":
        _program(n, b, "return $input.all().sort((a, b) => {\n" + str(n.has.get("code") or "") + "\n});")
    else:
        by = [("-" if f.get("order") == "descending" else "") + field(f.get("fieldName")) for f in group(n.has.get("sortFieldsUi"), "sortField")]
        if not by:
            raise CannotBe("it does not say by which field the rows are put in order")
        b.rows(n, "rows.sort", {"by": by})


@maker("limit")
def limit(n: Node, b: Laying) -> None:
    b.rows(n, "rows.limit", {"most": text(n.has.get("maxItems", 1)), "from": "end" if n.has.get("keep") == "lastItems" else ""})


@maker("removeDuplicates")
def unique(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    what = str(has.get("operation") or "removeDuplicateInputItems")
    if n.version >= 2 and what != "removeDuplicateInputItems":
        return _seen(n, b, what, options)
    compare_ = has.get("compare") or "allFields"
    b.rows(n, "rows.unique", {"by": names(has.get("fieldsToCompare")) if compare_ == "selectedFields" else [],
                              "without": names(has.get("fieldsToExclude")) if compare_ == "allFieldsExcept" else []})


def _seen(n: Node, b: Laying, what: str, options: dict[str, Any]) -> None:
    has = n.has
    shared = {"name": "workflow"} if options.get("scope") == "workflow" else {}  # one memory for all such nodes, or its own
    if what == "clearDeduplicationHistory":
        b.rows(n, "rows.new", {"forget": True, **shared})
        return
    logic = str(has.get("logic") or "removeItemsWithAlreadySeenKeyValues")
    if logic == "removeItemsWithAlreadySeenKeyValues":
        args = {"by": text(has.get("dedupeValue") or "={{ $json.id }}"), "most": int(_number(options.get("historySize"), 10000))}
    elif logic == "removeItemsUpToStoredIncrementalKey":
        args = {"by": text(has.get("incrementalDedupeValue")), "after": "number"}
    else:
        args = {"by": text(has.get("dedupeValue") or has.get("dateDedupeValue")), "after": "date"}
    b.rows(n, "rows.new", {**args, **shared})


@maker("summarize")
def summarize(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    how = {"append": ("list", "appended_"), "average": ("average", "average_"), "concatenate": ("join", "concatenated_"),
           "count": ("count", "count_"), "countUnique": ("different", "unique_count_"), "max": ("most", "max_"), "min": ("least", "min_"),
           "sum": ("sum", "sum_")}
    count = []
    for c in group(has.get("fieldsToSummarize"), "values"):
        what, name = str(c.get("aggregation") or "count"), field(c.get("field"))
        if what not in how:
            raise CannotBe(f"it counts by {what!r}, which is not known here")
        made: dict[str, Any] = {"how": how[what][0], "field": name, "as": how[what][1] + name.replace(".", "_")}
        if what == "concatenate":
            by = c.get("separateBy", ",\n")
            made["sep"] = c.get("customSeparator") or "" if by == "other" else by
        if c.get("includeEmpty"):
            made["empty"] = True
        count.append(made)
    by = names(has.get("fieldsToSplitBy"))
    if by and options.get("outputFormat") == "singleItem":
        raise CannotBe("it gives all its groups in one record, one inside another")
    b.rows(n, "rows.group", {"by": by, "count": count}, when="$input")


@maker("renameKeys")
def rename(n: Node, b: Laying) -> None:
    if (n.has.get("additionalOptions") or {}).get("regexReplacement"):
        raise CannotBe("it renames fields by a pattern")
    b.rows(n, "rows.rename", {"names": {field(k.get("currentKey")): field(k.get("newKey")) for k in group(n.has.get("keys"), "key")}})


@maker("itemLists")
def item_lists(n: Node, b: Laying) -> None:
    """One node of old for what is several now."""
    what = str(n.has.get("operation") or "splitOutItems")
    has = dict(n.has)
    if what in ("concatenateItems", "aggregateItems"):
        has["fieldsToAggregate"] = has.get("fieldsToAggregate") or {}
        aggregate(Node(n.name, "aggregate", 1, has, n.at, n.off, n.note, n.sign, n.settings), b)
    elif what in ("splitOutItems", "limit", "sort", "removeDuplicates", "summarize"):
        if what == "splitOutItems":
            has["fieldToSplitOut"] = has.get("fieldToSplitOut") or ""
        {"splitOutItems": split_out, "limit": limit, "sort": sort, "removeDuplicates": unique, "summarize": summarize}[what](
            Node(n.name, what, 1, has, n.at, n.off, n.note, n.sign, n.settings), b)
    else:
        raise CannotBe(f"its operation {what!r} is not known here")


# -- programs --------------------------------------------------------------------------------------------------------------------------------
# what a program here does not reach, by what it is called there
_BEYOND = ((r"\bhelpers\s*\.\s*(?:httpRequest|request)", "it sends requests itself: put a step http_request before it"),
           (r"(?<![\w.$])(?:fetch|axios)\s*[(.]", "it sends requests itself: put a step http_request before it"),
           (r"\$env\b", "it reads the environment, which a program here never does: give it the value from a step before it"),
           (r"(?<![\w.$])require\s*\(\s*['\"](?!crypto|buffer|url|util)[^'\"]+", "it loads a module, and a program here has none"))


@maker("code", "function", "functionItem", "codeNode")
def code(n: Node, b: Laying) -> None:
    language = str(n.has.get("language") or "javaScript")
    if language != "javaScript":
        raise CannotBe("its program is in Python; a program here is in the everyday part of JavaScript")
    program = str(n.has.get("jsCode") or n.has.get("functionCode") or "")
    _program(n, b, program, each=n.type == "functionItem" or n.has.get("mode") == "runOnceForEachItem")


def readable(program: str) -> frozenset[str]:
    """The names that a program reads and does not make itself; ``CannotBe`` when it cannot be run here."""
    if not program.strip():
        raise CannotBe("its program is empty")
    try:
        names_, _steps = script.reads(program, "program")
    except script.ScriptError as exc:
        raise CannotBe(f"its program cannot be read here: {exc}") from None
    bare = re.sub(r"//[^\n]*|/\*.*?\*/", "", program, flags=re.S)
    for pattern, why in _BEYOND:
        if re.search(pattern, bare):
            raise CannotBe(why)
    return names_


def _program(n: Node, b: Laying, program: str, each: bool = False) -> None:
    readable(program)
    b.step(n, "code", code="script", args={"program": program, **({"each": True} if each else {})}, when="$input")


# -- texts -------------------------------------------------------------------------------------------------------------------------------------
@maker("html", "htmlExtract")
def html(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    what = str(has.get("operation") or ("extractHtmlContent" if n.type == "htmlExtract" else "generateHtmlTemplate"))
    if what == "convertToHtmlTable":
        b.rows(n, "convert", {"how": "records to html"}, when="$input")
        return
    if what == "generateHtmlTemplate":
        b.rows(n, "rows.set", {"fields": [{"name": "html", "value": text(_as_text(has.get("html")))}], "keep": "none"})
        return
    take = []
    for v in group(has.get("extractionValues"), "values"):
        kind = str(v.get("returnValue") or "text")
        take.append({"name": field(v.get("key")), "select": text(v.get("cssSelector") or ""),
                     "what": text(v.get("attribute") or "") if kind == "attribute" else kind, **({"all": True} if v.get("returnArray") else {}),
                     **({"without": text(v["skipSelectors"])} if v.get("skipSelectors") else {}),
                     **({"tidy": False} if options.get("cleanUpText") is False else {})})
    if not take:
        raise CannotBe("it does not say what it takes from the page")
    b.rows(n, "html.pick", {"from": field(has.get("dataPropertyName") or "data"), "take": take, "keep": "none"})


def _as_text(value: Any) -> Any:
    """A text in which formulas are counted whether it begins with "=" or not (the template of a page)."""
    return value if not isinstance(value, str) or value.startswith("=") or "{{" not in value else "=" + value


@maker("markdown")
def markdown(n: Node, b: Laying) -> None:
    has = n.has
    back = has.get("mode") == "markdownToHtml"
    b.rows(n, "convert", {"how": "markdown to html" if back else "html to markdown", "text": text(has.get("markdown" if back else "html") or ""),
                          "into": field(has.get("destinationKey") or "data"), "without": names((has.get("options") or {}).get("ignore"))})


@maker("xml")
def xml(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    name = field(has.get("dataPropertyName") or "data")
    if has.get("mode") == "jsonToxml":
        b.rows(n, "convert", {"how": "records to xml", "into": name, "keep": "none"})
        return
    merged = options.get("mergeAttrs", True)
    b.rows(n, "convert", {"how": "xml to records", "from": name, "keep": "none", "lists": bool(options.get("explicitArray")),
                          "attributes": "" if merged else str(options.get("attrkey") or "$")})


@maker("crypto")
def crypto(n: Node, b: Laying) -> None:
    has = n.has
    what, into = str(has.get("action") or "hash"), field(has.get("dataPropertyName") or "data")
    kind = str(has.get("type") or ("MD5" if n.version < 2 else "SHA256")).lower().replace("sha3-", "sha3-")
    digest = f".digest({json.dumps(str(has.get('encoding') or 'hex').lower())})"
    if what == "generate":
        size, form = as_code(has.get("stringLength", 32)), str(has.get("encodingType") or "uuid")
        made = "crypto.randomUUID()" if form == "uuid" else f"crypto.randomBytes({size}).toString({json.dumps(form)}).slice(0, {size})"
    elif what in ("hash", "hmac"):
        if has.get("binaryData"):
            value = f"Buffer.from($binary[{as_code(has.get('binaryPropertyName') or 'data')}].data, 'base64')"
        else:
            value = f"String({as_code(has.get('value') or '')} ?? '')"
        if what == "hmac" and not has.get("secret"):
            raise CannotBe("it signs with a secret of a credential, and a formula here reads no secrets")
        begin_ = f"crypto.createHash({json.dumps(kind)})" if what == "hash" else f"crypto.createHmac({json.dumps(kind)}, String({as_code(has.get('secret'))}))"
        made = f"{begin_}.update({value}){digest}"
    else:
        raise CannotBe(f"it can {what!r}, which there is no step for")
    b.rows(n, "rows.set", {"fields": [{"name": into, "value": texts.formula(made)}]})


@maker("dateTime")
def date_time(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    if n.version < 2:
        return _old_date(n, b)
    what = str(has.get("operation") or "getCurrentDate")
    zone = as_code(options["timezone"]) if options.get("timezone") else ""

    def date(key: str) -> str:
        made = as_code(has.get(key))
        return f"({made}).toDateTime()" + (f".setZone({zone})" if zone else "")
    unit = json.dumps(str(has.get("timeUnit") or "days"))
    if what == "getCurrentDate":
        usual = "currentDate"
        made = ("$now" + (f".setZone({zone})" if zone else "")) + ("" if has.get("includeTime", True) else ".startOf('day')") + ".toISO()"
    elif what in ("addToDate", "subtractFromDate"):
        usual = "newDate"
        made = f"{date('magnitude')}.{'plus' if what == 'addToDate' else 'minus'}({{[{unit}]: Number({as_code(has.get('duration', 0))})}}).toISO()"
    elif what == "formatDate":
        usual, form = "formattedDate", str(has.get("format") or "MM/dd/yyyy")
        made = f"{date('date')}.toFormat({as_code(has.get('customFormat')) if form == 'custom' else json.dumps(form)})"
    elif what == "extractDate":
        usual, part = "datePart", str(has.get("part") or "month")
        made = f"{date('date')}.{'weekNumber' if part == 'week' else part}"
    elif what == "roundDate":
        usual, down = "roundedDate", (has.get("mode") or "roundDown") == "roundDown"
        to = json.dumps(str(has.get("toNearest") or "month"))
        made = f"{date('date')}.startOf({to})" + ("" if down else f".plus({{[{to}]: 1}})") + ".toISO()"
    elif what == "getTimeBetweenDates":
        usual, units = "timeDifference", has.get("units") or ["day"]
        made = f"{date('endDate')}.diff({date('startDate')}, {json.dumps(units)}).toObject()"
    else:
        raise CannotBe(f"its operation {what!r} is not known here")
    keep = "all" if options.get("includeInputFields") else "none"
    b.rows(n, "rows.set", {"fields": [{"name": field(has.get("outputFieldName") or usual), "value": texts.formula(made)}], "keep": keep})


def _old_date(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    into, value = field(has.get("dataPropertyName") or "data"), as_code(has.get("value") or "")
    if has.get("action") == "calculate":
        way = "minus" if has.get("operation") == "subtract" else "plus"
        made = f"({value}).toDateTime().{way}({{[{json.dumps(str(has.get('timeUnit') or 'days'))}]: Number({as_code(has.get('duration', 0))})}}).toISO()"
    else:
        form = str(has.get("toFormat") or "MM/DD/YYYY")
        form = {"X": "X", "x": "x"}.get(form) or re.sub(r"D+|Y+", lambda m: m.group().lower() if m.group()[0] == "D" else m.group().lower(), form)
        made = f"({value}).toDateTime().toFormat({json.dumps(form)})"
    if options.get("fromFormat"):
        b.say(n, "it reads the date in a form of its own there; here the usual forms are read")
    b.rows(n, "rows.set", {"fields": [{"name": into, "value": texts.formula(made)}]})


# -- files ---------------------------------------------------------------------------------------------------------------------------------------
def _keep_source(options: dict[str, Any]) -> str:
    return "all" if options.get("keepSource") in ("json", "both") else "none"


@maker("extractFromFile", "spreadsheetFile", "readPDF")
def from_file(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    what = str(has.get("operation") or {"extractFromFile": "csv", "spreadsheetFile": "fromFile", "readPDF": "pdf"}[n.type])
    if n.type == "spreadsheetFile" and what == "toFile":
        return to_file(n, b)
    file = field(has.get("binaryPropertyName") or "data")
    into = field(has.get("destinationKey") or "data")
    keep = _keep_source(options)
    if what in ("csv", "xlsx", "xls", "ods", "fromFile", "html", "rtf"):
        if what in ("xls", "ods", "rtf", "html"):
            raise CannotBe(f"it reads a table from a file .{what}, and here a table is read from .csv and .xlsx")
        if options.get("range"):
            raise CannotBe("it reads one part of a sheet (range)")
        b.rows(n, "file.read", {"file": file, "as": "table", "header": False if options.get("headerRow") is False else "",
                                "sheet": text(options.get("sheetName") or ""), "delimiter": options.get("delimiter") or "",
                                "encoding": options.get("encoding") or "", "skip": max(0, int(_number(options.get("fromLine"), 1)) - 1)
                                if options.get("fromLine") else ""}, when="$input")
    elif what == "pdf":
        if options.get("password"):
            raise CannotBe("the file is opened with a password")
        b.rows(n, "file.read", {"file": file, "as": "text", "into": "text", "keep": keep})
        b.say(n, "the text of the document stands in \"text\" as there; how many pages it has and who made it are not given")
    elif what in ("text", "fromJson", "binaryToPropery", "xml", "fromIcs"):
        if what == "fromIcs":
            raise CannotBe("it reads a calendar file (.ics)")
        b.rows(n, "file.read", {"file": file, "as": {"fromJson": "json", "binaryToPropery": "base64"}.get(what, "text"), "into": into, "keep": keep,
                                "encoding": options.get("encoding") or ""})
        if what == "xml":
            b.rows(n, "convert", {"how": "xml to records", "from": into, "into": into})
    else:
        raise CannotBe(f"its operation {what!r} is not known here")


@maker("convertToFile")
def to_file(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    what = str(has.get("operation") or "csv")
    if what == "toFile":
        what = str(has.get("fileFormat") or "csv")
    args: dict[str, Any] = {"into": field(has.get("binaryPropertyName") or "data"), "name": text(options.get("fileName") or ""), "keep": "none"}
    if what in ("csv", "xlsx"):
        args.update({"as": what, "header": False if options.get("headerRow") is False else "", "delimiter": options.get("delimiter") or "",
                     "sheet": text(options.get("sheetName") or ""), "bom": bool(options.get("addBOM"))})
    elif what == "toJson":
        args.update({"as": "json", "each": has.get("mode") == "each"})
    elif what in ("toText", "toBinary"):
        source = has.get("sourceProperty")
        if not source:
            raise CannotBe("it does not say from which field the file is made")
        args.update({"as": "text" if what == "toText" else "base64", "from": field(source), "type": text(options.get("mimeType") or "")})
    elif what in ("html", "xls", "ods", "rtf"):
        raise CannotBe(f"it makes a table as a file .{what}, and here one is made as .csv or .xlsx")
    else:
        raise CannotBe(f"it makes a file by {what!r}, which there is no step for")
    b.rows(n, "file.make", args)


@maker("readWriteFile", "readBinaryFile", "readBinaryFiles", "writeBinaryFile")
def disk(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    what = str(has.get("operation") or ("write" if n.type == "writeBinaryFile" else "read"))
    if what == "write":
        where = _path(n, b, text(has.get("fileName") or ""))
        args: dict[str, Any] = {"path": where, "file": texts.formula(f"$binary[{as_code(has.get('dataPropertyName') or 'data')}]"),
                                **({"append": True} if options.get("append") else {})}
        b.tool(n, "fs_save", args)
    else:
        where = _path(n, b, text(has.get("fileSelector") or has.get("filePath") or ""))
        b.tool(n, "fs_open", {"path": where, "into": field(options.get("dataPropertyName") or has.get("dataPropertyName") or "data")})


def _path(n: Node, b: Laying, where: Any) -> Any:
    """Where a file lies: here in the folder of the project, under the same path."""
    if not isinstance(where, str) or not where.strip():
        raise CannotBe("it does not say where the file is")
    made = re.sub(r"^(?:~/|[A-Za-z]:[/\\]+|/+)", "", where.strip())
    if made != where.strip():
        b.say(n, f"there the file lies at {where[:80]}; here in the project's folder, at {made[:80]}")
    return made.replace("\\", "/") if re.match(r"[A-Za-z]:", where) else made


@maker("moveBinaryData")
def move_data(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    if (has.get("mode") or "binaryToJson") == "binaryToJson":
        whole = has.get("setAllData", True)
        if whole:
            b.rows(n, "file.read", {"file": field(has.get("sourceKey") or "data"), "as": "json"})
        else:
            b.rows(n, "file.read", {"file": field(has.get("sourceKey") or "data"), "as": "json" if options.get("jsonParse") else "text",
                                    "into": field(has.get("destinationKey") or "data"), "keep": "all"})
        return
    into = field(has.get("destinationKey") or "data")
    if has.get("convertAllData", True):
        b.rows(n, "file.make", {"as": "json", "each": True, "into": into, "name": text(options.get("fileName") or ""), "keep": "none"})
    else:
        b.rows(n, "file.make", {"as": "base64" if options.get("dataIsBase64") else "text", "from": field(has.get("sourceKey") or "data"),
                                "into": into, "name": text(options.get("fileName") or ""), "type": text(options.get("mimeType") or "")})


# -- time, ends, calls ------------------------------------------------------------------------------------------------------------------------------
@maker("wait")
def wait(n: Node, b: Laying) -> None:
    has = n.has
    how = str(has.get("resume") or "timeInterval")
    if how in ("webhook", "form"):
        raise CannotBe("it waits for an answer from outside, by an address of its own: such a wait is on the way (NG-1502)")
    if how == "specificTime":
        b.rows(n, "wait", {"seconds": texts.formula(f"Math.max(0, ({as_code(has.get('dateTime'))}).toDateTime().toMillis() - Date.now()) / 1000")})
        b.say(n, "a wait is an hour at most for now: a longer one stops the run with a message (NG-1502)")
        return
    amount, unit = has.get("amount", 1 if n.version < 1.1 else 5), str(has.get("unit") or ("hours" if n.version < 1.1 else "seconds"))
    size = {"seconds": 1, "minutes": 60, "hours": 3600, "days": 86400}.get(unit, 1)
    if isinstance(amount, (int, float)):
        if amount * size > 3600:
            raise CannotBe(f"it waits {amount:g} {unit}, and a step waits an hour at most for now: a longer wait is on the way (NG-1502)")
        b.rows(n, "wait", {"seconds": amount * size})
    else:
        b.rows(n, "wait", {"seconds": texts.formula(f"{as_code(amount)} * {size}") if size != 1 else text(amount)})


@maker("stopAndError")
def stop(n: Node, b: Laying) -> None:
    said = n.has.get("errorObject") if n.has.get("errorType") == "errorObject" else n.has.get("errorMessage")
    b.step(n, "code", code="fail", args={"message": text(said or "the process was stopped here")}, when="$input")


@maker("respondToWebhook")
def respond(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    kind = str(has.get("respondWith") or "firstIncomingItem")
    args: dict[str, Any] = {"status": text(options.get("responseCode") or 200),
                            "headers": {str(e.get("name") or ""): text(e.get("value")) for e in group(options.get("responseHeaders"), "entries")}}
    if kind in ("json", "text"):
        body = has.get("responseBody", '{"myField": "value"}' if kind == "json" else "")
        args.update({"as": kind, "body": text(json.dumps(body, ensure_ascii=False) if isinstance(body, (dict, list)) else body)})
    elif kind == "binary":
        name = has.get("inputFieldName") if has.get("responseDataSource") == "set" else ""
        args.update({"as": "file", "body": texts.formula(f"$binary[{as_code(name)}]" if name else "Object.values($binary)[0]")})
    elif kind == "redirect":
        args.update({"as": "redirect", "body": text(has.get("redirectURL") or "")})
    elif kind == "noData":
        args["as"] = "none"
    elif kind in ("firstIncomingItem", "allIncomingItems"):
        args["as"] = "first" if kind == "firstIncomingItem" else "all"
    else:
        raise CannotBe(f"it answers with {kind!r}, which there is no step for")
    b.step(n, "code", code="answer", args={k: v for k, v in args.items() if v not in ("", {}, None)}, when="$input")
    b.output = b.output or b.mine[n.name][-1]["id"]


@maker("form")
def form(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    if has.get("operation") != "completion":
        raise CannotBe("it shows one more page of a form and waits for it: such a wait is on the way (NG-1502)")
    kind = str(has.get("respondWith") or "text")
    if kind == "redirect":
        args: dict[str, Any] = {"as": "redirect", "body": text(has.get("redirectUrl") or "")}
    elif kind == "showText":
        args = {"as": "html", "body": text(_as_text(has.get("responseText") or ""))}
    elif kind == "returnBinary":
        args = {"as": "file", "body": texts.formula(f"$binary[{as_code(has.get('inputDataFieldName') or 'data')}]")}
    else:
        args = {"as": "text", "title": text(has.get("completionTitle") or options.get("formTitle") or ""), "body": text(has.get("completionMessage") or "")}
    b.step(n, "code", code="answer", args={k: v for k, v in args.items() if v not in ("", None)}, when="$input")
    b.output = b.output or b.mine[n.name][-1]["id"]


@maker("executeWorkflow")
def call(n: Node, b: Laying) -> None:
    has = n.has
    said = has.get("workflowId")
    value = said.get("value") if isinstance(said, dict) else said
    if not calls_itself(n):
        name = str(said.get("cachedResultName") or value or "") if isinstance(said, dict) else str(value or "")
        raise CannotBe("it runs another workflow" + (f" ({name[:60]})" if name else "") + ": bring that one over too, as a process, and name it here")
    graph = part_called(b)
    each = has.get("mode") == "each"
    given = has.get("workflowInputs") or {}
    fields = given.get("value") if isinstance(given, dict) else None
    if isinstance(fields, dict) and fields:
        gone = {str(f.get("id")) for f in given.get("schema") or [] if isinstance(f, dict) and f.get("removed")}
        b.rows(n, "rows.set", {"fields": [{"name": k, "value": text(v)} for k, v in fields.items() if k not in gone], "keep": "none"})
    b.step(n, "skill", graph=graph, foreach="$input" if each else "")
    if (has.get("options") or {}).get("waitForSubWorkflow") is False:
        b.say(n, "there it goes on without waiting for what it calls; here it waits")


def _number(value: Any, other: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return other
