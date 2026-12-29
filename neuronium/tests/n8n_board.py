"""Workflows of n8n written by hand for the tests: a node in one line, and what the process made of them gave."""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from neuronium.n8n import Brought, bring
from neuronium.skills.ir import SkillGraph

from scripts import NO_EXPLORE

BASE, MINDS = "n8n-nodes-base", "@n8n/n8n-nodes-langchain"
OF_MINDS = ("agent", "chain", "lm", "memory", "outputParser", "tool", "openAi", "googleGemini", "anthropic", "informationExtractor", "textClassifier",
            "sentimentAnalysis", "chatTrigger", "mcp", "document", "embeddings", "vectorStore")
HAND = "manualTrigger"


def node(name: str, kind: str = "noOp", has: dict[str, Any] | None = None, after: Any = (), version: float = 1, *, of: Any = (),
         **settings: Any) -> dict[str, Any]:
    """A node as a file has it. ``after``: what leads to it: ``"Check"``, its second output ``"Check:1"``, that one into the
    second input ``"Check:1>1"``. ``of``: the node it is plugged into from below, and the plug: ``"Helper.tool"``."""
    return {"name": name, "type": f"{MINDS if kind.startswith(OF_MINDS) else BASE}.{kind}", "typeVersion": version, "parameters": has or {},
            **settings, "$after": [after] if isinstance(after, str) else list(after), "$of": [of] if isinstance(of, str) else list(of)}


def board(*nodes: dict[str, Any], **more: Any) -> dict[str, Any]:
    """The file that n8n makes of a workflow."""
    lines: dict[str, Any] = {}

    def line(src: str, kind: str, out: int, end: dict[str, Any]) -> None:
        outs = lines.setdefault(src, {}).setdefault(kind, [])
        outs.extend([] for _ in range(out + 1 - len(outs)))
        outs[out].append(end)
    for i, n in enumerate(nodes):
        n.setdefault("position", [200 * i, 0])
        for word in n["$after"]:
            way, _, into = word.partition(">")
            src, _, out = way.partition(":")
            line(src, "main", int(out or 0), {"node": n["name"], "type": "main", "index": int(into or 0)})
        for word in n["$of"]:
            root, _, plug = word.rpartition(".")
            line(n["name"], f"ai_{plug}", 0, {"node": root, "type": f"ai_{plug}", "index": 0})
    return {"name": "A board", "nodes": [{k: v for k, v in n.items() if not k.startswith("$")} for n in nodes], "connections": lines, **more}


def brought(*nodes: dict[str, Any], **more: Any) -> Brought:
    return bring(board(*nodes, **more))


def said(b: Brought, name: str) -> tuple[str, str]:
    """What the report says of a node: what became of it, and why."""
    told = next(t for t in b.nodes if t.node == name)
    return told.state, "; ".join(told.why)


def step(b: Brought, name: str) -> dict[str, Any]:
    """The step of a node: the last one that bears its name, in a group as well."""
    def find(plan: dict[str, Any]) -> Any:
        for s in reversed(plan["steps"]):
            if s["name"] == name:
                return s
            if s.get("graph") and (inner := find(s["graph"])):
                return inner
        return None
    found = find(b.plan)
    assert found, f"no step {name!r}"
    return found


def runs(e: Any, *nodes: dict[str, Any], rows: Any = None, name: str = "board", **more: Any) -> SimpleNamespace:
    """The workflow brought over, laid out as a process and run once. ``.of(name)`` is what a node gave: rows, or a record
    of its exits."""
    b = brought(*nodes, **more)
    if e.processes.get(name) is None:
        e.processes.lay_out(name, b.plan)
    out = e.processes.run(name, "", {} if rows is None else {"rows": rows})["result"]
    states = e.runs.graph(out["run_id"])["states"]
    ids = {s["name"]: s["id"] for s in b.plan["steps"]}
    return SimpleNamespace(brought=b, ok=out["ok"], error=out.get("error"), output=out["output"], states=states, run_id=out["run_id"],
                           of=lambda name: json.loads(states[ids[name]]["output"]), state=lambda name: states[ids[name]]["status"])


def graph(b: Brought) -> SkillGraph:
    return SkillGraph.from_plan(b.plan)


__all__ = ["HAND", "NO_EXPLORE", "board", "brought", "graph", "node", "runs", "said", "step"]
