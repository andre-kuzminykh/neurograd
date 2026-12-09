"""Scripted model answers shared by the agent and learning tests."""
from __future__ import annotations

NO_EXPLORE = {"learn": {"explore": False}}

LIST_PLAN = {"steps": [
    {"id": "s1", "kind": "code", "name": "split", "code": "text.split", "args": {"text": "{{task}}", "sep": ","}},
    {"id": "s2", "kind": "llm", "name": "describe each", "prompt": "Describe: {{item}}", "foreach": "{{s1}}"},
    {"id": "s3", "kind": "llm", "name": "combine", "prompt": "Combine into one list: {{s2}}", "after": ["s2"]}],
    "output": "s3"}


def first_line(req) -> str:
    return "ANSWER: " + req.messages[-1].content.split("\n")[0][:80]


LIST_SCRIPT = {
    "plan": LIST_PLAN,
    "thought.cot": first_line,
    "verify": {"pass": True, "score": 0.9, "issues": []},
    "distill": {"name": "describe-list", "description": "Describe each item of a list and combine them",
                "doc": "Split, describe each, combine."},
}
