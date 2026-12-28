"""A scripted language model behind a real socket, for the end-to-end tests.

``FakeLLM`` serves the OpenAI chat-completions and embeddings APIs and the Anthropic messages API on
127.0.0.1, so the engine's real HTTP adapters, retries, JSON mode and tool-call mapping are exercised over the
wire. The engine never sends a call's purpose to a provider, so the fake recognizes it the way a model must:
from what the prompt asks for (the markers below are quoted from ``neuronium/prompts.py``).

The answers are deterministic and small, but they carry what a real model's would: the planner returns
graphs that use the tools on offer, the tool loop reads tool results back, the RAG answer cites the evidence it
was given, the optimizer edits the instruction it was shown, and a worker follows a rule only when the rule is
in its prompt. So each journey proves that data really flows through every layer, not just that calls happen.

A prompt the fake does not recognize is recorded and answered with HTTP 400 (no retry): when the prompt
contract drifts, the suite says so instead of passing on a default answer.

It also serves ``GET /crm/clients``, a stand-in for an internal HTTP API reached through an ``apis`` tool.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

# (purpose, where to look, marker): the first match wins, so the more specific markers come first
MARKERS: list[tuple[str, str, str]] = [
    ("doctor", "user", "connectivity check from `neuronium doctor`"),
    ("loop", "system", "calling tools in a loop"),
    ("loop", "system", "Do the step with your tools"),  # an agent of a process that a person laid out
    ("compact", "user", "Summarise this agent transcript"),
    ("replan", "user", "Re-plan the REMAINING work"),
    ("plan.extend", "user", "This task is planned in parts"),  # the planner's next part: same system prompt
    ("plan.amend", "user", "This plan has run. Its steps"),  # what is still to do, after a check that failed
    ("plan", "system", "You are the PLANNER"),
    ("repair", "system", "You are the REPAIRER"),
    ("verify", "system", "You are the VERIFIER"),
    ("checklist", "system", "You are the CHECKLIST WRITER"),
    ("checklist.judge", "system", "You are the CHECKER"),
    ("skill.judge", "system", "You are the SKILL MATCHER"),
    ("diagnose", "system", "You are the DEBUGGER"),
    ("gradient", "system", "TEXTUAL GRADIENT"),
    ("update", "system", "You are the OPTIMIZER"),
    ("judge", "system", "You are an EVALUATOR"),
    ("reflect", "system", "You are the REFLECTOR"),
    ("distill", "system", "A plan just succeeded"),
    ("extract", "system", "Extract a knowledge graph from the text"),
    ("rag.answer", "system", "Answer the question using ONLY the numbered evidence"),
    ("rag.plan", "user", "Break it into at most 3 search queries"),
    ("rag.judge", "user", "Is this evidence sufficient"),
    ("refine", "user", "Improve the result so that it fully accomplishes"),
    ("thought.generate", "user", "Solve this independently (attempt"),
    ("thought.expand", "user", "different next reasoning steps"),
    ("thought.score", "user", "Rate how correct and useful"),
    ("thought.aggregate", "user", "Merge them into one solution"),
    ("thought.critique", "user", "List concrete errors or gaps"),
    ("thought.refine", "user", "Rewrite the solution fixing"),
    ("thought.final", "user", "Using this reasoning, give the complete final answer"),
    ("cot", "user", "Think step by step, then give the complete final answer after a line 'ANSWER:'"),
    ("records.answer", "system", "You answer from the company's TYPED RECORDS"),
    ("direct", "system", "You are the RESPONDER"),
    ("worker", "system", "You do one step of a process that a person laid out"),
    ("worker", "system", "You are part of Neuronium"),
]

# purposes whose prompt demands a JSON answer: over the OpenAI API they must arrive in JSON mode
JSON_PURPOSES = {"plan", "plan.extend", "plan.amend", "replan", "repair", "verify", "diagnose", "gradient", "update",
                 "judge", "reflect", "distill", "extract", "rag.plan", "rag.judge", "thought.expand", "thought.score",
                 "checklist", "checklist.judge", "skill.judge"}

RULE = "Start the summary with 'Summary:'."  # the rule the optimizer learns from feedback
SLOW = "slowly"  # a prompt with this word is answered after a pause (for cancellation)


def lowered(headers: Any) -> dict[str, str]:
    """Header names are case-insensitive (urllib sends ``X-api-key``): keep them lower-cased."""
    return {k.lower(): v for k, v in headers.items()}


@dataclass
class Call:
    api: str  # openai | anthropic | embeddings | crm
    purpose: str
    system: str = ""
    user: str = ""  # the last user turn's text
    json: bool = False  # the request asked for JSON output
    tools: list[str] = field(default_factory=list)
    specs: list[dict[str, Any]] = field(default_factory=list)  # the tools as sent: name, description, schema
    headers: dict[str, str] = field(default_factory=dict)
    turns: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    reply: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    images: list[str] = field(default_factory=list)  # the media type of each picture the request carried (NG-905)


def purpose_of(system: str, user: str) -> str:
    for purpose, where, marker in MARKERS:
        if marker in (system if where == "system" else user):
            return purpose
    return "unknown"


def section(text: str, head: str, *ends: str) -> str:
    """The text after ``head`` up to the first of ``ends`` (or the end)."""
    i = text.find(head)
    if i < 0:
        return ""
    rest = text[i + len(head):]
    cut = min([j for j in (rest.find(e) for e in ends) if j >= 0] or [len(rest)])
    return rest[:cut].strip()


# == the brain: one deterministic answer per purpose ==========================================================

def plan_for(task: str, tools: set[str], can_delegate: bool) -> dict[str, Any]:
    low = task.lower()
    if "status report" in low and "fs_write" in tools:
        return {"steps": [
            {"id": "s1", "kind": "llm", "name": "draft", "prompt": "Write a short status report about: {{task}}"},
            {"id": "s2", "kind": "tool", "name": "save", "tool": "fs_write",
             "args": {"path": "report.txt", "content": "{{s1}}"}, "after": ["s1"]}],
            "output": "s2"}
    if "client" in low and {"api__crm", "mcp__demo__registry_lookup"} <= tools:
        return {"steps": [
            {"id": "s1", "kind": "tool", "name": "crm", "tool": "api__crm", "args": {"q": "Acme Corp"}},
            {"id": "s2", "kind": "tool", "name": "registry", "tool": "mcp__demo__registry_lookup",
             "args": {"name": "Acme Corp"}},
            {"id": "s3", "kind": "llm", "name": "profile",
             "prompt": "Combine the CRM record and the registry entry into one client profile:\n{{s1}}\n{{s2}}",
             "after": ["s1", "s2"]}],
            "output": "s3"}
    if "founder and the founding year" in low and can_delegate:
        return {"steps": [
            {"id": "s1", "kind": "agent", "name": "founder", "task": "Find the founder of Acme Corp",
             "context": "Acme Corp is a robot maker.", "tools": [], "check": "names a person"},
            {"id": "s2", "kind": "agent", "name": "year", "task": "Find the founding year of Acme Corp",
             "context": "Acme Corp is a robot maker.", "tools": [], "check": "gives a year"},
            {"id": "s3", "kind": "llm", "name": "combine",
             "prompt": "Combine into one sentence: founder {{s1}}; founding year {{s2}}", "after": ["s1", "s2"]}],
            "output": "s3"}
    if "handbook" in low:  # five steps, one after another, the third of them long (a process is killed in it)
        return {"steps": [*({"id": f"s{n}", "kind": "llm", "name": f"chapter {n}", "after": [f"s{n - 1}"] if n > 1 else [],
                             "prompt": f"Write {SLOW + ' ' if n == 3 else ''}chapter {n} of the handbook"}
                            for n in (1, 2, 3, 4)),
                          {"id": "s5", "kind": "llm", "name": "book", "prompt": "Bind the handbook: {{s1}} {{s2}} {{s3}} {{s4}}",
                           "after": ["s4"]}],
                "output": "s5"}
    if "summar" in low:
        return {"steps": [
            {"id": "s1", "kind": "llm", "name": "facts", "prompt": "Extract the key facts from the notes: {{task}}"},
            {"id": "s2", "kind": "llm", "name": "summary", "prompt": "Write a one-line summary of these facts: {{s1}}",
             "after": ["s1"]}],
            "output": "s2"}
    if SLOW in low:
        return {"steps": [
            {"id": "s1", "kind": "llm", "name": "first", "prompt": "Think slowly about: {{task}}"},
            {"id": "s2", "kind": "llm", "name": "second", "prompt": "Think slowly again about: {{s1}}",
             "after": ["s1"]}],
            "output": "s2"}
    return {"steps": [{"id": "s1", "kind": "llm", "name": "answer", "prompt": "{{task}}"}], "output": "s1"}


def work(problem: str) -> str:
    """What a worker answers to one rendered instruction."""
    low = problem.lower()
    if "bind the handbook" in low:
        return " ".join(re.findall(r"Chapter \d is written\.", problem))
    if chapter := re.search(r"chapter (\d) of the handbook", low):
        return f"Chapter {chapter.group(1)} is written."
    if "extract the key facts" in low:
        return "Acme Corp was founded by Jane Roe in 1999; revenue grew 20% in 2025."
    if "one-line summary" in low:
        return ("Summary: " if RULE in problem else "") + "Acme Corp grew revenue 20% in 2025 under founder Jane Roe."
    if "status report" in low:
        return "Status: all systems nominal; three tasks done."
    if "combine the crm record" in low:
        parts = []
        if '"tier": "gold"' in problem:
            parts.append("a gold client since 2020")
        if "founder Jane Roe" in problem:
            parts.append("founded by Jane Roe (registry 12345)")
        return "Acme Corp: " + ("; ".join(parts) or "no records found") + "."
    if "combine into one sentence" in low:
        founder = "Jane Roe" if "Jane Roe" in problem else "an unknown founder"
        year = "1999" if "1999" in problem else "an unknown year"
        return f"Acme Corp was founded by {founder} in {year}."
    if "founder of acme" in low:
        return "Jane Roe"
    if "founding year of acme" in low:
        return "1999"
    if SLOW in low:
        return "Thought it through."
    if "summarise in one short line" in low:
        item = problem.split(":", 1)[-1].strip()
        return "- " + item.split(".")[0].strip()
    m = re.search(r"(\d+)\s*[*x×]\s*(\d+)", problem)
    if m:
        return str(int(m.group(1)) * int(m.group(2)))
    if "capital of portugal" in low:
        return "Lisbon"
    first = problem.strip().splitlines()[0] if problem.strip() else ""
    return "Done: " + first[:80]


def entities_in(text: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    names: list[str] = []
    for m in re.finditer(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b", text):
        if m.group(0) not in names:
            names.append(m.group(0))

    def kind(name: str) -> str:
        return "organization" if name.split()[-1] in ("Corp", "Ltd", "Inc", "LLC") else "person"

    ents = [{"name": n, "type": kind(n), "description": f"{n} as named in the text"} for n in names]
    rels = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        found = [n for n in names if n in sentence]
        if len(found) >= 2:
            verb = ("founded_by" if "founded by" in sentence else
                    "supplies" if "supplier" in sentence else "related_to")
            rels.append({"source": found[0], "relation": verb, "target": found[1]})
    return ents, rels


def rag_answer(user: str) -> str:
    question = section(user, "Question:\n", "\n\nEvidence:")
    evidence = user.split("Evidence:\n", 1)[-1]
    items = re.findall(r"^\[(\d+)\][^\n]*\n(.*?)(?=\n\n\[\d+\]|\Z)", evidence, re.S | re.M)
    words = [w for w in re.findall(r"\w+", question.lower()) if len(w) >= 4]
    best, cite, hits = "", "", 1  # the sentence sharing the most words with the question, if it shares 2+
    for n, text in items:
        for s in re.split(r"(?<=[.!?])\s+", text.strip()):
            got = sum(w in s.lower() for w in words)
            if got > hits:
                best, cite, hits = s.rstrip("."), n, got
    return f"{best} [{cite}]." if best else "This was not found in memory: the evidence does not say."


class Brain:
    """Purpose → answer. Returns (text, tool_calls)."""

    def __init__(self, fake: "FakeLLM") -> None:
        self.fake = fake

    def answer(self, call: Call) -> tuple[str, list[dict[str, Any]]]:
        p = call.purpose
        u = call.user
        if p == "doctor":
            return "ok", []
        if p in ("plan", "replan"):
            task = section(u, "Task:\n", "\n## ", "\nRecursion depth:", "\n\nThe plan you returned")
            tools = set(re.findall(r"^- ([A-Za-z0-9_\-]+)\(", section(u, "## Available tools\n", "\n## "), re.M))
            depth = re.search(r"Recursion depth: (\d+) of (\d+)", u)
            can_delegate = bool(depth) and int(depth.group(1)) < int(depth.group(2))
            return json.dumps(plan_for(task, tools, can_delegate)), []
        if p == "plan.extend":  # the brain plans every task in one part: nothing is ever left
            return json.dumps({"steps": [], "more": False}), []
        if p == "repair":
            return json.dumps({"action": "give_up", "why": "the failed step cannot be done another way"}), []
        if p == "verify":
            return json.dumps({"pass": True, "score": 0.9, "issues": []}), []
        if p == "refine":  # adds what a failed item quotes ("mentions 'X'"), keeps the rest
            current = section(u, "Current result:\n", "\n\nIssues:")
            wanted = re.findall(r"'([^']+)'", section(u, "Issues:\n", "\n\nReturn only"))
            missing = [w for w in wanted if w.lower() not in current.lower()]
            return (" ".join(missing) + " " + current).strip() if missing else current, []
        if p == "checklist":
            return json.dumps({"items": [
                {"text": "The result answers the task", "must": True, "check": None},
                {"text": "The result is one paragraph at most", "must": False,
                 "check": {"type": "max_len", "value": 2000}}]}), []
        if p == "skill.judge":  # the same job when the instructions share their first word
            task = section(u, "Task:\n", "\n\nSkill:").lower().split()
            what = section(u, "What it does: ", "\n").lower().split()
            fits = bool(task and what and task[0] == what[0])
            return json.dumps({"fits": fits, "reason": "compared the instructions"}), []
        if p == "checklist.judge":  # yes when the result has every phrase the criterion quotes; an empty result fails
            result = section(u, "Result:\n", "\n\nCriterion:")
            quoted = re.findall(r"'([^']+)'", section(u, "Criterion:\n"))
            ok = bool(result.strip()) and all(q.lower() in result.lower() for q in quoted)
            return json.dumps({"verdict": "yes" if ok else "no", "reason": "checked the quoted phrases"}), []
        if p == "distill":
            task = section(u, "Task:\n", "\n\nExecuted graph:")
            if "summar" in task.lower():
                return json.dumps({"name": "summarize-meeting-notes",
                                   "description": "Summarize meeting notes: extract the key facts, then write a "
                                                  "one-line summary",
                                   "doc": "1. Extract the key facts. 2. Write a one-line summary."}), []
            slug = "-".join(re.findall(r"[a-z]+", task.lower())[:4]) or "learned-skill"
            return json.dumps({"name": slug, "description": task[:120], "doc": "Learned from a run."}), []
        if p == "extract":
            ents, rels = entities_in(section(u, "Text:\n"))
            return json.dumps({"entities": ents, "relations": rels}), []
        if p == "rag.plan":
            return json.dumps({"queries": [section(u, "Question:\n", "\n\n")]}), []
        if p == "rag.judge":
            return json.dumps({"sufficient": True, "missing": "", "next_queries": []}), []
        if p == "rag.answer":
            return rag_answer(u), []
        if p == "records.answer":  # the best record's own facts, cited, as of the date asked
            as_of = section(u, "As of: ", "\n")
            first = re.search(r"^\[(\d+)\] (.+?)(?: \(holds |  !!|$)", section(u, "Records:\n", "\n\nSchema:"), re.M)
            if not first:
                return "The records do not answer this.", []
            return f"As of {as_of}: {first.group(2)} [{first.group(1)}].", []
        if p == "diagnose":
            listing = section(u, "Executed graph (each operation with its input and output):\n", "\n\nFinal output:")
            ids = re.findall(r"^(s\d+)\b", listing, re.M) or ["s1"]
            blamed = next((i for i in ids if re.search(rf"^{i}\b[^\n]*summary", listing, re.M | re.I)), ids[-1])
            return json.dumps({"step": blamed, "evidence": "the summary lacks the required prefix",
                               "argument": "the summary step writes the final text",
                               "edit": {"target": "prompt", "text": RULE}}), []
        if p == "gradient":
            op = section(u, "Operation:\n", "\n\nIts input:")
            if "summary" in op.lower():
                return json.dumps({"blame": 0.9, "gradient": RULE}), []
            return json.dumps({"blame": 0.1, "gradient": ""}), []
        if p == "update":
            current = section(u, "Current instruction:\n", "\n\nGradients:")
            return json.dumps({"text": f"{current.rstrip()}\n{RULE}", "change": f"added the rule: {RULE}"}), []
        if p == "judge":
            return json.dumps({"pass": True, "score": 1.0, "reason": "meets the criteria"}), []
        if p == "reflect":
            return json.dumps({"lessons": [{"section": "format", "text": "Keep summaries to a single line.",
                                             "evidence": "the feedback asks for one line"}]}), []
        if p == "compact":
            return "Goal, steps and facts so far (compacted).", []
        if p == "loop":
            return self.loop(call)
        if p == "thought.expand":
            return json.dumps({"steps": ["Multiply the tens and the units separately.", "Check by division."]}), []
        if p == "thought.score":
            return json.dumps({"score": 8, "reason": "correct and complete"}), []
        if p == "thought.critique":
            return "NO ISSUES", []
        if p == "thought.generate":
            return f"Reasoning briefly.\nANSWER: {work(u.split(chr(10) * 2 + 'Solve this independently')[0])}", []
        if p in ("thought.aggregate", "thought.refine", "thought.final"):
            return f"Merged.\nANSWER: {work(section(u, 'Problem:' + chr(10), chr(10) * 2))}", []
        if p == "cot":
            problem = u.split("\n\nThink step by step")[0]
            return f"Thinking it through.\nANSWER: {work(problem)}", []
        if p == "direct":  # answers a task marked "Quick:" itself; any other task goes to the planner
            task = section(u, "Task:\n")
            if task.lower().startswith("quick:"):
                return f"Easy.\nANSWER: {work(task)}", []
            return "NEEDS_PLAN", []
        if p == "worker":
            return work(u), []
        raise LookupError(p)

    def loop(self, call: Call) -> tuple[str, list[dict[str, Any]]]:
        """The tool loop: first ask for the tools the task needs, then answer from their results."""
        first = next((t["text"] for t in call.turns if t["role"] == "user" and t["text"].strip()), "")
        # the task follows "Task:" after the context, or is the whole turn when there is no context
        task = first.rsplit("Task:\n", 1)[-1] if first else ""
        results = [t["text"] for t in call.turns if t["role"] == "tool"]
        if not results:
            calls = []
            if "notes.txt" in task and "fs_read" in call.tools:
                calls.append({"name": "fs_read", "arguments": {"path": "notes.txt"}})
            m = re.search(r"(\d+)\s*\*\s*(\d+)", task)
            if m and "calc" in call.tools:
                calls.append({"name": "calc", "arguments": {"expression": m.group(0).replace(" ", "")}})
            if "chart.png" in task and "fs_read" in call.tools:
                calls.append({"name": "fs_read", "arguments": {"path": "chart.png"}})
            if "status report" in task.lower() and "fs_write" in call.tools:
                calls.append({"name": "fs_write", "arguments": {"path": "report.txt", "content": work("status report")}})
            if calls:
                return "", [{"id": f"call_{i + 1}", **c} for i, c in enumerate(calls)]
        joined = "\n".join(results)
        words = [w for w in ("alpha", "beta", "gamma") if w in joined]
        number = re.findall(r"\b\d{3,}\b", joined)
        parts = []
        if "chart.png" in task:  # what it was shown, never what the text says of it
            parts.append(f"chart.png: I see a picture ({call.images[-1]})" if call.images else
                         "chart.png: I cannot see the picture")
        if "wrote" in joined.lower():
            parts.append("Saved the status report to report.txt")
        elif "denied" in joined.lower() or "not allowed" in joined.lower():
            parts.append("Could not save the report: writing was not allowed")
        if words:
            parts.append(f"notes.txt has {len(words)} lines ({', '.join(words)})")
        if number:
            parts.append(f"the product is {number[-1]}")
        return "; ".join(parts) or "Nothing to report.", []


# == the server =================================================================================================

def _images(body: dict[str, Any]) -> list[str]:
    """The media types of the pictures in a request, in order: OpenAI's ``image_url`` parts (a ``data:`` URL) and
    Anthropic's ``image`` blocks, in a message or inside a tool's result."""
    found: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, list):
            for v in value:
                walk(v)
        elif isinstance(value, dict):
            if value.get("type") == "image_url":
                url = str((value.get("image_url") or {}).get("url") or "")
                found.append(url.split(";", 1)[0].removeprefix("data:"))
            elif value.get("type") == "image":
                found.append(str((value.get("source") or {}).get("media_type") or ""))
            else:
                walk(value.get("content"))
    walk(body.get("messages") or [])
    return found


def _openai_turns(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    system, turns = [], []
    for m in messages:
        content = m.get("content")
        text = content if isinstance(content, str) else "".join(
            p.get("text", "") for p in content or [] if isinstance(p, dict))
        if m.get("role") == "system":
            system.append(text or "")
            continue
        turn: dict[str, Any] = {"role": m.get("role"), "text": text or "", "tool_calls": []}
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            turn["tool_calls"].append({"id": c.get("id"), "name": fn.get("name"),
                                       "arguments": json.loads(fn.get("arguments") or "{}")})
        turns.append(turn)
    return "\n\n".join(system), turns


def _anthropic_turns(body: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    system = body.get("system") or ""
    if isinstance(system, list):
        system = "".join(b.get("text", "") for b in system if isinstance(b, dict))
    turns: list[dict[str, Any]] = []
    for m in body.get("messages") or []:
        blocks = m.get("content")
        if isinstance(blocks, str):
            blocks = [{"type": "text", "text": blocks}]
        texts, calls = [], []
        for b in blocks or []:
            if b.get("type") == "text":
                texts.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                calls.append({"id": b.get("id"), "name": b.get("name"), "arguments": b.get("input") or {}})
            elif b.get("type") == "tool_result":
                c = b.get("content")
                text = c if isinstance(c, str) else "".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
                turns.append({"role": "tool", "text": text, "tool_calls": []})
        if texts or calls:
            turns.append({"role": m.get("role"), "text": "".join(texts), "tool_calls": calls})
    return system, turns


def usage(system: str, turns: list[dict[str, Any]], specs: list[dict[str, Any]], text: str,
          calls: list[dict[str, Any]]) -> tuple[int, int]:
    """The tokens a provider would bill, at about four characters a token: the whole request (the system prompt,
    every turn with its tool calls and results, the tools' schemas) and the whole answer (its text and calls).
    Counting only the system prompt and the last message, as before, missed what a long run resends each turn."""
    def calls_text(cs: list[dict[str, Any]]) -> str:
        return json.dumps([{"name": c.get("name"), "arguments": c.get("arguments")} for c in cs]) if cs else ""

    sent = len(system) + len(json.dumps(specs) if specs else "") + sum(
        len(t.get("text") or "") + len(calls_text(t.get("tool_calls") or [])) for t in turns)
    return sent // 4 + 1, (len(text) + len(calls_text(calls))) // 4 + 1


def embed(text: str, dim: int = 64) -> list[float]:
    vec = [0.0] * dim
    for word in re.findall(r"\w+", text.lower()):
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 8) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeLLM:
    def __init__(self, *, pause: float = 2.0) -> None:
        self.pause = pause  # how long a "slowly" prompt takes
        self.calls: list[Call] = []
        self.unknown: list[str] = []
        self.lock = threading.Lock()
        self.brain = Brain(self)
        self.server: ThreadingHTTPServer | None = None
        self.root = ""

    # -- lifecycle ---------------------------------------------------------------------------------------------
    def start(self) -> "FakeLLM":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                url = urlparse(self.path)
                if url.path == "/crm/clients":
                    q = (parse_qs(url.query).get("q") or [""])[0]
                    fake.record(Call("crm", "crm", user=q, headers=lowered(self.headers)))
                    rows = [{"name": "Acme Corp", "tier": "gold", "since": 2020}] if "acme" in q.lower() else []
                    self.send(200, {"clients": rows})
                else:
                    self.send(404, {"error": "no such route"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                path = urlparse(self.path).path
                headers = lowered(self.headers)
                if path.endswith("/chat/completions"):
                    status, payload = fake.chat_openai(body, headers)
                elif path.endswith("/messages"):
                    status, payload = fake.chat_anthropic(body, headers)
                elif path.endswith("/embeddings"):
                    fake.record(Call("embeddings", "embed", model=str(body.get("model")), headers=headers))
                    texts = body.get("input") or []
                    texts = [texts] if isinstance(texts, str) else texts
                    status, payload = 200, {"object": "list", "model": body.get("model"),
                                            "data": [{"object": "embedding", "index": i, "embedding": embed(t)}
                                                     for i, t in enumerate(texts)],
                                            "usage": {"prompt_tokens": 1, "total_tokens": 1}}
                else:
                    status, payload = 404, {"error": {"message": f"no route {path}"}}
                self.send(status, payload)

            def send(self, status: int, payload: Any) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.root = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, name="fake-llm", daemon=True).start()
        return self

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    @property
    def base_url(self) -> str:
        return self.root + "/v1"

    # -- bookkeeping -------------------------------------------------------------------------------------------
    def record(self, call: Call) -> None:
        with self.lock:
            self.calls.append(call)

    def of(self, purpose: str, api: str | None = None) -> list[Call]:
        with self.lock:
            return [c for c in self.calls if c.purpose == purpose and (api is None or c.api == api)]

    def purposes(self) -> list[str]:
        with self.lock:
            return [c.purpose for c in self.calls]

    def reset(self) -> None:
        with self.lock:
            self.calls.clear()
            self.unknown.clear()

    # -- the APIs ----------------------------------------------------------------------------------------------
    def think(self, call: Call) -> tuple[str, list[dict[str, Any]]] | None:
        try:
            text, calls = self.brain.answer(call)
        except LookupError:
            with self.lock:
                self.unknown.append(f"system: {call.system[:160]!r} | user: {call.user[:240]!r}")
            return None
        if SLOW in call.user.lower() and call.purpose in ("cot", "worker"):
            time.sleep(self.pause)
        call.reply, call.tool_calls = text, calls
        self.record(call)
        return text, calls

    def chat_openai(self, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        system, turns = _openai_turns(body.get("messages") or [])
        user = next((t["text"] for t in reversed(turns) if t["role"] == "user"), "")
        call = Call("openai", purpose_of(system, user), system, user,
                    json=(body.get("response_format") or {}).get("type") == "json_object",
                    tools=[t["function"]["name"] for t in body.get("tools") or []], headers=headers, turns=turns,
                    model=str(body.get("model")), specs=[t["function"] for t in body.get("tools") or []],
                    images=_images(body))
        got = self.think(call)
        if got is None:
            return 400, {"error": {"message": "fake model: unrecognized prompt"}}
        text, calls = got
        message: dict[str, Any] = {"role": "assistant", "content": text or None}
        if calls:
            message["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                     for c in calls]
        sent, written = usage(system, turns, call.specs, text, calls)
        return 200, {"id": "chatcmpl-fake", "object": "chat.completion", "model": call.model,
                     "choices": [{"index": 0, "message": message,
                                  "finish_reason": "tool_calls" if calls else "stop"}],
                     "usage": {"prompt_tokens": sent, "completion_tokens": written, "total_tokens": sent + written}}

    def chat_anthropic(self, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        system, turns = _anthropic_turns(body)
        user = next((t["text"] for t in reversed(turns) if t["role"] == "user" and t["text"]), "")
        call = Call("anthropic", purpose_of(system, user), system, user,
                    tools=[t["name"] for t in body.get("tools") or []], headers=headers, turns=turns,
                    model=str(body.get("model")),
                    specs=[{"name": t["name"], "description": t.get("description", ""),
                            "parameters": t.get("input_schema") or {}} for t in body.get("tools") or []],
                    images=_images(body))
        got = self.think(call)
        if got is None:
            return 400, {"type": "error", "error": {"type": "invalid_request_error",
                                                    "message": "fake model: unrecognized prompt"}}
        text, calls = got
        content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
        content += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]} for c in calls]
        sent, written = usage(system, turns, call.specs, text, calls)
        return 200, {"id": "msg_fake", "type": "message", "role": "assistant", "model": call.model,
                     "content": content, "stop_reason": "tool_use" if calls else "end_turn",
                     "usage": {"input_tokens": sent, "output_tokens": written}}
