"""τ²-bench with Neuronium as the agent, beside τ²'s own agent on the same model: each customer message is one run.

τ²-bench (arXiv 2506.07982; github.com/sierra-research/tau2-bench) puts an agent in a customer-service
conversation with a simulated user, under a written domain policy and the domain's API tools (airline, retail,
telecom). τ²'s orchestrator executes the agent's tool calls against the domain's database; a task passes (reward
1) when the database ends as the task expects and the agent told the user what it had to.

Here every message from the user starts one ``Engine.run`` in loop mode, the way an application would put
Neuronium behind a chat: the task is the message, the context is the policy and the conversation so far, and the
tools are exactly the domain's, bridged. Neuronium's call of a tool becomes the agent's tool call in τ², which
executes it; τ²'s result comes back as the tool's result, and the run goes on. The run's answer is the agent's
next message to the user. The runs are not recorded as experience (the conversation itself is the context), and
everything else is Neuronium's default: its loop, its check of the answer.

The other arm, ``standard``, is τ²'s own ``llm_agent``: the same policy as its system prompt, the same tools as
native function calls, one model call per step. A third, ``checked`` (with ``--guard``), is that agent with
Neuronium's check before each call that changes the database, reading what it reads in Neuronium's arm, on the same
model and settings (``Checker``): beside the other two it tells the check's share of a difference from the loop's. Both arms meet the same customer on the same tasks with the same
seed, and the driver runs them task by task (Neuronium, then the standard agent), so a budget that runs out leaves
both with the same tasks.

    python3.12 -m venv VENV && VENV/bin/pip install -e TAU2_CLONE     # τ²-bench needs Python 3.12 or 3.13
    VENV/bin/python -m benchmarks.tau2_agent --domain airline --n 10 --seed 1 --exclude-dev \\
        --arm neuronium,standard --config model.json --agent-config agent.json --user-config user.json \\
        --budget 3 --label ab

``--config`` chooses Neuronium's model as in the pilots; ``--agent-config`` the standard agent's,
``--user-config`` the user simulator's and ``--judge-config`` τ²'s LLM judges', each a JSON object
``{"llm": ..., "llm_args": {...}}`` handed to τ²'s LiteLLM (an ``api_base`` there points it at any OpenAI-compatible
server, the relay of ``neuronium/tests/e2e/relay_llm.py`` included; give a server of your own an ``api_key`` there,
any word, or LiteLLM sends it ``OPENAI_API_KEY``). τ²'s 2026 leaderboard entries use GPT-5.2 with low reasoning
effort as the user simulator (the earlier ones and τ²'s defaults GPT-4.1); with another one a score is not
comparable with them. τ²'s step and error limits are its defaults, and it sets no wall-clock limit.

Every row keeps its dollars: the agent's and the customer's tokens, prompt-cache hits apart, priced by LiteLLM's
local price table (the one τ² installs, not downloaded), and the same table prices both arms. ``--budget`` stops
the driver before a task whose conversations, each at the price of the dearest one of its arm so far, would take the
label's spending past it. ``--exclude-dev`` draws only tasks outside ``DEV``, the ten the earlier pilots ran on and
the changes since were tried on; ``--exclude-pilot`` also leaves out the A/B pilot's ten (``PILOT_TASKS``), whose
conversations later fixes were read from, so a run on the rest measures what was not tuned on. Each row keeps the
commit of this code and of τ²'s, and a label runs on one τ² commit only.

Airline and retail are offered. Airline's reward is the database check and the information the agent had to
give, which is matched as substrings (``--communicate substring``, τ-bench's original rule) or by τ²'s default LLM
judge (``semantic``, which needs that judge's API key). Retail's is the database check and assertions about the
conversation that τ²'s LLM judge decides (its default model, called with the same key; its dollars are kept apart in
each row, ``judge_cost``, and count toward the budget). ``--judge-config`` puts that judge, and with ``--communicate
semantic`` the judge of the information the agent had to give, on a model of your choice, one served locally
included; the summary records it (``judge``; null: τ²'s own). The dev set and the pilot's ten that
``--exclude-dev`` and ``--exclude-pilot`` leave out are airline's: retail's and telecom's tasks are all unseen.

Telecom is dual control: the customer has a phone of their own, and τ²'s customer calls its tools (the status bar,
airplane mode, the APN settings, a speed test…) when the agent asks them to, while the agent has only the
operator's (the customer's lines, bills, roaming, data top-ups). Its reward is the state of the phone and of the
operator's records at the end (``env_assertions``), and for some tasks the agent's expected actions; no LLM judge.
τ² builds the customer with the task's own phone tools, so the agent's side is as in the other domains: Neuronium
gets the operator's tools only, bridged, and learns what the customer saw from what they say. Its task ids are long
(``[mobile_data_issue]airplane_mode_on|…[PERSONA:Easy]``): a conversation's file is named after a safe form of it
(``file_name``). Splits: base 114, train 74, test 40.

``--trials`` runs each task more than once, a trial at a time over the whole draw, each with its own seed for the
conversation (``--sim-seed`` plus the trial's number); the summary then gives pass^k as τ² does. The settings that
change the agent are recorded in the summary: ``--guard`` (the check before each call that changes τ²'s database),
``--handoff`` (the check also before a hand-off to a human), ``--checklist`` (the check judges by a checklist made
once from the policy, kept beside the label's results), ``--confirm-writes`` (the agent asks for the customer's yes,
with every detail and amount, before a call that changes the database; a hand-off is checked, not confirmed) and ``--verify-after`` (which turns the check after a turn
judges). ``--write-model`` asks a turn that changes the database again of ``roles.writer``'s model, and
``--cascade`` a turn whose answer code finds wrong in form, with no model, of ``roles.cascade``'s (an empty answer,
a call written as text, a tool not offered, arguments missing or of the wrong type); each row counts the turns the
cascade sent on and keeps the faults that sent them (``cascaded``, ``cascades``), and the summary counts them by
kind (``cascade_faults``).

``--learn`` teaches Neuronium on τ²'s train split, and ``--lessons`` measures what it learned on tasks it never
saw. Each conversation still runs in a fresh workspace; the lessons go from one to the next in a file beside the
label's results (``…-lessons.json``), with their counters. After a train conversation, τ²'s checks that code
computes give the verdict: the database's end state, the assertions on the environment, the expected actions, and
airline's information matched as substrings; an assertion or a piece of information that τ²'s LLM judge decides
does not count (retail's verdict is its database alone: a model's judgement never teaches). The lessons the
conversation was shown are counted as helping or hurting, and one that keeps hurting retires itself; a failed
conversation goes to Neuronium's reflector with what the checks found and one sequence of calls that reaches the
right end state, and each lesson it writes is a proposal Neuronium's learner passes through its gate. ``--lessons
FILE`` gives every conversation those lessons, frozen: no verdict counts, nothing is learned, and a draw with a train
task in it is refused. Each row records the lessons it was shown (``lessons_shown``) and, under ``--learn``, what
its verdict did (``learn``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

from . import ROOT
from .common import engine_env, environment
from .tau2_regrade import PILOT_TASKS

PILOT = ROOT / "results" / "pilot"
WAIT = 900.0  # seconds the bridge waits for a run's next tool call or answer: a guard against a stall, not a τ² limit
FALLBACK = "I'm sorry, I could not complete that just now."
ARMS = ("neuronium", "standard")
REFERENCE = "checked"  # τ²'s own agent with Neuronium's check before writes (--guard): what the check alone adds
ALL_ARMS = ARMS + (REFERENCE,)
HOLDS = 3  # answers in a row the check may hold back in the checked arm before the customer is told it cannot be done
DEV = ("8", "10", "23", "26", "30", "31", "32", "36", "37", "38")  # the earlier pilots' tasks: fixes were tried there
DOMAINS = ("airline", "retail", "telecom")  # DEV and the pilot's ten are airline's tasks
HANDOFF = re.compile(r"^transfer_to_human")  # the tool that hands the customer over, in τ²'s domains
DATED = re.compile(r"-\d{4}-\d{2}-\d{2}$")
KEYISH = re.compile(r"(API key provided: )\S+|\b(?:sk|rk)-[A-Za-z0-9_*.\-]{6,}")


def redact(text: str) -> str:
    """An error as a row may keep it: a provider that rejects a key echoes its start and end, and a row is committed."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NEURONIUM_API_KEY"):
        if len(os.environ.get(name, "")) >= 8:
            text = text.replace(os.environ[name], "[key]")
    return KEYISH.sub(lambda m: (m.group(1) or "") + "[key]", text)


def turn_task(message: str) -> str:
    """The task of one run: the customer's latest message, and what the answer is."""
    return ("You are the customer service agent, in a conversation with a customer. Follow the policy in the "
            "context exactly. The customer's latest message:\n\n" + message.strip() + "\n\nUse the tools to look up "
            "and change records as the policy allows. Your final answer is your next message to the customer, and "
            "only that message.")


def render(entries: list[tuple[str, str]]) -> str:
    """The conversation as the next run reads it, oldest first."""
    return "\n".join(f"{who}: {text}" for who, text in entries)


def speaker(role: str, error: bool = False) -> str:
    """Who said a message of the conversation, as the next run reads it; a tool's answer that is an error is marked
    as one, a call that changed nothing.
    Regression (retail, task 36): the check held back the first change that would have worked as "a second change",
    counting a call τ² had refused; the conversation showed the refusal as a result like any other."""
    if role == "tool" and error:
        return "result (an error: the call changed nothing)"
    return {"user": "customer", "assistant": "agent", "tool": "result"}.get(role, role)


def note(entries: list[tuple[str, str]], message: Any) -> None:
    """A τ² message added to the conversation as the next run reads it: each call the agent makes, then what was
    said or returned."""
    for m in getattr(message, "tool_messages", None) or [message]:
        role = getattr(m, "role", "")
        role = getattr(role, "value", role)
        for call in getattr(m, "tool_calls", None) or []:
            args = json.dumps(call.arguments, ensure_ascii=False)
            entries.append(("agent calls", f"{call.name} {args}"))
        if getattr(m, "content", None):
            entries.append((speaker(str(role), bool(getattr(m, "error", False))), str(m.content)))


def turn_context(policy: str, entries: list[tuple[str, str]]) -> str:
    parts = ["## The policy\n" + policy.strip()]
    if entries:
        parts.append("## The conversation so far (oldest first)\n" + render(entries))
    return "\n\n".join(parts)


def tally(usage: dict[str, dict[str, int]], model: str, input_tokens: int, cached: int, output: int) -> None:
    """Adds one call's tokens to ``{model: {"calls", "input", "cached", "output"}}``; input counts every prompt
    token, the ones read from the prompt cache included."""
    u = usage.setdefault(model or "unknown", {"calls": 0, "input": 0, "cached": 0, "output": 0})
    u["calls"] += 1
    u["input"] += input_tokens
    u["cached"] += cached
    u["output"] += output


def rates(table: dict[str, Any], model: str) -> dict[str, Any] | None:
    """A model's prices per token in a LiteLLM-style table, found by its name, without a provider prefix, or
    without a date (a provider answers ``gpt-4.1-mini-2025-04-14`` to ``gpt-4.1-mini``)."""
    bare = model.split("/")[-1]
    for name in (model, bare, DATED.sub("", bare)):
        entry = table.get(name) or {}
        if entry.get("input_cost_per_token") is not None and entry.get("output_cost_per_token") is not None:
            return entry
    return None


def dated_entries(table: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Entries for LiteLLM's table for the dated model names it lacks whose undated name it has, priced as that one.
    Regression: τ²'s judge of retail's assertions is ``gpt-5.4-mini-2026-03-17``; the local table LiteLLM reads
    (no download) has only ``gpt-5.4-mini``, so LiteLLM could not tell the provider and every judged conversation
    failed before the call was sent."""
    out: dict[str, Any] = {}
    for name in names:
        bare = str(name or "").split("/")[-1]
        undated = DATED.sub("", bare)
        if bare and bare not in table and undated != bare and isinstance(table.get(undated), dict):
            out[bare] = dict(table[undated])
    return out


def price(usage: dict[str, dict[str, int]], table: dict[str, Any]) -> float | None:
    """Dollars for token counts by model: cache hits at the cache-read price (the input price, where the table has
    none), the other prompt tokens at the input price, output at the output price. None if a model has no price."""
    total = 0.0
    for model, u in usage.items():
        entry = rates(table, model)
        if entry is None:
            return None
        fresh = entry["input_cost_per_token"]
        hit = entry.get("cache_read_input_token_cost")
        total += (u["input"] - u["cached"]) * fresh + u["cached"] * (fresh if hit is None else hit) \
            + u["output"] * entry["output_cost_per_token"]
    return round(total, 6)


def merged_usage(*usages: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """Token counts by model, several sides' added up."""
    out: dict[str, dict[str, int]] = {}
    for usage in usages:
        for model, u in usage.items():
            o = out.setdefault(model, {"calls": 0, "input": 0, "cached": 0, "output": 0})
            for k in o:
                o[k] += int(u.get(k) or 0)
    return out


def side_totals(usage: dict[str, dict[str, int]]) -> dict[str, int]:
    return {k: sum(u[k] for u in usage.values()) for k in ("calls", "input", "cached", "output")}


class Meter:
    """The tokens of each LiteLLM call τ² makes in one conversation, by side: the agent's while the standard agent
    writes its message, the judge's while τ²'s judge decides the conversation's assertions or whether the agent gave
    the information it had to, the customer's otherwise. τ² keeps a message's cost but not its prompt-cache hits.
    Regression: the judge's calls were told apart by the judge's model name, so a customer and a judge on one model
    served locally would have had every one of the customer's calls counted as the judge's."""

    def __init__(self) -> None:
        self.side = "user"
        self.usage: dict[str, dict[str, dict[str, int]]] = {"agent": {}, "user": {}, "judge": {}}

    def wrap(self, completion: Any) -> Any:
        def metered(*args: Any, **kwargs: Any) -> Any:
            response = completion(*args, **kwargs)
            usage = getattr(response, "usage", None)
            if usage is not None:
                details = getattr(usage, "prompt_tokens_details", None)
                tally(self.usage[self.side], str(getattr(response, "model", None) or kwargs.get("model") or ""),
                      int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(details, "cached_tokens", 0) or 0),
                      int(getattr(usage, "completion_tokens", 0) or 0))
            return response
        return metered

    def agent(self, generate: Any) -> Any:
        """``generate`` with its calls counted as the agent's."""
        return self._as("agent", generate)

    def judge(self, generate: Any) -> Any:
        """``generate`` with its calls counted as the judge's."""
        return self._as("judge", generate)

    def _as(self, side: str, generate: Any) -> Any:
        def metered(*args: Any, **kwargs: Any) -> Any:
            before, self.side = self.side, side
            try:
                return generate(*args, **kwargs)
            finally:
                self.side = before
        return metered


def engine_usage(db: Path) -> dict[str, Any]:
    """Model calls by purpose, the tokens the provider reported (by model, prompt-cache hits apart), tool calls,
    loops stopped, contexts clipped, and the checks before actions with the calls they held back, from the engine's
    database; ``guards``: each check's action, verdict and reason, kept in the row because the database is not;
    ``errors``: the tool calls that failed, and the checks or checklists whose model call failed, with the cause.
    Regression: only the counts were kept, so a check that let a forbidden write through could not say why; and a
    failure inside the check before a write reached the agent as a bare "ERROR" that no row kept (retail, task 17)."""
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        events = con.execute("SELECT type, data FROM events ORDER BY id").fetchall()
    finally:
        con.close()
    purposes: Counter[str] = Counter()
    by_model: dict[str, dict[str, int]] = {}
    tools = stops = clipped = checks = held = skipped = by_code = 0
    guards: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []  # each evaluation of the rules' tests (harness.guard_code)
    errors: list[dict[str, Any]] = []
    cascades: list[dict[str, Any]] = []  # each turn the cascade sent on, or tried to (harness.cascade)
    checklists: set[str] = set()
    shown: set[str] = set()  # the lessons the turns were given (--lessons, --learn)
    for kind, raw in events:
        data = json.loads(raw or "{}")
        if kind == "context":
            shown.update(str(p) for p in data.get("playbook") or [])
        if kind == "llm.call":
            purposes[str(data.get("purpose"))] += 1
        elif kind == "llm.result":  # what the provider reported; nothing, from a relay
            tally(by_model, str(data.get("model") or ""), int(data.get("input") or 0), int(data.get("cached") or 0),
                  int(data.get("output") or 0))
        tools += kind == "tool.call"
        stops += kind == "loop.turn_limit"
        clipped += kind == "context.clipped"
        if kind == "guard":  # the check before an action (harness.guard), and the calls it held back
            checks += 1
            held += data.get("allowed") is False
            by_code += data.get("by") == "code"
            guards.append({k: data.get(k) for k in ("action", "allowed", "reason", "instead", "error", "by", "test")
                           if k in data})
        if kind == "guard.tests":
            tests.append({"tool": data.get("tool"), "results": data.get("results"), "held": data.get("held")})
        if kind == "loop.cascade" and "faults" in data:
            cascades.append({k: data[k] for k in ("faults", "calls", "still", "error", "skipped") if k in data})
        skipped += kind == "verify.skipped"  # turns the check after a turn left alone (harness.verify_after)
        if kind == "guard.checklist" and data.get("key"):
            checklists.add(str(data["key"]))
        if kind == "tool.error" or (kind == "tool.result" and data.get("ok") is False):
            errors.append({"tool": data.get("tool"), "error": str(data.get("error") or "")[:300]})
        elif kind == "guard.checklist" and data.get("error"):
            errors.append({"checklist": data.get("key"), "error": str(data["error"])[:300]})
        elif kind == "guard.code" and data.get("error"):
            errors.append({"tests": data.get("tool"), "error": str(data["error"])[:300]})
    t = side_totals(by_model)
    return {"model_calls": sum(purposes.values()), "purposes": dict(purposes), "input_tokens": t["input"],
            "cached_tokens": t["cached"], "output_tokens": t["output"], "by_model": by_model, "tool_calls": tools,
            "loop_stops": stops, "context_clipped": clipped, "guard_checks": checks, "guard_blocked": held,
            **({"guards": guards} if guards else {}), **({"checks_skipped": skipped} if skipped else {}),
            **({"code_blocked": by_code, "tests": tests} if tests else {}),
            **({"checklists": sorted(checklists)} if checklists else {}), **({"errors": errors} if errors else {}),
            **({"cascaded": sum("calls" in c for c in cascades), "cascades": cascades} if cascades else {}),
            **({"lessons_shown": sorted(shown)} if shown else {})}


FAULT_KINDS = [(kind, re.compile(rx)) for kind, rx in (  # the faults Neuronium's cascade names, by their words
    ("empty answer", r"^an empty answer"), ("call written as text", r"^a call written as text"),
    ("tool not offered", r" is not one of the tools offered$"),
    ("arguments not JSON", r": the arguments are not a JSON"), ("argument unknown", r" is not one of its arguments$"),
    ("argument of the wrong type", r" is (null|boolean|integer|number|string|array|object), not [a-z ]+$"),
    ("value outside its enum", r" is not one of "), ("argument missing", r": missing \S+$"))]


def fault_kind(fault: str) -> str:
    """The kind of a fault the cascade named (``neuronium.agent.loop.faults``). Which kind is common says what to
    fix first: calls written as text are the server's tool parser's to fix (vLLM's ``--tool-call-parser``), not the
    model's."""
    return next((kind for kind, rx in FAULT_KINDS if rx.search(fault)), "other")


def preflight(config: dict[str, Any], home: Path, model: Any = None) -> list[str]:
    """Each model Neuronium's config names (the agent's, and every role's own) asked one short JSON question, with
    the parameters its role sends, before the first conversation: what the key cannot reach fails here for a
    fraction of a cent, with the provider's own words, and not inside every check of every conversation.
    Regression: in two retail pilots (36 conversations) no check before a write ever finished, the cause was kept
    nowhere, and the agent told customers it had a technical issue; 1 task of 18 passed in each."""
    from neuronium import Engine
    from neuronium.models.base import Message, ModelRequest

    engine = Engine(home, config=config, env=engine_env(), model=model)
    failed: list[str] = []
    seen: set[str] = set()
    try:
        for role in ["worker", *sorted(config.get("roles") or {})]:
            served = engine.router.for_role(role)
            params = engine.router.params(role)
            key = json.dumps([engine.router.role_line(role), sorted(params)], sort_keys=True, default=str)
            if key in seen or getattr(served, "offline", False):
                continue
            seen.add(key)
            request = ModelRequest(messages=[Message("system", "Answer in JSON."),
                                             Message("user", 'Return the JSON {"ok": true}.')],
                                   json=True, max_tokens=max(512, int(params.get("max_tokens") or 0)),
                                   purpose="preflight", role=role, temperature=params.get("temperature"),
                                   reasoning_effort=params.get("reasoning_effort"),
                                   extra=dict(params.get("extra") or {}))
            try:
                served.complete(request)
            except Exception as exc:  # the provider's words: a model the key cannot use, a parameter it refuses
                failed.append(f"{role} ({getattr(served, 'name', '')}): {type(exc).__name__}: {str(exc)[:400]}")
    finally:
        engine.close()
    return failed


def agent_class() -> type:
    """The τ² agent class (τ² is imported only here: the rest of this module and its tests run without it)."""
    from tau2.agent.base_agent import HalfDuplexAgent
    from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, UserMessage

    from neuronium import Engine
    from neuronium.tools.base import Tool, ToolError

    class NeuroniumAgent(HalfDuplexAgent[list]):
        """A half-duplex τ² agent whose turns are Neuronium runs in a worker thread."""

        def __init__(self, tools: list, domain_policy: str, *, config: dict[str, Any], home: Path,
                     model: Any = None, guard: list[str] | None = None, harness: dict[str, Any] | None = None
                     ) -> None:
            super().__init__(tools=tools, domain_policy=domain_policy)
            self.engine = Engine(home, config=config, env=engine_env(), model=model)  # model: a test's script
            self.engine.approver = lambda request: True  # the policy, not a person, says when to ask the customer
            self.out: queue.Queue = queue.Queue()  # from the run: ("call", ToolCall) or ("done", text, result)
            self.back: queue.Queue = queue.Queue()  # to the run: (content, error) of the call it waits on
            self.entries: list[tuple[str, str]] = []
            self.records: list[dict[str, Any]] = []  # the calls that worked and their results, for the rules' tests
            self.results: list[Any] = []
            self.names: list[str] = []
            self.guard = list(guard or [])  # the tools τ² says change its database: checked before they run
            self.harness = dict(harness or {})  # the run's other settings (the checklist, the yes, the checks)
            for tool in tools:  # risk "write" for all: the loop never runs two of them at once, so each call is
                # one message of the conversation, answered before the next (a read-only pair would run in parallel)
                spec = tool.openai_schema["function"]
                params = spec.get("parameters") or {"type": "object", "properties": {}}
                self.engine.tools.add(Tool(spec["name"], spec.get("description") or "", params,
                                           self._bridge(spec["name"]), risk="write", source="tau2"))
                self.names.append(spec["name"])  # the run's exact grant: the domain's tools and nothing else

        def _bridge(self, name: str):
            def call(args: dict[str, Any], _ctx: Any) -> str:
                self.out.put(("call", ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=name,
                                               arguments=dict(args), requestor="assistant")))
                content, error = self.back.get(timeout=WAIT)
                if error:
                    raise ToolError(content or "the call failed")
                self.records.append({"tool": name, "args": dict(args), "result": content or ""})
                return content or ""
            return call

        def _note(self, message: Any) -> None:
            note(self.entries, message)

        def get_init_state(self, message_history: list | None = None) -> list:
            for message in message_history or []:
                self._note(message)
            return list(message_history or [])

        def generate_next_message(self, message: Any, state: list) -> tuple[Any, list]:
            state.append(message)
            if isinstance(message, UserMessage):
                context = turn_context(self.domain_policy, self.entries)
                self._note(message)
                threading.Thread(target=self._run, args=(str(message.content or ""), context), daemon=True).start()
            else:
                for m in message.tool_messages if isinstance(message, MultiToolMessage) else [message]:
                    self._note(m)
                    self.back.put((m.content, bool(m.error)))
            event = self.out.get(timeout=WAIT)
            if event[0] == "call":
                reply = AssistantMessage(role="assistant", content=None, tool_calls=[event[1]])
            else:
                reply = AssistantMessage(role="assistant", content=event[1])
            self._note(reply)
            state.append(reply)
            return reply, state

        def _run(self, text: str, context: str) -> None:
            try:
                # the policy names the date the domain lives on, so the loop's lines of this computer's date and
                # folder (harness.environment) stay out, and runs compare with those made before they existed
                harness: dict[str, Any] = {"_tools": self.names, "environment": False, **self.harness}
                if harness.pop("compute", False):  # Neuronium's own calculator beside the domain's tools
                    harness["_tools"] = [*self.names, "calc"]
                if self.guard:
                    harness["guard"] = self.guard
                if harness.pop("checklist", False):  # the policy is the rules a checklist is made from, once
                    harness["rules"] = self.domain_policy
                if harness.get("guard_code"):  # what earlier turns read, for the tests of the rules
                    harness["_records"] = list(self.records)
                result = self.engine.run(turn_task(text), mode="loop", context=context, record=False,
                                         harness=harness)
                self.results.append(result)
                answer = result.text().strip() if result.ok and result.output is not None else ""
                self.out.put(("done", answer or FALLBACK, result))
            except Exception as exc:  # the conversation goes on; the failure is in the row
                self.results.append(exc)
                self.out.put(("done", FALLBACK, exc))

    return NeuroniumAgent


class Checker:
    """Neuronium's check before an action, put to τ²'s own agent: the reference arm ``checked``, which tells what the
    check adds without Neuronium's loop. The check reads what it reads in Neuronium's arm at the same point: the
    policy and the conversation before the customer's latest message as the context given with the task, the turn's
    task, and the turn's calls so far with what they returned; it runs on the same model (``roles.guard``, else
    Neuronium's), with the same settings (``--handoff``, ``--checklist``, ``--rules-code``). A call it holds back
    never reaches τ²: the agent reads Neuronium's words for it in place of a result and goes on, and the calls it
    let through in the same answer run as usual. After ``HOLDS`` answers held back in a row the customer is told the
    change cannot be made now."""

    def __init__(self, env: Any, policy: str, config: dict[str, Any], home: Path, writes: list[str],
                 settings: dict[str, Any]) -> None:
        from neuronium import Engine
        from neuronium.tools.base import Tool

        self.engine = Engine(home, config=config, env=engine_env())
        for tool in env.get_tools():  # the descriptions the check reads, as Neuronium's arm registers the tools
            spec = tool.openai_schema["function"]
            self.engine.tools.add(Tool(spec["name"], spec.get("description") or "",
                                       spec.get("parameters") or {"type": "object", "properties": {}},
                                       lambda args, _ctx: "", risk="write", source="tau2"))
        self.policy, self.writes = policy, set(writes)
        self.settings: dict[str, Any] = {"guard": sorted(writes)}
        if settings.get("checklist"):  # as NeuroniumAgent._run: the policy is the rules a checklist is made from
            self.settings.update(rules=policy, checklist_dir=settings.get("checklist_dir") or "")
        if settings.get("guard_code"):
            self.settings["guard_code"] = True
        self.entries: list[tuple[str, str]] = []  # the conversation, as Neuronium's arm keeps it
        self.records: list[dict[str, Any]] = []  # the calls that worked and what they returned (the rules' tests)
        self.context, self.task = "", ""
        self.steps: list[tuple[str, dict[str, Any], str, bool]] = []  # this turn's calls and what they returned
        self.calls: dict[str, Any] = {}  # the calls sent to τ², by id, until their results come back
        self.queued: list[Any] = []  # the held calls' answers, given with the results of the ones let through

    def wrap(self, generate: Any) -> Any:
        """τ²'s agent's ``generate_next_message`` with every call that changes the database checked first."""
        from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage, UserMessage

        from neuronium import prompts

        def answer(call: Any, text: str) -> Any:
            return ToolMessage(id=call.id, role="tool", content=text, requestor="assistant", error=True,
                               execution_status="rejected")

        def checked(message: Any, state: Any) -> tuple[Any, Any]:
            if isinstance(message, UserMessage):
                self.context, self.task = turn_context(self.policy, self.entries), turn_task(str(message.content or ""))
                self.steps = []
            else:
                for m in getattr(message, "tool_messages", None) or [message]:
                    call = self.calls.pop(m.id, None)
                    if call is not None:
                        self.steps.append((call.name, dict(call.arguments), str(m.content or ""), not m.error))
                        if not m.error:
                            self.records.append({"tool": call.name, "args": dict(call.arguments),
                                                 "result": str(m.content or "")})
                if self.queued:  # the agent asked for those too: it reads why they were not made
                    message = MultiToolMessage(role="tool", tool_messages=[
                        *(getattr(message, "tool_messages", None) or [message]), *self.queued])
                    self.queued = []
            note(self.entries, message)
            reply, state = generate(message, state)
            for held_in_a_row in range(HOLDS + 1):
                calls = list(reply.tool_calls or [])
                held = {c.id: self.check(c) for c in calls if c.name in self.writes}
                held = {k: v for k, v in held.items() if v[0]}
                if not held:
                    break
                stopped = [c for c in calls if c.id in held]
                answers = [answer(c, prompts.guard_blocked(c.name, *held[c.id])) for c in stopped]
                note(self.entries, AssistantMessage(role="assistant", content=None, tool_calls=stopped))
                self.steps += [(c.name, dict(c.arguments), a.content, False) for c, a in zip(stopped, answers)]
                let = [c for c in calls if c.id not in held]
                if let:  # the others go to τ²; the agent reads the held ones' answers with their results
                    self.queued = answers
                    reply = AssistantMessage(role="assistant", content=reply.content, tool_calls=let)
                    break
                note(self.entries, MultiToolMessage(role="tool", tool_messages=answers))
                if held_in_a_row == HOLDS:  # answered in its own history; the customer hears it cannot be done
                    state.messages.extend(answers)
                    reply = AssistantMessage(role="assistant", content=FALLBACK)
                    state.messages.append(reply)
                    break
                reply, state = generate(MultiToolMessage(role="tool", tool_messages=answers), state)
            self.calls.update({c.id: c for c in reply.tool_calls or []})
            note(self.entries, reply)
            return reply, state

        return checked

    def check(self, call: Any) -> tuple[str, str]:
        """Neuronium's check of one call, in a run of its own as in Neuronium's arm: ("", "") when it may run, else
        why not and what to do instead. A check that fails holds the call back, as Neuronium's does."""
        from neuronium.runctx import CONTEXT_TOKENS
        from neuronium.skills.ir import Edge, Op, SkillGraph
        from neuronium.skills.runtime import OpState, Outcome
        from neuronium.util import head_tail

        e = self.engine
        base = e.workspace.config["harness"]
        harness = {**base, **self.settings, "_context_title": "Context given with the task",
                   "_context": head_tail(self.context, int(base.get("context_tokens") or CONTEXT_TOKENS) * 2)}
        if harness.get("guard_code"):
            harness["_records"] = list(self.records)
        graph, states, prev = SkillGraph([], [], ""), {}, None
        for i, (name, args, text, ok) in enumerate(self.steps, 1):
            oid = f"t{i}"
            graph.ops.append(Op(oid, "tool", name=name, tool=name, args=dict(args)))
            if prev:
                graph.edges.append(Edge(prev, oid))
            states[oid] = OpState("done" if ok else "failed", text if ok else None, "" if ok else text, attempts=1)
            prev = oid
        ctx = e.open_run(self.task, kind="agent", task_type="tau2", harness=harness, record=False)
        try:
            evidence = e.agent.evidence(Outcome("running", None, graph, states), ctx)
            verdict = e.agent.guard(call.name, dict(call.arguments), self.task, ctx, evidence)
            e.close_run(ctx, "ok")
            return verdict
        except Exception as exc:  # the check could not judge: the call stays out of τ², and the row says why
            reason = f"the check could not be made ({type(exc).__name__})"
            ctx.emit("guard", tool=call.name, action=f"{call.name} {json.dumps(call.arguments)}"[:600], allowed=False,
                     reason=reason, error=redact(str(exc))[:300])
            e.close_run(ctx, "failed", error=str(exc))
            return reason, ""


def choose(ids: list[str], n: int, seed: int, tasks: str = "", exclude: tuple[str, ...] = ()) -> list[str]:
    if tasks:
        want = [t.strip() for t in tasks.split(",") if t.strip()]
        unknown = [t for t in want if t not in ids]
        if unknown:
            raise SystemExit(f"tau2_agent: unknown tasks: {', '.join(unknown)}")
        return want
    pool = sorted(set(ids) - set(exclude))
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda t: (len(t), t))


def excluded(dev: bool, pilot: bool, domain: str = "airline") -> tuple[str, ...]:
    """The tasks a draw leaves out: the dev set the earlier pilots ran on, and the A/B pilot's ten whose conversations
    later fixes were read from. Both are airline's: in another domain no task was read, and the ids are other
    tasks'."""
    if domain != "airline":
        return ()
    return (DEV if dev else ()) + (tuple(PILOT_TASKS.split(",")) if pilot else ())


def tau2_commit() -> str:
    """The commit of the τ² clone the package was installed from (``+dirty`` with changes to tracked files), or
    its version when it is not a clone."""
    import tau2

    where = Path(tau2.__file__).resolve().parent
    try:
        head = subprocess.run(["git", "-C", str(where), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(where), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        from importlib.metadata import PackageNotFoundError, version
        try:
            return "version " + version("tau2")
        except PackageNotFoundError:
            return "unknown"


CODE_CHECKS = ("DB", "ENV_ASSERTION", "ACTION", "COMMUNICATE")  # the parts of τ²'s reward code computes


def code_verdict(info: Any, communicate: str = "substring") -> tuple[float | None, list[str], list[str]]:
    """τ²'s verdict on a conversation from the checks code computes alone (1.0 or 0.0; None with no such check),
    what they found wrong, and the parts of the task's reward left out because a model decides them: an assertion
    about the conversation (retail's), and the information the agent had to give when ``--communicate semantic``
    asks τ²'s judge. Rule 5 of the family: a model's judgement never teaches."""
    met: list[bool] = []
    failed: list[str] = []
    judged: list[str] = []
    coded = False  # whether a part of the reward was decided by code here
    for part in [str(getattr(b, "value", b)) for b in (info.reward_basis or [])]:
        if part == "DB" and info.db_check is not None:
            coded = True
            met.append(bool(info.db_check.db_match))
            if not info.db_check.db_match:
                failed.append("the records at the end are not what the task required")
        elif part == "ENV_ASSERTION" and info.env_assertions is not None:
            coded = True
            for c in info.env_assertions:
                met.append(bool(c.met))
                if not c.met:
                    a = c.env_assertion
                    failed.append(f"on the {a.env_type}'s side, {a.func_name}"
                                  f"({json.dumps(a.arguments or {}, ensure_ascii=False)}) should be "
                                  f"{a.assert_value}" + (f" ({a.message})" if a.message else ""))
        elif part == "ACTION" and info.action_checks is not None:
            coded = True
            for c in info.action_checks:
                met.append(bool(c.action_match))
                if not c.action_match:
                    failed.append(f"the expected call {c.action.name}"
                                  f"({json.dumps(c.action.arguments or {}, ensure_ascii=False)}) was not made")
        elif part == "COMMUNICATE" and communicate == "substring" and info.communicate_checks is not None:
            coded = True
            for c in info.communicate_checks:
                met.append(bool(c.met))
                if not c.met:
                    failed.append(f"the customer was not told: {c.info}")
        elif part not in CODE_CHECKS or (part == "COMMUNICATE" and communicate != "substring"):
            judged.append(part)
    if not coded:
        return None, failed, judged
    return (1.0 if all(met) else 0.0), failed, judged


def reference_calls(task: Any) -> str:
    """One sequence of calls that reaches the end state a train task asks for (τ²'s reference; another path may
    reach it too), each with who makes it: the agent, or the customer on their own device."""
    lines = []
    for a in (task.evaluation_criteria.actions or []) if task.evaluation_criteria else []:
        who = "customer" if str(getattr(a.requestor, "value", a.requestor)) == "user" else "agent"
        lines.append(f"{who}: {a.name}({json.dumps(a.arguments or {}, ensure_ascii=False)})")
    return "\n".join(lines)


class Lessons:
    """The lessons a label learned on τ²'s train tasks, in a file beside its results. Each conversation's fresh
    workspace takes them in (``seed``); with ``learn``, the workspace's playbook after a train conversation is
    written back (``keep``), its counters and any lesson the conversation added included."""

    def __init__(self, path: Path, domain: str, *, learn: bool) -> None:
        self.path, self.domain, self.learn = path, domain, learn
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if data and data.get("domain") != domain:
            raise SystemExit(f"tau2_agent: {path.name} holds {data.get('domain')}'s lessons, not {domain}'s")
        self.items: list[dict[str, Any]] = list(data.get("lessons") or [])
        self.learned_on: list[str] = list(data.get("learned_on") or [])
        self.source = f"tau2:{domain}:train"

    def seed(self, engine: Any) -> None:
        engine.playbook.load(self.items, source=self.source)

    def keep(self, engine: Any, run: str) -> None:
        self.items = engine.playbook.export()
        self.learned_on.append(run)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"domain": self.domain, "learned_on": self.learned_on, "lessons": self.items},
                                  ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def digest(self) -> dict[str, Any]:
        """What the summary says of them: the file, its hash, and the lessons active and retired."""
        raw = self.path.read_bytes() if self.path.exists() else b""
        return {"file": self.path.name, "sha256": hashlib.sha256(raw).hexdigest()[:16] if raw else None,
                "active": sum(i.get("status") != "retired" for i in self.items),
                "retired": sum(i.get("status") == "retired" for i in self.items),
                "learned_on": len(self.learned_on)}


def learn_from(agent: Any, task: Any, sim: Any, domain: str, communicate: str) -> dict[str, Any]:
    """What a train conversation teaches Neuronium: its verdict from τ²'s checks that code computes counts for each
    lesson its turns were shown (one that keeps hurting retires itself), and a failed one goes to the reflector with
    what the checks found and τ²'s reference calls; each lesson the reflector writes is a proposal the learner's
    gate decides. A conversation in which content addressed the agent teaches nothing, as in Neuronium's own
    learner."""
    e = agent.engine
    runs = [r.run_id for r in agent.results if getattr(r, "run_id", None)]
    verdict, failed, judged = code_verdict(sim.reward_info, communicate) if sim.reward_info else (None, [], [])
    out: dict[str, Any] = {"verdict": verdict, **({"judged_apart": judged} if judged else {})}
    if verdict is None:
        out["skipped"] = "no check of this task is computed by code"
        return out
    used = sorted({str(p) for rid in runs for ev in e.events.of_run(rid, ("context",))
                   for p in ev["data"].get("playbook") or []})
    if used:
        out["counted"] = used
        retired = e.playbook.mark(used, helpful=verdict == 1.0)
        if retired:
            out["retired"] = retired
    if verdict == 1.0 or not runs:
        return out
    if any(e.events.of_run(rid, ("integrity.suspect",)) for rid in runs):
        out["held"] = "content addressed the agent in this conversation: no lesson is learned from it"
        return out
    final = next((text for who, text in reversed(agent.entries) if who == "agent"), "")
    ctx = e.open_run(f"learn from τ² {domain} train task {task.id}", kind="learn", record=False)
    try:
        conversation = (f"A customer-service conversation under this policy:\n{clip_text(agent.domain_policy, 8000)}"
                        f"\n\nThe conversation:\n{clip_text(render(agent.entries), 12000)}")
        signal = {"reward": 0.0, "comment": "The checks computed by code found: " + "; ".join(failed or ["a fault"]),
                  "correction": "One sequence of calls that reaches the right end state (another may too):\n"
                                + (reference_calls(task) or "none given"), "node": None}
        lessons = e.learner.reflect({"task": conversation, "output": final}, signal, {}, ctx)
        decided = [e.learner.submit({"kind": "playbook_add", "target": lesson["section"], "run_id": runs[0],
                                     "payload": lesson}, ctx) for lesson in lessons]
        out["proposals"] = [{"status": d["status"], "text": d["change"]} for d in decided]
        e.close_run(ctx, "ok", output=f"{len(decided)} lesson(s) proposed")
    except Exception as exc:  # a failed reflection costs this conversation its lessons, not the run
        e.close_run(ctx, "failed", error=str(exc))
        out["error"] = redact(f"{type(exc).__name__}: {exc}")[:300]
    return out


def taught(learned: dict[str, Any]) -> str:
    """One line on what a train conversation taught, for the driver's output."""
    if learned.get("error"):
        return f"learned nothing: {learned['error'][:120]}"
    if learned.get("verdict") is None:
        return "learned nothing: " + str(learned.get("skipped") or "no verdict")
    parts = [f"verdict {learned['verdict']:.0f} by code"]
    if learned.get("counted"):
        parts.append(f"{len(learned['counted'])} lesson(s) counted")
    if learned.get("retired"):
        parts.append(f"{len(learned['retired'])} retired")
    if learned.get("proposals") is not None:
        applied = sum(p.get("status") == "applied" for p in learned["proposals"])
        parts.append(f"{applied} of {len(learned['proposals'])} new lesson(s) applied")
    if learned.get("held"):
        parts.append("held: " + learned["held"])
    return ", ".join(parts)


def clip_text(text: str, limit: int) -> str:
    """``text`` at most ``limit`` characters: its start and its end, with a mark where the middle went."""
    return text if len(text) <= limit else text[:limit // 2] + "\n[…]\n" + text[-(limit // 2):]


def run_task(domain: str, task: Any, config: dict[str, Any], user: dict[str, Any], home: Path, *, arm: str,
             agent_llm: dict[str, Any] | None, table: dict[str, Any], max_steps: int, max_errors: int, seed: int,
             communicate: str = "substring", guard: bool = False, handoff: bool = False,
             harness: dict[str, Any] | None = None, judge: dict[str, Any] | None = None,
             lessons: Lessons | None = None) -> tuple[dict[str, Any], Any]:
    """One conversation of one arm. A failure inside τ² still gives a row, with what its calls cost. ``guard``:
    Neuronium checks each call of a tool that τ² marks as changing its database before it runs; ``handoff``: and
    each hand-off to a human. ``harness``: Neuronium's other settings for each turn. ``judge``: the model of τ²'s
    LLM judges, ``{"llm": ..., "llm_args": {...}}``, in place of τ²'s own. ``lessons``: what Neuronium's workspace
    starts with, and, when they ``learn``, what the conversation's verdict teaches them (the row's ``learn``)."""
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.semantic_communication import CommunicateScoring, SemanticCommunicateSettings
    from tau2.evaluator import evaluator_communicate, evaluator_nl_assertions
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner import build_environment, build_user, run_simulation
    from tau2.runner.build import build_agent
    from tau2.utils import llm_utils

    meter = Meter()
    completion = llm_utils.completion
    llm_utils.completion = meter.wrap(completion)  # every LiteLLM call of this conversation, both sides
    judges = (evaluator_nl_assertions, evaluator_communicate)  # where τ²'s LLM judges call the model from
    saved = [(module, "generate", module.generate) for module in judges]
    for module in judges:
        module.generate = meter.judge(module.generate)
    scoring = CommunicateScoring(scorer=communicate)
    if judge:  # read when the judge is called, so put back after this conversation
        saved += [(evaluator_nl_assertions, name, getattr(evaluator_nl_assertions, name))
                  for name in ("DEFAULT_LLM_NL_ASSERTIONS", "DEFAULT_LLM_NL_ASSERTIONS_ARGS")]
        evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = judge["llm"]
        evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(judge.get("llm_args") or {})
        if communicate == "semantic":
            scoring = CommunicateScoring(scorer=communicate, judge=SemanticCommunicateSettings(
                model=judge["llm"], model_args=dict(judge.get("llm_args") or {})))
    env = build_environment(domain)
    changes = sorted(t.name for t in env.get_tools() if env.tools.tool_mutates_state(t.name))
    writes = sorted(set(changes) | {t.name for t in env.get_tools() if handoff and HANDOFF.match(t.name)}) \
        if guard else []  # the calls checked before they run, in Neuronium's arm and the checked one
    if arm == "neuronium":
        settings = dict(harness or {})
        if settings.get("confirm_writes") is True:  # the yes is asked before a change of the records, not before a
            settings["confirm_writes"] = changes   # hand-off: that one is only checked
        agent = agent_class()(env.get_tools(), env.get_policy(), config=config, home=home, guard=writes,
                              harness=settings)
        if lessons is not None:
            lessons.seed(agent.engine)
    else:
        agent = build_agent("llm_agent", env, llm=agent_llm["llm"], llm_args=dict(agent_llm.get("llm_args") or {}))
        agent.generate_next_message = meter.agent(agent.generate_next_message)
        if arm == REFERENCE:  # τ²'s own agent, each of its writes put to Neuronium's check first
            checker = Checker(env, env.get_policy(), config, home, writes, dict(harness or {}))
            agent.generate_next_message = checker.wrap(agent.generate_next_message)
    simulator = build_user("user_simulator", env, task, llm=user.get("llm"), llm_args=dict(user.get("llm_args") or {}))
    orch = Orchestrator(domain=domain, agent=agent, user=simulator, environment=env, task=task, max_steps=max_steps,
                        max_errors=max_errors, seed=seed)
    sim, error, learned = None, "", None
    started = time.monotonic()  # a model you serve costs no dollars: its time is what a conversation costs
    try:
        sim = run_simulation(orch, evaluation_type=EvaluationType.ALL, communicate_scoring=scoring)
    except Exception as exc:  # the row says so, and keeps what was spent
        error = redact(f"{type(exc).__name__}: {exc}")[:500]
    finally:
        llm_utils.completion = completion
        for module, name, value in saved:
            setattr(module, name, value)
        if arm == "neuronium":
            try:  # what a finished train conversation teaches, before its workspace closes
                if sim is not None and lessons is not None and lessons.learn:
                    learned = learn_from(agent, task, sim, domain, communicate)
                    lessons.keep(agent.engine, str(task.id))
            except Exception as exc:  # the conversation's row stands; its lessons are lost, and the row says so
                learned = {"error": redact(f"{type(exc).__name__}: {exc}")[:300]}
            finally:
                agent.engine.close()
        elif arm == REFERENCE:
            checker.engine.close()
    seconds = time.monotonic() - started  # the conversation and its scoring, and what it taught (--learn)
    reward = sim.reward_info.reward if sim is not None and sim.reward_info else None
    row: dict[str, Any] = {"id": str(task.id), "domain": domain, "arm": arm, "reward": reward,
                           "passed": reward == 1.0, "termination": str(getattr(sim.termination_reason, "value",
                                                                                sim.termination_reason))
                           if sim is not None else "driver_error", "messages": len(sim.messages) if sim else 0,
                           "seconds": round(seconds, 1)}
    if error:
        row["error"] = error
    if learned is not None:
        row["learn"] = learned
    if arm == "neuronium":
        usage = engine_usage(home / ".neuronium" / "neuronium.db")
        failed = [r for r in agent.results if not getattr(r, "ok", False)]
        row.update(turns=len(agent.results), failed_turns=[redact(str(getattr(r, "error", r)))[:300] for r in failed],
                   notes=sorted({n for r in agent.results for n in (getattr(r, "notes", None) or [])}), **usage)
        agent_usage = usage.get("by_model") or {}
    else:
        agent_usage = meter.usage["agent"]
        checks: dict[str, Any] = {}
        if arm == REFERENCE:  # the check's calls are Neuronium's, counted from its database, and the agent's cost
            checks = engine_usage(home / ".neuronium" / "neuronium.db")
            agent_usage = merged_usage(agent_usage, checks.get("by_model") or {})
        t = side_totals(agent_usage)
        calls = [c for m in (sim.messages if sim else []) if isinstance(m, AssistantMessage)
                 for c in (m.tool_calls or [])]
        row.update(model_calls=t["calls"], input_tokens=t["input"], cached_tokens=t["cached"],
                   output_tokens=t["output"], by_model=agent_usage, tool_calls=len(calls))
        if arm == REFERENCE:
            row.update(check_calls=checks.get("model_calls", 0),
                       **{k: checks[k] for k in ("guard_checks", "guard_blocked", "guards", "code_blocked", "tests",
                                                 "checklists", "errors") if k in checks})
    u = side_totals(meter.usage["user"])
    agent_cost, user_cost = price(agent_usage, table), price(meter.usage["user"], table)
    judge_cost = price(meter.usage["judge"], table)
    if meter.usage["judge"]:  # τ²'s judge of the conversation's assertions (retail): paid for, kept apart
        row.update(judge_calls=side_totals(meter.usage["judge"])["calls"], judge_cost=judge_cost)
    row.update(user_input_tokens=u["input"], user_cached_tokens=u["cached"], user_output_tokens=u["output"],
               agent_cost=agent_cost, user_cost=user_cost,
               cost=None if None in (agent_cost, user_cost, judge_cost)
               else round(agent_cost + user_cost + judge_cost, 6),
               tau2_agent_cost=getattr(sim, "agent_cost", None), tau2_user_cost=getattr(sim, "user_cost", None))
    return row, sim


def pass_hat(done: list[dict[str, Any]]) -> dict[str, float]:
    """pass^k as τ² gives it: for each task, the chance that k of its scored runs drawn at random all passed,
    averaged over the tasks; for each k up to the fewest runs a task has."""
    runs: dict[str, list[bool]] = {}
    for r in done:
        runs.setdefault(r["id"], []).append(bool(r["passed"]))
    if not runs:
        return {}
    fewest = min(len(v) for v in runs.values())
    return {str(k): round(sum(comb(sum(v), k) / comb(len(v), k) for v in runs.values()) / len(runs), 3)
            for k in range(1, fewest + 1)}


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r.get("reward") is not None]
    passed = sum(r["passed"] for r in done)
    out: dict[str, Any] = {
        "tasks": len({r["id"] for r in rows}), "scored": len(done), "passed": passed,
        "pass_rate": round(passed / len(done), 3) if done else None,
        **({"trials": 1 + max(r.get("trial", 0) for r in done), "pass_hat": pass_hat(done)}
           if any(r.get("trial") for r in done) else {}),
        **{k: sum(r.get(k) or 0 for r in done) for k in ("model_calls", "input_tokens", "cached_tokens",
                                                         "output_tokens", "tool_calls")},
        "terminations": dict(Counter(r.get("termination") for r in done)),
        **({"seconds": round(sum(r.get("seconds") or 0 for r in done), 1)} if any("seconds" in r for r in done)
           else {}),
        "commits": dict(Counter(r["commit"] for r in done if r.get("commit")))}  # the code the conversations ran
    if any("guard_checks" in r for r in done):  # the checks before actions, and the calls they held back
        out.update({k: sum(r.get(k) or 0 for r in done) for k in ("guard_checks", "guard_blocked")})
    if any("code_blocked" in r for r in done):  # the calls the rules' tests held back with no model
        out["code_blocked"] = sum(r.get("code_blocked") or 0 for r in done)
    if any("checks_skipped" in r for r in done):  # turns the check after a turn left alone
        out["checks_skipped"] = sum(r.get("checks_skipped") or 0 for r in done)
    if any("cascades" in r for r in done):  # turns sent on to the cascade's model, and the faults that sent them
        out["cascaded"] = sum(r.get("cascaded") or 0 for r in done)
        out["cascade_faults"] = dict(Counter(fault_kind(f) for r in done for c in r.get("cascades") or []
                                             for f in c.get("faults") or []).most_common())
    if any("learn" in r for r in rows):  # what the train conversations taught (--learn)
        taught = [r["learn"] for r in rows if "learn" in r]
        out["learned"] = {"verdicts": sum(t.get("verdict") is not None for t in taught),
                          "failed": sum(t.get("verdict") == 0.0 for t in taught),
                          "lessons_proposed": sum(len(t.get("proposals") or []) for t in taught),
                          "lessons_applied": sum(p.get("status") == "applied" for t in taught
                                                 for p in t.get("proposals") or []),
                          "retired": sum(len(t.get("retired") or []) for t in taught),
                          "errors": sum(bool(t.get("error")) for t in taught)}
    if any("lessons_shown" in r for r in done):  # the distinct lessons the conversations were given
        out["lessons_shown"] = len({p for r in done for p in r.get("lessons_shown") or []})
    if any(r.get("error") for r in rows):  # conversations τ² could not finish, run again on the next call
        out["failed_conversations"] = sum(bool(r.get("error")) for r in rows)
    if any("tau2_commit" in r for r in rows):
        out["tau2_commits"] = dict(Counter(r.get("tau2_commit") for r in rows))
    if any("cost" in r for r in rows):  # every conversation's dollars, scored or not: all of them were paid for
        known = all(r.get("cost") is not None for r in rows)
        for key in ("agent_cost", "user_cost", "cost") + (("judge_cost",) if any("judge_cost" in r for r in rows)
                                                           else ()):
            out[key] = round(sum(r.get(key) or 0 for r in rows), 4) if known else None
        out["agent_cost_per_pass"] = round(out["agent_cost"] / passed, 4) if known and passed else None
        out["cost_per_pass"] = round(out["cost"] / passed, 4) if known and passed else None
    return out


def spent(rows: list[dict[str, Any]]) -> float | None:
    """Dollars the rows cost, or None if one of them has no price."""
    if any(r.get("cost") is None for r in rows):
        return None
    return sum(r["cost"] for r in rows)


def fits(rows: dict[str, list[dict[str, Any]]], todo: list[str], budget: float | None) -> tuple[bool, str]:
    """Whether the conversations of ``todo``'s arms may start: what the label has spent, plus for each of them the
    dearest conversation of its arm so far (nothing before the first), stays within the budget."""
    if budget is None:
        return True, ""
    every = [r for arm_rows in rows.values() for r in arm_rows]
    paid = spent(every)
    if paid is None:
        return False, "a conversation has no price, so the budget cannot be kept"
    ahead = sum(max((r["cost"] for r in rows.get(arm, [])), default=0.0) for arm in todo)
    if paid + ahead > budget:
        return False, f"${paid:.4f} spent and up to ${ahead:.4f} for the next task would pass the ${budget:.2f} budget"
    return True, ""


def pending(rows: dict[str, list[dict[str, Any]]], arms: list[str], tid: str, trial: int = 0) -> list[str]:
    """The arms that still owe task ``tid`` a conversation in ``trial``: none yet, or only ones τ² could not finish
    (run again; what they cost stays in the label's spending). A row from before trials were kept is trial 0."""
    return [arm for arm in arms if not any(r["id"] == tid and r.get("trial", 0) == trial and not r.get("error")
                                           for r in rows.get(arm, []))]


def run_name(tid: str, trial: int) -> str:
    """How a conversation is named in files and lists: the task's id, then the trial's number after the first."""
    return tid if not trial else f"{tid}.t{trial}"


def file_name(run: str) -> str:
    """A conversation's file name for its run name: the name itself when it is letters, digits, ``.``, ``-`` and
    ``_`` (airline's and retail's numbers); else (telecom's ``[…]a|b[PERSONA:Easy]``) those kept, the rest ``_``, and a
    short hash of the name, so two ids never share a file and a shell needs no quotes."""
    if re.fullmatch(r"[\w.-]+", run, re.ASCII):
        return run
    safe = re.sub(r"[^\w.-]+", "_", run, flags=re.ASCII).strip("_")[:120]
    return f"{safe}-{hashlib.sha256(run.encode('utf-8')).hexdigest()[:8]}"


def paired(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    """The conversations both arms finished with a score, task by task and trial by trial, by outcome: both passed,
    only one did, neither."""
    first = {run_name(r["id"], r.get("trial", 0)): r["passed"] for r in a if r.get("reward") is not None}
    second = {run_name(r["id"], r.get("trial", 0)): r["passed"] for r in b if r.get("reward") is not None}
    both = sorted(set(first) & set(second), key=lambda t: (len(t.split(".")[0]), t))
    return {"tasks": len(both), "both": sum(first[t] and second[t] for t in both),
            "only_first": [t for t in both if first[t] and not second[t]],
            "only_second": [t for t in both if second[t] and not first[t]],
            "neither": sum(not first[t] and not second[t] for t in both)}


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []


def same_model(llm: str, name: str) -> bool:
    """Whether τ²'s LiteLLM name of a model (with a provider before it, or not) is Neuronium's ``name``; a name
    served locally may hold a slash of its own (``openai/Qwen/Qwen3-32B-AWQ`` is ``Qwen/Qwen3-32B-AWQ``)."""
    return llm == name or llm.endswith("/" + name)


def public(llm: dict[str, Any]) -> dict[str, Any]:
    """A model's settings as a summary may show them: no key, wherever it is."""
    args = {k: v for k, v in (llm.get("llm_args") or {}).items() if "key" not in k.lower()}
    return {"llm": llm.get("llm"), "llm_args": args}


def load_config(path: str | None) -> dict[str, Any]:
    """Neuronium's config for a conversation: no exploration, no learned skills, writes asked about (the bridge
    says yes), and the given file merged in (the model), a section at a time."""
    config: dict[str, Any] = {"permissions": {"mode": "ask"}, "learn": {"explore": False, "auto_skills": False}}
    for key, value in (json.loads(Path(path).read_text(encoding="utf-8")) if path else {}).items():
        config[key] = {**config[key], **value} if isinstance(value, dict) and isinstance(config.get(key), dict) \
            else value
    return config


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # LiteLLM reads it on import: no price download
    import litellm
    from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, DEFAULT_MAX_ERRORS, DEFAULT_MAX_STEPS, DEFAULT_SEED
    from tau2.runner import get_tasks

    ap = argparse.ArgumentParser(prog="tau2_agent", description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", default="airline", choices=list(DOMAINS))
    ap.add_argument("--arm", default="neuronium", help="neuronium, standard, checked (τ²'s agent with Neuronium's "
                    "check before writes; needs --guard), or several comma-separated")
    ap.add_argument("--communicate", default="substring", choices=["substring", "semantic"],
                    help="how the information the agent had to give is matched (semantic: τ²'s LLM judge)")
    ap.add_argument("--split", default="base", help="τ²'s task split (airline: base 50, train 30, test 20; retail "
                    "and telecom: base 114, train 74, test 40)")
    ap.add_argument("--tasks", default="", help="task ids, comma-separated (default: --n drawn with --seed)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="the draw of the tasks")
    ap.add_argument("--exclude-dev", action="store_true", help="draw only tasks outside DEV")
    ap.add_argument("--exclude-pilot", action="store_true", help="draw only tasks outside the A/B pilot's ten too")
    ap.add_argument("--sim-seed", type=int, default=DEFAULT_SEED, help="the conversations' seed (τ²'s default)")
    ap.add_argument("--trials", type=int, default=1, help="conversations per task and arm, a trial at a time; trial k "
                    "runs with seed --sim-seed + k")
    ap.add_argument("--config", help="a JSON file merged into Neuronium's config (the model)")
    ap.add_argument("--agent-config", help='the standard agent\'s model, a JSON file: {"llm": ..., "llm_args": {...}}')
    ap.add_argument("--user-config", required=True, help='a JSON file: {"llm": ..., "llm_args": {...}}')
    ap.add_argument("--judge-config", help='τ²\'s LLM judges\' model, a JSON file {"llm": ..., "llm_args": {...}}: '
                    "the judge of retail's assertions and, with --communicate semantic, of the information the agent "
                    "had to give (default: τ²'s own)")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--max-errors", type=int, default=DEFAULT_MAX_ERRORS)
    ap.add_argument("--budget", type=float, help="dollars this label may spend, both arms together")
    ap.add_argument("--limit", type=int, help="run at most this many of the draw's tasks in this call (a smoke run)")
    ap.add_argument("--prices", help="a JSON file of prices per token, {model: {input_cost_per_token, "
                    "cache_read_input_token_cost, output_cost_per_token}}, for a model LiteLLM's table lacks (one "
                    "you serve yourself)")
    ap.add_argument("--guard", action="store_true",
                    help="Neuronium checks each call of a tool that changes τ²'s database before it runs")
    ap.add_argument("--handoff", action="store_true", help="with --guard: a hand-off to a human is checked too")
    ap.add_argument("--checklist", action="store_true", help="with --guard: the check judges by a checklist made once "
                    "from the policy (harness.rules), kept beside the label's results")
    ap.add_argument("--confirm-writes", action="store_true", help="Neuronium asks for the customer's yes, with every "
                    "detail and amount, before a call that changes the database (harness.confirm_writes)")
    ap.add_argument("--compute", action="store_true", help="Neuronium's own calculator (calc: arithmetic, min, max, "
                    "round) is offered beside the domain's tools, and the agent works out every figure with it")
    ap.add_argument("--rules-code", action="store_true", help="with --checklist: the checklist's conditions as tests "
                    "a model writes once and Neuronium evaluates with no model over the call and what the tools "
                    "returned; a test they show false holds the call back (harness.guard_code)")
    ap.add_argument("--write-model", action="store_true", help="a turn whose calls change τ²'s database is asked "
                    "again of the writer role's model (roles.writer in --config; harness.write_model), and its "
                    "answer is the turn")
    ap.add_argument("--cascade", action="store_true", help="cheap first: a turn whose answer code finds wrong in "
                    "form, with no model (an empty answer, a call written as text, a tool not offered, arguments "
                    "missing or of the wrong type), is asked again of the cascade role's model (roles.cascade in "
                    "--config; harness.cascade), and its answer is the turn")
    ap.add_argument("--verify-after", default="any", choices=["any", "tools", "writes"],
                    help="which turns Neuronium's check after a turn judges (harness.verify_after): every turn, one "
                    "with a tool call, or one with a call the check before actions covers (--guard; without it, "
                    "any call: the bridged tools all count as acting)")
    ap.add_argument("--learn", action="store_true", help="on --split train: each conversation's verdict from τ²'s "
                    "checks that code computes teaches Neuronium's playbook, kept in the label's lessons file")
    ap.add_argument("--lessons", help="a lessons file a --learn label wrote: every conversation of Neuronium's arm "
                    "starts with those lessons, frozen; a draw with a train task in it is refused")
    ap.add_argument("--label", required=True)
    a = ap.parse_args(argv)
    if (a.checklist or a.handoff) and not a.guard:
        raise SystemExit("tau2_agent: --checklist and --handoff need --guard")
    if a.rules_code and not a.checklist:
        raise SystemExit("tau2_agent: --rules-code needs --checklist")
    if a.trials < 1:
        raise SystemExit("tau2_agent: --trials is at least 1")
    arms = [x.strip() for x in a.arm.split(",") if x.strip()]
    if not arms or any(x not in ALL_ARMS for x in arms) or len(set(arms)) != len(arms):
        raise SystemExit(f"tau2_agent: --arm takes {', '.join(ALL_ARMS)}, or several comma-separated")
    if REFERENCE in arms and not (a.guard and a.config and a.agent_config):
        raise SystemExit("tau2_agent: the checked arm is τ²'s agent (--agent-config) with Neuronium's check before "
                         "writes (--guard, on the model --config names)")
    if a.learn and (a.split != "train" or arms != ["neuronium"]):
        raise SystemExit("tau2_agent: --learn runs Neuronium's arm alone on τ²'s train split (--split train "
                         "--arm neuronium): the test split stays unseen")
    if a.learn and a.lessons:
        raise SystemExit("tau2_agent: --learn keeps its own lessons file; --lessons is for a run that measures them")
    if a.lessons and not Path(a.lessons).is_file():
        raise SystemExit(f"tau2_agent: no lessons file {a.lessons}")
    if "neuronium" in arms and not a.config:
        raise SystemExit("tau2_agent: the neuronium arm needs --config")
    if "standard" in arms and not a.agent_config:
        raise SystemExit("tau2_agent: the standard arm needs --agent-config")
    config = load_config(a.config)
    if a.write_model and not isinstance((config.get("roles") or {}).get("writer"), dict):
        raise SystemExit("tau2_agent: --write-model needs a writer role in --config (roles.writer)")
    if a.cascade and not isinstance((config.get("roles") or {}).get("cascade"), dict):
        raise SystemExit("tau2_agent: --cascade needs a cascade role in --config (roles.cascade)")
    agent_llm = json.loads(Path(a.agent_config).read_text(encoding="utf-8")) if a.agent_config else None
    user = json.loads(Path(a.user_config).read_text(encoding="utf-8"))
    judge = json.loads(Path(a.judge_config).read_text(encoding="utf-8")) if a.judge_config else None
    if judge is not None and not (isinstance(judge, dict) and judge.get("llm")):
        raise SystemExit('tau2_agent: --judge-config is {"llm": ..., "llm_args": {...}}')
    if agent_llm and a.config and not same_model(str(agent_llm.get("llm", "")),
                                                 str((config.get("model") or {}).get("name", ""))):
        print("tau2_agent: the two arms run different models, so they are not compared on the same one", flush=True)
    known = dated_entries(litellm.model_cost, [(judge or {}).get("llm") or DEFAULT_LLM_NL_ASSERTIONS,
                                               (agent_llm or {}).get("llm", ""), user.get("llm", "")])
    if known:  # so LiteLLM can send their calls, and price them as the undated model
        litellm.register_model(known)
    table = {**litellm.model_cost, **(json.loads(Path(a.prices).read_text(encoding="utf-8")) if a.prices else {})}
    tasks = {str(t.id): t for t in get_tasks(a.domain, task_split_name=a.split)}
    base = f"tau2-{a.domain}-{a.label}"
    lessons = Lessons(PILOT / f"{base}-lessons.json", a.domain, learn=True) if a.learn else \
        Lessons(Path(a.lessons), a.domain, learn=False) if a.lessons else None
    files = {arm: PILOT / f"{base}-{arm}.jsonl" for arm in arms}
    rows = {arm: read_rows(path) for arm, path in files.items()}
    harness = tau2_commit()
    other = sorted({r.get("tau2_commit") for arm_rows in rows.values() for r in arm_rows} - {harness})
    if other:
        raise SystemExit(f"tau2_agent: label {a.label} ran on τ² {', '.join(map(str, other))}, this is {harness}: "
                         "a label keeps one τ² commit (use a new label)")
    for arm in arms:
        (PILOT / f"{base}-{arm}").mkdir(parents=True, exist_ok=True)
    if "neuronium" in arms or REFERENCE in arms:  # every model Neuronium will call answers, before a dollar goes
        with tempfile.TemporaryDirectory(prefix="tau2-preflight-") as home:
            failed = preflight(config, Path(home))
        if failed:
            raise SystemExit("tau2_agent: a model Neuronium's config names did not answer, so no conversation "
                             "was run:\n  " + "\n  ".join(failed))
    commit = environment()["commit"]  # the code each conversation ran, kept with it: a pilot may span a fix
    settings = {"confirm_writes": a.confirm_writes, "verify_after": a.verify_after,  # Neuronium's, for each turn
                "compute": a.compute, "write_model": a.write_model, "guard_code": a.rules_code,
                "cascade": a.cascade}
    if a.checklist:  # one checklist for every conversation of the label, made by the first check that needs it
        settings.update(checklist=True, checklist_dir=str(PILOT / f"{base}-checklists"))
    stop = ""
    ran = 0
    draw = choose(list(tasks), a.n, a.seed, a.tasks, excluded(a.exclude_dev, a.exclude_pilot, a.domain))
    if lessons is not None and not lessons.learn:  # lessons are measured on tasks they were not learned on
        seen = ({str(t.id) for t in get_tasks(a.domain, task_split_name="train")} | set(lessons.learned_on)) \
            & set(draw)
        if seen:
            raise SystemExit(f"tau2_agent: the lessons were learned on τ²'s train split, and the draw holds "
                             f"{len(seen)} of its tasks ({', '.join(sorted(seen)[:5])}): measure them on --split test")
    for trial, tid in ((t, tid) for t in range(a.trials) for tid in draw):  # a whole trial before the next
        todo = pending(rows, arms, tid, trial)
        if not todo:
            continue
        if a.limit is not None and ran >= a.limit:
            break
        ran += 1
        ok, stop = fits(rows, todo, a.budget)
        if not ok:
            break
        for arm in todo:
            with tempfile.TemporaryDirectory(prefix="tau2-neuronium-") as home:
                row, sim = run_task(a.domain, tasks[tid], config, user, Path(home), arm=arm, agent_llm=agent_llm,
                                    table=table, max_steps=a.max_steps, max_errors=a.max_errors,
                                    seed=a.sim_seed + trial, communicate=a.communicate, guard=a.guard,
                                    handoff=a.handoff, harness=settings, judge=judge,
                                    lessons=lessons if arm == "neuronium" else None)
            row.update(commit=commit, tau2_commit=harness, **({"trial": trial} if trial else {}))
            if sim is not None:
                (PILOT / f"{base}-{arm}" / f"{file_name(run_name(tid, trial))}.json").write_text(
                    sim.model_dump_json(indent=1), encoding="utf-8")
            with files[arm].open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows[arm].append(row)
            cost = "no price" if row.get("cost") is None else f"${row['cost']:.4f}"
            print(f"{a.domain} {run_name(tid, trial)} {arm}: reward {row['reward']} ({row['termination']}), "
                  f"{row.get('model_calls')} model calls, {row.get('cached_tokens')}/{row.get('input_tokens')} "
                  f"prompt tokens cached, {cost}" + (f"; failed: {row['error'][:200]}" if row.get("error") else "")
                  + (f"; {taught(row['learn'])}" if "learn" in row else ""), flush=True)
    if stop:
        print(f"tau2_agent: stopped before the next task: {stop}", flush=True)
    prices = {m: [rates(table, m).get(k) for k in ("input_cost_per_token", "cache_read_input_token_cost",
                                                   "output_cost_per_token")]
              for arm_rows in rows.values() for r in arm_rows for m in (r.get("by_model") or {}) if rates(table, m)}
    report = {"pilot": base, "environment": environment(), "split": a.split, "seed": a.seed,
              "exclude_dev": a.exclude_dev, "exclude_pilot": a.exclude_pilot, "sim_seed": a.sim_seed,
              "trials": a.trials, "max_steps": a.max_steps, "max_errors": a.max_errors, "communicate": a.communicate,
              "guard": a.guard, "handoff": a.handoff, "checklist": a.checklist, "confirm_writes": a.confirm_writes,
              "verify_after": a.verify_after, "compute": a.compute, "write_model": a.write_model,
              "rules_code": a.rules_code, "cascade": a.cascade, "learn": a.learn,
              "lessons": lessons.digest() if lessons is not None else None,
              "budget": a.budget, "stopped": stop or None,
              "user_simulator": public(user), "standard_agent": public(agent_llm) if agent_llm else None,
              "judge": public(judge) if judge else None,
              "neuronium_model": {k: v for k, v in (config.get("model") or {}).items() if "key" not in k.lower()},
              "neuronium_roles": {role: {k: v for k, v in cfg.items() if "key" not in k.lower()}
                                  for role, cfg in (config.get("roles") or {}).items() if isinstance(cfg, dict)},
              "prices_per_token": prices, "arms": {arm: summary(rows[arm]) for arm in arms}}
    if len(arms) >= 2:  # the first two arms, and with the checked arm too, every pair
        pairs = [{"first": x, "second": y, **paired(rows[x], rows[y])}
                 for i, x in enumerate(arms) for y in arms[i + 1:]]
        report["paired"] = pairs[0]
        if len(pairs) > 1:
            report["pairs"] = pairs
    (PILOT / f"{base}.summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    # the whole results files, every run so far under this label, not only this call's tasks
    for arm in arms:
        print(f"{arm}: all {len(rows[arm])} rows: " + json.dumps(summary(rows[arm]), ensure_ascii=False))
    for pair in report.get("pairs") or ([report["paired"]] if "paired" in report else []):
        print("paired: " + json.dumps(pair, ensure_ascii=False))
    return 0


def cli(argv: list[str] | None = None) -> int:
    """``main`` from the command line. A run stopped with a message (the preflight's "did not answer", a label on
    another τ² commit) also prints it on standard output when standard error goes elsewhere.
    Regression: ``tau2_ab.sh`` appends the driver's standard error to τ²'s log, so the retail diagnostic run's
    preflight said why it stopped only in ``$TAU2_WORK/logs/pilot.log``, never in ``docker logs``, where the owner
    reads a run."""
    try:
        return main(argv)
    except SystemExit as exc:
        if isinstance(exc.code, str) and not same_stream(sys.stdout, sys.stderr):
            print(exc.code, flush=True)
        raise


def same_stream(a: Any, b: Any) -> bool:
    """Whether two open streams write to one file (a terminal, or one log), so a message on both would show
    twice; False when either has no file of its own."""
    try:
        x, y = os.fstat(a.fileno()), os.fstat(b.fileno())
    except (AttributeError, OSError, ValueError):  # io.UnsupportedOperation is both
        return False
    return (x.st_dev, x.st_ino) == (y.st_dev, y.st_ino)


if __name__ == "__main__":
    sys.exit(cli())
