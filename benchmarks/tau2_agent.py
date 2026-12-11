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
native function calls, one model call per step. Both arms meet the same customer on the same tasks with the same
seed, and the driver runs them task by task (Neuronium, then the standard agent), so a budget that runs out leaves
both with the same tasks.

    python3.12 -m venv VENV && VENV/bin/pip install -e TAU2_CLONE     # τ²-bench needs Python 3.12 or 3.13
    VENV/bin/python -m benchmarks.tau2_agent --domain airline --n 10 --seed 1 --exclude-dev \\
        --arm neuronium,standard --config model.json --agent-config agent.json --user-config user.json \\
        --budget 3 --label ab

``--config`` chooses Neuronium's model as in the pilots; ``--agent-config`` the standard agent's and
``--user-config`` the user simulator's, each a JSON object ``{"llm": ..., "llm_args": {...}}`` handed to τ²'s
LiteLLM (an ``api_base`` there points it at any OpenAI-compatible server, the relay of
``neuronium/tests/e2e/relay_llm.py`` included). τ²'s 2026 leaderboard entries use GPT-5.2 with low reasoning effort
as the user simulator (the earlier ones and τ²'s defaults GPT-4.1); with another one a score is not comparable with
them. τ²'s step and error limits are its defaults, and it sets no wall-clock limit.

Every row keeps its dollars: the agent's and the customer's tokens, prompt-cache hits apart, priced by LiteLLM's
local price table (the one τ² installs, not downloaded), and the same table prices both arms. ``--budget`` stops
the driver before a task whose conversations, each at the price of the dearest one of its arm so far, would take the
label's spending past it. ``--exclude-dev`` draws only tasks outside ``DEV``, the ten the earlier pilots ran on and
the changes since were tried on; ``--exclude-pilot`` also leaves out the A/B pilot's ten (``PILOT_TASKS``), whose
conversations later fixes were read from, so a run on the rest measures what was not tuned on. Each row keeps the
commit of this code and of τ²'s, and a label runs on one τ² commit only.

Only the airline domain is offered: its reward is the database check and the information the agent had to give,
which is matched as substrings (``--communicate substring``, τ-bench's original rule) or by τ²'s default LLM judge
(``semantic``, which needs that judge's API key). Retail's reward includes assertions an LLM judges, and telecom's
user has tools of its own.
"""
from __future__ import annotations

import argparse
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
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from . import ROOT
from .common import engine_env, environment
from .tau2_regrade import PILOT_TASKS

PILOT = ROOT / "results" / "pilot"
WAIT = 900.0  # seconds the bridge waits for a run's next tool call or answer: a guard against a stall, not a τ² limit
FALLBACK = "I'm sorry, I could not complete that just now."
ARMS = ("neuronium", "standard")
DEV = ("8", "10", "23", "26", "30", "31", "32", "36", "37", "38")  # the earlier pilots' tasks: fixes were tried there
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


def side_totals(usage: dict[str, dict[str, int]]) -> dict[str, int]:
    return {k: sum(u[k] for u in usage.values()) for k in ("calls", "input", "cached", "output")}


class Meter:
    """The tokens of each LiteLLM call τ² makes in one conversation, by side: the agent's while the standard agent
    writes its message, the customer's otherwise. τ² keeps a message's cost but not its prompt-cache hits."""

    def __init__(self) -> None:
        self.side = "user"
        self.usage: dict[str, dict[str, dict[str, int]]] = {"agent": {}, "user": {}}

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
        def metered(*args: Any, **kwargs: Any) -> Any:
            self.side = "agent"
            try:
                return generate(*args, **kwargs)
            finally:
                self.side = "user"
        return metered


def engine_usage(db: Path) -> dict[str, Any]:
    """Model calls by purpose, the tokens the provider reported (by model, prompt-cache hits apart), tool calls,
    loops stopped, contexts clipped, and the checks before actions with the calls they held back, from the engine's
    database; ``guards``: each check's action, verdict and reason, kept in the row because the database is not.
    Regression: only the counts were kept, so a check that let a forbidden write through could not say why."""
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        events = con.execute("SELECT type, data FROM events ORDER BY id").fetchall()
    finally:
        con.close()
    purposes: Counter[str] = Counter()
    by_model: dict[str, dict[str, int]] = {}
    tools = stops = clipped = checks = held = 0
    guards: list[dict[str, Any]] = []
    for kind, raw in events:
        data = json.loads(raw or "{}")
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
            guards.append({k: data.get(k) for k in ("action", "allowed", "reason")})  # the engine's db is temporary
    t = side_totals(by_model)
    return {"model_calls": sum(purposes.values()), "purposes": dict(purposes), "input_tokens": t["input"],
            "cached_tokens": t["cached"], "output_tokens": t["output"], "by_model": by_model, "tool_calls": tools,
            "loop_stops": stops, "context_clipped": clipped, "guard_checks": checks, "guard_blocked": held,
            **({"guards": guards} if guards else {})}


def agent_class() -> type:
    """The τ² agent class (τ² is imported only here: the rest of this module and its tests run without it)."""
    from tau2.agent.base_agent import HalfDuplexAgent
    from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, UserMessage

    from neuronium import Engine
    from neuronium.tools.base import Tool, ToolError

    class NeuroniumAgent(HalfDuplexAgent[list]):
        """A half-duplex τ² agent whose turns are Neuronium runs in a worker thread."""

        def __init__(self, tools: list, domain_policy: str, *, config: dict[str, Any], home: Path,
                     model: Any = None, guard: list[str] | None = None) -> None:
            super().__init__(tools=tools, domain_policy=domain_policy)
            self.engine = Engine(home, config=config, env=engine_env(), model=model)  # model: a test's script
            self.engine.approver = lambda request: True  # the policy, not a person, says when to ask the customer
            self.out: queue.Queue = queue.Queue()  # from the run: ("call", ToolCall) or ("done", text, result)
            self.back: queue.Queue = queue.Queue()  # to the run: (content, error) of the call it waits on
            self.entries: list[tuple[str, str]] = []
            self.results: list[Any] = []
            self.names: list[str] = []
            self.guard = list(guard or [])  # the tools τ² says change its database: checked before they run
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
                return content or ""
            return call

        def _note(self, message: Any) -> None:
            for m in getattr(message, "tool_messages", None) or [message]:
                role = getattr(m, "role", "")
                role = getattr(role, "value", role)
                for call in getattr(m, "tool_calls", None) or []:
                    args = json.dumps(call.arguments, ensure_ascii=False)
                    self.entries.append(("agent calls", f"{call.name} {args}"))
                if getattr(m, "content", None):
                    who = {"user": "customer", "assistant": "agent", "tool": "result"}.get(str(role), str(role))
                    self.entries.append((who, str(m.content)))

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
                harness: dict[str, Any] = {"_tools": self.names}
                if self.guard:
                    harness["guard"] = self.guard
                result = self.engine.run(turn_task(text), mode="loop", context=context, record=False,
                                         harness=harness)
                self.results.append(result)
                answer = result.text().strip() if result.ok and result.output is not None else ""
                self.out.put(("done", answer or FALLBACK, result))
            except Exception as exc:  # the conversation goes on; the failure is in the row
                self.results.append(exc)
                self.out.put(("done", FALLBACK, exc))

    return NeuroniumAgent


def choose(ids: list[str], n: int, seed: int, tasks: str = "", exclude: tuple[str, ...] = ()) -> list[str]:
    if tasks:
        want = [t.strip() for t in tasks.split(",") if t.strip()]
        unknown = [t for t in want if t not in ids]
        if unknown:
            raise SystemExit(f"tau2_agent: unknown tasks: {', '.join(unknown)}")
        return want
    pool = sorted(set(ids) - set(exclude))
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda t: (len(t), t))


def excluded(dev: bool, pilot: bool) -> tuple[str, ...]:
    """The tasks a draw leaves out: the dev set the earlier pilots ran on, and the A/B pilot's ten whose conversations
    later fixes were read from."""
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


def run_task(domain: str, task: Any, config: dict[str, Any], user: dict[str, Any], home: Path, *, arm: str,
             agent_llm: dict[str, Any] | None, table: dict[str, Any], max_steps: int, max_errors: int, seed: int,
             communicate: str = "substring", guard: bool = False) -> tuple[dict[str, Any], Any]:
    """One conversation of one arm. A failure inside τ² still gives a row, with what its calls cost. ``guard``:
    Neuronium checks each call of a tool that τ² marks as changing its database before it runs."""
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.semantic_communication import CommunicateScoring
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner import build_environment, build_user, run_simulation
    from tau2.runner.build import build_agent
    from tau2.utils import llm_utils

    meter = Meter()
    completion = llm_utils.completion
    llm_utils.completion = meter.wrap(completion)  # every LiteLLM call of this conversation, both sides
    env = build_environment(domain)
    if arm == "neuronium":
        writes = sorted(t.name for t in env.get_tools() if env.tools.tool_mutates_state(t.name)) if guard else []
        agent = agent_class()(env.get_tools(), env.get_policy(), config=config, home=home, guard=writes)
    else:
        agent = build_agent("llm_agent", env, llm=agent_llm["llm"], llm_args=dict(agent_llm.get("llm_args") or {}))
        agent.generate_next_message = meter.agent(agent.generate_next_message)
    simulator = build_user("user_simulator", env, task, llm=user.get("llm"), llm_args=dict(user.get("llm_args") or {}))
    orch = Orchestrator(domain=domain, agent=agent, user=simulator, environment=env, task=task, max_steps=max_steps,
                        max_errors=max_errors, seed=seed)
    sim, error = None, ""
    try:
        sim = run_simulation(orch, evaluation_type=EvaluationType.ALL,
                             communicate_scoring=CommunicateScoring(scorer=communicate))
    except Exception as exc:  # the row says so, and keeps what was spent
        error = redact(f"{type(exc).__name__}: {exc}")[:500]
    finally:
        llm_utils.completion = completion
        if arm == "neuronium":
            agent.engine.close()
    reward = sim.reward_info.reward if sim is not None and sim.reward_info else None
    row: dict[str, Any] = {"id": str(task.id), "domain": domain, "arm": arm, "reward": reward,
                           "passed": reward == 1.0, "termination": str(getattr(sim.termination_reason, "value",
                                                                                sim.termination_reason))
                           if sim is not None else "driver_error", "messages": len(sim.messages) if sim else 0}
    if error:
        row["error"] = error
    if arm == "neuronium":
        usage = engine_usage(home / ".neuronium" / "neuronium.db")
        failed = [r for r in agent.results if not getattr(r, "ok", False)]
        row.update(turns=len(agent.results), failed_turns=[redact(str(getattr(r, "error", r)))[:300] for r in failed],
                   notes=sorted({n for r in agent.results for n in (getattr(r, "notes", None) or [])}), **usage)
        agent_usage = usage.get("by_model") or {}
    else:
        agent_usage = meter.usage["agent"]
        t = side_totals(agent_usage)
        calls = [c for m in (sim.messages if sim else []) if isinstance(m, AssistantMessage)
                 for c in (m.tool_calls or [])]
        row.update(model_calls=t["calls"], input_tokens=t["input"], cached_tokens=t["cached"],
                   output_tokens=t["output"], by_model=agent_usage, tool_calls=len(calls))
    u = side_totals(meter.usage["user"])
    agent_cost, user_cost = price(agent_usage, table), price(meter.usage["user"], table)
    row.update(user_input_tokens=u["input"], user_cached_tokens=u["cached"], user_output_tokens=u["output"],
               agent_cost=agent_cost, user_cost=user_cost,
               cost=None if agent_cost is None or user_cost is None else round(agent_cost + user_cost, 6),
               tau2_agent_cost=getattr(sim, "agent_cost", None), tau2_user_cost=getattr(sim, "user_cost", None))
    return row, sim


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r.get("reward") is not None]
    passed = sum(r["passed"] for r in done)
    out: dict[str, Any] = {
        "tasks": len({r["id"] for r in rows}), "scored": len(done), "passed": passed,
        "pass_rate": round(passed / len(done), 3) if done else None,
        **{k: sum(r.get(k) or 0 for r in done) for k in ("model_calls", "input_tokens", "cached_tokens",
                                                         "output_tokens", "tool_calls")},
        "terminations": dict(Counter(r.get("termination") for r in done)),
        "commits": dict(Counter(r["commit"] for r in done if r.get("commit")))}  # the code the conversations ran
    if any("guard_checks" in r for r in done):  # the checks before actions, and the calls they held back
        out.update({k: sum(r.get(k) or 0 for r in done) for k in ("guard_checks", "guard_blocked")})
    if any(r.get("error") for r in rows):  # conversations τ² could not finish, run again on the next call
        out["failed_conversations"] = sum(bool(r.get("error")) for r in rows)
    if any("tau2_commit" in r for r in rows):
        out["tau2_commits"] = dict(Counter(r.get("tau2_commit") for r in rows))
    if any("cost" in r for r in rows):  # every conversation's dollars, scored or not: all of them were paid for
        known = all(r.get("cost") is not None for r in rows)
        for key in ("agent_cost", "user_cost", "cost"):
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


def pending(rows: dict[str, list[dict[str, Any]]], arms: list[str], tid: str) -> list[str]:
    """The arms that still owe task ``tid`` a conversation: none yet, or only ones τ² could not finish (run again;
    what they cost stays in the label's spending)."""
    return [arm for arm in arms if not any(r["id"] == tid and not r.get("error") for r in rows.get(arm, []))]


def paired(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    """The tasks both arms finished with a score, by outcome: both passed, only one did, neither."""
    first = {r["id"]: r["passed"] for r in a if r.get("reward") is not None}
    second = {r["id"]: r["passed"] for r in b if r.get("reward") is not None}
    both = sorted(set(first) & set(second), key=lambda t: (len(t), t))
    return {"tasks": len(both), "both": sum(first[t] and second[t] for t in both),
            "only_first": [t for t in both if first[t] and not second[t]],
            "only_second": [t for t in both if second[t] and not first[t]],
            "neither": sum(not first[t] and not second[t] for t in both)}


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []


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
    from tau2.config import DEFAULT_MAX_ERRORS, DEFAULT_MAX_STEPS, DEFAULT_SEED
    from tau2.runner import get_tasks

    ap = argparse.ArgumentParser(prog="tau2_agent", description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", default="airline", choices=["airline"])
    ap.add_argument("--arm", default="neuronium", help="neuronium, standard, or both comma-separated")
    ap.add_argument("--communicate", default="substring", choices=["substring", "semantic"],
                    help="how the information the agent had to give is matched (semantic: τ²'s LLM judge)")
    ap.add_argument("--split", default="base", help="τ²'s task split (base: all 50; train: 30; test: 20)")
    ap.add_argument("--tasks", default="", help="task ids, comma-separated (default: --n drawn with --seed)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="the draw of the tasks")
    ap.add_argument("--exclude-dev", action="store_true", help="draw only tasks outside DEV")
    ap.add_argument("--exclude-pilot", action="store_true", help="draw only tasks outside the A/B pilot's ten too")
    ap.add_argument("--sim-seed", type=int, default=DEFAULT_SEED, help="the conversations' seed (τ²'s default)")
    ap.add_argument("--config", help="a JSON file merged into Neuronium's config (the model)")
    ap.add_argument("--agent-config", help='the standard agent\'s model, a JSON file: {"llm": ..., "llm_args": {...}}')
    ap.add_argument("--user-config", required=True, help='a JSON file: {"llm": ..., "llm_args": {...}}')
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--max-errors", type=int, default=DEFAULT_MAX_ERRORS)
    ap.add_argument("--budget", type=float, help="dollars this label may spend, both arms together")
    ap.add_argument("--limit", type=int, help="run at most this many of the draw's tasks in this call (a smoke run)")
    ap.add_argument("--prices", help="a JSON file of prices per token, {model: {input_cost_per_token, "
                    "cache_read_input_token_cost, output_cost_per_token}}, for a model LiteLLM's table lacks (one "
                    "you serve yourself)")
    ap.add_argument("--guard", action="store_true",
                    help="Neuronium checks each call of a tool that changes τ²'s database before it runs")
    ap.add_argument("--label", required=True)
    a = ap.parse_args(argv)
    arms = [x.strip() for x in a.arm.split(",") if x.strip()]
    if not arms or any(x not in ARMS for x in arms) or len(set(arms)) != len(arms):
        raise SystemExit(f"tau2_agent: --arm takes {' or '.join(ARMS)}, or both")
    if "neuronium" in arms and not a.config:
        raise SystemExit("tau2_agent: the neuronium arm needs --config")
    if "standard" in arms and not a.agent_config:
        raise SystemExit("tau2_agent: the standard arm needs --agent-config")
    config = load_config(a.config)
    agent_llm = json.loads(Path(a.agent_config).read_text(encoding="utf-8")) if a.agent_config else None
    user = json.loads(Path(a.user_config).read_text(encoding="utf-8"))
    if agent_llm and a.config and str(agent_llm.get("llm", "")).split("/")[-1] != \
            str((config.get("model") or {}).get("name", "")):
        print("tau2_agent: the two arms run different models, so they are not compared on the same one", flush=True)
    table = {**litellm.model_cost, **(json.loads(Path(a.prices).read_text(encoding="utf-8")) if a.prices else {})}
    tasks = {str(t.id): t for t in get_tasks(a.domain, task_split_name=a.split)}
    base = f"tau2-{a.domain}-{a.label}"
    files = {arm: PILOT / f"{base}-{arm}.jsonl" for arm in arms}
    rows = {arm: read_rows(path) for arm, path in files.items()}
    harness = tau2_commit()
    other = sorted({r.get("tau2_commit") for arm_rows in rows.values() for r in arm_rows} - {harness})
    if other:
        raise SystemExit(f"tau2_agent: label {a.label} ran on τ² {', '.join(map(str, other))}, this is {harness}: "
                         "a label keeps one τ² commit (use a new label)")
    for arm in arms:
        (PILOT / f"{base}-{arm}").mkdir(parents=True, exist_ok=True)
    commit = environment()["commit"]  # the code each conversation ran, kept with it: a pilot may span a fix
    stop = ""
    ran = 0
    for tid in choose(list(tasks), a.n, a.seed, a.tasks, excluded(a.exclude_dev, a.exclude_pilot)):
        todo = pending(rows, arms, tid)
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
                                    seed=a.sim_seed, communicate=a.communicate, guard=a.guard)
            row.update(commit=commit, tau2_commit=harness)
            if sim is not None:
                (PILOT / f"{base}-{arm}" / f"{tid}.json").write_text(sim.model_dump_json(indent=1), encoding="utf-8")
            with files[arm].open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows[arm].append(row)
            cost = "no price" if row.get("cost") is None else f"${row['cost']:.4f}"
            print(f"{a.domain} {tid} {arm}: reward {row['reward']} ({row['termination']}), "
                  f"{row.get('model_calls')} model calls, {row.get('cached_tokens')}/{row.get('input_tokens')} "
                  f"prompt tokens cached, {cost}" + (f"; failed: {row['error'][:200]}" if row.get("error") else ""),
                  flush=True)
    if stop:
        print(f"tau2_agent: stopped before the next task: {stop}", flush=True)
    prices = {m: [rates(table, m).get(k) for k in ("input_cost_per_token", "cache_read_input_token_cost",
                                                   "output_cost_per_token")]
              for arm_rows in rows.values() for r in arm_rows for m in (r.get("by_model") or {}) if rates(table, m)}
    report = {"pilot": base, "environment": environment(), "split": a.split, "seed": a.seed,
              "exclude_dev": a.exclude_dev, "exclude_pilot": a.exclude_pilot, "sim_seed": a.sim_seed,
              "max_steps": a.max_steps, "max_errors": a.max_errors, "communicate": a.communicate, "guard": a.guard,
              "budget": a.budget, "stopped": stop or None,
              "user_simulator": public(user), "standard_agent": public(agent_llm) if agent_llm else None,
              "neuronium_model": {k: v for k, v in (config.get("model") or {}).items() if "key" not in k.lower()},
              "prices_per_token": prices, "arms": {arm: summary(rows[arm]) for arm in arms}}
    if len(arms) == 2:
        report["paired"] = {"first": arms[0], "second": arms[1], **paired(rows[arms[0]], rows[arms[1]])}
    (PILOT / f"{base}.summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    # the whole results files, every run so far under this label, not only this call's tasks
    for arm in arms:
        print(f"{arm}: all {len(rows[arm])} rows: " + json.dumps(summary(rows[arm]), ensure_ascii=False))
    if "paired" in report:
        print("paired: " + json.dumps(report["paired"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
