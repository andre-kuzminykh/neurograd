"""τ²-bench with Neuronium as the agent: each customer message is one Neuronium run, its tools the domain's.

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

    python3.12 -m venv VENV && VENV/bin/pip install -e TAU2_CLONE     # τ²-bench needs Python 3.12 or 3.13
    VENV/bin/python -m benchmarks.tau2_agent --domain airline --n 10 --seed 0 --config model.json \\
        --user-config user.json --label relay

``--config`` chooses Neuronium's model as in the pilots; ``--user-config`` the user simulator's, a JSON object
``{"llm": ..., "llm_args": {...}}`` handed to τ²'s LiteLLM (an ``api_base`` there points it at any
OpenAI-compatible server, the relay of ``neuronium/tests/e2e/relay_llm.py`` included). τ²'s published results use
a GPT-4.1 user simulator; with another one a score is not comparable with them.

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
import sqlite3
import sys
import tempfile
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from . import ROOT
from .common import engine_env, environment

PILOT = ROOT / "results" / "pilot"
WAIT = 7200.0  # seconds the orchestrator waits for the run's next tool call or answer (a relay is slow)
FALLBACK = "I'm sorry, I could not complete that just now."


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


def engine_usage(db: Path) -> dict[str, Any]:
    """Model calls by purpose, the tokens the provider reported, tool calls, loops stopped and contexts clipped,
    from the engine's database."""
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        events = con.execute("SELECT type, data FROM events ORDER BY id").fetchall()
    finally:
        con.close()
    purposes: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    tools = stops = clipped = 0
    for kind, raw in events:
        data = json.loads(raw or "{}")
        if kind == "llm.call":
            purposes[str(data.get("purpose"))] += 1
        elif kind == "llm.result":  # what the provider reported; nothing, from a relay
            tokens.update(input_tokens=int(data.get("input") or 0), output_tokens=int(data.get("output") or 0))
        tools += kind == "tool.call"
        stops += kind == "loop.turn_limit"
        clipped += kind == "context.clipped"
    return {"model_calls": sum(purposes.values()), "purposes": dict(purposes), "input_tokens": tokens["input_tokens"],
            "output_tokens": tokens["output_tokens"], "tool_calls": tools, "loop_stops": stops,
            "context_clipped": clipped}


def agent_class() -> type:
    """The τ² agent class (τ² is imported only here: the rest of this module and its tests run without it)."""
    from tau2.agent.base_agent import HalfDuplexAgent
    from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, UserMessage

    from neuronium import Engine
    from neuronium.tools.base import Tool, ToolError

    class NeuroniumAgent(HalfDuplexAgent[list]):
        """A half-duplex τ² agent whose turns are Neuronium runs in a worker thread."""

        def __init__(self, tools: list, domain_policy: str, *, config: dict[str, Any], home: Path,
                     model: Any = None) -> None:
            super().__init__(tools=tools, domain_policy=domain_policy)
            self.engine = Engine(home, config=config, env=engine_env(), model=model)  # model: a test's script
            self.engine.approver = lambda request: True  # the policy, not a person, says when to ask the customer
            self.out: queue.Queue = queue.Queue()  # from the run: ("call", ToolCall) or ("done", text, result)
            self.back: queue.Queue = queue.Queue()  # to the run: (content, error) of the call it waits on
            self.entries: list[tuple[str, str]] = []
            self.results: list[Any] = []
            self.names: list[str] = []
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
                result = self.engine.run(turn_task(text), mode="loop", context=context, record=False,
                                         harness={"_tools": self.names})
                self.results.append(result)
                answer = result.text().strip() if result.ok and result.output is not None else ""
                self.out.put(("done", answer or FALLBACK, result))
            except Exception as exc:  # the conversation goes on; the failure is in the row
                self.results.append(exc)
                self.out.put(("done", FALLBACK, exc))

    return NeuroniumAgent


def choose(ids: list[str], n: int, seed: int, tasks: str = "") -> list[str]:
    if tasks:
        want = [t.strip() for t in tasks.split(",") if t.strip()]
        unknown = [t for t in want if t not in ids]
        if unknown:
            raise SystemExit(f"tau2_agent: unknown tasks: {', '.join(unknown)}")
        return want
    return sorted(random.Random(seed).sample(sorted(ids), min(n, len(ids))), key=lambda t: (len(t), t))


def run_task(domain: str, task: Any, config: dict[str, Any], user: dict[str, Any], home: Path, *,
             max_steps: int, max_errors: int, seed: int, communicate: str = "substring") -> tuple[dict[str, Any], Any]:
    from tau2.data_model.semantic_communication import CommunicateScoring
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner import build_environment, build_user, run_simulation

    env = build_environment(domain)
    agent = agent_class()(env.get_tools(), env.get_policy(), config=config, home=home)
    simulator = build_user("user_simulator", env, task, llm=user.get("llm"), llm_args=user.get("llm_args"))
    orch = Orchestrator(domain=domain, agent=agent, user=simulator, environment=env, task=task, max_steps=max_steps,
                        max_errors=max_errors, seed=seed)
    sim = run_simulation(orch, evaluation_type=EvaluationType.ALL,
                         communicate_scoring=CommunicateScoring(scorer=communicate))
    agent.engine.close()
    reward = sim.reward_info.reward if sim.reward_info else None
    failed = [r for r in agent.results if not getattr(r, "ok", False)]
    row = {"id": str(task.id), "domain": domain, "reward": reward, "passed": reward == 1.0,
           "termination": str(getattr(sim.termination_reason, "value", sim.termination_reason)),
           "messages": len(sim.messages), "turns": len(agent.results),
           "failed_turns": [str(getattr(r, "error", r))[:300] for r in failed],
           "notes": sorted({n for r in agent.results for n in (getattr(r, "notes", None) or [])}),
           **engine_usage(home / ".neuronium" / "neuronium.db")}
    return row, sim


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r.get("reward") is not None]
    return {"tasks": len(rows), "scored": len(done), "passed": sum(r["passed"] for r in done),
            "pass_rate": round(sum(r["passed"] for r in done) / len(done), 3) if done else None,
            **{k: sum(r.get(k) or 0 for r in done) for k in ("model_calls", "input_tokens", "output_tokens",
                                                             "tool_calls")},
            "terminations": dict(Counter(r.get("termination") for r in done)),
            "commits": dict(Counter(r["commit"] for r in done if r.get("commit")))}  # the code the conversations ran


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # LiteLLM reads it on import: no price download
    from tau2.config import DEFAULT_MAX_ERRORS, DEFAULT_MAX_STEPS
    from tau2.runner import get_tasks

    ap = argparse.ArgumentParser(prog="tau2_agent", description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", default="airline", choices=["airline"])
    ap.add_argument("--communicate", default="substring", choices=["substring", "semantic"],
                    help="how the information the agent had to give is matched (semantic: τ²'s LLM judge)")
    ap.add_argument("--split", default="base", help="τ²'s task split (base: every task)")
    ap.add_argument("--tasks", default="", help="task ids, comma-separated (default: --n drawn with --seed)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", required=True, help="a JSON file merged into Neuronium's config (the model)")
    ap.add_argument("--user-config", required=True, help='a JSON file: {"llm": ..., "llm_args": {...}}')
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--max-errors", type=int, default=DEFAULT_MAX_ERRORS)
    ap.add_argument("--label", required=True)
    a = ap.parse_args(argv)
    config = {"permissions": {"mode": "ask"}, "learn": {"explore": False, "auto_skills": False}}
    for key, value in json.loads(Path(a.config).read_text(encoding="utf-8")).items():
        config[key] = {**config[key], **value} if isinstance(value, dict) and isinstance(config.get(key), dict) \
            else value
    user = json.loads(Path(a.user_config).read_text(encoding="utf-8"))
    tasks = {str(t.id): t for t in get_tasks(a.domain, task_split_name=a.split)}
    name = f"tau2-{a.domain}-{a.label}"
    out = PILOT / f"{name}.jsonl"
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()} \
        if out.exists() else set()
    sims = PILOT / name
    sims.mkdir(parents=True, exist_ok=True)
    commit = environment()["commit"]  # the code each conversation ran, kept with it: a pilot may span a fix
    for tid in choose(list(tasks), a.n, a.seed, a.tasks):
        if tid in done:
            continue
        with tempfile.TemporaryDirectory(prefix="tau2-neuronium-") as home:
            row, sim = run_task(a.domain, tasks[tid], config, user, Path(home), max_steps=a.max_steps,
                                max_errors=a.max_errors, seed=a.seed, communicate=a.communicate)
        row["commit"] = commit
        (sims / f"{tid}.json").write_text(sim.model_dump_json(indent=1), encoding="utf-8")
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{a.domain} {tid}: reward {row['reward']} ({row['termination']}), {row.get('model_calls')} model "
              f"calls, {row['turns']} turns", flush=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    # the environment is the one that wrote this summary; the code each conversation ran is in "commits"
    (PILOT / f"{name}.summary.json").write_text(json.dumps(
        {"pilot": name, "environment": environment(), "split": a.split, "seed": a.seed,
         "user_simulator": user.get("llm"), "communicate": a.communicate, **summary(rows)}, ensure_ascii=False,
        indent=1) + "\n", encoding="utf-8")
    # the whole results file, every run so far under this label, not only this call's tasks
    print(f"all {len(rows)} rows in {out.name}: " + json.dumps(summary(rows), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
