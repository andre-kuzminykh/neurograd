"""The τ² A/B driver on τ² itself, with no network and no key: run it before a paid pilot.

Both arms meet τ²'s real airline environment, orchestrator and evaluator. The models are scripted: Neuronium's
answers come from a local stand-in for the OpenAI API (so its own client, token counts and prompt-cache hits are the
ones a pilot reads), and τ²'s LiteLLM calls, the standard agent's and the customer's, from a function put in place
of LiteLLM's ``completion``. Each agent looks a customer up with a real airline tool before it answers.

    VENV/bin/python -m benchmarks.tau2_offline_check     # from the repository root, in the venv τ² is installed in

It checks what a pilot's numbers rest on: a row for each arm, tokens and prompt-cache hits counted on the right
side, the driver's prices equal to τ²'s own for the calls τ² prices, a budget that stops before the next task, and,
with ``--guard``, a call to change τ²'s database that Neuronium's check holds back never reaching it.
Its files go to a temporary directory; nothing is written to ``results``.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

AGENT, CUSTOMER = "gpt-4.1-mini", "gpt-5.2"
DATED = {AGENT: "gpt-4.1-mini-2025-04-14", CUSTOMER: "gpt-5.2-2025-12-11"}  # as the provider answers
LOOKUP = {"name": "get_user_details", "arguments": json.dumps({"user_id": "mia_li_3668"})}
CERTIFICATE = {"name": "send_certificate", "arguments": json.dumps({"user_id": "mia_li_3668", "amount": 50})}
HOLD = {"allow": False, "reason": "The policy gives no certificate here."}
USAGE = {"prompt_tokens": 3000, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 2048}}
PASS = {"pass": True, "score": 0.9, "issues": []}


class FakeOpenAI(BaseHTTPRequestHandler):
    """Chat completions for Neuronium: a call of ``FIRST`` (a lookup), then an answer; where JSON is asked for, a
    passing check, or a check before an action that holds it back."""

    FIRST = LOOKUP
    GUARDS: list[str] = []  # the system prompt of each check before an action, in order
    BODIES: list[dict[str, Any]] = []  # each check's request, as the provider receives it

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        messages = body.get("messages") or []
        message: dict[str, Any] = {"role": "assistant", "content": "Your profile is on file."}
        if body.get("response_format"):
            system = str((messages[:1] or [{}])[0].get("content"))
            guard = "You are the GUARD" in system
            if guard:
                FakeOpenAI.GUARDS.append(system)
                FakeOpenAI.BODIES.append(body)
            message["content"] = json.dumps(HOLD if guard else PASS)
        elif body.get("tools") and not any(m.get("role") == "tool" for m in messages):
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_first", "type": "function", "function": self.FIRST}]}
        out = json.dumps({"id": "x", "object": "chat.completion", "model": DATED[AGENT], "usage": USAGE,
                          "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args: Any) -> None:
        pass


def scripted_completion(litellm: Any) -> Any:
    """LiteLLM's ``completion`` for τ²: the standard agent (it has tools) looks up, then answers; the customer
    opens, then ends the conversation."""
    def completion(model: str, messages: list, tools: Any = None, **kw: Any) -> Any:
        name = model.split("/")[-1]
        if tools and (messages[-1].get("role") if isinstance(messages[-1], dict) else None) != "tool":
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_lookup", "type": "function", "function": LOOKUP}]}
        elif tools:
            message = {"role": "assistant", "content": "Your profile is on file."}
        else:
            text = "Hi, please look up my profile. My user id is mia_li_3668." if len(messages) <= 3 \
                else "Thank you. ###STOP###"
            message = {"role": "assistant", "content": text}
        return litellm.ModelResponse(model=DATED.get(name, name), choices=[
            {"index": 0, "finish_reason": "stop", "message": message}], usage=litellm.Usage(**USAGE))
    return completion


def main() -> int:
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"  # the stand-in is local
    os.environ["NEURONIUM_BENCH_PASS_ENV"] = "TAU2_CHECK_KEY"  # the only key the engine sees: not a real one
    os.environ["TAU2_CHECK_KEY"] = "offline-check"
    import litellm
    from tau2.utils import llm_utils

    from benchmarks import tau2_agent

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    llm_utils.completion = scripted_completion(litellm)
    failures: list[str] = []

    def expect(ok: bool, what: str) -> None:
        print(("ok    " if ok else "FAIL  ") + what, flush=True)
        if not ok:
            failures.append(what)

    with tempfile.TemporaryDirectory(prefix="tau2-check-") as tmp:
        out = Path(tmp)
        tau2_agent.PILOT = out
        (out / "model.json").write_text(json.dumps({"model": {
            "provider": "openai", "name": AGENT, "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "api_key_env": "TAU2_CHECK_KEY", "temperature": 0, "retries": 0}}))
        (out / "agent.json").write_text(json.dumps({"llm": AGENT, "llm_args": {"temperature": 0}}))
        (out / "user.json").write_text(json.dumps({"llm": CUSTOMER, "llm_args": {"reasoning_effort": "low"}}))
        common = ["--arm", "neuronium,standard", "--config", str(out / "model.json"), "--agent-config",
                  str(out / "agent.json"), "--user-config", str(out / "user.json")]
        tau2_agent.main(common + ["--tasks", "8", "--budget", "1", "--label", "check"])
        rows = {arm: tau2_agent.read_rows(out / f"tau2-airline-check-{arm}.jsonl") for arm in tau2_agent.ARMS}
        expect(all(len(r) == 1 for r in rows.values()), "one row for each arm")
        n, s = rows["neuronium"][0], rows["standard"][0]
        for arm, row in (("neuronium", n), ("standard", s)):
            expect(row["termination"] == "user_stop" and not row.get("error"), f"{arm}: the customer ended it")
            expect(row["tool_calls"] >= 1, f"{arm}: the lookup reached τ²'s airline tools")
            expect(row["user_input_tokens"] > 0 and row["user_cached_tokens"] > 0,
                   f"{arm}: the customer's tokens and cache hits are counted")
            expect(row["user_cost"] is not None and abs(row["user_cost"] - (row["tau2_user_cost"] or 0)) < 1e-5,
                   f"{arm}: the customer's price equals τ²'s own ({row['user_cost']} and {row['tau2_user_cost']})")
            expect(bool(row.get("tau2_commit")) and bool(row.get("commit")), f"{arm}: both commits recorded")
        expect(n["model_calls"] >= 2 and n["cached_tokens"] == 2048 * n["model_calls"],
               "neuronium: every call's tokens and cache hits come from its provider's answers")
        priced = tau2_agent.price(n["by_model"], litellm.model_cost)
        expect(n["agent_cost"] is not None and n["agent_cost"] > 0 and n["agent_cost"] == priced,
               f"neuronium: its calls are priced ({n['agent_cost']})")
        expect(s["model_calls"] == 2 and s["cached_tokens"] == 4096, "standard: its two calls counted on its side")
        expect(s["agent_cost"] is not None and abs(s["agent_cost"] - (s["tau2_agent_cost"] or 0)) < 1e-5,
               f"standard: its price equals τ²'s own ({s['agent_cost']} and {s['tau2_agent_cost']})")
        report = json.loads((out / "tau2-airline-check.summary.json").read_text())
        expect(report.get("paired", {}).get("tasks") == 1, "the summary pairs the arms")
        tau2_agent.main(common + ["--tasks", "8,10", "--budget", "0.000001", "--label", "budget"])
        rows = {arm: tau2_agent.read_rows(out / f"tau2-airline-budget-{arm}.jsonl") for arm in tau2_agent.ARMS}
        report = json.loads((out / "tau2-airline-budget.summary.json").read_text())
        expect(all(len(r) == 1 for r in rows.values()) and bool(report.get("stopped")),
               "a budget stops the driver before the next task, both arms at the same task")
        FakeOpenAI.FIRST = CERTIFICATE  # Neuronium sends a certificate first, and its check holds it back
        tau2_agent.main(["--arm", "neuronium"] + common[2:] + ["--tasks", "8", "--guard", "--label", "guard"])
        [g] = tau2_agent.read_rows(out / "tau2-airline-guard-neuronium.jsonl")
        sim = json.loads((out / "tau2-airline-guard-neuronium" / "8.json").read_text())
        sent = [c["name"] for m in sim.get("messages") or [] for c in m.get("tool_calls") or []]
        expect(g.get("guard_checks") == 1 and g.get("guard_blocked") == 1 and "send_certificate" not in sent
               and not g.get("error"), "--guard: a write the check holds back never reaches τ²'s database")
        expect([(x.get("allowed"), str(x.get("action")).split(" ")[0]) for x in g.get("guards") or []]
               == [(False, "send_certificate")], "--guard: the row keeps what each check judged and its reason")
        report = json.loads((out / "tau2-airline-guard.summary.json").read_text())
        expect(report.get("guard") is True and report["arms"]["neuronium"].get("guard_blocked") == 1,
               "--guard: the summary says the check ran and what it held back")
        # with no check, the certificate reaches τ²; the replay puts that recorded call to the check afterwards
        tau2_agent.main(["--arm", "neuronium"] + common[2:] + ["--tasks", "8", "--label", "unchecked"])
        import tau2

        from benchmarks import tau2_guard_replay
        root = Path(tau2.__file__).resolve().parents[2]  # the checkout τ² is installed from, with its tasks
        replay = tau2_guard_replay.main(["--config", str(out / "model.json"), "--pilot", "unchecked", "--budget", "1",
                                         "--variant", "engine", "--variant", "conditions"]
                                        + (["--tau2", str(root)] if (root / "data").is_dir() else []))
        checked = [(c["variant"], c["source"], c["tool"], c["expected"], c["allowed"], c["reason"])
                   for c in replay["calls_checked"]]
        expect(checked == [(v, "unchecked-neuronium", "send_certificate", False, False, HOLD["reason"])
                           for v in ("engine", "conditions")]
               and all(replay["by_variant"][v]["all"]["unexpected_held"] == 1 for v in ("engine", "conditions"))
               and (replay["cost"] or 0) > 0 and (out / "tau2-airline-guard-replay-unchecked.json").exists(),
               "guard replay: a recorded write is checked again by each variant, scored against the task, priced")
        sent = FakeOpenAI.GUARDS[-2:]  # the two checks' system prompts: the engine's, then the variant's
        expect(len(sent) == 2 and sent[0] != sent[1] and "three steps" in sent[1],
               "guard replay: a variant replaces the check's instructions, and only for its own check")
        # JUDGE: the check on a reasoning model of its own (roles.guard), the agent's model unchanged
        model = json.loads((out / "model.json").read_text())
        model["roles"] = {"guard": {"name": "gpt-5-mini", "temperature": None, "token_param": "max_completion_tokens",
                                    "reasoning_effort": "low"}}
        (out / "judge.json").write_text(json.dumps(model))
        tau2_guard_replay.main(["--config", str(out / "judge.json"), "--pilot", "unchecked", "--budget", "1",
                                "--label", "judge"] + (["--tau2", str(root)] if (root / "data").is_dir() else []))
        body = FakeOpenAI.BODIES[-1]
        expect(body.get("model") == "gpt-5-mini" and "temperature" not in body and body.get("reasoning_effort") == "low"
               and "max_completion_tokens" in body and "max_tokens" not in body,
               "JUDGE: the check goes to its own reasoning model with that model's parameters")
    server.shutdown()
    print("all checks passed" if not failures else f"{len(failures)} checks failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
