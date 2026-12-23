"""The τ² A/B driver on τ² itself, with no network and no key: run it before a paid pilot.

Both arms meet τ²'s real airline environment, orchestrator and evaluator. The models are scripted: Neuronium's
answers come from a local stand-in for the OpenAI API (so its own client, token counts and prompt-cache hits are the
ones a pilot reads), and τ²'s LiteLLM calls, the standard agent's and the customer's, from a function put in place
of LiteLLM's ``completion``. Each agent looks a customer up with a real airline tool before it answers.

    VENV/bin/python -m benchmarks.tau2_offline_check     # from the repository root, in the venv τ² is installed in

It checks what a pilot's numbers rest on: a row for each arm, tokens and prompt-cache hits counted on the right
side, the driver's prices equal to τ²'s own for the calls τ² prices, a budget that stops before the next task, and,
with ``--guard``, a call to change τ²'s database that Neuronium's check holds back never reaching it. Then the
settings of a second-round run (``--checklist --handoff --confirm-writes --verify-after writes --trials 2``), and
retail, whose reward asks τ²'s judge (scripted here too) and whose judge calls are priced apart, telecom (dual
control), learning on the train split and measuring what was learned on the test split (``--learn``, ``--lessons``),
the checked arm (τ²'s agent with Neuronium's check before writes), and the turns a
stronger model is asked again for (``--write-model``; ``--cascade``, for a call the agent's server wrote out as
text that Neuronium's reader of such calls could not take; one it could take costs no second call). Last, a retail
run
as on models you serve yourself: every model on the stand-in, τ²'s calls through LiteLLM's own ``completion``, no
key, the customer and τ²'s judge on one model (``--judge-config``).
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
CODE = {"tests": [{"condition": "the user id is known", "test": 'called("get_user_details", user_id=args.user_id)'},
                  {"condition": "the reservation was changed or cancelled first", "test": None}]}
WRITER = "gpt-4.1"  # --write-model: the model asked again for a turn that changes the database
DATED = {AGENT: "gpt-4.1-mini-2025-04-14", CUSTOMER: "gpt-5.2-2025-12-11"}  # as the provider answers
LOOKUP = {"name": "get_user_details", "arguments": json.dumps({"user_id": "mia_li_3668"})}
CERTIFICATE = {"name": "send_certificate", "arguments": json.dumps({"user_id": "mia_li_3668", "amount": 50})}
HOLD = {"allow": False, "reason": "The policy gives no certificate here.",
        "instead": "offer to change or cancel the reservation first"}
CHECKLIST = {"general": ["the user id is known"],
             "tools": {"send_certificate": ["the reservation was changed or cancelled first"]}}
RETAIL_LOOKUP = {"name": "get_user_details", "arguments": json.dumps({"user_id": "noah_brown_6181"})}
PHONE = {"name": "get_customer_by_phone", "arguments": json.dumps({"phone_number": "555-123-2002"})}  # telecom
STATUS_BAR = {"name": "check_status_bar", "arguments": "{}"}  # telecom: a tool of the customer's own phone
NO_ACCESS = "gpt-no-access"  # a model the stand-in refuses, as OpenAI refuses one the key may not use
JUDGE = "gpt-5.4-mini-2026-03-17"  # τ²'s judge of a conversation's assertions (DEFAULT_LLM_NL_ASSERTIONS)
USAGE = {"prompt_tokens": 3000, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 2048}}
PASS = {"pass": True, "score": 0.9, "issues": []}
SERVED_AGENT, SERVED = "local-agent", "local-7b"  # models "served locally": the agent's; the customer's and the judge's
MET = {"results": [{"expectedOutcome": "the assertion", "reasoning": "scripted", "metExpectation": True}]}
LESSON = "Before a change, read the reservation and tell the customer what it will cost."  # the reflector's


class FakeOpenAI(BaseHTTPRequestHandler):
    """Chat completions for Neuronium: a call of ``FIRST`` (a lookup), then an answer; where JSON is asked for, a
    passing check, a check before an action that holds it back, or the checklist read from the rules."""

    FIRST = LOOKUP
    GUARDS: list[str] = []  # the system prompt of each check before an action, in order
    BODIES: list[dict[str, Any]] = []  # each check's request, as the provider receives it
    READERS: list[dict[str, Any]] = []  # each request for a checklist of the rules
    CODERS: list[dict[str, Any]] = []  # each request for the checklist's tests (--rules-code)
    REFLECTORS: list[dict[str, Any]] = []  # each request for lessons from a failed train conversation (--learn)
    LOOPS: list[dict[str, Any]] = []  # each request of the agent's loop (it offers tools)
    SERVED: list[tuple[str | None, dict[str, Any]]] = []  # each request to a model "served locally", with its key
    WRITE_OUT = ""  # a model whose first turn writes its call out as text, as a server whose tool parser missed it
    WRITE_BROKEN = False  # and writes it so that no reader can take it (its JSON cut short)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        messages = body.get("messages") or []
        served = body.get("model") in (SERVED_AGENT, SERVED)
        if served:
            FakeOpenAI.SERVED.append((self.headers.get("Authorization"), body))
        if body.get("model") == NO_ACCESS:  # as OpenAI answers a model the key may not use
            out = json.dumps({"error": {"message": f"The model `{NO_ACCESS}` does not exist or you do not have "
                                                   "access to it.", "code": "model_not_found"}}).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        message: dict[str, Any] = {"role": "assistant", "content": "Your profile is on file."}
        if body.get("response_format"):
            system = str((messages[:1] or [{}])[0].get("content"))
            guard = "You are the GUARD" in system
            if guard:
                FakeOpenAI.GUARDS.append(system)
                FakeOpenAI.BODIES.append(body)
            if "RULES READER" in system:
                FakeOpenAI.READERS.append(body)
            if "RULES CODER" in system:
                FakeOpenAI.CODERS.append(body)
            reflector = "You are the REFLECTOR" in system
            if reflector:
                FakeOpenAI.REFLECTORS.append(body)
            judge = "expectedOutcomes" in json.dumps(messages)  # τ²'s judge of a conversation's assertions
            message["content"] = json.dumps(HOLD if guard else CHECKLIST if "RULES READER" in system
                                            else CODE if "RULES CODER" in system else MET if judge
                                            else {"lessons": [{"section": "pitfall", "text": LESSON,
                                                              "evidence": "it changed the booking at once"}]} if reflector
                                            else PASS)
        elif body.get("model") == SERVED and not body.get("tools"):  # the customer, as scripted_completion's
            message["content"] = "Hi, please look up my profile. My user id is noah_brown_6181." \
                if len(messages) <= 3 else "Thank you. ###STOP###"
        elif body.get("tools") and not any(m.get("role") == "tool" for m in messages):
            FakeOpenAI.LOOPS.append(body)
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_first", "type": "function", "function": self.FIRST}]}
            if body.get("model") == FakeOpenAI.WRITE_OUT:
                call = json.dumps({"name": self.FIRST["name"], "arguments": json.loads(self.FIRST["arguments"])})
                call = call[:-1] if FakeOpenAI.WRITE_BROKEN else call
                message = {"role": "assistant", "content": f"<tool_call>\n{call}\n</tool_call>"}
        elif body.get("tools"):
            FakeOpenAI.LOOPS.append(body)
        out = json.dumps({"id": "x", "object": "chat.completion", "model": body["model"] if served else DATED[AGENT],
                          "usage": USAGE,  # a local server reports the name it serves
                          "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args: Any) -> None:
        pass


STANDARD_FIRST: list[dict[str, str]] = []  # the standard agent's first calls, when a check is to judge them
AGENT_ASKED: list[list[Any]] = []  # the messages of each call of τ²'s standard agent


def scripted_completion(litellm: Any) -> Any:
    """LiteLLM's ``completion`` for τ²: the standard agent (it has tools) looks up, then answers; the customer
    opens, then ends the conversation, and with tools of its own (telecom) first checks its phone's status bar;
    τ²'s judge finds each assertion met."""
    def role(m: Any) -> Any:
        return m.get("role") if isinstance(m, dict) else getattr(m, "role", None)

    def completion(model: str, messages: list, tools: Any = None, **kw: Any) -> Any:
        name = model.split("/")[-1]
        offered = [t.get("function", {}).get("name") for t in tools or [] if isinstance(t, dict)]
        if name == JUDGE:
            message = {"role": "assistant", "content": json.dumps({"results": [
                {"expectedOutcome": "the assertion", "reasoning": "scripted", "metExpectation": True}]})}
        elif name == CUSTOMER and "check_status_bar" in offered and len(messages) > 3 \
                and not any(role(m) == "tool" for m in messages):  # dual control: the customer's own phone
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_status", "type": "function", "function": STATUS_BAR}]}
        elif name != CUSTOMER and tools and role(messages[-1]) != "tool":
            AGENT_ASKED.append(list(messages))
            first = STANDARD_FIRST or [LOOKUP if "get_user_details" in offered else PHONE]
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"call_{i}", "type": "function", "function": f} for i, f in enumerate(first)]}
        elif name != CUSTOMER and tools:
            AGENT_ASKED.append(list(messages))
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
    real = llm_utils.completion  # LiteLLM's own, for the run on models "served locally"
    llm_utils.completion = scripted = scripted_completion(litellm)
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
        # the checked arm: τ²'s own agent sends the certificate, and Neuronium's check, reading what it reads in
        # Neuronium's arm, holds it back before τ²; the agent reads Neuronium's words for it and goes on
        global STANDARD_FIRST
        STANDARD_FIRST = [CERTIFICATE]
        AGENT_ASKED.clear()
        bodies = len(FakeOpenAI.BODIES)
        try:
            tau2_agent.main(["--arm", "neuronium,standard,checked"] + common[2:]
                            + ["--tasks", "8", "--guard", "--label", "checked"])
        finally:
            STANDARD_FIRST = []
        [c] = tau2_agent.read_rows(out / "tau2-airline-checked-checked.jsonl")
        sim = json.loads((out / "tau2-airline-checked-checked" / "8.json").read_text())
        sent = [x["name"] for m in sim.get("messages") or [] for x in m.get("tool_calls") or []]
        reread = [str(m.get("content") if isinstance(m, dict) else getattr(m, "content", ""))
                  for m in (AGENT_ASKED[-1] if AGENT_ASKED else [])]
        check = json.dumps(FakeOpenAI.BODIES[-1]["messages"]) if len(FakeOpenAI.BODIES) > bodies else ""
        expect(c.get("guard_checks") == 1 and c.get("guard_blocked") == 1 and "send_certificate" not in sent
               and not c.get("error") and c["termination"] == "user_stop"
               and any(t.startswith("NOT DONE: send_certificate was not run") and HOLD["instead"] in t
                       for t in reread),
               "checked arm: τ²'s agent's certificate is held back before τ², and the agent reads Neuronium's words")
        expect("Airline Agent Policy" in check and "please look up my profile" in check
               and "send_certificate" in check,
               "checked arm: the check reads the policy, the conversation and the customer's turn, as in "
               "Neuronium's arm")
        expect(c.get("check_calls") == 1 and c["model_calls"] == 3 and (c.get("agent_cost") or 0) > 0
               and c["agent_cost"] == tau2_agent.price(c["by_model"], litellm.model_cost),
               "checked arm: the check's call is counted and priced with the agent's own two")
        report = json.loads((out / "tau2-airline-checked.summary.json").read_text())
        expect([(p["first"], p["second"]) for p in report.get("pairs") or []]
               == [("neuronium", "standard"), ("neuronium", "checked"), ("standard", "checked")]
               and report["paired"]["second"] == "standard" and report["arms"]["checked"].get("guard_blocked") == 1,
               "checked arm: the summary pairs every two arms")
        STANDARD_FIRST = [LOOKUP, CERTIFICATE]  # one answer with a read and a write: the read goes to τ²
        AGENT_ASKED.clear()
        try:
            tau2_agent.main(["--arm", "checked"] + common[2:] + ["--tasks", "8", "--guard", "--label", "mixed"])
        finally:
            STANDARD_FIRST = []
        [c] = tau2_agent.read_rows(out / "tau2-airline-mixed-checked.jsonl")
        sim = json.loads((out / "tau2-airline-mixed-checked" / "8.json").read_text())
        sent = [x["name"] for m in sim.get("messages") or [] for x in m.get("tool_calls") or []]
        answered = [m for m in (AGENT_ASKED[-1] if AGENT_ASKED else []) if (m.get("role") if isinstance(m, dict)
                                                                            else getattr(m, "role", "")) == "tool"]
        expect(sent == ["get_user_details"] and c.get("guard_blocked") == 1 and len(answered) == 2
               and not c.get("error"),
               "checked arm: in one answer the read the check lets through reaches τ², and the agent reads its result "
               "and the held write's answer together")
        try:
            tau2_agent.main(["--arm", "checked"] + common[2:] + ["--tasks", "8", "--label", "unguarded"])
            refused = ""
        except SystemExit as exc:
            refused = str(exc)
        expect("check before writes (--guard" in refused, "the checked arm without --guard stops at once")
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
        read = json.dumps(FakeOpenAI.BODIES[-1]["messages"])
        expect("Airline Agent Policy" in read and "characters cut" not in read[:200],
               "guard replay: the check reads the policy and the conversation, as a run is given them")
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
        # a check on a model the key may not use: the driver stops before the first conversation, saying why
        model["roles"]["guard"]["name"] = NO_ACCESS
        (out / "no-access.json").write_text(json.dumps(model))
        try:
            tau2_agent.main(["--arm", "neuronium", "--config", str(out / "no-access.json")] + common[6:]
                            + ["--tasks", "8", "--guard", "--label", "no-access"])
            said = ""
        except SystemExit as exc:
            said = str(exc)
        expect("guard (gpt-no-access): ModelError" in said and "do not have access" in said
               and not (out / "tau2-airline-no-access-neuronium.jsonl").exists(),
               "a model the key cannot use stops the pilot before any conversation, with the provider's words")
        replay = tau2_guard_replay.main(["--config", str(out / "model.json"), "--pilot", "unchecked", "--budget", "1",
                                         "--checklist", "--label", "checklist"]
                                        + (["--tau2", str(root)] if (root / "data").is_dir() else []))
        [c] = replay["calls_checked"]
        expect(len(FakeOpenAI.READERS) == 1 and replay.get("checklist") is True and not c["allowed"]
               and c.get("instead") == HOLD["instead"]
               and len(list((out / "tau2-airline-guard-replay-checklists").glob("*.json"))) == 1,
               "guard replay --checklist: the policy read into a checklist once, the held call's advice kept")
        # the second round's settings, two trials: the checklist made once, the check's advice back in the loop,
        # the yes asked before a change (not before a hand-off, which is checked), each trial a row and a file
        FakeOpenAI.FIRST = CERTIFICATE
        read_before = len(FakeOpenAI.READERS)
        tau2_agent.main(["--arm", "neuronium"] + common[2:] + [
            "--tasks", "8", "--guard", "--handoff", "--checklist", "--confirm-writes", "--verify-after", "writes",
            "--trials", "2", "--label", "v2"])
        rows2 = tau2_agent.read_rows(out / "tau2-airline-v2-neuronium.jsonl")
        expect([r.get("trial", 0) for r in rows2] == [0, 1] and not any(r.get("error") for r in rows2)
               and all((out / "tau2-airline-v2-neuronium" / f"{n}.json").exists() for n in ("8", "8.t1")),
               "--trials 2: a row and a conversation file for each trial")
        kept = list((out / "tau2-airline-v2-checklists").glob("*.json"))
        reader = (FakeOpenAI.READERS[-1:] or [{}])[0].get("messages") or [{}]
        expect(len(FakeOpenAI.READERS) == read_before + 1 and len(kept) == 1
               and [r.get("checklists") for r in rows2] == [[kept[0].stem]] * 2,
               "--checklist: the rules are read into a checklist once, kept, and used by every conversation")
        expect("transfer_to_human_agents" in str(reader[-1].get("content")),
               "--handoff: the hand-off is among the calls checked")
        expect(str(FakeOpenAI.BODIES[-1]["messages"][-1]["content"]).endswith(
            "- the user id is known\n- the reservation was changed or cancelled first\n"),
            "--checklist: the check judges the conditions of the call's tool")
        told = [str(m.get("content")) for b in FakeOpenAI.LOOPS[-2:] for m in b.get("messages") or []]
        expect(any(f"What to do instead: {HOLD['instead']}." in t for t in told),
               "a held call tells the agent what to do instead")
        import re
        named = re.search(r"changes records \(([^)]*)\)", str(FakeOpenAI.LOOPS[-1]["messages"][0]["content"]))
        expect(bool(named) and "send_certificate" in named.group(1)
               and "transfer_to_human_agents" not in named.group(1),
               "--confirm-writes: the yes is asked before a change of the records, not before a hand-off")
        report = json.loads((out / "tau2-airline-v2.summary.json").read_text())
        arm = report["arms"]["neuronium"]
        expect(report.get("trials") == 2 and report.get("checklist") is True and arm.get("trials") == 2
               and set(arm.get("pass_hat") or {}) == {"1", "2"}, "the summary gives the trials and pass^k")
        FakeOpenAI.FIRST = LOOKUP  # a turn that only reads: the check after it is left out
        tau2_agent.main(["--arm", "neuronium"] + common[2:] + ["--tasks", "8", "--guard", "--verify-after", "writes",
                                                               "--label", "quiet"])
        [q] = tau2_agent.read_rows(out / "tau2-airline-quiet-neuronium.jsonl")
        expect(q.get("checks_skipped") == 1 and "verify" not in (q.get("purposes") or {}) and not q.get("error"),
               "--verify-after writes: a turn that only read is not checked again")
        # retail: the reward asks τ²'s judge, whose calls are metered, priced, and counted in the row's cost
        FakeOpenAI.FIRST = RETAIL_LOOKUP
        tau2_agent.main(["--arm", "neuronium", "--domain", "retail"] + common[2:] + ["--tasks", "2", "--budget", "1",
                                                                                     "--label", "retail"])
        [r] = tau2_agent.read_rows(out / "tau2-retail-retail-neuronium.jsonl")
        sim = json.loads((out / "tau2-retail-retail-neuronium" / "2.json").read_text())
        judged = (sim.get("reward_info") or {}).get("nl_assertions") or []
        expect(r.get("reward") is not None and not r.get("error") and r["tool_calls"] >= 1 and bool(judged),
               "retail: a conversation on τ²'s retail tools, its assertions judged")
        expect(r.get("judge_calls") == 1 and (r.get("judge_cost") or 0) > 0
               and abs(r["cost"] - (r["agent_cost"] + r["user_cost"] + r["judge_cost"])) < 1e-6,
               f"retail: the judge's call is priced apart and counted in the cost ({r.get('judge_cost')})")
        report = json.loads((out / "tau2-retail-retail.summary.json").read_text())
        expect(report["arms"]["neuronium"].get("judge_cost") == round(r["judge_cost"], 4),
               "retail: the summary keeps the judge's dollars")
        # telecom, dual control: the customer checks their own phone with τ²'s tools for it, the agent uses the
        # operator's; both arms, scored on the end state, the files named after a safe form of the long task ids
        from tau2.runner import get_tasks

        from benchmarks import tau2_show
        tid = str(get_tasks("telecom", task_split_name="test")[0].id)
        FakeOpenAI.FIRST = PHONE
        tau2_agent.main(["--domain", "telecom", "--split", "test"] + common + ["--tasks", tid, "--budget", "1",
                                                                                "--label", "telecom"])
        for arm in tau2_agent.ARMS:
            [t] = tau2_agent.read_rows(out / f"tau2-telecom-telecom-{arm}.jsonl")
            path = out / f"tau2-telecom-telecom-{arm}" / f"{tau2_agent.file_name(tid)}.json"
            sim = json.loads(path.read_text()) if path.exists() else {}
            calls = [(m.get("role"), c["name"]) for m in sim.get("messages") or [] for c in m.get("tool_calls") or []]
            answered = [m for m in sim.get("messages") or [] if m.get("role") == "tool"
                        and m.get("requestor") == "user" and not m.get("error")]
            expect(t["termination"] == "user_stop" and not t.get("error") and t["reward"] is not None
                   and ("assistant", "get_customer_by_phone") in calls and ("user", "check_status_bar") in calls
                   and len(answered) == 1 and "env_assertions" in (sim.get("reward_info") or {})
                   and not any(n == "check_status_bar" for r, n in calls if r == "assistant"),
                   f"telecom, {arm}: the agent calls the operator's tools, the customer their phone's, and the "
                   "end state is scored")
        tau2_show.PILOT = out
        shown = tau2_show.show("telecom", "telecom", list(tau2_agent.ARMS), [tid], out, 120, 80, brief=True)
        expect(shown.count("customer call: check_status_bar") == 2 and "not run" not in shown,
               "telecom: tau2_show finds both conversations by the task's id and marks the customer's own calls")
        # --learn on the train split: the verdict of τ²'s checks that code computes teaches the playbook, kept in
        # the label's lessons file; --lessons then gives the lessons, frozen, to a conversation on the test split
        FakeOpenAI.FIRST = LOOKUP
        train = next(t for t in get_tasks("airline", task_split_name="train")
                     if any(a.name.startswith(("book_", "cancel_", "update_")) for a in
                            t.evaluation_criteria.actions or []))
        tau2_agent.main(["--arm", "neuronium", "--split", "train"] + common[2:] + [
            "--tasks", str(train.id), "--trials", "2", "--learn", "--label", "learn"])
        rows = tau2_agent.read_rows(out / "tau2-airline-learn-neuronium.jsonl")
        book = json.loads((out / "tau2-airline-learn-lessons.json").read_text())
        [lesson] = book["lessons"]
        asked = str((FakeOpenAI.REFLECTORS[:1] or [{}])[0].get("messages"))
        first, second = rows
        expect(len(rows) == 2 and first["learn"]["verdict"] == 0.0 and not first.get("lessons_shown")
               and [p["status"] for p in first["learn"]["proposals"]] == ["applied"]
               and lesson["text"] == LESSON and lesson["status"] == "active"
               and book["learned_on"] == [str(train.id)] * 2 and (first.get("purposes") or {}).get("reflect") == 1,
               "--learn: a train conversation the database check fails teaches a lesson, through the learner's gate, "
               "and the row pays for the reflection")
        expect("The checks computed by code found: the records at the end are not what the task required" in asked
               and "One sequence of calls that reaches the right end state" in asked
               and f"agent: {train.evaluation_criteria.actions[0].name}(" in asked and "Airline Agent Policy" in asked,
               "--learn: the reflector reads the policy, the conversation, what the checks found and τ²'s reference "
               "calls")
        expect(second.get("lessons_shown") == [lesson["id"]] and second["learn"].get("counted") == [lesson["id"]]
               and lesson["harmful"] == 1,
               "--learn: the next conversation is shown the lesson, and its failed verdict counts against it")
        report = json.loads((out / "tau2-airline-learn.summary.json").read_text())
        expect(report.get("learn") is True and report["lessons"]["active"] == 1
               and report["arms"]["neuronium"]["learned"] == {"verdicts": 2, "failed": 2, "lessons_proposed": 2,
                                                              "lessons_applied": 2, "retired": 0, "errors": 0},
               "--learn: the summary counts the verdicts, the lessons and the lessons file")
        reflected, before = len(FakeOpenAI.REFLECTORS), (out / "tau2-airline-learn-lessons.json").read_bytes()
        FakeOpenAI.LOOPS.clear()
        test = str(get_tasks("airline", task_split_name="test")[0].id)
        lessons = str(out / "tau2-airline-learn-lessons.json")
        tau2_agent.main(["--split", "test"] + common + ["--tasks", test, "--lessons", lessons, "--label", "learned"])
        [m] = tau2_agent.read_rows(out / "tau2-airline-learned-neuronium.jsonl")
        [st] = tau2_agent.read_rows(out / "tau2-airline-learned-standard.jsonl")
        told = [str(msg.get("content")) for b in FakeOpenAI.LOOPS for msg in b.get("messages") or []]
        report = json.loads((out / "tau2-airline-learned.summary.json").read_text())
        expect(m.get("lessons_shown") == [lesson["id"]] and "learn" not in m and any(LESSON in t for t in told)
               and "lessons_shown" not in st and len(FakeOpenAI.REFLECTORS) == reflected
               and (out / "tau2-airline-learn-lessons.json").read_bytes() == before
               and report["lessons"]["active"] == 1 and report.get("learn") is False,
               "--lessons: a test conversation's agent is given the lessons, frozen: nothing is counted or learned, "
               "and the standard arm is untouched")
        refused = []
        for args in (["--split", "train", "--tasks", str(train.id), "--lessons", lessons],
                     ["--split", "test", "--tasks", test, "--learn"]):
            try:
                tau2_agent.main(["--arm", "neuronium"] + common[2:] + args + ["--label", "refused"])
                refused.append("")
            except SystemExit as exc:
                refused.append(str(exc))
        expect("learned on τ²'s train split" in refused[0] and "test split stays unseen" in refused[1]
               and not (out / "tau2-airline-refused-neuronium.jsonl").exists(),
               "lessons are never measured on a train task, and --learn never runs on the test split")
        # --compute: Neuronium's calculator beside the domain's tools; its calls stay inside Neuronium
        FakeOpenAI.FIRST = {"name": "calc", "arguments": json.dumps({"expression": "min(46.85, 46.66)"})}
        FakeOpenAI.LOOPS.clear()
        tau2_agent.main(["--arm", "neuronium", "--domain", "retail"] + common[2:] + ["--tasks", "2", "--budget", "1",
                                                                                     "--compute", "--label", "calc"])
        [c] = tau2_agent.read_rows(out / "tau2-retail-calc-neuronium.jsonl")
        sim = json.loads((out / "tau2-retail-calc-neuronium" / "2.json").read_text())
        sent = [t.get("name") for m in sim.get("messages") or [] for t in m.get("tool_calls") or []]
        offered = [t["function"]["name"] for t in FakeOpenAI.LOOPS[0].get("tools") or []]
        system = str(FakeOpenAI.LOOPS[0]["messages"][0].get("content"))
        answered = [m for m in FakeOpenAI.LOOPS[1:] for m in m.get("messages") or [] if m.get("role") == "tool"]
        expect("calc" in offered and "calculate" in offered and "with calc, not in your head" in system
               and "calc" not in sent and not c.get("error") and any(m.get("content") == "46.66" for m in answered)
               and json.loads((out / "tau2-retail-calc.summary.json").read_text()).get("compute") is True,
               "--compute: calc is offered beside τ²'s tools, answers inside Neuronium, and τ² never sees it")
        # --write-model: a turn whose call changes the database is asked again of roles.writer's model
        FakeOpenAI.FIRST = CERTIFICATE
        FakeOpenAI.LOOPS.clear()
        (out / "writer.json").write_text(json.dumps({**json.loads((out / "model.json").read_text()),
                                                     "roles": {"writer": {"name": WRITER}}}))
        mixed = ["--arm", "neuronium", "--config", str(out / "writer.json"), "--user-config", str(out / "user.json"),
                 "--tasks", "8", "--budget", "1", "--guard"]
        tau2_agent.main(mixed + ["--write-model", "--label", "writer"])
        [w] = tau2_agent.read_rows(out / "tau2-airline-writer-neuronium.jsonl")
        report = json.loads((out / "tau2-airline-writer.summary.json").read_text())
        asked = [(b.get("model"), [t["function"]["name"] for t in b.get("tools") or []]) for b in FakeOpenAI.LOOPS]
        expect(len(asked) >= 2 and [m for m, _ in asked[:2]] == [AGENT, WRITER] and asked[0][1] == asked[1][1]
               and w.get("guard_blocked") == 1 and not w.get("error") and report.get("write_model") is True
               and report.get("neuronium_roles") == {"writer": {"name": WRITER}},
               "--write-model: the turn that sends a certificate is asked again of the writer's model, with the "
               "same tools, and its call is the one the check judges")
        try:
            tau2_agent.main(["--arm", "neuronium"] + common[2:] + ["--tasks", "8", "--write-model", "--label", "nw"])
            refused = ""
        except SystemExit as exc:
            refused = str(exc)
        expect("needs a writer role" in refused, "--write-model with no writer role in the config stops at once")
        # --cascade: a call the agent's server left in its words, well formed, is read from them by Neuronium's
        # adapter: it is made with no second model call, and the cascade has nothing to send on
        FakeOpenAI.FIRST, FakeOpenAI.WRITE_OUT = LOOKUP, AGENT
        FakeOpenAI.LOOPS.clear()
        (out / "cascade.json").write_text(json.dumps({**json.loads((out / "model.json").read_text()),
                                                      "roles": {"cascade": {"name": WRITER}}}))
        try:
            tau2_agent.main(["--arm", "neuronium", "--config", str(out / "cascade.json"), "--user-config",
                             str(out / "user.json"), "--tasks", "8", "--budget", "1", "--cascade",
                             "--label", "read"])
        finally:
            FakeOpenAI.WRITE_OUT = ""
        [k] = tau2_agent.read_rows(out / "tau2-airline-read-neuronium.jsonl")
        sim = json.loads((out / "tau2-airline-read-neuronium" / "8.json").read_text())
        sent = [c["name"] for m in sim.get("messages") or [] for c in m.get("tool_calls") or []]
        said = [str(m.get("content")) for m in sim.get("messages") or [] if m.get("role") == "assistant"]
        expect(WRITER not in [b.get("model") for b in FakeOpenAI.LOOPS] and sent == ["get_user_details"]
               and not any("<tool_call>" in t for t in said) and not k.get("cascaded") and not k.get("error"),
               "--cascade: a well-formed call the agent's server wrote out as text is read from it and made, with no "
               "second model call, and never reaches the customer as words")
        # one written so that it cannot be read is asked again of roles.cascade's model
        FakeOpenAI.WRITE_OUT, FakeOpenAI.WRITE_BROKEN = AGENT, True
        FakeOpenAI.LOOPS.clear()
        try:
            tau2_agent.main(["--arm", "neuronium", "--config", str(out / "cascade.json"), "--user-config",
                             str(out / "user.json"), "--tasks", "8", "--budget", "1", "--cascade",
                             "--label", "cascade"])
        finally:
            FakeOpenAI.WRITE_OUT, FakeOpenAI.WRITE_BROKEN = "", False
        [k] = tau2_agent.read_rows(out / "tau2-airline-cascade-neuronium.jsonl")
        sim = json.loads((out / "tau2-airline-cascade-neuronium" / "8.json").read_text())
        sent = [c["name"] for m in sim.get("messages") or [] for c in m.get("tool_calls") or []]
        said = [str(m.get("content")) for m in sim.get("messages") or [] if m.get("role") == "assistant"]
        report = json.loads((out / "tau2-airline-cascade.summary.json").read_text())
        expect([b.get("model") for b in FakeOpenAI.LOOPS[:2]] == [AGENT, WRITER] and sent == ["get_user_details"]
               and not any("<tool_call>" in t for t in said) and k.get("cascaded") == 1 and not k.get("error")
               and k["cascades"][0]["faults"] == ["a call written as text (<tool_call>), not made"]
               and report.get("cascade") is True
               and report["arms"]["neuronium"].get("cascade_faults") == {"call written as text": 1},
               "--cascade: a call the agent's server wrote out as text no reader could take is made by the cascade's "
               "model, reaches τ², and never reaches the customer as words; the row and the summary count it")
        try:
            tau2_agent.main(["--arm", "neuronium"] + common[2:] + ["--tasks", "8", "--cascade", "--label", "nk"])
            refused = ""
        except SystemExit as exc:
            refused = str(exc)
        expect("needs a cascade role" in refused, "--cascade with no cascade role in the config stops at once")
        # --rules-code: the checklist's tests, written once, hold a certificate for a user nobody looked up
        FakeOpenAI.FIRST = CERTIFICATE
        guards = len(FakeOpenAI.GUARDS)
        tau2_agent.main(["--arm", "neuronium"] + common[2:] + ["--tasks", "8", "--budget", "1", "--guard",
                                                               "--checklist", "--rules-code", "--label", "code"])
        [k] = tau2_agent.read_rows(out / "tau2-airline-code-neuronium.jsonl")
        sim = json.loads((out / "tau2-airline-code-neuronium" / "8.json").read_text())
        sent = [c["name"] for m in sim.get("messages") or [] for c in m.get("tool_calls") or []]
        kept = list((out / "tau2-airline-code-checklists").glob("*.code.*.json"))
        report = json.loads((out / "tau2-airline-code.summary.json").read_text())
        expect(k.get("code_blocked") == 1 and len(FakeOpenAI.GUARDS) == guards and "send_certificate" not in sent
               and len(FakeOpenAI.CODERS) == 1 and len(kept) == 1 and not k.get("error")
               and [g.get("by") for g in k.get("guards") or []] == ["code"]
               and report.get("rules_code") is True and report["arms"]["neuronium"].get("code_blocked") == 1,
               "--rules-code: the tests are written once and kept, and one the records show false holds the "
               "certificate with no model's check")
        try:
            tau2_agent.main(["--arm", "neuronium"] + common[2:] + ["--tasks", "8", "--rules-code", "--label", "nc"])
            refused = ""
        except SystemExit as exc:
            refused = str(exc)
        expect("needs --checklist" in refused, "--rules-code with no checklist stops at once")
        # tau2_rules_check: the tests written before a run from the train split, then put to its expected actions
        from benchmarks import tau2_rules_check
        coders = len(FakeOpenAI.CODERS)
        made = tau2_rules_check.main(["--domain", "airline", "--label", "vet", "--config", str(out / "model.json"),
                                      "--handoff", "--write"])
        folder = out / "tau2-airline-vet-checklists"
        files = sorted(folder.glob("*.code.*.json"))
        expect(len(FakeOpenAI.CODERS) - coders == len(made["written"]) == len(files) >= 5
               and made["verdicts"]["held"] > 0 and made["verdicts"]["false"] == 0,
               f"rules check --write: each checked tool's tests written once from the train split's results "
               f"({made['written']}) and none false on its expected calls ({made['verdicts']})")
        booked = next(f for f in files if json.loads(f.read_text())["tool"] == "book_reservation")
        data = json.loads(booked.read_text())
        data["tests"].append({"condition": "a wrong test", "test": 'args.user_id == "nobody"'})
        booked.write_text(json.dumps(data))
        again = tau2_rules_check.main(["--domain", "airline", "--label", "vet", "--prune"])
        kept = json.loads(booked.read_text())["tests"][-1]
        expect(again["before_pruning"]["calls_held_back"] > 0 and again["pruned"] == 1 and kept["test"] is None
               and kept["was"] == 'args.user_id == "nobody"' and kept["pruned"].startswith("false on train task")
               and again["verdicts"]["false"] == 0 and len(FakeOpenAI.CODERS) - coders == len(made["written"]),
               "rules check --prune: a test false on an expected call is set to null in its file, with the case")
        readers, coders = len(FakeOpenAI.READERS), len(FakeOpenAI.CODERS)
        FakeOpenAI.FIRST = CERTIFICATE
        tau2_agent.main(["--arm", "neuronium"] + common[2:] + ["--tasks", "8", "--budget", "1", "--guard", "--handoff",
                                                               "--checklist", "--rules-code", "--label", "vet"])
        [v] = tau2_agent.read_rows(out / "tau2-airline-vet-neuronium.jsonl")
        expect(len(FakeOpenAI.READERS) == readers and len(FakeOpenAI.CODERS) == coders and v.get("code_blocked") == 1
               and not v.get("error"), "a conversation reads the checklist and the tests written before it, and "
               "they hold the certificate: no reader, no coder, no model's check")
        # every model served locally, as on the owner's own GPU: Neuronium on the stand-in with no key; the standard
        # agent, the customer and τ²'s judge through τ²'s own LiteLLM to it, the customer and the judge on one model
        from tau2.evaluator import evaluator_nl_assertions

        FakeOpenAI.FIRST = RETAIL_LOOKUP
        FakeOpenAI.SERVED.clear()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        served = {"api_base": base, "api_key": "local"}  # any word: a server of your own takes it
        free = {"input_cost_per_token": 0.0, "cache_read_input_token_cost": 0.0, "output_cost_per_token": 0.0}
        files = {"local-model": {"model": {"provider": "openai-compatible", "name": SERVED_AGENT, "base_url": base,
                                           "temperature": 0, "retries": 0}},
                 "local-agent": {"llm": f"openai/{SERVED_AGENT}", "llm_args": {**served, "temperature": 0}},
                 "local-user": {"llm": f"openai/{SERVED}", "llm_args": {**served, "temperature": 0.7}},
                 "local-judge": {"llm": f"openai/{SERVED}", "llm_args": {**served, "temperature": 0,
                                                                         "response_format": {"type": "json_object"}}},
                 "local-prices": {SERVED_AGENT: free, SERVED: free}}
        for name, data in files.items():
            (out / f"{name}.json").write_text(json.dumps(data))
        key = os.environ.pop("OPENAI_API_KEY", None)  # none is needed
        llm_utils.completion = real
        try:
            tau2_agent.main(["--arm", "neuronium,standard", "--domain", "retail", "--tasks", "2", "--label", "local",
                             "--config", str(out / "local-model.json"), "--agent-config", str(out / "local-agent.json"),
                             "--user-config", str(out / "local-user.json"), "--judge-config",
                             str(out / "local-judge.json"), "--prices", str(out / "local-prices.json")])
        finally:
            llm_utils.completion = scripted
            if key is not None:
                os.environ["OPENAI_API_KEY"] = key
        local = [r for arm in tau2_agent.ARMS for r in tau2_agent.read_rows(out / f"tau2-retail-local-{arm}.jsonl")]
        report = json.loads((out / "tau2-retail-local.summary.json").read_text())
        expect(len(local) == 2 and all(r.get("reward") is not None and not r.get("error") and r["tool_calls"] >= 1
                                       for r in local),
               f"every model served locally, no key: both arms' conversations ran on retail and were scored "
               f"({[r.get('error') for r in local]})")
        expect(all(r.get("judge_calls") == 1 and r.get("user_input_tokens", 0) > 0 for r in local),
               "local: τ²'s judge on the customer's own model is metered as the judge, the customer as the customer")
        expect(all(r.get("cost") == 0 and r.get("judge_cost") == 0 for r in local) and report.get("budget") is None,
               "local: a model you serve costs $0 under the name its server reports, and no budget is needed")
        expect(report.get("judge") == {"llm": f"openai/{SERVED}", "llm_args": {
            "api_base": base, "temperature": 0, "response_format": {"type": "json_object"}}},
               "local: the summary records τ²'s judge, without its key")
        keys = {(body.get("model"), auth) for auth, body in FakeOpenAI.SERVED}
        judged = [body for _, body in FakeOpenAI.SERVED if "expectedOutcomes" in json.dumps(body.get("messages"))]
        customer = [body for _, body in FakeOpenAI.SERVED if body.get("model") == SERVED and body not in judged]
        expect(keys == {(SERVED_AGENT, None), (SERVED_AGENT, "Bearer local"), (SERVED, "Bearer local")},
               "local: Neuronium sends its server no key, τ²'s LiteLLM the word it was given "
               f"({sorted(keys, key=str)})")
        expect(len(judged) == 2 and all(b.get("response_format") == {"type": "json_object"} for b in judged)
               and customer and all(b.get("temperature") == 0.7 and "seed" in b for b in customer),
               "local: the judge is asked for a JSON object; the customer samples at its temperature, seeded by τ²")
        expect(evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS == JUDGE
               and evaluator_nl_assertions.generate is llm_utils.generate,
               "local: τ²'s own judge is put back after the run")
        try:  # the calls above were scripted: a real one needs LiteLLM to know the judge's provider
            provider = litellm.get_llm_provider(JUDGE)[1]
        except Exception as exc:  # noqa: BLE001 - LiteLLM's own error, reported
            provider = f"{type(exc).__name__}"
        expect(provider == "openai", f"retail: LiteLLM can send τ²'s judge its calls ({provider})")
    server.shutdown()
    print("all checks passed" if not failures else f"{len(failures)} checks failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
