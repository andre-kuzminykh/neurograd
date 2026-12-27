"""The tools and the model a run's caller brings (NG-1201…1206): the engine works with a product's tools, instructions
and model while the calls are made by the product, where its rights and its keys are."""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

import pytest

from neuronium.caller import MAX_TOOLS, Exchange, check_model, check_tools
from neuronium.models.base import ModelError
from neuronium.serve.http import Api
from neuronium.transcript import ResumeRefused

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}
READ = {"name": "file_read", "description": "Read one of the company's files.", "risk": "read",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
WRITE = {"name": "file_write", "description": "Save a file.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}


def turn(*calls: tuple[str, dict[str, Any]], text: str = "") -> dict[str, Any]:
    return {"text": text, "tool_calls": [{"id": f"c{i}{n}", "name": n, "arguments": a} for i, (n, a) in enumerate(calls)]}


def offered(model: Any, purpose: str = "loop", i: int = 0) -> list[str]:
    return [t.name for t in [c for c in model.calls if c.purpose == purpose][i].tools]


# == from Python ============================================================================================

def test_the_loop_calls_the_callers_tools_and_reads_what_they_return(make_engine) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def call(name: str, args: dict[str, Any]) -> str:
        seen.append((name, args))
        return "Prices: box 2 900" if name == "file_read" else "saved"
    e, model = make_engine({"loop": [turn(("file_read", {"path": "prices.md"})),
                                     turn(("file_write", {"path": "offer.md", "content": "2 900"})), "Offer is ready."],
                            "verify": PASS}, NO_EXPLORE)
    r = e.run("Write the offer from the prices", mode="loop", tools=[READ, WRITE], call=call)
    assert r.ok and r.text() == "Offer is ready."
    assert seen == [("file_read", {"path": "prices.md"}), ("file_write", {"path": "offer.md", "content": "2 900"})]
    said = [m.content for m in model.calls[1].messages if m.role == "tool"]
    assert said == ["Prices: box 2 900"]
    # without ``toolset`` the workspace's own tools are there too
    assert {"file_read", "file_write", "fs_read"} <= set(offered(model))
    # the tools were this run's alone
    assert e.tools.get("file_read") is None and not e.exchanges


def test_a_caller_only_run_has_nothing_of_the_engines_own(make_engine, tmp_path) -> None:
    e, model = make_engine({"loop": ["Done."], "verify": PASS}, NO_EXPLORE)
    (e.workspace.project_root / "AGENTS.md").write_text("Speak like a pirate.", encoding="utf-8")
    e.remember("The safe's code is 4417.")
    e.run("Say what you can do", mode="loop", tools=[READ], call=lambda n, a: "", toolset="caller",
          instructions="You are Nr. Never name the supplier.")
    assert offered(model) == ["file_read", "delegate", "steps"]  # its caller's tool, and what the loop itself offers
    system, user = model.calls[0].messages[0].content, model.calls[0].messages[1].content
    assert "Never name the supplier" in system and "pirate" not in system
    assert "4417" not in user and str(e.workspace.project_root) not in user and "Permissions:" not in user


def test_the_instructions_reach_every_kind_of_call(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "llm", "prompt": "Write it", "after": []}], "output": "s1"}
    e, model = make_engine({"plan": plan, "answer": "Written.", "verify": PASS}, NO_EXPLORE)
    e.run("Write a post", mode="plan", tools=[READ], call=lambda n, a: "", toolset="caller",
          instructions="Prices are said with the period.")
    texts = {c.purpose: "\n".join(m.content for m in c.messages) for c in model.calls}
    assert {"plan", "verify"} <= set(texts)
    assert all(t.count("Prices are said with the period.") == 1 for t in texts.values()), \
        {p: t.count("Prices are said with the period.") for p, t in texts.items()}


def test_a_sub_agent_works_with_the_same_tools_and_instructions(make_engine) -> None:
    seen: list[str] = []

    def loop(req: Any) -> Any:
        sub = "Read the prices" in req.messages[-1].content and len(req.messages) == 2
        if any(m.role == "tool" for m in req.messages):
            return "It says 2 900."
        return turn(("file_read", {"path": "prices.md"})) if sub else turn(("delegate", {"task": "Read the prices"}))
    e, model = make_engine({"loop": loop, "verify": PASS}, NO_EXPLORE)
    r = e.run("What does the box cost?", mode="loop", tools=[READ], toolset="caller", instructions="You are Nr.",
              call=lambda n, a: seen.append(n) or "box 2 900", harness={"engine": "loop"})
    assert r.ok and seen == ["file_read"]
    systems = {c.messages[0].content.count("You are Nr.") for c in model.calls if c.purpose == "loop"}
    assert systems == {1}


def test_the_caller_decides_and_a_deny_rule_still_holds(make_engine) -> None:
    """``permissions.mode: ask`` asks no person about a caller's tool: its caller asks its own people."""
    def refuse(name: str, args: dict[str, Any]) -> str:
        raise PermissionError("Анна said no")
    e, model = make_engine({"loop": [turn(("file_write", {"path": "a.md", "content": "x"})), "I did not save it."],
                            "verify": PASS}, NO_EXPLORE)
    e.approver = lambda req: pytest.fail("the engine asked a person")
    e.run("Save a.md", mode="loop", tools=[WRITE], call=refuse)
    assert "Анна said no" in [m.content for m in model.calls[1].messages if m.role == "tool"][0]
    e2, model2 = make_engine({"loop": [turn(("file_write", {"path": "a.md", "content": "x"})), "Not allowed."],
                              "verify": PASS}, {**NO_EXPLORE, "permissions": {"deny": ["file_write"]}})
    e2.run("Save a.md", mode="loop", tools=[WRITE], call=lambda n, a: pytest.fail("a denied call ran"))
    assert "was not allowed" in [m.content for m in model2.calls[1].messages if m.role == "tool"][0]


def test_a_model_of_the_callers_serves_every_call_of_its_run(make_engine) -> None:
    from neuronium import ScriptedModel

    e, own = make_engine({"*": "from the engine's model"}, NO_EXPLORE)
    brought = ScriptedModel({"loop": "from the caller's model", "verify": PASS}, name="product-model")
    r = e.run("Say who answers", mode="loop", model=brought)
    assert r.text() == "from the caller's model" and not own.calls and brought.purposes() == ["loop", "verify"]
    assert not e.router.callers
    assert e.run("Say who answers", mode="loop").text() == "from the engine's model"


def test_a_run_may_name_a_model_of_the_config(make_engine) -> None:
    e, _ = make_engine({"*": "ok"}, {**NO_EXPLORE, "models": {"fast": {"name": "small"}}})
    r = e.run("Hello", mode="loop", model="fast", harness={"verify": False})
    assert r.ok
    with pytest.raises(ValueError, match="no model named 'slow'.*fast"):
        e.run("Hello", model="slow")


# == what a caller may bring ================================================================================

@pytest.mark.parametrize("tools,why", [
    ("file_read", "must be a list"),
    ([1], "tools\\[0\\] must be an object"),
    ([{"name": "read file"}], "letters, digits"),
    ([{"name": "delegate"}], "the engine's own"),
    ([{"name": "skill__x"}], "the engine's own"),
    ([READ, READ], "given twice"),
    ([{"name": "a", "parameters": {"type": "array"}}], "JSON schema of an object"),
    ([{"name": "a", "risk": "maybe"}], "risk must be one of"),
    ([{"name": "a", "timeout": -1}], "timeout must be between"),
    ([{"name": f"t{i}"} for i in range(MAX_TOOLS + 1)], "at most"),
])
def test_tools_that_are_not_tools_are_refused_with_the_reason(tools: Any, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        check_tools(tools)


def test_a_tool_with_nothing_said_of_it_is_one_that_acts() -> None:
    tool = check_tools([{"name": "send", "input_schema": {"properties": {"to": {"type": "string"}}}}])[0]
    assert tool["risk"] == "write" and tool["parameters"]["type"] == "object" and tool["description"] == "send"


def test_the_models_description_is_checked() -> None:
    assert check_model({"by": "caller"})["name"] == "caller"
    with pytest.raises(ValueError, match="context_window"):
        check_model({"by": "caller", "context_window": "big"})


# == over the API ===========================================================================================

class Product:
    """A product on the other side of the API: it follows a run's stream and answers its calls."""

    def __init__(self, api: Api, tools: dict[str, Callable[[dict], Any]] | None = None, model: Any = None) -> None:
        self.api, self.tools, self.model = api, tools or {}, model
        self.events: list[dict[str, Any]] = []
        self.refused: type[Exception] | tuple = ()  # what a tool raises when a person of the product said no

    def post(self, path: str, body: Any = None) -> tuple[int, Any]:
        r = self.api.dispatch("POST", path, json.dumps(body or {}).encode())
        return r.status, r.body

    def get(self, path: str) -> tuple[int, Any]:
        r = self.api.dispatch("GET", path)
        return r.status, r.body

    def start(self, **body: Any) -> str:
        status, out = self.post("/v1/runs", {"wait": False, "mode": "loop", **body})
        assert status == 202, out
        return out["run_id"]

    def follow(self, rid: str) -> dict[str, Any]:
        """The events until the run ends; each call answered in a thread of its own, as a product would."""
        after = self.events[-1]["id"] if self.events else 0
        for frame in self.api.dispatch("GET", f"/v1/runs/{rid}/stream?after={after}").stream:
            data = next((line[6:] for line in frame.decode().splitlines() if line.startswith("data: ")), "{}")
            ev = json.loads(data)
            if not ev:
                continue
            self.events.append(ev)
            if ev["type"] in ("tool.request", "model.request"):
                threading.Thread(target=self.serve, args=(rid, ev["data"]["id"]), daemon=True).start()
        return self.get(f"/v1/runs/{rid}")[1]["run"]

    def serve(self, rid: str, cid: str) -> None:
        status, call = self.get(f"/v1/runs/{rid}/calls/{cid}")
        assert status == 200, call
        if call["kind"] == "tool":
            try:
                answer: Any = {"content": self.tools[call["tool"]](call["args"])}
            except Exception as exc:
                answer = {"ok": False, "error": str(exc), **({"refused": True} if isinstance(exc, self.refused) else {})}
        else:
            answer = self.model(call)
        assert self.post(f"/v1/runs/{rid}/calls/{cid}", answer)[0] == 200

    def types(self) -> list[str]:
        return [e["type"] for e in self.events]


def script(turns: list[Any]) -> Callable[[dict[str, Any]], dict[str, Any]]:
    left = list(turns)

    def model(call: dict[str, Any]) -> dict[str, Any]:
        if call["purpose"] == "verify":
            return {"text": json.dumps(PASS), "usage": {"input": 5, "output": 5}}
        out = left.pop(0) if len(left) > 1 else left[0]
        return out if isinstance(out, dict) else {"text": out, "usage": {"input": 100, "output": 20, "cached": 60}}
    return model


def test_a_product_answers_the_calls_of_its_tools_and_its_model(engine) -> None:
    """NG-1202, NG-1204: over the API a run works with a product's tools and model; the engine holds no key and
    reaches no address."""
    product = Product(Api(engine), {"file_read": lambda a: f"text of {a['path']}"},
                      script([turn(("file_read", {"path": "a.md"}), ("file_read", {"path": "b.md"})), "Both read."]))
    rid = product.start(task="Read both files", tools=[READ], toolset="caller", instructions="You are Nr.",
                        model={"by": "caller", "name": "product/large", "context_window": 200000}, record=False)
    run = product.follow(rid)
    assert run["status"] == "ok" and run["output"] == "Both read."
    assert product.types().count("tool.request") == 2 and product.types().count("model.request") == 3
    results = [e["data"] for e in product.events if e["type"] == "llm.result"]
    assert results[1]["cached"] == 60 and results[1]["input"] == 100
    # the trace names the model's call, and does not hold a second copy of what it was asked
    asked = [e["data"] for e in product.events if e["type"] == "model.request"]
    assert all("messages" in d and isinstance(d["messages"], int) for d in asked)
    assert product.get(f"/v1/runs/{rid}/calls")[1] == {"calls": []}


def test_the_models_request_is_whole_and_in_plain_data(engine) -> None:
    asked: list[dict[str, Any]] = []

    def model(call: dict[str, Any]) -> dict[str, Any]:
        asked.append(call)
        return {"text": "Fine."}
    product = Product(Api(engine), {}, model)
    product.follow(product.start(task="How are you?", model={"by": "caller"}, toolset="caller",
                                 tools=[READ], harness={"verify": False, "max_depth": 0}))
    assert [m["role"] for m in asked[0]["messages"]] == ["system", "user"] and asked[0]["json"] is False
    assert [t["name"] for t in asked[0]["tools"]] == ["file_read", "steps"] and asked[0]["max_tokens"] == 4096
    assert "temperature" not in asked[0]


def test_a_failed_call_of_the_model_is_asked_again_only_when_it_may_pass(engine, monkeypatch) -> None:
    from neuronium.agent import loop

    monkeypatch.setattr(loop, "_pause", lambda *a, **k: None, raising=False)
    tries: list[int] = []

    def model(call: dict[str, Any]) -> dict[str, Any]:
        tries.append(1)
        return {"error": "busy", "transient": True, "status": 529} if len(tries) == 1 else {"text": "Now it works."}
    product = Product(Api(engine), {}, model)
    run = product.follow(product.start(task="Go", model={"by": "caller"}, harness={"verify": False}))
    assert run["output"] == "Now it works." and len(tries) == 2
    broke = Product(Api(engine), {}, lambda call: {"error": "the company's budget is spent"})
    run = broke.follow(broke.start(task="Go", model={"by": "caller"}, harness={"verify": False}))
    assert run["status"] == "failed" and "the company's budget is spent" in run["error"]
    assert broke.types().count("model.request") == 1


def test_a_refusal_is_words_the_model_reads(engine) -> None:
    said: list[str] = []

    def write(args: dict[str, Any]) -> str:
        raise PermissionError("the owner did not allow it")

    def model(call: dict[str, Any]) -> dict[str, Any]:
        results = [m["content"] for m in call["messages"] if m["role"] == "tool"]
        said.extend(results)
        return {"text": "I did not save it."} if results else turn(("file_write", {"path": "a", "content": "b"}))
    product = Product(Api(engine), {"file_write": write}, model)
    run = product.follow(product.start(task="Save", tools=[WRITE], model={"by": "caller"}, harness={"verify": False}))
    assert run["status"] == "ok" and "the owner did not allow it" in said[0]


def test_a_no_of_the_callers_person_is_final(engine) -> None:
    """Regression: an answer that said the person had refused the letter failed its check, went back to work, and the
    person was asked about the same letter again (NG-1209)."""
    asked: list[str] = []
    checks: list[str] = []

    def send(args: dict[str, Any]) -> str:
        asked.append(args["path"])
        raise PermissionError("Anna said no: not this week")

    def model(call: dict[str, Any]) -> dict[str, Any]:
        if call["purpose"] == "verify":
            checks.append(call["messages"][-1]["content"])
            return {"text": json.dumps({"pass": False, "score": 0.2, "issues": ["the letter is not sent"]})}
        done = any(m["role"] == "tool" for m in call["messages"])
        return {"text": "Anna said no, so I did not send it."} if done else turn(("file_write", {"path": "a", "content": "b"}))
    product = Product(Api(engine), {"file_write": send}, model)
    product.refused = PermissionError
    run = product.follow(product.start(task="Send the letter", tools=[WRITE], model={"by": "caller"},
                                       harness={"check_rounds": 2, "refine": False}))
    assert run["status"] == "ok" and run["output"] == "Anna said no, so I did not send it." and asked == ["a"]
    assert len(checks) == 1 and "- file_write: Anna said no: not this week" in checks[0]
    assert product.types().count("tool.denied") == 1 and "loop.sent_back" not in product.types()


def test_a_stopped_run_stops_waiting_for_its_caller(engine) -> None:
    api = Api(engine)
    product = Product(api)
    rid = product.start(task="Wait", tools=[READ], model={"by": "caller"})
    deadline = time.monotonic() + 5
    while not (open_ := product.get(f"/v1/runs/{rid}/calls")[1]["calls"]) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [c["kind"] for c in open_] == ["model"] and "messages" not in open_[0]
    assert product.post(f"/v1/runs/{rid}/cancel", {"reason": "stopped"})[0] == 200
    while rid in api.jobs and time.monotonic() < deadline:
        time.sleep(0.01)
    assert product.get(f"/v1/runs/{rid}")[1]["run"]["status"] == "cancelled"
    assert product.post(f"/v1/runs/{rid}/calls/{open_[0]['id']}", {"text": "late"})[0] == 404


def test_a_call_nobody_answers_ends_in_words(engine) -> None:
    said: list[str] = []

    def model(call: dict[str, Any]) -> dict[str, Any]:
        said.extend(m["content"] for m in call["messages"] if m["role"] == "tool")
        return {"text": "It gave no answer."} if said else turn(("file_write", {"path": "a", "content": "b"}))
    product = Product(Api(engine), {"file_write": lambda a: time.sleep(1)}, model)
    serve = product.serve
    product.serve = lambda rid, cid: None if cid in {c["id"] for c in product.get(  # type: ignore[method-assign]
        f"/v1/runs/{rid}/calls")[1]["calls"] if c["kind"] == "tool"} else serve(rid, cid)
    run = product.follow(product.start(task="Save", tools=[{**WRITE, "timeout": 0.3}], model={"by": "caller"},
                                       harness={"verify": False}))
    assert run["status"] == "ok" and "gave no answer within 0.3s" in said[0] and "may still have happened" in said[0]


def test_what_a_caller_sends_is_checked_before_the_run(engine) -> None:
    product = Product(Api(engine))
    for body, why in (({"tools": [READ]}, '"wait": false'), ({"model": {"by": "caller"}}, '"wait": false'),
                      ({"tools": "x", "wait": False}, "must be a list"),
                      ({"model": {"by": "me"}, "wait": False}, '"by": "caller"'),
                      ({"model": "absent"}, "no model named"), ({"toolset": "mine"}, "toolset must be"),
                      ({"instructions": ["x"]}, "instructions must be text")):
        status, out = product.post("/v1/runs", {"task": "Go", **body})
        assert status == 400 and why in out["error"], (body, out)
    assert product.get("/v1/runs")[1]["runs"] == []


def test_an_answer_is_taken_once_and_must_be_one(engine) -> None:
    ex, got = Exchange(), {}
    asked = threading.Event()
    t = threading.Thread(target=lambda: got.update(ex.ask(
        "tool", {"tool": "a", "args": {}}, run_id="r", emit=lambda *a, **k: asked.set(), event={}, limit=5,
        stopped=threading.Event()) or {}))
    t.start()
    assert asked.wait(5)
    cid = ex.pending()[0]["id"]
    with pytest.raises(ValueError, match="an answer to a tool"):
        ex.answer(cid, {"text": "?"})
    ex.answer(cid, {"content": {"rows": 3}})
    t.join(5)
    assert got["ok"] is True and got["content"] == {"rows": 3}
    with pytest.raises(ValueError, match="is over"):
        ex.answer(cid, {"content": "again"})
    with pytest.raises(LookupError):
        ex.answer("call_none", {"content": ""})


def test_a_person_the_caller_waited_for_does_not_spend_the_runs_time(make_engine) -> None:
    """Regression: an owner's yes that came after a quarter of an hour ended the run on its time budget."""
    from neuronium.events import Budget

    b = Budget(max_seconds=10)
    b.started -= 8
    b.give_back(6)
    assert 1.9 < b.max_seconds - b.left()["seconds"] < 2.5
    b.give_back(1000)  # never more than has passed
    assert b.left()["seconds"] <= 10


def test_the_person_adds_to_a_running_task(engine) -> None:
    product = Product(Api(engine))
    heard: list[str] = []
    go = threading.Event()

    def model(call: dict[str, Any]) -> dict[str, Any]:
        if any(m["role"] == "tool" for m in call["messages"]):
            heard.append(call["messages"][-1]["content"])
            return {"text": "Done with it."}
        return turn(("file_read", {"path": "a"}))
    product.model, product.tools = model, {"file_read": lambda a: go.wait(5) and "text"}
    rid = product.start(task="Read a", tools=[READ], model={"by": "caller"}, harness={"verify": False})
    t = threading.Thread(target=product.follow, args=(rid,))
    t.start()
    deadline = time.monotonic() + 5
    while "tool.request" not in product.types() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert product.post(f"/v1/runs/{rid}/say", {"text": "and count the words"})[0] == 200
    go.set()
    t.join(10)
    assert "and count the words" in heard[0]
    assert product.post(f"/v1/runs/{rid}/say", {"text": "too late"})[0] == 409


def test_a_run_not_recorded_leaves_nothing_learned_and_a_forgotten_one_leaves_nothing(engine) -> None:
    product = Product(Api(engine), {}, lambda call: {"text": "The box costs 2 900."})
    rid = product.start(task="What does the box cost?", model={"by": "caller"}, record=False, harness={"verify": False})
    product.follow(rid)
    assert engine.store.query("SELECT * FROM cases") == [] and not engine.has_memory()
    kept = product.start(task="What does the box cost?", model={"by": "caller"}, harness={"verify": False})
    product.follow(kept)
    assert engine.has_memory() and engine.store.query("SELECT * FROM transcript WHERE run_id=?", [kept])
    assert product.post(f"/v1/runs/{kept}/forget")[1]["forgotten"] is True
    for table in ("events", "transcript", "graphs", "cases"):
        assert engine.store.query(f"SELECT * FROM {table} WHERE run_id=?", [kept]) == [], table
    assert not engine.has_memory() and product.get(f"/v1/runs/{kept}")[0] == 404
    assert product.get(f"/v1/runs/{rid}")[0] == 200


def test_only_the_caller_continues_a_run_that_worked_with_its_tools(engine) -> None:
    """NG-1205: a run of the caller's tools that stopped goes on when the caller gives them again, and no server
    continues it by itself."""
    turns = iter([turn(("file_read", {"path": "a"})), {"error": "the line broke"}])
    product = Product(Api(engine), {"file_read": lambda a: "text of a"}, lambda call: next(turns))
    rid = product.start(task="Read a", tools=[READ], toolset="caller", model={"by": "caller"}, harness={"verify": False})
    assert product.follow(rid)["status"] == "failed"
    with pytest.raises(ResumeRefused, match="its caller's tools and model"):
        engine.resume(rid)
    assert product.post(f"/v1/runs/{rid}/resume", {"wait": False})[0] == 409
    seen: list[dict[str, Any]] = []
    product.model = lambda call: seen.append(call) or {"text": "It says: text of a."}
    status, out = product.post(f"/v1/runs/{rid}/resume", {"wait": False, "tools": [READ], "model": {"by": "caller"}})
    assert status == 202, out
    assert product.follow(rid)["output"] == "It says: text of a."
    assert "text of a" in [m["content"] for m in seen[0]["messages"] if m["role"] == "tool"][0]
    assert [t["name"] for t in seen[0]["tools"] if t["name"] != "delegate"] == ["file_read", "steps"]


def test_a_dead_server_does_not_continue_a_callers_run_by_itself(engine) -> None:
    engine.store.insert("runs", {"id": "run_dead", "root_id": "run_dead", "kind": "agent", "task": "x",
                                 "status": "running", "owner": "elsewhere:1", "lease_until": "2020-01-01T00:00:00+00:00",
                                 "carried": {"_caller": {"tools": ["file_read"]}}})
    engine.store.execute("INSERT INTO transcript (run_id, seq, role, content) VALUES ('run_dead', 0, 'user', 'x')")
    plan = engine.recover(auto=True)
    assert plan["resume"] == [] and "only the caller" in plan["skipped"][0]["reason"]


def test_two_runs_at_once_never_see_each_others_tools(engine) -> None:
    api = Api(engine)
    out: dict[str, dict[str, Any]] = {}

    def one(who: str) -> None:
        product = Product(api, {f"read_{who}": lambda a: f"the secret of {who}"},
                          lambda call: {"text": next((m["content"] for m in call["messages"] if m["role"] == "tool"), "")}
                          if any(m["role"] == "tool" for m in call["messages"])
                          else (names.setdefault(who, [t["name"] for t in call["tools"]]) and
                                turn((f"read_{who}", {}))))
        rid = product.start(task="Read it", tools=[{"name": f"read_{who}", "risk": "read"}], toolset="caller",
                            model={"by": "caller"}, harness={"verify": False, "max_depth": 0})
        out[who] = product.follow(rid)
    names: dict[str, list[str]] = {}
    threads = [threading.Thread(target=one, args=(w,)) for w in ("alfa", "beta")]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert names == {"alfa": ["read_alfa", "steps"], "beta": ["read_beta", "steps"]}
    assert {w: r["output"] for w, r in out.items()} == {"alfa": "the secret of alfa", "beta": "the secret of beta"}


def test_an_error_of_the_model_keeps_its_kind() -> None:
    from neuronium.caller import CallerModel
    from neuronium.events import Budget
    from neuronium.models.base import ContextOverflow, Message, ModelRequest

    class Now(Exchange):
        def __init__(self, answer: dict[str, Any] | None) -> None:
            super().__init__()
            self.given = answer

        def ask(self, *a: Any, **k: Any) -> Any:
            return self.given
    req = ModelRequest([Message("user", "hi")])
    made = lambda a: CallerModel({"by": "caller"}, Now(a), run_id="r", emit=lambda *x, **y: None, budget=Budget())  # noqa: E731
    with pytest.raises(ContextOverflow):
        made({"error": "too long", "overflow": True, "transient": False, "status": 400}).complete(req)
    with pytest.raises(ModelError) as late:
        made(None).complete(req)
    assert late.value.transient
