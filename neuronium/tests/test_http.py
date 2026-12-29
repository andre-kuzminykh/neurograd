"""The HTTP API the UI talks to: routes, auth, approvals, streaming, confinement — mostly without a socket."""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from neuronium.serve.http import Api, build_server, is_loopback

TOKEN = "test-token-123"


@pytest.fixture
def api(engine):
    return Api(engine, token=TOKEN, cors="http://ui.local", approval_timeout=5)


def call(api: Api, method: str, path: str, body=None, token: str | None = TOKEN, **headers):
    hdrs = {"Authorization": f"Bearer {token}"} if token else {}
    hdrs.update(headers)
    resp = api.dispatch(method, path, json.dumps(body).encode() if body is not None else b"", hdrs)
    return resp.status, resp.body, resp


def test_health_is_open_and_everything_else_needs_the_token(api) -> None:
    assert call(api, "GET", "/v1/health", token=None)[0] == 200
    assert call(api, "GET", "/v1/info", token=None)[0] == 401
    assert call(api, "GET", "/v1/info", token="wrong")[0] == 401
    status, body, _ = call(api, "GET", "/v1/info")
    assert status == 200 and body["model"]["offline"] is True


def test_info_says_what_serves_each_role_and_never_a_key(make_engine) -> None:
    e, _ = make_engine(config={"model": {"api_key_env": "PLANNER_KEY"},
                               "roles": {"critic": {"temperature": 0.0, "seed": 7},
                                         "planner": {"provider": "anthropic", "name": "strong"}}})
    status, body, _ = call(Api(e, token=TOKEN), "GET", "/v1/info")
    roles = body["model"]["role_models"]
    assert status == 200 and roles["critic"] == {"provider": "openai", "name": "test-model", "temperature": 0.0,
                                                 "seed": 7, "max_tokens": 2048, "timeout": 120}
    assert roles["planner"] == {"provider": "anthropic", "name": "strong"}  # another provider inherits nothing
    assert "PLANNER_KEY" not in json.dumps(body)


def test_route_index_and_errors(api) -> None:
    status, body, _ = call(api, "GET", "/v1")
    paths = {r["path"] for r in body["routes"]}
    assert "/v1/runs" in paths and "/v1/approvals/(?P<aid>[^/]+)" in paths
    assert call(api, "GET", "/v1/nothing")[0] == 404
    assert call(api, "GET", "/v1/ask")[0] == 405
    assert call(api, "POST", "/v1/runs", {})[0] == 400
    resp = api.dispatch("POST", "/v1/runs", b"not json", {"Authorization": f"Bearer {TOKEN}"})
    assert resp.status == 400 and "JSON" in resp.body["error"]


def test_cors_only_for_the_configured_origin(api) -> None:
    _, _, resp = call(api, "GET", "/v1/health", token=None, Origin="http://ui.local")
    assert resp.headers["Access-Control-Allow-Origin"] == "http://ui.local"
    _, _, resp = call(api, "GET", "/v1/health", token=None, Origin="http://evil.example")
    assert "Access-Control-Allow-Origin" not in resp.headers
    assert api.dispatch("OPTIONS", "/v1/runs", b"", {"Origin": "http://ui.local"}).status == 204


def test_run_feedback_and_review_cycle(api) -> None:
    status, run, _ = call(api, "POST", "/v1/runs", {"task": "Name two primes"})
    assert status == 200 and run["status"] == "ok"
    rid = run["run_id"]
    status, got, _ = call(api, "GET", f"/v1/runs/{rid}")
    assert got["run"]["task"] == "Name two primes" and got["graph"]["status"] == "ok" and not got["running"]
    assert call(api, "GET", f"/v1/runs/{rid}/graph")[1]["mermaid"].startswith("graph TD")
    events = call(api, "GET", f"/v1/runs/{rid}/events")[1]
    assert events["events"][0]["type"] == "run.start" and events["last"] == events["events"][-1]["id"]
    later = call(api, "GET", f"/v1/runs/{rid}/events?after={events['last']}")[1]
    assert later["events"] == []
    status, fb, _ = call(api, "POST", f"/v1/runs/{rid}/feedback", {"rating": "-", "comment": "explain why"})
    assert status == 200 and {p["kind"] for p in fb["learn"]["proposals"]} == {"eval_add", "playbook_add"}
    proposals = call(api, "GET", "/v1/proposals")[1]["proposals"]
    assert len(proposals) == 2 and call(api, "GET", f"/v1/proposals/{proposals[0]['id']}")[0] == 200
    lesson = call(api, "GET", "/v1/playbook")[1]["items"][0]
    assert call(api, "POST", f"/v1/playbook/{lesson['id']}", {"status": "retired"})[1]["status"] == "retired"
    assert call(api, "GET", "/v1/runs?kind=agent")[1]["runs"][0]["id"] == rid
    assert call(api, "GET", "/v1/runs")[1]["runs"][0]["kind"] == "learn"  # learning is a run too


def test_async_run_stream_replays_and_ends(api) -> None:
    status, started, _ = call(api, "POST", "/v1/runs", {"task": "Write a haiku", "wait": False})
    assert status == 202
    rid = started["run_id"]
    for _ in range(200):
        if call(api, "GET", f"/v1/runs/{rid}")[1]["run"]["status"] != "running":
            break
        time.sleep(0.01)
    _, _, resp = call(api, "GET", f"/v1/runs/{rid}/stream")
    frames = b"".join(resp.stream).decode()
    kinds = [line[7:] for line in frames.splitlines() if line.startswith("event: ")]
    assert kinds[0] == "run.start" and "run.end" in kinds and kinds[-1] == "end"


def test_the_stream_of_a_run_that_ends_just_now_has_its_end(api, engine) -> None:
    """Regression: a run's row says it is over a moment before its last event is written, and a stream opened between the
    two closed without ``run.end``."""
    rid = engine.runs.start("Write a haiku", kind="agent")
    engine.store.update("runs", {"id": rid}, {"status": "ok"})  # the first half of Runs.end
    frames = call(api, "GET", f"/v1/runs/{rid}/stream")[2].stream
    assert b"event: run.start" in next(frames)
    late = threading.Timer(0.1, lambda: engine.events.emit(rid, "run.end", status="ok"))
    late.start()
    kinds = [line[7:] for line in b"".join(frames).decode().splitlines() if line.startswith("event: ")]
    assert kinds == ["run.end", "end"]
    seen = engine.events.of_run(rid)[-1]["id"]  # and whoever has read it all gets an end, not a wait for ever
    assert b"".join(call(api, "GET", f"/v1/runs/{rid}/stream?after={seen}")[2].stream) == b"event: end\ndata: {}\n\n"


def test_graph_run_with_an_approval_over_the_api(api, engine) -> None:
    graph = {"steps": [{"id": "w", "kind": "tool", "tool": "fs_write", "args": {"path": "out.txt", "content": "hi"}}],
             "output": "w"}
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("r", call(api, "POST", "/v1/runs",
                                                                      {"task": "write", "graph": graph})))
    t.start()
    pending = []
    for _ in range(300):
        pending = call(api, "GET", "/v1/approvals")[1]["approvals"]
        if pending:
            break
        time.sleep(0.01)
    assert pending and pending[0]["kind"] == "tool" and "fs_write" in pending[0]["prompt"]
    status, answered, _ = call(api, "POST", f"/v1/approvals/{pending[0]['id']}", {"answer": "allow"})
    assert status == 200 and answered["status"] == "allowed"
    t.join(10)
    assert result["r"][1]["status"] == "ok" and (engine.workspace.project_root / "out.txt").read_text() == "hi"
    assert call(api, "POST", f"/v1/approvals/{pending[0]['id']}", {"answer": "allow"})[0] == 409


def test_unanswered_approval_is_denied(engine) -> None:
    api = Api(engine, approval_timeout=0.05)
    graph = {"steps": [{"id": "w", "kind": "tool", "tool": "fs_write", "args": {"path": "o.txt", "content": "x"}}],
             "output": "w"}
    status, run, _ = call(api, "POST", "/v1/runs", {"task": "write", "graph": graph}, token=None)
    assert run["status"] == "failed" and "not allowed" in run["error"]
    assert call(api, "GET", "/v1/approvals?status=expired", token=None)[1]["approvals"]


def test_a_loops_question_answered_late_over_the_api_reaches_it_and_one_left_open_is_withdrawn(make_engine) -> None:
    """NG-803: a run's question waits in the queue; answered after the run went on, it reaches the loop's next
    request; still open when the run ends, it is withdrawn, and an answer to it is refused."""
    from neuronium.tools.base import Tool, schema

    ask = {"tool_calls": [{"name": "ask_person", "arguments": {"question": "Which colour?", "options": ["red", "blue"],
                                                               "wait_seconds": 0}}]}
    e, model = make_engine({"loop": [ask, {"tool_calls": [{"name": "pause", "arguments": {}}]}, "Blue.",
                                     ask, "Red, on an assumption."],
                            "verify": {"pass": True, "score": 1.0, "issues": []}}, {"learn": {"explore": False}})
    api = Api(e, token=TOKEN, approval_timeout=5)
    answered = threading.Event()
    e.events.subscribe(lambda ev: answered.set() if ev["type"] == "question.answered" else None)
    asked: list[dict] = []

    def pause(args: dict, t) -> str:  # the person answers over the API while the run does other work
        [item] = call(api, "GET", "/v1/approvals")[1]["approvals"]
        asked.append(item)
        assert call(api, "POST", f"/v1/approvals/{item['id']}", {"answer": "blue"})[0] == 200
        assert answered.wait(5)
        return "paused"
    e.tools.add(Tool("pause", "Wait a moment.", schema({}), pause))
    status, run, _ = call(api, "POST", "/v1/runs", {"task": "Paint the fence", "mode": "loop"})
    assert status == 200 and run["status"] == "ok" and run["output"] == "Blue."
    assert asked[0]["kind"] == "question" and asked[0]["prompt"] == "Which colour?\nOptions: red · blue"
    late = [c for c in model.calls if c.purpose == "loop"][2].messages[-1].content
    assert late.startswith("The person has now answered your earlier question") and late.endswith(
        "): blue\nWhere you went on with an assumption that this answer changes, correct what you did.")
    status, run, _ = call(api, "POST", "/v1/runs", {"task": "Paint the gate", "mode": "loop"})
    assert status == 200 and run["output"] == "Red, on an assumption."
    [left] = call(api, "GET", "/v1/approvals?status=withdrawn")[1]["approvals"]
    assert left["run_id"] == run["run_id"] and call(api, "GET", "/v1/approvals")[1]["approvals"] == []
    status, body, _ = call(api, "POST", f"/v1/approvals/{left['id']}", {"answer": "red"})
    assert status == 409 and "withdrawn" in body["error"]
    assert [ev["type"] for ev in e.events.of_run(run["run_id"]) if ev["type"].startswith("approval.")] == [
        "approval.request", "approval.withdrawn"]


def test_what_a_run_changed_in_the_folder_over_the_api(make_engine) -> None:
    """NG-306: the run's answer and GET /v1/runs/{id}/changes both say what it changed, from any run of its tree."""
    write = {"tool_calls": [{"name": "fs_write", "arguments": {"path": "a.txt", "content": "x\ny\n"}}]}
    e, _ = make_engine({"loop": [write, "Done."], "verify": {"pass": True, "score": 1.0, "issues": []}},
                       {"learn": {"explore": False}})
    api = Api(e, token=TOKEN, approval_timeout=5)
    e.approver = lambda request: True  # the person allows the write
    status, run, _ = call(api, "POST", "/v1/runs", {"task": "Write a.txt", "mode": "loop"})
    assert status == 200 and run["changes"]["files"] == [{"path": "a.txt", "change": "added", "size_before": None,
                                                          "size_after": 4, "added": 2, "removed": 0}]
    status, body, _ = call(api, "GET", f"/v1/runs/{run['run_id']}/changes")
    assert status == 200 and body["run_id"] == run["run_id"] and body["running"] is False
    assert {k: v for k, v in body["changes"].items() if k != "depth"} == run["changes"]
    status, run, _ = call(api, "POST", "/v1/runs", {"task": "Say hello", "mode": "loop"})
    assert call(api, "GET", f"/v1/runs/{run['run_id']}/changes")[1]["changes"] is None  # it changed nothing
    assert call(api, "GET", "/v1/runs/run_nope/changes")[0] == 404


def test_the_steps_a_run_works_by_are_in_its_view(make_engine) -> None:
    """NG-704: the list the tool loop's model keeps, as it now stands; null for a run that keeps none."""
    def steps(*items: tuple[str, str]) -> dict[str, Any]:
        return {"name": "steps", "arguments": {"steps": [{"state": s, "what": w} for s, w in items]}}
    look = {"name": "fs_list", "arguments": {}}
    e, _ = make_engine({"loop": [{"tool_calls": [steps(("now", "List the files"), ("next", "Count them"), ("next", "Say it")), look]},
                                 {"tool_calls": [steps(("done", "List the files"), ("now", "Count them"), ("next", "Say it")), look]},
                                 "None."],
                        "verify": {"pass": True, "score": 1.0, "issues": []}}, {"learn": {"explore": False}})
    api = Api(e, token=TOKEN, approval_timeout=5)
    run = call(api, "POST", "/v1/runs", {"task": "Count the files", "mode": "loop"})[1]
    got = call(api, "GET", f"/v1/runs/{run['run_id']}")[1]["steps"]
    assert (got["n"], got["of"]) == (2, 3) and got["steps"] == [
        {"id": "step1", "what": "List the files", "state": "done"}, {"id": "step2", "what": "Count them", "state": "done"},
        {"id": "step3", "what": "Say it", "state": "next"}]  # the model answered before it marked the last one
    run = call(api, "POST", "/v1/runs", {"task": "Say hello", "mode": "loop"})[1]
    assert call(api, "GET", f"/v1/runs/{run['run_id']}")[1]["steps"] is None


def test_invalid_graph_is_refused(api) -> None:
    graph = {"steps": [{"id": "x", "kind": "tool", "tool": "no_such_tool"}], "output": "x"}
    status, body, _ = call(api, "POST", "/v1/runs", {"task": "t", "graph": graph})
    assert status == 400 and "unknown tool" in body["error"]


def test_memory_routes_and_confinement(api, engine) -> None:
    status, rep, _ = call(api, "POST", "/v1/ingest", {"text": "Acme Corp was founded by Jane Roe.", "source": "a.txt"})
    assert status == 200 and rep["chunks"] == 1
    (engine.workspace.project_root / "docs").mkdir()
    (engine.workspace.project_root / "docs" / "b.md").write_text("Beta Ltd is in Porto.")
    assert call(api, "POST", "/v1/ingest", {"path": "docs"})[1]["files"] == 1
    assert call(api, "POST", "/v1/ingest", {"path": "../../etc"})[0] == 403
    ans = call(api, "POST", "/v1/ask", {"question": "Who founded Acme Corp?"})[1]
    assert "Jane Roe" in ans["answer"] and ans["evidence"]
    assert call(api, "GET", "/v1/graph/search?q=Porto")[1]["hits"]
    node = call(api, "GET", "/v1/graph/find?name=Jane%20Roe")[1]["nodes"][0]
    assert call(api, "GET", f"/v1/graph/nodes/{node['id']}")[1]["neighbors"]
    assert call(api, "GET", "/v1/graph/export?format=mermaid")[1]["mermaid"].startswith("graph")
    assert call(api, "POST", "/v1/remember", {"text": "Deploys happen on Tuesday."})[0] == 200


def test_skill_routes(api) -> None:
    graph = {"steps": [{"id": "n", "kind": "code", "code": "list.count", "args": {"items": "{{task}}"}}], "output": "n"}
    status, sk, _ = call(api, "POST", "/v1/skills", {"name": "count", "graph": graph, "description": "count items"})
    assert status == 201 and sk["status"] == "confirmed"
    assert call(api, "GET", "/v1/skills")[1]["skills"][0]["name"] == "count"
    assert call(api, "GET", "/v1/skills/count")[1]["versions"][0]["version"] == 1
    assert call(api, "POST", "/v1/skills/count/rollback")[0] == 409
    assert call(api, "POST", "/v1/skills/count/status", {"status": "retired"})[1]["status"] == "retired"
    run = call(api, "POST", "/v1/runs", {"task": "a\nb\nc", "skill": "count"})[1]
    assert run["status"] == "failed"  # a retired skill is not used


def test_cancel_route(api) -> None:
    assert call(api, "POST", "/v1/runs/run_nope/cancel", {})[0] == 404


def test_server_binding_rules(engine) -> None:
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("localhost")
    assert not is_loopback("0.0.0.0")
    with pytest.raises(ValueError, match="allow-remote"):
        build_server(engine, host="0.0.0.0", port=0)
    with pytest.raises(ValueError, match="token"):
        build_server(engine, host="0.0.0.0", port=0, allow_remote=True)


def test_a_port_that_is_taken_is_said_in_words(engine) -> None:
    """Regression: `neuronium serve` on a port of another program ended with a traceback."""
    import socket

    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        with pytest.raises(ValueError, match=f"cannot listen on 127.0.0.1:{port} .*--port"):
            build_server(engine, host="127.0.0.1", port=port)


def test_over_a_real_socket(engine, monkeypatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    server, api = build_server(engine, host="127.0.0.1", port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base + "/v1/health") as r:
            assert json.loads(r.read())["ok"] is True
        req = urllib.request.Request(base + "/v1/runs", data=json.dumps({"task": "hi"}).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with opener.open(req) as r:
            rid = json.loads(r.read())["run_id"]
        with opener.open(f"{base}/v1/runs/{rid}/stream") as r:
            assert r.headers["Content-Type"] == "text/event-stream"
            assert b"event: end" in r.read()
    finally:
        server.shutdown()
        server.server_close()


def _route_forms(pattern: str) -> list[str]:
    """A route's regex as the documentation writes it: each parameter is ``{…}``; a parameter that is one of a
    few words may also be written as each of them."""
    path = pattern.rstrip("$")
    forms = [path]
    for group in re.finditer(r"\(\?P<\w+>([^)]*)\)", path):
        body = group.group(1)
        words = body.split("|") if re.fullmatch(r"[a-z_]+(\|[a-z_]+)+", body) else []
        forms = [f.replace(group.group(0), w, 1) for f in forms for w in (["{}"] + words)]
    return forms


def test_every_route_is_documented_and_every_documented_route_exists(api) -> None:
    """docs/API.md is the contract a UI and other clients are built from: it lists every route the server has,
    and no route it does not."""
    doc = (Path(__file__).resolve().parents[1] / "docs" / "API.md").read_text(encoding="utf-8")
    documented = {(m, re.sub(r"\{[^}]*\}", "{}", p)) for m, p in re.findall(r"\b(GET|POST) (/[^\s`?|)]*)", doc)}
    served = {(m, f) for m, rx, _, _ in api.routes for f in _route_forms(rx.pattern)}
    missing = sorted(f"{m} {_route_forms(rx.pattern)[0]}" for m, rx, _, _ in api.routes
                     if not any((m, f) in documented for f in _route_forms(rx.pattern)))
    stale = sorted(f"{m} {p}" for m, p in documented if (m, p) not in served)
    assert not missing, "routes missing from docs/API.md:\n" + "\n".join(missing)
    assert not stale, "docs/API.md documents routes the server does not have:\n" + "\n".join(stale)


def _stopped_run(e, task: str = "Count the jars") -> str:
    """A run of the tool loop whose process died after its first words were written (NG-504)."""
    import socket
    import subprocess
    import sys

    from neuronium.models.base import Message
    from neuronium.transcript import Transcript

    ctx = e.open_run(task)
    Transcript(e.store, ctx.run_id).sync([Message("system", "You work with tools."), Message("user", task)])
    e.live.pop(ctx.run_id, None)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    e.runs.set(ctx.run_id, owner=f"{socket.gethostname()}:{gone.pid}")
    return ctx.run_id


def test_resume_route_goes_on_with_a_stopped_run(make_engine) -> None:
    e, _ = make_engine({"loop": ["Done after the stop.", "Done too."], "verify": {"pass": True, "score": 1.0,
                                                                                   "issues": []}},
                       {"learn": {"explore": False}})
    api = Api(e, token=TOKEN)
    rid = _stopped_run(e)
    status, body, _ = call(api, "POST", f"/v1/runs/{rid}/resume", {})
    assert status == 200 and body["run_id"] == rid and body["status"] == "ok" and body["output"] == "Done after the stop."
    status, body, _ = call(api, "POST", f"/v1/runs/{rid}/resume", {})
    assert status == 409 and "finished" in body["error"]
    assert call(api, "POST", "/v1/runs/run_nope/resume", {})[0] == 404
    other = _stopped_run(e, "Count the cups")
    status, body, _ = call(api, "POST", f"/v1/runs/{other}/resume", {"wait": False})
    assert status == 202 and body == {"run_id": other, "status": "running", "stream": f"/v1/runs/{other}/stream"}
    thread = api.jobs.get(other)
    if thread is not None:
        thread.join(10)
    assert e.runs.get(other)["status"] == "ok"


def test_the_server_continues_a_stopped_run_by_itself_when_auto_is_on(make_engine) -> None:
    for auto in (False, True):
        e, _ = make_engine({"loop": ["Done after the stop."], "verify": {"pass": True, "score": 1.0, "issues": []}},
                           {"learn": {"explore": False}, "resume": {"auto": auto}})
        api = Api(e, token=TOKEN)
        rid = _stopped_run(e)
        plan = api.recover()
        assert plan["interrupted"] == [rid] and plan["resume"] == ([rid] if auto else [])
        thread = api.jobs.get(rid)
        if thread is not None:
            thread.join(10)
        assert e.runs.get(rid)["status"] == ("ok" if auto else "interrupted")
