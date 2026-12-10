"""End-to-end journeys through the HTTP API: ``neuronium serve`` runs as a subprocess and a client drives it over
the socket — runs, feedback and learning, approvals answered by a person, cancellation, the event stream."""
from __future__ import annotations

import json
import threading
import time

from conftest import KEY, base_env, make_project, model_env

DOC = ("Acme Corp was founded by Jane Roe in 1999. Acme Corp makes industrial robots. "
       "Beta Ltd is a supplier of Acme Corp.")


def test_the_learning_cycle_over_http(tmp_path, fake, serve) -> None:
    # the model from the config file, its key named by an environment variable and never written down
    model = {"provider": "openai", "name": "fake-model", "base_url": fake.base_url, "api_key_env": "FAKE_LLM_KEY"}
    cli = make_project(tmp_path, base_env(FAKE_LLM_KEY=KEY), {"model": model, "learn": {"explore": False}})
    assert KEY not in (cli.root / ".neuronium" / "config.json").read_text(encoding="utf-8")
    api = serve(cli)

    assert api.request("GET", "/info", token="wrong")[0] == 401
    assert api.request("GET", "/health", token="")[0] == 200  # liveness needs no token
    info = api.get("/info")
    assert info["model"]["name"] == "fake-model" and not info["model"]["offline"]

    ingested = api.post("/ingest", {"text": DOC, "source": "notes"})
    assert ingested["chunks"] == 1 and ingested["entities"] >= 2
    answer = api.post("/ask", {"question": "Who founded Acme Corp?"})
    assert "Jane Roe" in answer["answer"] and answer["mode"] == "model" and answer["grounded"] == 1.0
    assert any(ev["type"] == "chunk" and ev["source"] == "notes" for ev in answer["evidence"])  # what it cites

    first = api.post("/runs", {"task": "Summarize the meeting notes about Acme"})
    assert first["status"] == "ok" and first["created_skill"] == "summarize-meeting-notes"
    second = api.post("/runs", {"task": "Summarize the meeting notes about Beta"})
    assert second["skill"] == "summarize-meeting-notes" and not second["output"].startswith("Summary:")

    # a person adds a check from the terminal while the server runs; the gate reads it from disk
    cli("eval", "add", "notes", "--task", "Summarize the meeting notes about Delta", "--check", "contains=Summary:",
        "--skill", "summarize-meeting-notes")
    rated = api.post(f"/runs/{second['run_id']}/feedback",
                     {"rating": "-", "comment": "Start the summary with 'Summary:'",
                      "correction": "Summary: Acme Corp grew revenue 20% in 2025 under founder Jane Roe."})
    proposals = {p["kind"]: p for p in rated["learn"]["proposals"]}
    assert {k: p["status"] for k, p in proposals.items()} == \
        {"eval_add": "applied", "playbook_add": "applied", "skill_edit": "applied"}
    assert "validated: 0.00 → 1.00 on 1 case(s)" in proposals["skill_edit"]["reason"]

    skill = api.get("/skills/summarize-meeting-notes")
    assert skill["version"] == 2 and skill["status"] == "provisional"
    assert [v["version"] for v in skill["versions"]] == [1, 2] and "graph TD" in skill["mermaid"]
    third = api.post("/runs", {"task": "Summarize the meeting notes about Gamma"})
    assert third["skill"] == "summarize-meeting-notes" and third["output"].startswith("Summary: ")

    assert {p["kind"] for p in api.get("/proposals")["proposals"]} == {"eval_add", "playbook_add", "skill_edit"}
    assert [i["text"] for i in api.get("/playbook")["items"]] == ["Keep summaries to a single line."]
    assert api.post("/skills/summarize-meeting-notes/rollback")["version"] == 1

    # verified runs become training data with every model call they made; the run rated "-" does not
    trajectories = {t["id"]: t for t in api.get("/trajectories")["trajectories"]}
    assert first["run_id"] in trajectories and third["run_id"] in trajectories
    assert second["run_id"] not in trajectories
    calls = trajectories[first["run_id"]]["calls"]
    # the responder handed the task on (it needs the notes), then the planner planned it
    assert [c["purpose"] for c in calls][:2] == ["direct", "plan"] and all(c["messages"] and c["response"]
                                                                           for c in calls)

    graph = api.get(f"/runs/{first['run_id']}/graph")
    assert set(graph["states"]) == {"s1", "s2"} and "graph TD" in graph["mermaid"]
    assert api.get(f"/runs/{first['run_id']}/thoughts")["thoughts"]  # the reasoning graphs inside llm ops
    assert api.request("GET", "/runs/run_nope")[0] == 404


def test_a_person_approves_or_denies_a_write_over_the_api(tmp_path, fake, serve) -> None:
    cli = make_project(tmp_path, model_env(fake), {"permissions": {"mode": "ask"}, "learn": {"explore": False},
                                                   "server": {"approval_timeout": 60}})
    api = serve(cli)
    report = cli.root / "report.txt"

    def started(answer: str) -> tuple[dict, list]:
        run = api.post("/runs", {"task": "Write a status report to report.txt", "mode": "plan", "wait": False},
                       expect=202)
        events: list = []
        reader = threading.Thread(target=lambda: events.extend(api.sse(run["stream"].removeprefix("/v1"))))
        reader.start()
        pending = wait_for(lambda: api.get("/approvals")["approvals"])
        assert len(pending) == 1 and pending[0]["run_id"] == run["run_id"]
        assert "fs_write" in pending[0]["prompt"] and "report.txt" in pending[0]["prompt"]
        assert api.get(f"/runs/{run['run_id']}")["approvals"][0]["id"] == pending[0]["id"]
        decided = api.post(f"/approvals/{pending[0]['id']}", {"answer": answer})
        assert decided["status"] == ("allowed" if answer == "allow" else "denied")
        assert api.request("POST", f"/approvals/{pending[0]['id']}", {"answer": "allow"})[0] == 409  # answered
        done = api.wait_run(run["run_id"])["run"]
        reader.join(30)
        return done, events

    done, events = started("allow")
    assert done["status"] == "ok"
    assert report.read_text(encoding="utf-8") == "Status: all systems nominal; three tasks done."
    names = [name for name, _ in events]
    assert "approval.request" in names and names[-2:] == ["run.end", "end"]

    report.unlink()
    done, events = started("deny")
    assert done["status"] == "failed" and "not allowed" in done["error"] and not report.exists()
    assert ("approval.request" in [name for name, _ in events])


def test_a_running_task_is_cancelled_over_the_api(tmp_path, fake, serve) -> None:
    cli = make_project(tmp_path, model_env(fake), {"learn": {"explore": False}})
    api = serve(cli)
    run = api.post("/runs", {"task": "Think slowly about the history of robots", "mode": "plan", "wait": False},
                   expect=202)
    rid = run["run_id"]
    wait_for(lambda: [ev for ev in api.get(f"/runs/{rid}/events")["events"]  # the first slow step is under way
                      if ev["type"] == "op.start" and ev["node"] == "s1"])
    began = time.monotonic()
    assert api.post(f"/runs/{rid}/cancel", {"reason": "changed my mind"})["cancelling"] is True
    done = api.wait_run(rid)["run"]
    assert done["status"] == "cancelled" and done["error"] == "changed my mind"
    assert time.monotonic() - began < fake.pause * 2  # it stopped after the step under way, not at the end
    assert not [c for c in fake.calls if "slowly again" in c.user]  # the second step never ran
    status, body = api.request("POST", f"/runs/{rid}/cancel", {})
    assert status == 409 and "not running" in body["error"]


def wait_for(probe, timeout: float = 30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        got = probe()
        if got:
            return got
        time.sleep(0.05)
    raise AssertionError(f"nothing after {timeout}s")


def test_bad_requests_get_clear_errors(tmp_path, serve) -> None:
    cli = make_project(tmp_path, base_env())
    api = serve(cli)
    assert api.request("POST", "/runs", {})[0] == 400  # no task
    status, body = api.request("POST", "/ingest", {"path": "../outside.txt"})
    assert status == 403 and "confined" in body["error"]
    status, body = api.request("GET", "/runs/whatever/nope")
    assert status == 404
    routes = api.get("")["routes"]
    assert {"method": "POST", "path": "/v1/runs/(?P<rid>[^/]+)/cancel", "doc": "stop a running tree"} in routes
    assert json.loads(json.dumps(api.get("/tools")))["mode"]
