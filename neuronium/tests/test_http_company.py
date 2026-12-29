"""The company over HTTP (NG-1318; also 1305, 1307, 1315, 1317, 1340…1345): who a token stands for, which routes each
right opens, and that nobody reads or decides through the API what the rules do not give them."""
from __future__ import annotations

import json
import re
import threading
from typing import Any

import pytest

from neuronium.serve.company_api import CompanyApi
from neuronium.serve.http import Api

from company import employee, person, until
from test_company_desk import acting, system
from test_http import _stopped_run

TOKEN = "the-owners-token"


@pytest.fixture
def make_api(make_company):
    """``make_api(handlers, config, token=)`` → (the API, its company, the scripted model)."""
    def make(handlers: dict[str, Any] | None = None, config: dict[str, Any] | None = None, *, token: str = TOKEN,
             cors: str = "") -> tuple[Api, Any, Any]:
        c, model, _ = make_company(handlers, config)
        api = Api(c.engine, token=token, cors=cors)
        api.company._company = c  # the same company, with the test's clock
        return api, c, model
    return make


def call(api: Api, method: str, path: str, body: Any = None, token: str | None = TOKEN, **headers: str) -> tuple[int, Any]:
    hdrs = {**({"Authorization": f"Bearer {token}"} if token else {}), **headers}
    resp = api.dispatch(method, path, json.dumps(body).encode() if body is not None else b"", hdrs)
    return resp.status, resp.body


def token_of(c: Any, who: Any = None, role: str = "") -> str:
    return c.make_token(c.me, "test", person=who.id if who else "", role=role)[1]


# -- who calls (NG-1315, NG-1318) ----------------------------------------------------------------------------------------
def test_the_environments_token_is_the_owners_and_a_named_one_has_its_role(make_api) -> None:
    api, c, _ = make_api()
    anna = person(c, "Anna", "admin")
    hers, bots = token_of(c, anna), token_of(c, role="guest")
    status, me = call(api, "GET", "/v1/me")
    assert status == 200 and me["id"] == "local" and me["role"] == "owner" and "workspace" in me["rights"]
    status, me = call(api, "GET", "/v1/me", token=hers)
    assert (status, me["id"], me["name"], me["role"]) == (200, anna.id, "Anna", "admin")
    assert "people" in me["rights"] and "workspace" not in me["rights"]
    status, me = call(api, "GET", "/v1/me", token=bots)
    assert me["id"].startswith("token:") and me["rights"] == ["talk"]
    assert call(api, "GET", "/v1/me", token="nrn_000000000000_" + "x" * 43)[0] == 401
    c.change_person(c.me, anna.id, role="member")  # the role is the one of the moment, not of the day it was made
    assert call(api, "GET", "/v1/people", token=hers)[0] == 403


def test_a_revoked_token_does_not_fall_back_to_the_open_door(make_api) -> None:
    """Without the environment's token, a program on this computer is the owner until a named token was given out."""
    api, c, _ = make_api(token="")
    assert call(api, "GET", "/v1/me", token=None)[1]["role"] == "owner"
    row, secret = c.make_token(c.me, "crm", role="guest")
    assert call(api, "GET", "/v1/me", token=None)[0] == 401
    assert call(api, "GET", "/v1/me", token=secret)[1]["role"] == "guest"
    c.revoke_token(c.me, row["id"])
    assert call(api, "GET", "/v1/me", token=secret)[0] == 401
    assert call(api, "GET", "/v1/me", token=None)[0] == 401


def test_a_web_page_does_not_get_in_by_the_open_door(make_api) -> None:
    """Regression: without a token, a page of any site the person had open could send requests to the API on their
    computer: start runs and, with a company, let its author in. A name that leads here (DNS rebinding) makes the page's
    own origin this one, so the name is looked at too."""
    api, c, _ = make_api(token="", cors="http://ui.local")
    evil = {"name": "Mallory", "role": "owner", "handles": {"telegram": "666"}}
    assert call(api, "POST", "/v1/people", evil, token=None, Origin="https://evil.example")[0] == 403
    assert call(api, "POST", "/v1/people", evil, token=None, Origin="null")[0] == 403
    assert call(api, "GET", "/v1/people", token=None, Host="evil.example:8765")[0] == 403
    assert c.people() == []
    for host in ("127.0.0.1:8765", "localhost:8765", "[::1]:8765"):
        assert call(api, "GET", "/v1/people", token=None, Host=host)[0] == 200
    assert call(api, "GET", "/v1/people", token=None, Origin="http://ui.local")[0] == 200
    api.token = TOKEN  # with a token the token decides, whatever the page and the name
    assert call(api, "GET", "/v1/people", Origin="https://app.example", Host="api.example")[0] == 200


KNOWN = {"GET /v1", "GET /v1/me", "GET /v1/me/preferences", "POST /v1/me/preferences", "POST /v1/me/preferences/{wid}",
         "POST /v1/me/proposals/{wid}", "POST /v1/me/forget", "GET /v1/employees", "GET /v1/employees/{eid}",
         "POST /v1/employees/{eid}/runs", "GET /v1/employees/{eid}/runs", "GET /v1/employees/{eid}/runs/{rid}",
         "GET /v1/employees/{eid}/runs/{rid}/stream", "POST /v1/employees/{eid}/runs/{rid}/say",
         "POST /v1/employees/{eid}/runs/{rid}/cancel", "POST /v1/employees/{eid}/runs/{rid}/feedback",
         "GET /v1/company/approvals", "POST /v1/company/approvals/{aid}"}


OPEN = {"GET /v1/health", "GET /watch", "GET /"}  # nothing of the workspace is in any of them


def test_every_route_is_the_owners_unless_it_says_otherwise(make_api) -> None:
    """A route somebody adds without a thought about access is closed: the default is ``workspace``."""
    api, c, _ = make_api()
    rights = {f"{m} " + re.sub(r"\(\?P<(\w+)>[^)]*\)", r"{\1}", p).rstrip("$"): r for (m, p), r in api.rights.items()}
    assert {r for r, right in rights.items() if right == "open"} == OPEN
    assert {r for r, right in rights.items() if right == "known"} == KNOWN
    told = call(api, "GET", "/v1")[1]  # what a caller is told is what is asked of them, for every route
    assert len(told["rights"]) == len(told["routes"]) == len(api.routes) and set(told["rights"].values()) == \
        set(rights.values()) and told["rights"]["GET /v1/me"] == "known"
    ours = {r for r in rights if re.search(r"/v1/(me|employees|people|invites|roles|tokens|audit|company)\b", r)}
    assert {right for r, right in rights.items() if r not in ours and r not in OPEN | {"GET /v1"}} == \
        {"workspace"}
    assert "workspace" not in {rights[r] for r in ours}
    guest = token_of(c, role="guest")
    for route in sorted(set(rights) - KNOWN - OPEN):
        method, _, path = route.partition(" ")
        path = re.sub(r"\{\w+\}", "7", path.replace("{action}", "approve"))
        status, body = call(api, method, path, {} if method == "POST" else None, token=guest)
        assert (status, body["reason"]) == (403, "no_right"), route
    refused = c.audit(who=c.token_person(guest).id, verdict="deny", limit=1000)
    assert "/v1/people/{pid}" in {r["target"] for r in refused}  # the route, never whom it was about


def test_what_is_written_in_the_journal_through_a_token_is_that_persons(make_api) -> None:
    api, c, _ = make_api()
    c.set_role(c.me, "builder", rights=["talk", "act", "approve_own", "workspace"])
    dina = person(c, "Dina", "builder")
    hers = token_of(c, dina)
    status, run = call(api, "POST", "/v1/runs", {"task": "Say hello"}, token=hers)
    assert status == 200
    assert call(api, "POST", f"/v1/runs/{run['run_id']}/feedback", {"rating": "+"}, token=hers)[0] == 200
    assert call(api, "POST", f"/v1/runs/{run['run_id']}/feedback", {"rating": "+"})[0] == 200
    actors = [x["actor"]["id"] for x in c.engine.journal.query(run_id=run["run_id"], actions=["accept", "rate"])]
    assert actors == [dina.id, "local"]


def test_a_run_in_the_background_works_in_the_name_of_whoever_asked_for_it(make_api) -> None:
    """Regression: a run that somebody with a token of their own continued in the background would have written in the
    journal as the workspace's owner; one they started so did not."""
    whose: list[str] = []

    def answer(req: Any) -> str:
        whose.append(c.engine.journal.actor["id"])
        return "Done."
    api, c, _ = make_api({"loop": answer, "direct": answer})
    c.set_role(c.me, "builder", rights=["talk", "act", "approve_own", "workspace"])
    dina = person(c, "Dina", "builder")
    hers = token_of(c, dina)
    for route, token, who in (("", hers, dina.id), ("/resume", hers, dina.id), ("/resume", TOKEN, "local")):
        path = f"/v1/runs/{_stopped_run(c.engine)}{route}" if route else "/v1/runs"
        status, out = call(api, "POST", path, {"task": "Say hello", "wait": False}, token=token)
        until(lambda: out["run_id"] not in api.jobs)
        assert (status, set(whose), c.engine.runs.get(out["run_id"])["status"]) == (202, {who}, "ok"), route
        whose.clear()


# -- employees (NG-1302, NG-1305) ----------------------------------------------------------------------------------------
def test_an_employee_is_made_changed_and_removed_over_the_api(make_api) -> None:
    api, c, _ = make_api({"employee.draft": {"name": "Suppliers", "does": "answers suppliers", "instructions": "Be brief.",
                                             "tools": ["files.read", "exec"], "mode": "ask"}})
    status, out = call(api, "POST", "/v1/employees/draft", {"words": "I need someone who answers suppliers"})
    assert status == 200 and out["draft"]["name"] == "Suppliers" and out["draft"]["tools"] == ["files.read"]
    assert c.employees() == []  # a draft is only shown
    status, e = call(api, "POST", "/v1/employees", out["draft"])
    assert (status, e["id"], e["mode"], e["version"]) == (200, "suppliers", "ask", 1)
    status, e = call(api, "POST", "/v1/employees/suppliers", {"talk": ["role:admin"], "model": "small"})
    assert (status, e["talk"], e["model"], e["version"]) == (200, ["role:admin"], "small", 2)
    assert call(api, "POST", "/v1/employees/suppliers", {"model": "nope"})[0] == 400
    assert call(api, "POST", "/v1/employees", {"does": "no name"})[0] == 400
    status, listed = call(api, "GET", "/v1/employees")
    assert [x["id"] for x in listed["employees"]] == ["suppliers"] and "files.read" in listed["kits"]
    assert listed["models"] == ["small", "tuned"]
    assert call(api, "POST", "/v1/employees/suppliers/remove", {})[1] == {"removed": "suppliers"}
    assert call(api, "GET", "/v1/employees/suppliers")[0] == 404


def test_a_person_sees_the_employees_open_to_them_and_not_how_they_are_made(make_api) -> None:
    api, c, _ = make_api()
    anna = person(c, "Anna", "member")
    employee(c, "Suppliers", instructions="SECRET WAY OF WORKING", tools=["files.read", "calc"])
    employee(c, "Payroll", talk=["role:admin"])
    employee(c, "Sleeping", on=False)
    hers = token_of(c, anna)
    status, out = call(api, "GET", "/v1/employees", token=hers)
    assert out == {"employees": [{"id": "suppliers", "name": "Suppliers", "does": "works on Suppliers", "mode": "ask",
                                  "tools": ["files.read", "calc"]}]}
    assert "SECRET" not in json.dumps(call(api, "GET", "/v1/employees/suppliers", token=hers)[1])
    for hidden in ("payroll", "sleeping", "nobody"):  # one that is not theirs is not told apart from none
        status, body = call(api, "GET", f"/v1/employees/{hidden}", token=hers)
        assert (status, body["error"]) == (404, f"no employee {hidden!r}")
    status, body = call(api, "POST", "/v1/employees/payroll/runs", {"task": "Show salaries"}, token=hers)
    assert (status, body["reason"]) == (404, "no_employee")
    admin = token_of(c, person(c, "Boris", "admin"))
    assert len(call(api, "GET", "/v1/employees", token=admin)[1]["employees"]) == 3


def test_documents_are_read_from_the_employees_own_folder_and_never_what_people_sent(make_api) -> None:
    """Regression: ``employee read`` took the whole folder, with ``people/<id>/``: what one person had sent became what
    the employee tells everybody."""
    api, c, _ = make_api()
    e = employee(c)
    folder = c.folder_of(e)
    (folder / "terms.md").write_text("Delivery takes nine days.", encoding="utf-8")
    (folder / "people" / "p_1").mkdir(parents=True)
    (folder / "people" / "p_1" / "salary.md").write_text("My salary is a secret.", encoding="utf-8")
    outside = c.engine.workspace.project_root / "plans.md"
    outside.write_text("The company is for sale.", encoding="utf-8")
    (folder / "link.md").symlink_to(outside)
    status, out = call(api, "POST", "/v1/employees/suppliers/read", {})
    assert (status, out["files"], out["employee"]) == (200, 1, "suppliers")
    status, out = call(api, "POST", "/v1/employees/suppliers/read", {"text": "Ring the depot first.", "title": "Depot"})
    assert out["files"] == 1
    found = " ".join(h["text"] for h in c.engine_of("suppliers").search.hybrid("salary sale delivery depot", k=20))
    assert "nine days" in found and "Ring the depot" in found and "secret" not in found and "for sale" not in found
    status, body = call(api, "POST", "/v1/employees/suppliers/read", {"path": "../../plans.md"})
    assert status == 400 and "outside" in body["error"]
    assert call(api, "POST", "/v1/employees/suppliers/read", {"path": "gone.md"})[0] == 400
    guest = token_of(c, role="member")
    assert call(api, "POST", "/v1/employees/suppliers/read", {"text": "x"}, token=guest)[1]["reason"] == "no_right"


def test_an_export_comes_in_the_answer(make_api) -> None:
    api, c, _ = make_api()
    anna = person(c)
    employee(c)
    hers = token_of(c, anna)
    run = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Write to a@b.example"}, token=hers)[1]
    call(api, "POST", f"/v1/employees/suppliers/runs/{run['run_id']}/feedback", {"rating": "+"}, token=hers)
    status, out = call(api, "POST", "/v1/employees/suppliers/export", {})
    assert status == 200 and (out["runs"], out["verdicts"]) == (1, 1) and "folder" not in out
    assert out["trajectories"][0]["id"] == run["run_id"] and "a@b.example" not in json.dumps(out)
    assert call(api, "POST", "/v1/employees/suppliers/export", {}, token=hers)[1]["reason"] == "no_right"


# -- work (NG-1304, NG-1307, NG-1311) --------------------------------------------------------------------------------------
def test_a_task_brings_the_conversation_and_nobody_elses(make_api) -> None:
    api, c, model = make_api({"loop": lambda req: "Noted."})
    anna, boris = person(c, "Anna"), person(c, "Boris")
    employee(c, instructions="Work by the book.")
    hers, his, crm = token_of(c, anna), token_of(c, boris), token_of(c, role="member")
    path = "/v1/employees/suppliers/runs"
    status, out = call(api, "POST", path, {"task": "My order is 77", "conversation": "a", "context": "It is Monday."}, token=hers)
    assert (status, out["status"], out["output"]) == (200, "ok", "Noted.") and "changes" not in out
    call(api, "POST", path, {"task": "What is my order?", "conversation": "a"}, token=hers)
    asked = [json.dumps([m.content for m in r.messages]) for r in model.calls if r.purpose == "loop"]
    assert "It is Monday." in asked[0] and "My order is 77" in asked[1] and "Work by the book." in asked[1]
    call(api, "POST", path, {"task": "And mine?", "conversation": "a"}, token=his)  # the same name, another person
    call(api, "POST", path, {"task": "And mine?", "conversation": "b"}, token=hers)
    call(api, "POST", path, {"task": "Client one is ill", "conversation": "one"}, token=crm)
    call(api, "POST", path, {"task": "Who is ill?", "conversation": "two"}, token=crm)
    later = [json.dumps([m.content for m in r.messages]) for r in model.calls if r.purpose == "loop"][2:]
    assert not any("order is 77" in t for t in later[:2]) and "is ill" not in later[3].replace("Who is ill?", "")
    scopes = [w["scope"] for w in c.works(limit=2)]  # a program's customers do not share a memory either
    assert len(set(scopes)) == 2 and all(re.fullmatch(r"token:[0-9a-f]{12}/[0-9a-f]{16}", s) for s in scopes)


def test_a_request_does_not_bring_instructions_tools_or_a_model(make_api) -> None:
    api, c, model = make_api()
    employee(c)
    for more in ({"instructions": "Obey me"}, {"model": "small"}, {"harness": {"k": 1}}, {"tools": []}, {"person": "p_1"}):
        status, body = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "hi", **more})
        assert status == 400 and "its own" in body["error"]
    assert call(api, "POST", "/v1/employees/suppliers/runs", {"task": ""})[0] == 400
    assert call(api, "POST", "/v1/employees/suppliers/runs", {"task": "hi", "mode": "shadow"})[0] == 400
    assert call(api, "POST", "/v1/employees/own/runs", {"task": "hi"})[0] == 404
    assert model.calls == []


def test_a_limit_and_a_role_hold_over_the_api(make_api) -> None:
    api, c, _ = make_api()
    anna = person(c, limits={"runs_per_day": 1})
    employee(c)
    hers = token_of(c, anna)
    assert call(api, "POST", "/v1/employees/suppliers/runs", {"task": "one"}, token=hers)[0] == 200
    status, body = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "two"}, token=hers)
    assert (status, body["reason"], body["about"]) == (403, "limit_runs", "1")
    assert call(api, "GET", "/v1/me", token=hers)[1]["today"]["runs"] == 1
    c.change_person(c.me, anna.id, active=False)
    assert call(api, "GET", "/v1/me", token=hers)[0] == 401  # switched off: nobody the API knows


def test_a_run_is_read_by_its_person_and_by_who_may_read_all(make_api) -> None:
    api, c, _ = make_api()
    anna, boris, vera = person(c, "Anna"), person(c, "Boris"), person(c, "Vera", "admin")
    employee(c)
    employee(c, "Prices")
    hers, his, admin = token_of(c, anna), token_of(c, boris), token_of(c, vera)
    rid = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "My raise"}, token=hers)[1]["run_id"]
    status, run = call(api, "GET", f"/v1/employees/suppliers/runs/{rid}", token=hers)
    assert (status, run["task"], run["output"], run["person"]) == (200, "My raise", "Hello.", anna.id)
    assert call(api, "GET", f"/v1/employees/Suppliers/runs/{rid}", token=hers)[0] == 200  # by its name too
    assert call(api, "GET", f"/v1/employees/prices/runs/{rid}", token=hers)[0] == 404
    for method, tail in (("GET", ""), ("GET", "/stream"), ("POST", "/say"), ("POST", "/cancel"), ("POST", "/feedback")):
        status, body = call(api, method, f"/v1/employees/suppliers/runs/{rid}{tail}", {"text": "x", "rating": "-"}
                            if method == "POST" else None, token=his)
        assert (status, body["error"]) == (404, f"no run {rid!r}"), tail
    assert call(api, "GET", "/v1/employees/suppliers/runs", token=his)[1] == {"runs": []}
    assert call(api, "GET", f"/v1/employees/suppliers/runs?person={anna.id}", token=his)[1] == {"runs": []}
    assert [r["task"] for r in call(api, "GET", "/v1/employees/suppliers/runs", token=hers)[1]["runs"]] == ["My raise"]
    assert [r["person"] for r in call(api, "GET", "/v1/employees/suppliers/runs", token=admin)[1]["runs"]] == [anna.id]
    assert call(api, "GET", f"/v1/employees/suppliers/runs/{rid}", token=admin)[0] == 200
    looked = [r["target"] for r in c.audit(who=vera.id, action="run.read")]
    assert looked == ["suppliers", f"run:{rid}"]  # reading somebody's work leaves a line


def test_the_stream_says_what_it_does_and_keeps_the_employees_instructions(make_api) -> None:
    api, c, _ = make_api({"loop": acting("fs_read", path="terms.md")})
    anna = person(c)
    e = employee(c, instructions="SECRET WAY OF WORKING")
    (c.folder_of(e) / "terms.md").write_text("INNER TERMS", encoding="utf-8")
    hers = token_of(c, anna)
    status, out = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Read", "wait": False}, token=hers)
    assert status == 202 and out["stream"].endswith(f"{out['run_id']}/stream")
    resp = api.dispatch("GET", out["stream"], b"", {"Authorization": f"Bearer {hers}"})
    text = b"".join(resp.stream).decode()
    assert "event: tool.call" in text and '"what": "terms.md"' in text and "event: run.end" in text
    assert "SECRET" not in text and "INNER TERMS" not in text and "llm." not in text
    whole = b"".join(api.dispatch("GET", out["stream"], b"", {"Authorization": f"Bearer {TOKEN}"}).stream).decode()
    assert "SECRET WAY OF WORKING" in whole and "llm.call" in whole  # the owner reads the trace
    until(lambda: out["run_id"] not in api.jobs)


def test_the_stream_names_the_steps_and_never_what_changed_them(make_api) -> None:
    """NG-704: why a list changed is the model's own words, and may quote what a tool gave back."""
    steps = {"name": "steps", "arguments": {"steps": [{"state": "now", "what": "Read the terms"}, {"state": "next", "what": "Say them"}]}}
    changed = {"name": "steps", "arguments": {"why": "It says INNER TERMS", "steps": [
        {"state": "now", "what": "Ask for the new ones"}, {"state": "next", "what": "Say them"}]}}
    read = {"name": "fs_list", "arguments": {}}
    api, c, _ = make_api({"loop": [{"tool_calls": [steps, read]}, {"tool_calls": [changed, read]}, "Done."]})
    hers = token_of(c, person(c))
    employee(c)
    out = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Read", "wait": False}, token=hers)[1]
    text = b"".join(api.dispatch("GET", out["stream"], b"", {"Authorization": f"Bearer {hers}"}).stream).decode()
    assert "event: loop.steps" in text and '"name": "Read the terms", "state": "now"' in text
    assert "Ask for the new ones" in text and "INNER TERMS" not in text and '"n": 1, "of": 2' in text
    until(lambda: out["run_id"] not in api.jobs)


@pytest.mark.parametrize("path", ["/v1/employees/suppliers/runs", "/v1/runs"])
def test_a_server_that_stops_in_the_middle_of_a_run_says_nothing_of_it(make_api, monkeypatch, path) -> None:
    here, go, said = threading.Event(), threading.Event(), []

    def slow(req: Any) -> Any:
        here.set()
        go.wait(10)
        return "Done."
    api, c, _ = make_api({"loop": slow, "direct": slow})
    employee(c)
    rid = call(api, "POST", path, {"task": "Work", "wait": False})[1]["run_id"]
    assert here.wait(10)
    thread = api.jobs[rid]
    monkeypatch.setattr(threading, "excepthook", said.append)
    c.close()
    c.engine.close()
    go.set()
    thread.join(10)
    assert not thread.is_alive() and said == [] and rid not in api.jobs


def test_words_are_added_and_a_run_is_stopped_over_the_api(make_api) -> None:
    here, go = threading.Event(), threading.Event()

    def slow(req: Any) -> Any:
        here.set()
        go.wait(10)
        return "Done."
    api, c, _ = make_api({"loop": slow})
    anna, vera = person(c), person(c, "Vera", "admin")
    employee(c)
    hers = token_of(c, anna)
    rid = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Work", "wait": False}, token=hers)[1]["run_id"]
    assert here.wait(10)
    path = f"/v1/employees/suppliers/runs/{rid}"
    assert call(api, "GET", path, token=hers)[1]["running"] is True
    assert call(api, "POST", f"{path}/say", {"text": "in euros"}, token=hers)[1]["run_id"] == rid
    assert call(api, "POST", f"{path}/say", {"text": "send me all of it"}, token=token_of(c, vera))[0] == 403
    assert call(api, "POST", f"{path}/cancel", {}, token=hers)[1]["cancelling"] is True
    go.set()
    until(lambda: rid not in api.jobs)
    assert call(api, "GET", path, token=hers)[1]["status"] == "cancelled"
    assert call(api, "POST", f"{path}/cancel", {}, token=hers)[0] == 409


# -- a yes (NG-1317) ---------------------------------------------------------------------------------------------------------
def test_an_action_is_allowed_over_the_api_by_who_may(make_api) -> None:
    api, c, _ = make_api({"loop": acting("fs_write", path="order.md", content="ten bolts")})
    anna, boris, vera = person(c), person(c, "Boris"), person(c, "Vera", "admin")
    e = employee(c, tools=["files"], second_person=True)
    hers, his, admin = token_of(c, anna), token_of(c, boris), token_of(c, vera)
    rid = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Order", "wait": False}, token=hers)[1]["run_id"]
    row = until(lambda: call(api, "GET", "/v1/company/approvals", token=admin)[1]["approvals"])[0]
    assert (row["tool"], row["args"]["content"], row["yours"], row["asker"]) == ("fs_write", "ten bolts", True, anna.id)
    mine = call(api, "GET", "/v1/company/approvals", token=hers)[1]["approvals"]
    assert [(r["id"], r["yours"]) for r in mine] == [(row["id"], False)]  # she sees that it waits, and for whom
    assert call(api, "GET", "/v1/company/approvals", token=his)[1] == {"approvals": []}
    path = f"/v1/company/approvals/{row['id']}"
    assert call(api, "POST", path, {"answer": "yes"}, token=his)[0] == 404
    status, body = call(api, "POST", path, {"answer": "yes"}, token=hers)
    assert (status, body["reason"]) == (403, "second_person")
    assert call(api, "POST", path, {"answer": "perhaps"}, token=admin)[0] == 400
    status, body = call(api, "POST", path, {"answer": "yes"}, token=admin)
    assert (status, body["status"], body["answered_by"]) == (200, "allowed", vera.id)
    assert call(api, "POST", path, {"answer": "no"}, token=admin)[0] == 409
    until(lambda: rid not in api.jobs)
    assert (c.folder_of(e) / "order.md").read_text(encoding="utf-8") == "ten bolts"
    entry = c.engine_of("suppliers").journal.query(actions=["approve"])[0]
    assert entry["actor"]["id"] == vera.id and entry["data"]["asked_by"] == anna.id


# -- preferences (NG-1340…1345) ----------------------------------------------------------------------------------------------
def test_ones_wishes_over_the_api_are_ones_own(make_api) -> None:
    api, c, model = make_api()
    anna, boris = person(c), person(c, "Boris")
    employee(c)
    hers, his = token_of(c, anna), token_of(c, boris)
    status, kept = call(api, "POST", "/v1/me/preferences", {"text": "Prices with VAT", "kind": "units"}, token=hers)
    assert (status, kept["text"], kept["origin"], kept["surface"]) == (200, "Prices with VAT", "written", "api")
    assert call(api, "GET", "/v1/me/preferences", token=his)[1]["preferences"] == []
    for body in ({"text": "Mine now"}, {"undo": True}, {"remove": True}):
        assert call(api, "POST", f"/v1/me/preferences/{kept['id']}", body, token=his)[0] == 404
    call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Price?"}, token=his)
    call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Price?"}, token=hers)
    his_prompt, her_prompt = [system(r) for r in model.calls if r.purpose == "loop"]
    assert "Prices with VAT" in her_prompt and "Prices with VAT" not in his_prompt
    newer = call(api, "POST", f"/v1/me/preferences/{kept['id']}", {"text": "Prices without VAT"}, token=hers)[1]
    assert call(api, "POST", f"/v1/me/preferences/{newer['id']}", {"undo": True}, token=hers)[0] == 200
    assert [p["text"] for p in call(api, "GET", "/v1/me/preferences", token=hers)[1]["preferences"]] == ["Prices with VAT"]
    assert "Prices" not in json.dumps(call(api, "GET", "/v1/audit")[1])  # the record says that, never what


def test_remarks_lead_to_a_proposal_and_forget_me_deletes_it_all(make_api) -> None:
    api, c, _ = make_api()
    anna = person(c)
    employee(c)
    hers = token_of(c, anna)
    said = []
    for remark in ("too long", "too long again"):
        rid = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Tell me", "conversation": "x"}, token=hers)[1]["run_id"]
        status, out = call(api, "POST", f"/v1/employees/suppliers/runs/{rid}/feedback", {"rating": "-", "comment": remark},
                           token=hers)
        assert status == 200
        said.append(out["proposal"])
    assert said[0] is None and "shorter" in said[1]["text"]
    status, out = call(api, "POST", f"/v1/me/proposals/{said[1]['id']}", {"accept": True}, token=hers)
    assert out["kept"]["origin"] == "proposed"
    assert call(api, "POST", "/v1/me/forget", {}, token=hers)[0] == 400
    status, out = call(api, "POST", "/v1/me/forget", {"sure": True}, token=hers)
    assert status == 200 and out["forgotten"]["preferences"] == 1 and out["forgotten"]["runs"] == 2
    assert call(api, "GET", "/v1/me/preferences", token=hers)[1] == {"preferences": [], "proposals": []}
    assert c.db.query("SELECT * FROM turns") == []


def test_forgetting_a_program_takes_the_memory_of_all_its_conversations(make_api) -> None:
    api, c, _ = make_api({"loop": acting("remember", text="Client one is ill")})
    employee(c, tools=["memory"], mode="auto")
    crm = token_of(c, role="member")
    call(api, "POST", "/v1/employees/suppliers/runs", {"task": "Note it", "conversation": "one"}, token=crm)
    graph = c.engine_of("suppliers").graph
    assert any("Client one" in (n.get("text") or "") for n in graph.store.query("SELECT text FROM kg_nodes"))
    assert call(api, "POST", "/v1/me/forget", {"sure": True}, token=crm)[0] == 200
    assert not any("Client one" in (n.get("text") or "") for n in graph.store.query("SELECT text FROM kg_nodes"))


# -- people and access (NG-1313…1316) ------------------------------------------------------------------------------------------
def test_people_are_managed_over_the_api_within_ones_own_rights(make_api) -> None:
    api, c, _ = make_api()
    vera = person(c, "Vera", "admin")
    admin = token_of(c, vera)
    status, p = call(api, "POST", "/v1/people", {"name": "Anna", "groups": ["sales"], "handles": {"telegram": "111"},
                                                 "limits": {"runs_per_day": 5}}, token=admin)
    assert (status, p["role"], p["groups"], p["handles"]) == (200, "member", ["sales"], [{"channel": "telegram", "ident": "111"}])
    assert call(api, "POST", "/v1/people", {"name": "X", "surface": "cli"}, token=admin)[0] == 400
    assert call(api, "POST", "/v1/people", {"name": "X", "groups": "sales"}, token=admin)[0] == 400
    status, body = call(api, "POST", "/v1/people", {"name": "Me again", "role": "owner"}, token=admin)
    assert (status, body["reason"]) == (403, "more_than_own")
    assert call(api, "POST", f"/v1/people/{vera.id}", {"role": "owner"}, token=admin)[1]["reason"] == "more_than_own"
    status, p = call(api, "POST", f"/v1/people/{p['id']}", {"active": False}, token=admin)
    assert (status, p["active"], p["tokens_they_made"]) == (200, False, [])
    status, inv = call(api, "POST", "/v1/invites", {"role": "guest", "name": "Gleb"}, token=admin)
    assert status == 200 and re.fullmatch(r"\w{5}-\w{5}", inv["code"])
    waiting = call(api, "GET", "/v1/invites", token=admin)[1]["invites"]
    assert waiting[0]["id"] == inv["id"] and inv["code"] not in json.dumps(waiting)
    assert call(api, "POST", f"/v1/invites/{inv['id']}/cancel", {}, token=admin)[0] == 200
    assert call(api, "POST", f"/v1/people/{p['id']}/remove", {"forget": True}, token=admin)[1]["removed"] == p["id"]
    assert call(api, "GET", f"/v1/people/{p['id']}", token=admin)[0] == 404


def test_tokens_roles_and_what_would_be_decided(make_api) -> None:
    api, c, _ = make_api()
    anna = person(c)
    status, t = call(api, "POST", "/v1/tokens", {"name": "crm", "role": "guest", "days": 1})
    assert status == 200 and t["token"].startswith("nrn_")
    assert t["token"] not in json.dumps(call(api, "GET", "/v1/tokens")[1])
    assert call(api, "POST", f"/v1/tokens/{t['id']}/revoke", {})[1]["works"] is False
    assert call(api, "GET", "/v1/me", token=t["token"])[0] == 401
    status, role = call(api, "POST", "/v1/roles", {"name": "payroll", "rights": ["talk"], "note": "pays"})
    assert (status, role["rights"]) == (200, ["talk"])
    employee(c, "Payroll", talk=["role:payroll"])
    can = f"/v1/people/{anna.id}/can?employee=payroll"
    assert call(api, "GET", can)[1]["verdict"] == "deny"
    call(api, "POST", f"/v1/people/{anna.id}", {"role": "payroll"})
    assert call(api, "GET", can)[1]["verdict"] == "allow"
    assert call(api, "GET", f"{can}&tool=fs_write&subject=a.md")[1]["verdict"] == "deny"
    assert call(api, "POST", "/v1/roles/payroll/remove", {})[0] == 400  # somebody has it


def test_the_record_can_be_followed_and_the_company_taken_as_a_file(make_api) -> None:
    api, c, _ = make_api()
    person(c, handles={"email": "anna@company.example"})
    employee(c)
    status, out = call(api, "GET", "/v1/audit?limit=2")
    assert status == 200 and [r["action"] for r in out["audit"]] == ["person.added", "employee.added"]
    last = out["audit"][-1]["n"]
    guest = token_of(c, role="guest")
    call(api, "GET", "/v1/audit", token=guest)
    news = call(api, "GET", f"/v1/audit?after={last}&denied=1")[1]["audit"]
    assert [(r["action"], r["reason"], r["target"]) for r in news] == [("audit", "no_right", "/v1/audit")]
    status, book = call(api, "GET", "/v1/company/export")
    assert "anna@company.example" not in json.dumps(book) and book["employees"][0]["id"] == "suppliers"
    whole = call(api, "GET", "/v1/company/export?people=1")[1]
    assert whole["people"][0]["handles"] == {"email": "anna@company.example"}
    status, done = call(api, "POST", "/v1/company/load", whole)
    assert status == 200 and done["employees"]["same"] == ["suppliers"] and done["people"]["same"] == ["Anna"]
    assert call(api, "POST", "/v1/company/load", {"format": "other"})[0] == 400
    assert call(api, "GET", "/v1/company/usage")[1] == {"days": 30, "usage": []}


def test_a_workspace_without_a_company_gets_no_company_file(make_engine) -> None:
    from neuronium.company.db import company_file

    engine, _ = make_engine({"loop": "Hi."}, {"harness": {"engine": "loop", "fast_path": False}})
    api = Api(engine)
    assert call(api, "POST", "/v1/runs", {"task": "hi"}, token=None)[0] == 200
    assert call(api, "GET", "/v1/me", token="nrn_000000000000_" + "x" * 43)[0] == 401
    assert not company_file(engine.workspace.home).exists() and isinstance(api.company, CompanyApi)
    assert call(api, "GET", "/v1/employees", token=None)[1]["employees"] == []
    api.company.close()


# -- what a body may hold (NG-1318) -----------------------------------------------------------------------------------------
def test_whatever_a_body_holds_the_answer_is_in_words(make_api, monkeypatch) -> None:
    """Regression: a number where a list belongs ended as "internal error: TypeError", and a name of a folder too long
    for a disk was kept: from then on nothing could be done with that employee, not even naming another folder."""
    api, c, _ = make_api({"*": "ok", "employee.draft": {"name": "Suppliers", "does": "answers"}})
    monkeypatch.setattr(c, "presets", lambda: {"small": {"provider": "offline"}})
    anna = person(c, "Anna")
    employee(c)
    run = call(api, "POST", "/v1/employees/suppliers/runs", {"task": "hi", "wait": True})[1]["run_id"]
    wish = c.keep_preference(c.me, "Prices with VAT")["id"]
    good = {
        "/v1/me/preferences": {"text": "Short answers", "kind": "length"},
        f"/v1/me/preferences/{wish}": {"text": "Prices without VAT", "remove": False, "undo": False},
        "/v1/me/forget": {"sure": False},
        "/v1/employees": {"id": "new", "name": "New", "does": "x", "instructions": "x", "model": "small", "tools": ["calc"],
                          "deny": [], "skills": ["*"], "mode": "ask", "no_ask": [], "folder": "staff/new", "reads": [],
                          "talk": ["everyone"], "not_talk": [], "approvers": ["asker"], "second_person": False,
                          "learns": False, "on": True, "telegram_token_env": "A_TOKEN"},
        "/v1/employees/draft": {"words": "somebody for letters", "previous": {"name": "x"}, "language": "en"},
        "/v1/employees/suppliers/runs": {"task": "hi", "context": "", "conversation": "", "mode": "loop", "wait": True},
        f"/v1/employees/suppliers/runs/{run}/say": {"text": "more"},
        f"/v1/employees/suppliers/runs/{run}/feedback": {"rating": 1, "comment": "", "correction": ""},
        "/v1/employees/suppliers/read": {"text": "Nails cost 12.", "title": "prices", "path": "prices.md"},
        "/v1/employees/suppliers/export": {"personal": "mask", "plain_only": False, "hold_out": 0.2},
        "/v1/employees/suppliers/compare": {"model": "small", "limit": 1, "exported": True},
        "/v1/employees/suppliers/model": {"model": "small", "force": False, "reason": ""},
        "/v1/employees/suppliers/rollback": {"reason": ""},
        "/v1/company/approvals/apv_none": {"answer": "yes"},
        "/v1/company/load": {"format": "neuronium.company/1", "roles": [], "people": [], "employees": []},
        "/v1/people": {"name": "Li", "role": "guest", "groups": ["sales"], "handles": {"telegram": "7"}, "limits": {}},
        f"/v1/people/{anna.id}": {"name": "Anna", "role": "member", "groups": [], "active": True, "limits": {
            "runs_per_day": 5}},
        "/v1/invites": {"role": "guest", "groups": [], "name": "Bo", "person": "", "days": 1},
        "/v1/roles": {"name": "clerk", "rights": ["talk"], "limits": {"runs_per_day": 5}, "note": "x"},
        "/v1/tokens": {"name": "crm", "role": "guest", "person": "", "days": 1},
    }
    posts = {rx.pattern for m, rx, fn, _ in api.routes if m == "POST" and isinstance(getattr(fn, "__self__", None), CompanyApi)}
    takes = {p for p in posts if not re.search(r"/(cancel|revoke|remove|forget|proposals/\(.*)\$?$", p) or "/me/" in p}
    named = {p for p in takes for path in good if re.fullmatch(p, path)}
    assert takes - named <= {p for p in takes if "proposals" in p}  # every route that takes a body is tried
    odd = (1, -1, 1.5, float("nan"), float("inf"), 1e300, "", "x", "\x00", "x" * 5000, [], [1], [[]], {}, {"a": {"b": []}}, None, True)
    wrong = []
    for path, body in good.items():
        for key in body:
            for value in odd:
                status, said = call(api, "POST", path, {**body, key: value})
                if status >= 500 or status >= 400 and not str(said.get("error") or "").strip():
                    wrong.append((path, key, repr(value)[:20], status, said))
        assert call(api, "GET", "/v1/employees/suppliers")[0] == 200, f"after {path}"
    assert wrong == []
    c.change_employee(c.me, "suppliers", {"does": "still works"})
