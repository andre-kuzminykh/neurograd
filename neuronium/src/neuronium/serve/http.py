"""The HTTP JSON API: what a user interface (ours is sold separately; yours is welcome) and services talk to, and one
page of its own, ``/watch``: a run as a graph of operations, live (NG-1403).

Standard library only (``http.server`` with a thread per request). Every route of the API is under ``/v1``;
``GET /v1`` lists them, and ``docs/API.md`` describes each.

Security, by default:

* it binds ``127.0.0.1``; a non-loopback address needs ``--allow-remote`` **and** a token;
* the token is read from the environment variable named by ``server.token_env`` (``NEURONIUM_API_TOKEN``):
  when set, every route except ``/v1/health`` and the page ``/watch`` (it has no data in it, and asks for the token)
  needs ``Authorization: Bearer <token>``. It is the owner's;
* a named token (``neuronium tokens add``) stands for a person or a role of the company and opens the routes their
  rights allow: every route names the right it needs, and one that names none needs ``workspace``, which is the
  owner's. Once a named token was given out, nobody gets in without a token, on this computer either;
* a tool call that needs approval waits in a queue (``GET /v1/approvals``, ``POST /v1/approvals/{id}``) and
  is denied when nobody answers within ``server.approval_timeout`` seconds;
* ingesting by path is confined to the project folder;
* browsers are allowed only from the origins given with ``--cors`` / ``server.cors``, and from this server's own page.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import queue
import re
import sqlite3
import sys
import threading
import time
import traceback
from contextvars import copy_context
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, Callable, Iterator
from urllib.parse import parse_qs, unquote, urlsplit

from .._version import __version__
from ..caller import check_tools
from ..company.access import Person
from ..company.directory import Refused
from ..files import LISTED, Folder
from ..journal import acting
from ..opgraph import Reader
from ..skills.ir import MissingInputs
from ..store import loads
from ..transcript import ResumeRefused
from ..util import clip, new_id, now
from ..web import page
from .company_api import CompanyApi

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine

MAX_BODY = 20_000_000
OPEN, KNOWN = "open", "known"  # the right a route needs: none and no token; any token that works
PAGE = {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer", "Content-Security-Policy": "frame-ancestors 'none'"}
EVENTS = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Response:
    status: int = 200
    body: Any = None  # said as JSON; bytes are sent as they are
    headers: dict[str, str] = field(default_factory=dict)
    stream: Iterator[bytes] | None = None


# == approvals ================================================================================================

class ApprovalQueue:
    """The engine's approver while serving: a request waits until a person answers over the API. A run's question
    (NG-803) can be taken back with ``withdraw`` when the run no longer waits for it: it is then ``withdrawn``, and
    an answer to it is refused like one to any approval that is no longer pending."""

    def __init__(self, engine: "Engine", timeout: float = 300.0) -> None:
        self.engine = engine
        self.timeout = float(timeout)
        self.waiting: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self.questions: dict[str, str] = {}  # the run's question id → its approval
        self.lock = threading.Lock()

    def __call__(self, req: dict[str, Any]) -> Any:
        e = self.engine
        aid = new_id("apv")
        kind = str(req.get("kind") or "tool")
        prompt = (f"allow {req.get('tool')} ({req.get('risk')}) with "
                  f"{clip(json.dumps(req.get('args') or {}, ensure_ascii=False, default=str), 2000)}"
                  if kind == "tool" else str(req.get("prompt") or ""))
        e.store.insert("approvals", {"id": aid, "run_id": req.get("run_id"), "node": req.get("node"), "kind": kind,
                                     "prompt": prompt, "status": "pending", "answer": None, "created": now()})
        done, holder = threading.Event(), {}
        qid = str(req.get("question_id") or "")
        with self.lock:
            self.waiting[aid] = (done, holder)
            if qid:
                self.questions[qid] = aid
        extra = {"options": req["options"]} if kind == "question" and req.get("options") else {}
        e.events.emit(req.get("run_id"), "approval.request", req.get("node"), id=aid, kind=kind, prompt=prompt,
                      tool=req.get("tool"), risk=req.get("risk"), **extra)
        done.wait(self.timeout)
        with self.lock:  # an answer that came as the wait ended is taken: the two are decided under the lock
            self.waiting.pop(aid, None)
            if qid:
                self.questions.pop(qid, None)
            answered = done.is_set()
        if holder.get("withdrawn"):
            return None
        if not answered:
            e.store.update("approvals", {"id": aid}, {"status": "expired"})
            e.events.emit(req.get("run_id"), "approval.expired", req.get("node"), id=aid)
            return None if kind == "question" else False
        answer = holder.get("answer")
        if kind == "tool":
            text = str(answer).lower() if answer is not None else ""
            if answer is True or text in ("allow", "yes", "y", "approve", "true"):
                return True
            return "always" if text == "always" else False
        return None if answer in (None, "") else str(answer)

    def answer(self, aid: str, answer: Any) -> dict[str, Any]:
        e = self.engine
        with self.lock:  # one decision per approval: an answer, its expiry or its withdrawal
            row = e.store.one("SELECT * FROM approvals WHERE id=?", [aid])
            if row is None:
                raise HttpError(404, f"no approval {aid!r}")
            if row["status"] != "pending":
                raise HttpError(409, f"approval {aid} is already {row['status']}")
            waiter = self.waiting.get(aid)
            if waiter is None:  # the run that asked is gone (a restart): nothing is waiting for it
                e.store.update("approvals", {"id": aid}, {"status": "expired"})
                raise HttpError(410, f"approval {aid} is no longer awaited")
            status = "answered"
            if row["kind"] == "tool":
                status = "allowed" if str(answer).lower() in ("allow", "yes", "y", "approve", "true", "always") \
                    or answer is True else "denied"
            e.store.update("approvals", {"id": aid}, {"status": status,
                                                      "answer": json.dumps(answer, ensure_ascii=False)})
            done, holder = waiter
            holder["answer"] = answer
            done.set()
        return e.store.one("SELECT * FROM approvals WHERE id=?", [aid]) or {}

    def withdraw(self, question_id: str) -> None:
        """The run no longer waits for its question ``question_id``: a pending approval for it becomes
        ``withdrawn`` (event ``approval.withdrawn``)."""
        e = self.engine
        with self.lock:
            aid = self.questions.pop(str(question_id), None)
            waiter = self.waiting.get(aid) if aid else None
            if waiter is None or waiter[0].is_set():
                return
            e.store.update("approvals", {"id": aid}, {"status": "withdrawn"})
            done, holder = waiter
            holder["withdrawn"] = True
            done.set()
        row = e.store.one("SELECT run_id, node FROM approvals WHERE id=?", [aid]) or {}
        e.events.emit(row.get("run_id"), "approval.withdrawn", row.get("node"), id=aid)

    def list(self, status: str | None = "pending", limit: int = 100) -> list[dict[str, Any]]:
        if status:
            return self.engine.store.query("SELECT * FROM approvals WHERE status=? ORDER BY created DESC LIMIT ?",
                                           [status, limit])
        return self.engine.store.query("SELECT * FROM approvals ORDER BY created DESC LIMIT ?", [limit])


# == the API ==================================================================================================

Handler = Callable[..., Response | Any]


class Api:
    """Routes → engine calls. Independent of the socket server, so it is tested without one."""

    def __init__(self, engine: "Engine", *, token: str = "", cors: str = "", approval_timeout: float = 300.0) -> None:
        self.engine = engine
        self.token = token
        self.cors = [o.strip() for o in (cors or "").split(",") if o.strip()]
        self.approvals = ApprovalQueue(engine, approval_timeout)
        engine.approver = self.approvals
        self.jobs: dict[str, threading.Thread] = {}
        self.routes: list[tuple[str, re.Pattern[str], Handler, str]] = []
        self.rights: dict[tuple[str, str], str] = {}  # (method, pattern) → what a caller must hold
        self.company = CompanyApi(self)
        self.folder = Folder(engine.workspace.project_root)
        r = self.route
        r("GET", "/v1", self.index, "this list of routes", right=KNOWN)
        r("GET", "/v1/health", self.health, "liveness (no token needed)", right=OPEN)
        r("GET", "/watch", self.watch, "a page that shows runs as graphs of operations, live (no data in it, no token "
          "needed)", right=OPEN)
        r("GET", "/", lambda **_: Response(302, None, {"Location": "/watch"}), "leads to /watch", right=OPEN)
        r("GET", "/v1/info", self.info, "workspace, model, memory and counts")
        r("POST", "/v1/runs", self.run_start, "solve a task: {task, skill?, inputs?, context?, mode?, harness?, wait?, "
          "tools?, toolset?, instructions?, model?, record?}")
        r("GET", "/v1/runs", self.run_list, "recent runs: ?limit=&all=&kind=")
        r("GET", "/v1/runs/(?P<rid>[^/]+)", self.run_get, "a run with its realized graph, sub-runs and feedback")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/events", self.run_events, "events of the run tree: ?after=<event id>")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/stream", self.run_stream, "the run tree's events as Server-Sent Events")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/graph", self.run_graph, "the realized graph (+ mermaid)")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/operations", self.run_operations,
          "the run as one graph of operations, as patches that build and rebuild it")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/operations/stream", self.run_operations_stream,
          "the same as Server-Sent Events while the run works, in whichever process: ?after=<event id>")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/thoughts", self.run_thoughts, "the reasoning graphs of the tree")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/changes", self.run_changes,
          "what the run changed in the working folder: files added, modified, deleted, with lines")
        r("GET", "/v1/files", self.files, "the project's files and which of them name which: ?limit=")
        r("GET", "/v1/files/content", self.file_content, "one file of the project to read: ?path=")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/feedback", self.run_feedback,
          "rate a run: {rating, comment?, correction?, node?, learn?}")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/calls", self.run_calls,
          "the calls a running tree waits on its caller for: its tools', its model's")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/calls/(?P<cid>[^/]+)", self.run_call, "one of them, whole")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/calls/(?P<cid>[^/]+)", self.run_call_answer,
          "its answer: {content} or {error} for a tool; {text, tool_calls?, usage?} or {error, transient?} for a model")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/say", self.run_say, "what the person adds while it runs: {text}")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/forget", self.run_forget,
          "delete a finished run with everything kept of it: its events, conversation, graphs and what it left in memory")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/cancel", self.run_cancel, "stop a running tree")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/resume", self.run_resume,
          "go on with a run that stopped (its process died, it failed or was cancelled) from what it had done: {wait?, "
          "tools?, model?}")
        r("GET", "/v1/runs/(?P<rid>[^/]+)/checklist", self.run_checklist, "the run's checklist and item verdicts")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/checklist", self.run_check,
          "judge the result by items: {items?, verdicts?: {item: yes|no}, generate?}")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/redo", self.run_redo,
          "one more attempt at what failed: {note?, items?, max_iter?}")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/auto", self.run_auto,
          "improve until the checklist reaches the target: {target?, max_iter?, items?}")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/ways", self.run_ways,
          "do the task again in other ways, a run of its own that keeps the best answer: {context?, harness?, wait?}")
        r("POST", "/v1/runs/(?P<rid>[^/]+)/accept", self.run_accept, "a person accepts the result: {reason?, scope?}")
        r("POST", "/v1/ask", self.ask, "answer from memory with agentic GraphRAG: {question, k?, rounds?}")
        r("POST", "/v1/think", self.think, "one reasoning graph: {problem, strategy?, k?}")
        r("POST", "/v1/ingest", self.ingest, "add to the data graph: {text, source?, title?} or {path}")
        r("POST", "/v1/remember", self.remember, "store a fact: {text, source?}")
        r("GET", "/v1/graph/stats", self.graph_stats, "the data graph's size")
        r("GET", "/v1/graph/search", self.graph_search, "hybrid search: ?q=&k=&types=")
        r("GET", "/v1/graph/find", self.graph_find, "entities by name: ?name=&type=")
        r("GET", "/v1/graph/nodes/(?P<nid>[^/]+)", self.graph_node, "a node and its neighbours")
        r("GET", "/v1/graph/export", self.graph_export, "?format=json|mermaid&limit=&types=")
        r("GET", "/v1/skills", self.skills_list, "the skill library: ?status=&all=")
        r("POST", "/v1/skills", self.skills_add, "add a static workflow as a skill: {name, graph, description?, status?}")
        r("GET", "/v1/skills/graph", self.skills_graph, "skills and their links, co-use included (+ mermaid)")
        r("GET", "/v1/skills/search", self.skills_search, "skills for a task, graph-expanded: ?q=&k=")
        r("GET", "/v1/skills/calibration", self.skills_calibration,
          "the relevance threshold history supports: ?target=&min_n=")
        r("POST", "/v1/skills/calibration", self.skills_calibrate, "store a threshold for \"auto\": {threshold}")
        r("GET", "/v1/skills/(?P<name>[^/]+)", self.skills_get, "a skill (current or ?version=) with its versions")
        r("POST", "/v1/skills/(?P<name>[^/]+)/status", self.skills_status, "{status: confirmed|retired, version?}")
        r("POST", "/v1/skills/(?P<name>[^/]+)/rollback", self.skills_rollback, "make the previous version current")
        r("GET", "/v1/skills/(?P<name>[^/]+)/inspect", self.skills_inspect, "I/O, record, links, acceptance, steps")
        r("POST", "/v1/skills/(?P<name>[^/]+)/acceptance", self.skills_acceptance,
          "set what done means for the skill's job: {items}")
        r("POST", "/v1/skills/(?P<name>[^/]+)/io", self.skills_io, "declare {inputs?, output?, requires?}")
        r("GET", "/v1/approvals", self.approvals_list, "approval requests: ?status=pending|allowed|denied|expired|all")
        r("POST", "/v1/approvals/(?P<aid>[^/]+)", self.approvals_answer, "{answer: allow|deny|always|<text>}")
        r("POST", "/v1/learn", self.learn, "learn from pending feedback: {run?}")
        r("GET", "/v1/proposals", self.proposals_list, "what the learner proposed: ?status=")
        r("GET", "/v1/proposals/(?P<pid>[^/]+)", self.proposals_get, "one proposal")
        r("POST", "/v1/proposals/(?P<pid>[^/]+)", self.proposals_decide, "{decision: accept|reject, reason?}")
        r("GET", "/v1/playbook", self.playbook_list, "lessons learned: ?all=")
        r("POST", "/v1/playbook", self.playbook_add, "{section, text}")
        r("POST", "/v1/playbook/(?P<pid>[^/]+)", self.playbook_status, "{status: active|retired}")
        r("GET", "/v1/harness", self.harness_list, "harness variants: ?type=&all=")
        r("GET", "/v1/tools", self.tools_list, "tools with their risk and permission: ?source=")
        r("GET", "/v1/apps", self.apps_list, "the services that steps of a process can work with")
        r("GET", "/v1/apps/(?P<name>[^/]+)", self.apps_get, "one of them: how it is signed in to, what can be done there, field by field")
        r("GET", "/v1/connections", self.connections_list, "what steps sign in to services with, and what each still lacks; never a value")
        r("GET", "/v1/evals", self.evals_list, "eval suites")
        r("POST", "/v1/evals/(?P<suite>[^/]+)/run", self.evals_run, "run a suite")
        r("POST", "/v1/bench", self.bench_run,
          "harness variants over a suite: {suite, arms?: {name: harness}, repeat?, cache?}")
        r("GET", "/v1/bench", self.bench_list, "past benches: ?limit=")
        r("GET", "/v1/bench/(?P<bid>[^/]+)", self.bench_get, "one bench report")
        r("POST", "/v1/experiments", self.experiments_new,
          "start an experiment: {hypothesis, arms: {name: harness}, task_type?, metric?, min_n?}")
        r("GET", "/v1/experiments", self.experiments_list, "experiments: ?status=running|decided|stopped")
        r("GET", "/v1/experiments/(?P<xid>[^/]+)", self.experiments_get, "an experiment with its measurement")
        r("POST", "/v1/experiments/(?P<xid>[^/]+)/decide", self.experiments_decide,
          "decide from the measurement: {apply?, force?, reason?}")
        r("POST", "/v1/experiments/(?P<xid>[^/]+)/stop", self.experiments_stop, "stop without a decision: {reason?}")
        r("GET", "/v1/records/schema", self.records_schema, "the ER schema the records are typed by")
        r("POST", "/v1/records/schema", self.records_schema_set,
          "type the records by a schema: {schema: \"demo\" | {…schema…}, reason?}")
        r("GET", "/v1/records/stats", self.records_stats, "records, links and versions by type; alarm precision")
        r("POST", "/v1/records/ask", self.records_ask,
          "answer from the typed records as of a date: {question, at?, known?, k?}")
        r("GET", "/v1/records/audit", self.records_audit, "what the schema says is wrong: ?at=&known=")
        r("GET", "/v1/records/alarms", self.records_alarms, "alarms and each check's precision: ?status=&check=")
        r("POST", "/v1/records/alarms/(?P<aid>[^/]+)", self.records_settle,
          "settle an alarm: {verdict: confirmed | dismissed}")
        r("POST", "/v1/records/links", self.records_link,
          "link two records: {rel, src, dst, valid_from?, valid_to?, attrs?, source?, note?}")
        r("POST", "/v1/records/links/end", self.records_unlink, "end a link: {rel, src, dst, valid_to?, note?}")
        r("POST", "/v1/records/import", self.records_import, "apply operations in order: {lines: [{op, …}]}")
        r("GET", "/v1/records", self.records_find, "records that hold: ?type=&at=&known=&limit=&ATTR=VALUE")
        r("POST", "/v1/records", self.records_put,
          "state a record: {type, attrs, id?, valid_from?, valid_to?, source?, note?}")
        r("GET", "/v1/records/(?P<rid>[^/]+)", self.records_get, "a record as of a date: ?at=&known=")
        r("GET", "/v1/records/(?P<rid>[^/]+)/history", self.records_history, "every version, superseded ones too")
        r("POST", "/v1/records/(?P<rid>[^/]+)/update", self.records_update,
          "change attributes for a period: {changes, valid_from?, valid_to?, source?, note?}")
        r("POST", "/v1/records/(?P<rid>[^/]+)/end", self.records_end, "it stops holding: {valid_to?, note?}")
        r("POST", "/v1/records/(?P<rid>[^/]+)/retract", self.records_retract, "it was never true: {note?}")
        r("POST", "/v1/records/(?P<rid>[^/]+)/confirm", self.records_confirm,
          "someone checked it and it is still right: {at?, source?}")
        r("GET", "/v1/trajectories", self.trajectories, "good runs with their model calls: ?min_score=&limit=")
        r("GET", "/v1/journal", self.journal_list, "the decision journal: ?run=&action=&origin=&effective=&limit=")
        r("GET", "/v1/journal/stats", self.journal_stats, "journal counts by action and origin")
        r("GET", "/v1/journal/(?P<jid>[^/]+)", self.journal_get, "one journal entry")
        r("POST", "/v1/journal/(?P<jid>[^/]+)/revoke", self.journal_revoke, "withdraw an entry: {reason}")
        r("GET", "/v1/plugins", self.plugins_list, "configured plug-ins and their role")
        r("GET", "/v1/artifacts", self.artifacts_list, "plug-in artifacts: ?status=")
        r("POST", "/v1/artifacts", self.artifacts_submit, "submit an artifact manifest: {manifest, plugin?}")
        r("GET", "/v1/artifacts/(?P<aid>[^/]+)", self.artifacts_get, "one artifact with its gate report")
        r("POST", "/v1/artifacts/(?P<aid>[^/]+)/admit", self.artifacts_admit, "run the gate: {force?, reason?}")
        r("POST", "/v1/artifacts/(?P<aid>[^/]+)/rollback", self.artifacts_rollback, "take it out of service: {reason?}")
        r("POST", "/v1/plugins/(?P<name>[^/]+)/predict", self.plugins_predict,
          "a simulator's advisory verdicts, journaled as simulated: {persona, as_of, runs: [id…]} or {…, candidates}")
        r("POST", "/v1/plugins/(?P<name>[^/]+)/simulate", self.plugins_simulate,
          "a simulator walks an app as a persona: {persona, as_of, app: {name, steps: [{id, text}]}}")
        r("GET", "/v1/processes", self.processes_list, "static processes, each pinned to a skill version")
        r("POST", "/v1/processes", self.processes_new,
          "a process: {name, plan: your steps or a workflow of n8n}, or a skill pinned: {name, skill, skill_version?}")
        r("POST", "/v1/processes/check", self.processes_check,
          "what steps, or a workflow of n8n, would be as a process, and what cannot be; nothing is kept: {plan}")
        r("GET", "/v1/processes/(?P<name>[^/]+)", self.processes_get, "a process with its versions and their rates")
        r("POST", "/v1/processes/(?P<name>[^/]+)/run", self.processes_run,
          "run the active version (and the shadow one beside it): {task?, inputs?}")
        r("POST", "/v1/processes/(?P<name>[^/]+)/propose", self.processes_propose,
          "a new version, in shadow: {plan | skill_version?, reason?, shadow?}")
        r("POST", "/v1/processes/(?P<name>[^/]+)/heal", self.processes_heal,
          "a heal proposal: a newer skill version in shadow, or what is needed")
        r("GET", "/v1/processes/(?P<name>[^/]+)/drift", self.processes_drift,
          "the active version's latest runs against its earlier ones: ?window=")
        r("POST", "/v1/processes/(?P<name>[^/]+)/rollback", self.processes_rollback,
          "the version the active one replaced is active again: {reason?}")
        r("GET", "/v1/processes/(?P<name>[^/]+)/versions/(?P<version>[0-9]+)/compare", self.processes_compare,
          "a shadow version against the active runs it was paired with")
        r("POST", "/v1/processes/(?P<name>[^/]+)/versions/(?P<version>[0-9]+)/(?P<action>shadow|approve|reject)",
          self.processes_decide, "move a version: shadow | approve {force?, reason?} | reject {reason?}")
        r("GET", "/v1/security/probes", self.security_probes, "the injection probes (their canaries included)")
        r("POST", "/v1/security/probe", self.security_probe,
          "run the injection probes and measure the attack success rate: {skill?}")
        r("POST", "/v1/security/scan", self.security_scan, "text that addresses the agent: {text}")
        self.company.add_routes(r)

    def route(self, method: str, pattern: str, fn: Handler, doc: str, *, right: str = "workspace") -> None:
        """``right``: what the caller must hold (``access.RIGHTS``), ``KNOWN`` for anybody with a token that works (the
        company's rules decide the rest), ``OPEN`` for no token at all. A route that says nothing is the owner's."""
        rx = re.compile(pattern + "$")
        self.routes.append((method, rx, fn, doc))
        self.rights[method, rx.pattern] = right

    # -- dispatch ---------------------------------------------------------------------------------------------
    @property
    def owner(self) -> Person:
        """Whoever has the environment's token, or calls from this computer while no token was given out."""
        return Person(str((self.engine.workspace.config.get("identity") or {}).get("person") or "local"), "owner")

    def caller(self, headers: dict[str, str]) -> Person | None:
        """Who calls (NG-1318), or None for nobody known. A named token is never taken for less than it says: one that was
        revoked does not fall back to the open door of a computer without tokens."""
        given = headers.get("authorization", "")
        given = given[7:].strip() if given.lower().startswith("bearer ") else ""
        if self.token and hmac.compare_digest(given.encode(), self.token.encode()):
            return self.owner
        if given.startswith("nrn_"):
            return self.company.of_token(given)
        if self.token or self.company.tokens_given_out():
            return None
        # A page of any site can send a request to this computer: a browser holds back only the answer. And a name of
        # that site may lead here (DNS rebinding), which makes the page's own origin this one: the name must be this
        # computer's. Under such a name, the origin that is the address asked is our own page (/watch).
        # Regression: without a token, any page the person had open could start runs and, with a company, let people in.
        origin, host = headers.get("origin", ""), urlsplit("//" + headers.get("host", "")).hostname or ""
        own = origin == "http://" + headers.get("host", "")
        if (origin and not own and origin not in self.cors and "*" not in self.cors) or (host and not is_loopback(host)):
            raise HttpError(403, "without a token this API answers programs of this computer, and pages only from the "
                                 "origins given with --cors")
        return self.owner

    def cors_headers(self, headers: dict[str, str]) -> dict[str, str]:
        origin = headers.get("origin", "")
        if origin and (origin in self.cors or "*" in self.cors):
            return {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
                    "Access-Control-Allow-Headers": "Authorization, Content-Type",
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS"}
        return {}

    def dispatch(self, method: str, target: str, body: bytes = b"", headers: dict[str, str] | None = None) -> Response:
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        parts = urlsplit(target)
        path = parts.path.rstrip("/") or "/"
        query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        cors = self.cors_headers(headers)
        if method == "OPTIONS":
            return Response(204, None, cors)
        try:
            who = self.caller(headers)
            if who is None and not any(self.rights[m, rx.pattern] == OPEN and rx.match(path) for m, rx, _, _ in self.routes):
                raise HttpError(401, "a bearer token is required")
            allowed = []
            for m, rx, fn, _ in self.routes:
                match = rx.match(path)
                if not match:
                    continue
                if m != method:
                    allowed.append(m)
                    continue
                right = self.rights.get((m, rx.pattern), "workspace")
                if right not in (OPEN, KNOWN) and who is not None and who.role != "owner":
                    self.company.need(who, right, _shape(rx))
                data: dict[str, Any] = {}
                if method == "POST" and body:
                    try:
                        data = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise HttpError(400, f"the body is not JSON: {exc}") from exc
                    if not isinstance(data, dict):
                        raise HttpError(400, "the body must be a JSON object")
                kwargs = {k: unquote(v) for k, v in match.groupdict().items()}
                with acting(who.id if who is not None else ""):  # a decision made here is theirs in the journal
                    out = fn(query=query, body=data, who=who, **kwargs)
                resp = out if isinstance(out, Response) else Response(200, out)
                resp.headers.update(cors)
                return resp
            if allowed:
                raise HttpError(405, f"{method} is not allowed here; use {', '.join(sorted(set(allowed)))}")
            raise HttpError(404, f"no route {path}")
        except HttpError as exc:
            return Response(exc.status, {"error": exc.message}, cors)
        except Refused as exc:  # who asks is known, and may not (or there is nothing there, as far as they are told)
            return Response(404 if exc.decision.reason == "no_employee" else 403,
                            {"error": str(exc), "reason": exc.decision.reason, "about": exc.decision.detail}, cors)
        except KeyError as exc:
            return Response(404, {"error": str(exc.args[0] if exc.args else exc)}, cors)
        except (ValueError, FileNotFoundError, PermissionError) as exc:
            return Response(400, {"error": str(exc)}, cors)
        except Exception as exc:  # reported, logged, never a stack trace to the client
            traceback.print_exc(file=sys.stderr)
            return Response(500, {"error": f"internal error: {type(exc).__name__}"}, cors)

    # -- helpers ------------------------------------------------------------------------------------------------
    @staticmethod
    def _need(body: dict[str, Any], key: str) -> Any:
        value = body.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise HttpError(400, f"{key!r} is required")
        return value

    def _run(self, rid: str) -> dict[str, Any]:
        run = self.engine.runs.resolve(rid)
        if run is None:
            raise HttpError(404, f"no run {rid!r}")
        return run

    @staticmethod
    def _int(query: dict[str, str], key: str, default: int, top: int = 10_000) -> int:
        try:
            return max(0, min(top, int(query.get(key, default))))
        except ValueError as exc:
            raise HttpError(400, f"{key} must be an integer") from exc

    @staticmethod
    def _flag(query: dict[str, str], key: str) -> bool:
        return query.get(key, "").lower() in ("1", "true", "yes")

    # -- routes ---------------------------------------------------------------------------------------------------
    def index(self, **_: Any) -> Any:
        routes = [(m, rx.pattern.rstrip("$"), doc, self.rights[m, rx.pattern]) for m, rx, _, doc in self.routes]
        return {"version": __version__, "routes": [{"method": m, "path": path, "doc": doc} for m, path, doc, _ in routes],
                "rights": {f"{m} {path}": right for m, path, _, right in routes}}

    def health(self, **_: Any) -> Any:
        return {"ok": True, "version": __version__}

    def watch(self, **_: Any) -> Any:
        return Response(200, page().encode("utf-8"), dict(PAGE))

    def info(self, **_: Any) -> Any:
        return self.engine.info()

    def run_start(self, body: dict[str, Any], **_: Any) -> Any:
        e = self.engine
        task = str(self._need(body, "task"))
        kwargs = {"skill": body.get("skill"), "inputs": body.get("inputs") or None, "mode": body.get("mode"),
                  "harness": body.get("harness") or None, "context": body.get("context"),
                  "checklist": body.get("checklist") or None, "toolset": body.get("toolset") or None,
                  "instructions": body.get("instructions") or None, "record": body.get("record", True) is not False,
                  **self._brought(body)}
        e.check_brought(kwargs["toolset"], kwargs["instructions"], kwargs["model"])
        if body.get("graph"):
            from ..skills.ir import SkillGraph

            graph = SkillGraph.from_plan(body["graph"]) if "steps" in body["graph"] else SkillGraph.from_dict(body["graph"])
            problems = graph.validate(tools=e.tools.names(), skills=e.skills.names(), code=e.ops.names())
            if problems:
                raise HttpError(400, "the graph is not valid: " + "; ".join(problems[:8]))
            kwargs["graph"] = graph
        if body.get("wait", True):
            result = e.run(task, **kwargs)
            return result.to_dict()
        rid = new_id("run")
        self._background(rid, lambda: e.run(task, run_id=rid, **kwargs))
        return Response(202, {"run_id": rid, "status": "running", "stream": f"/v1/runs/{rid}/stream"})

    @staticmethod
    def _brought(body: dict[str, Any]) -> dict[str, Any]:
        """The tools and the model a caller brings (NG-1201, NG-1204), checked before the run starts. Their calls are
        answered while the run goes on, so its caller must not be waiting for the run's end."""
        tools, model = body.get("tools") or None, body.get("model") or None
        if tools is not None:
            check_tools(tools)
        if (tools or isinstance(model, dict)) and body.get("wait", True):
            raise HttpError(400, 'a run with its caller\'s tools or model needs "wait": false: the caller answers its '
                                 "calls while it runs")
        return {"tools": tools, "model": model}

    def _exchange(self, rid: str) -> tuple[dict[str, Any], Any]:
        run = self._run(rid)
        return run, self.engine.exchanges.get(run.get("root_id") or run["id"])

    def run_calls(self, rid: str, **_: Any) -> Any:
        _, exchange = self._exchange(rid)
        return {"calls": exchange.pending() if exchange is not None else []}

    def _open_call(self, rid: str, cid: str) -> tuple[Any, Any]:
        run, exchange = self._exchange(rid)
        try:
            if exchange is None:
                raise LookupError(f"run {run['id']} waits for nothing from its caller")
            return exchange, exchange.get(cid)
        except LookupError as exc:
            raise HttpError(404, str(exc)) from exc
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc

    def run_call(self, rid: str, cid: str, **_: Any) -> Any:
        return self._open_call(rid, cid)[1].to_dict(whole=True)

    def run_call_answer(self, rid: str, cid: str, body: dict[str, Any], **_: Any) -> Any:
        exchange, wait = self._open_call(rid, cid)
        try:
            exchange.answer(cid, body)
        except ValueError as exc:
            raise HttpError(409 if wait.done.is_set() or " is over" in str(exc) else 400, str(exc)) from exc
        return {"id": cid, "answered": True}

    def run_say(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        run = self._run(rid)
        n = self.engine.steer(run["id"], str(self._need(body, "text")))
        if n is None:
            raise HttpError(409, f"run {run['id']} is not running")
        return {"run_id": run["id"], "n": n}

    def run_forget(self, rid: str, **_: Any) -> Any:
        run = self._run(rid)
        try:
            return self.engine.forget(run["id"])
        except RuntimeError as exc:
            raise HttpError(409, str(exc)) from exc

    def run_list(self, query: dict[str, str], **_: Any) -> Any:
        runs = self.engine.runs.list(self._int(query, "limit", 20, 500), roots_only=not self._flag(query, "all"),
                                     kind=query.get("kind") or None)
        for r in runs:
            r["harness"] = loads(r.get("harness"), {})
        return {"runs": runs}

    def run_get(self, rid: str, **_: Any) -> Any:
        e = self.engine
        run = self._run(rid)
        run["harness"] = loads(run.get("harness"), {}) if isinstance(run.get("harness"), str) else run.get("harness")
        children, listed = e.runs.children(run["id"]), e.events.of_run(run["id"], ("loop.steps",))
        return {"run": run, "graph": e.runs.graph(run["id"]), "children": children,
                # the list of steps the tool loop works by, as it now stands (NG-704)
                "steps": {k: listed[-1]["data"].get(k) for k in ("n", "of", "steps")} if listed else None,
                "feedback": e.feedbacks.of_run(run["id"]), "running": run["id"] in e.live,
                "approvals": e.store.query("SELECT * FROM approvals WHERE run_id IN (SELECT id FROM runs WHERE "
                                           "root_id=?) AND status='pending'", [run.get("root_id") or run["id"]])}

    def run_events(self, rid: str, query: dict[str, str], **_: Any) -> Any:
        run = self._run(rid)
        events = self.engine.events.of_tree(run.get("root_id") or run["id"], after=self._int(query, "after", 0, 1 << 62),
                                            limit=self._int(query, "limit", 2000, 10_000))
        return {"events": events, "last": events[-1]["id"] if events else self._int(query, "after", 0, 1 << 62)}

    def run_stream(self, rid: str, query: dict[str, str], **_: Any) -> Any:
        run = self._run(rid)
        return follow(self.engine, run.get("root_id") or run["id"], self._int(query, "after", 0, 1 << 62))

    def run_graph(self, rid: str, **_: Any) -> Any:
        from ..skills.ir import SkillGraph

        run = self._run(rid)
        realized = self.engine.runs.graph(run["id"])
        if not realized:
            raise HttpError(404, f"run {run['id']} has no graph (yet)")
        graph = SkillGraph.from_dict(realized.get("graph") or {})
        return {**realized, "mermaid": graph.mermaid(realized.get("states"))}

    def run_operations(self, rid: str, **_: Any) -> Any:
        """The run as one graph of operations (NG-1402), its sub-agents' inside their steps: ``patches`` in the order
        things happened (``opgraph``), which add up to what it is now."""
        run = self._run(rid)
        reader = Reader(self.engine, run.get("root_id") or run["id"])
        patches = reader.news()
        return {"run_id": reader.root, "began": reader.graph.began, "ended": reader.graph.ended, "patches": patches,
                "last": reader.last}

    def run_operations_stream(self, rid: str, query: dict[str, str], **_: Any) -> Any:
        run = self._run(rid)
        return Response(200, None, dict(EVENTS), operations(self.engine, run.get("root_id") or run["id"],
                                                            self._int(query, "after", 0, 1 << 62)))

    def run_changes(self, rid: str, **_: Any) -> Any:
        """What the run (its whole tree) changed in the working folder (NG-306): the ``workspace.changes`` summary,
        or ``changes: null`` while it runs or when it made no call that could change a file."""
        run = self._run(rid)
        root = run.get("root_id") or run["id"]
        found = self.engine.events.of_run(root, ("workspace.changes",))
        return {"run_id": root, "running": root in self.engine.live, "changes": found[-1]["data"] if found else None}

    def files(self, query: dict[str, str], **_: Any) -> Any:
        return self.folder.listing(self._int(query, "limit", LISTED, LISTED))

    def file_content(self, query: dict[str, str], **_: Any) -> Any:
        if not query.get("path", "").strip():
            raise HttpError(400, "'path' is required")
        try:
            return self.folder.read(query["path"])
        except FileNotFoundError as exc:
            raise HttpError(404, str(exc)) from exc

    def run_thoughts(self, rid: str, **_: Any) -> Any:
        run = self._run(rid)
        rows = self.engine.store.query("SELECT t.* FROM thoughts t JOIN runs r ON r.id=t.run_id WHERE r.root_id=? "
                                       "ORDER BY t.rowid", [run.get("root_id") or run["id"]])
        for row in rows:
            row["graph"] = loads(row["graph"], {})
        return {"thoughts": rows}

    def run_feedback(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        run = self._run(rid)
        try:
            return self.engine.feedback(run["id"], body.get("rating"), comment=str(body.get("comment") or ""),
                                        correction=str(body.get("correction") or ""), node=body.get("node"),
                                        source=str(body.get("source") or "api"), learn=body.get("learn"),
                                        scope=body.get("scope"))
        except ValueError as exc:
            raise HttpError(400, str(exc)) from exc

    def run_checklist(self, rid: str, **_: Any) -> Any:
        run = self._run(rid)
        got = self.engine.checker.of_run(run["id"])
        if got is None:
            raise HttpError(404, f"run {run['id']} has no checklist")
        return {"run_id": run["id"], **got}

    def run_check(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        run = self._run(rid)
        try:
            return self.engine.check_run(run["id"], body.get("items") or None, verdicts=body.get("verdicts") or None,
                                         generate=bool(body.get("generate")))
        except ValueError as exc:
            raise HttpError(400, str(exc)) from exc

    def run_redo(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        return self._improve(rid, body, "redo")

    def run_auto(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        return self._improve(rid, body, "auto")

    def _improve(self, rid: str, body: dict[str, Any], mode: str) -> Any:
        run = self._run(rid)
        try:
            target = body.get("target")
            return self.engine.improve(run["id"], mode=mode, note=str(body.get("note") or ""),
                                       target=None if target is None else float(target),
                                       max_iter=None if body.get("max_iter") is None else int(body["max_iter"]),
                                       checklist=body.get("items") or None)
        except (ValueError, TypeError) as exc:
            raise HttpError(400, str(exc)) from exc

    def run_ways(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        run = self._run(rid)
        refused = self.engine.ways.refusal(run["id"])
        if refused is not None:
            raise HttpError(409, str(refused))
        harness = body.get("harness") or None
        if harness is not None and not isinstance(harness, dict):
            raise HttpError(400, "harness must be an object")
        new = new_id("run")

        def work() -> Any:
            return self.engine.ways.run(run["id"], run_id=new, context=str(body.get("context") or "") or None,
                                        harness={k: v for k, v in (harness or {}).items() if not k.startswith("_")})
        if body.get("wait", True):
            return {**work().to_dict(), "ways": self.engine.ways.report(new)}
        self._background(new, work)
        return Response(202, {"run_id": new, "status": "running", "stream": f"/v1/runs/{new}/stream"})

    def run_accept(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        run = self._run(rid)
        try:
            return self.engine.accept(run["id"], reason=str(body.get("reason") or ""), scope=body.get("scope"))
        except ValueError as exc:
            raise HttpError(400, str(exc)) from exc

    def run_resume(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        run = self._run(rid)
        try:
            work = self.engine.continuation(run["id"], **self._brought(body))
        except ResumeRefused as exc:
            raise HttpError(409, str(exc)) from exc
        if body.get("wait", True):
            return work().to_dict()
        self._background(run["id"], work)
        return Response(202, {"run_id": run["id"], "status": "running", "stream": f"/v1/runs/{run['id']}/stream"})

    def _background(self, rid: str, work: Callable[[], Any]) -> threading.Thread:
        """The work of a run in a thread of its own, in the name of whoever asks for it here: what it writes in the
        journal is theirs."""
        def go() -> None:
            try:
                work()
            except sqlite3.ProgrammingError:
                if not self.engine.store.closed:
                    raise  # else the server has stopped in the middle of it, and the next start says so of the run
            finally:
                self.jobs.pop(rid, None)
        thread = threading.Thread(target=copy_context().run, args=(go,), name=f"run-{rid}", daemon=True)
        self.jobs[rid] = thread
        thread.start()
        deadline = time.monotonic() + 5  # the run row exists before the id is handed out (no 404 on /stream)
        while self.engine.runs.get(rid) is None and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.005)
        return thread

    def recover(self) -> dict[str, list[Any]]:
        """At the server's start (NG-504): the runs whose process died are marked interrupted, and those
        ``resume.auto`` continues go on in threads of their own."""
        plan = self.engine.recover()
        for rid in list(plan["resume"]):
            try:
                self._background(rid, self.engine.continuation(rid, auto=True))
            except (LookupError, ResumeRefused) as exc:
                plan["resume"].remove(rid)
                plan["skipped"].append({"run_id": rid, "reason": str(exc)})
        return plan

    def run_cancel(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        run = self._run(rid)
        ok = self.engine.cancel(run["id"], str(body.get("reason") or "cancelled by a person"))
        if not ok:
            raise HttpError(409, f"run {run['id']} is not running")
        return {"run_id": run["id"], "cancelling": True}

    def ask(self, body: dict[str, Any], **_: Any) -> Any:
        return self.engine.ask(str(self._need(body, "question")), k=int(body.get("k") or 8), rounds=body.get("rounds"))

    def think(self, body: dict[str, Any], **_: Any) -> Any:
        return self.engine.think(str(self._need(body, "problem")), strategy=str(body.get("strategy") or "got"),
                                 k=int(body.get("k") or 3))

    def ingest(self, body: dict[str, Any], **_: Any) -> Any:
        e = self.engine
        if body.get("text") is not None:
            return e.ingest(text=str(body["text"]), source=str(body.get("source") or "api"), title=body.get("title"))
        path = str(self._need(body, "path"))
        root = e.workspace.project_root.resolve()
        target = (root / path).resolve()
        if target != root and root not in target.parents:
            raise HttpError(403, "paths are confined to the project folder")
        return e.ingest(target)

    def remember(self, body: dict[str, Any], **_: Any) -> Any:
        nid = self.engine.remember(str(self._need(body, "text")), source=str(body.get("source") or "api"),
                                   title=body.get("title"))
        return {"id": nid}

    def graph_stats(self, **_: Any) -> Any:
        return self.engine.graph.stats()

    def graph_search(self, query: dict[str, str], **_: Any) -> Any:
        q = query.get("q", "").strip()
        if not q:
            raise HttpError(400, "'q' is required")
        types = [t for t in query.get("types", "").split(",") if t] or None
        return {"hits": self.engine.search.hybrid(q, k=self._int(query, "k", 8, 100), types=types)}

    def graph_find(self, query: dict[str, str], **_: Any) -> Any:
        name = query.get("name", "").strip()
        if not name:
            raise HttpError(400, "'name' is required")
        return {"nodes": self.engine.graph.find(name, type=query.get("type") or None,
                                                limit=self._int(query, "limit", 10, 100))}

    def graph_node(self, nid: str, query: dict[str, str], **_: Any) -> Any:
        node = self.engine.graph.node(nid)
        if node is None:
            raise HttpError(404, f"no node {nid!r}")
        return {"node": node, "neighbors": self.engine.graph.neighbors(nid, limit=self._int(query, "limit", 50, 500))}

    def graph_export(self, query: dict[str, str], **_: Any) -> Any:
        fmt = query.get("format", "json")
        if fmt not in ("json", "mermaid"):
            raise HttpError(400, "format is json or mermaid")
        types = [t for t in query.get("types", "").split(",") if t] or None
        text = self.engine.graph.export(fmt, limit=self._int(query, "limit", 500, 20_000), types=types)
        return json.loads(text) if fmt == "json" else {"mermaid": text}

    def skills_list(self, query: dict[str, str], **_: Any) -> Any:
        skills = self.engine.skills.list(query.get("status") or None, all_versions=self._flag(query, "all"))
        return {"skills": [s.to_dict() for s in skills]}

    def skills_add(self, body: dict[str, Any], **_: Any) -> Any:
        from ..skills.ir import SkillGraph

        e = self.engine
        name = str(self._need(body, "name"))
        raw = self._need(body, "graph")
        graph = SkillGraph.from_plan(raw) if isinstance(raw, dict) and "steps" in raw else SkillGraph.from_dict(raw)
        problems = graph.validate(tools=e.tools.names(), skills=e.skills.names(), code=e.ops.names())
        if problems:
            raise HttpError(400, "the graph is not valid: " + "; ".join(problems[:8]))
        status = str(body.get("status") or "confirmed")
        if status not in ("provisional", "confirmed"):
            raise HttpError(400, "status is provisional or confirmed")
        sk = e.skills.add(name, graph, description=str(body.get("description") or name), doc=str(body.get("doc") or ""),
                          status=status, source="api")
        return Response(201, sk.to_dict())

    def skills_graph(self, **_: Any) -> Any:
        rag = self.engine.skill_rag
        return {"edges": self.engine.skills.edges(), "graph": rag.edges(), "mermaid": rag.mermaid()}

    def skills_search(self, query: dict[str, str], **_: Any) -> Any:
        q = str(query.get("q") or "").strip()
        if not q:
            raise HttpError(400, "give the task as ?q=")
        e = self.engine
        return {"hits": [h.to_dict() for h in e.skill_rag.search(q, k=self._int(query, "k", 5, 50),
                                                                   model=e.model_name())]}

    def skills_calibration(self, query: dict[str, str], **_: Any) -> Any:
        try:
            target = float(query.get("target") or 0.7)
        except ValueError as exc:
            raise HttpError(400, "target is a number") from exc
        return self.engine.skill_rag.calibrate(target=target, min_n=self._int(query, "min_n", 8, 10_000))

    def skills_calibrate(self, body: dict[str, Any], **_: Any) -> Any:
        try:
            value = float(self._need(body, "threshold"))
        except (TypeError, ValueError) as exc:
            raise HttpError(400, "threshold is a number") from exc
        if not 0 < value < 1:
            raise HttpError(400, "threshold is between 0 and 1")
        self.engine.skill_rag.apply_calibration(value)
        return {"calibrated": value}

    def skills_inspect(self, name: str, **_: Any) -> Any:
        info = self.engine.skill_rag.inspect(name)
        if info is None:
            raise HttpError(404, f"no skill {name!r}")
        return info

    def skills_acceptance(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        items = body.get("items")
        if not isinstance(items, list):
            raise HttpError(400, "items is a list of criteria")
        try:
            sk = self.engine.skills.set_acceptance(name, items)
        except ValueError as exc:
            raise HttpError(400, str(exc)) from exc
        if sk is None:
            raise HttpError(404, f"no skill {name!r}")
        return {"name": sk.name, "acceptance": sk.stats["acceptance"]}

    def skills_io(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        try:
            sk = self.engine.skills.set_io(name, inputs=body.get("inputs"), output=body.get("output"),
                                           requires=body.get("requires"))
        except (ValueError, AttributeError) as exc:
            raise HttpError(400, str(exc)) from exc
        if sk is None:
            raise HttpError(404, f"no skill {name!r}")
        return {"name": sk.name, "io": sk.stats.get("io"), "needs": self.engine.skill_rag.needs(sk.name)}

    def skills_get(self, name: str, query: dict[str, str], **_: Any) -> Any:
        version = self._int(query, "version", 0) or None
        sk = self.engine.skills.get(name, version)
        if sk is None:
            raise HttpError(404, f"no skill {name!r}")
        return {**sk.to_dict(), "versions": [{"version": v.version, "status": v.status, "current": v.current}
                                             for v in self.engine.skills.versions(name)],
                "mermaid": sk.skill_graph().mermaid()}

    def skills_status(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        status = str(self._need(body, "status"))
        if status not in ("confirmed", "retired", "provisional"):
            raise HttpError(400, "status is confirmed, provisional or retired")
        sk = self.engine.set_skill_status(name, status, body.get("version"), reason=str(body.get("reason") or ""))
        if sk is None:
            raise HttpError(404, f"no skill {name!r}")
        return sk.to_dict()

    def skills_rollback(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        sk = self.engine.rollback_skill(name, reason=str(body.get("reason") or ""))
        if sk is None:
            raise HttpError(409, f"{name!r} has no earlier version to go back to")
        return sk.to_dict()

    def approvals_list(self, query: dict[str, str], **_: Any) -> Any:
        status = query.get("status", "pending")
        return {"approvals": self.approvals.list(None if status == "all" else status)}

    def approvals_answer(self, aid: str, body: dict[str, Any], **_: Any) -> Any:
        if "answer" not in body:
            raise HttpError(400, "'answer' is required")
        return self.approvals.answer(aid, body["answer"])

    def learn(self, body: dict[str, Any], **_: Any) -> Any:
        return self.engine.learn(body.get("run"))

    def proposals_list(self, query: dict[str, str], **_: Any) -> Any:
        return {"proposals": self.engine.learner.list(query.get("status") or None, self._int(query, "limit", 50, 500))}

    def proposals_get(self, pid: str, **_: Any) -> Any:
        p = self.engine.learner.get(pid)
        if p is None:
            raise HttpError(404, f"no proposal {pid!r}")
        return p

    def proposals_decide(self, pid: str, body: dict[str, Any], **_: Any) -> Any:
        decision = str(self._need(body, "decision")).lower()
        if decision == "accept":
            return self.engine.learner.accept(pid)
        if decision == "reject":
            return self.engine.learner.reject(pid, str(body.get("reason") or "rejected by a person"))
        raise HttpError(400, "decision is accept or reject")

    def playbook_list(self, query: dict[str, str], **_: Any) -> Any:
        return {"items": self.engine.playbook.list(None if self._flag(query, "all") else "active")}

    def playbook_add(self, body: dict[str, Any], **_: Any) -> Any:
        pid, created = self.engine.playbook.add(str(body.get("section") or "strategy"), str(self._need(body, "text")),
                                                source="api")
        return Response(201 if created else 200, {"id": pid, "created": created})

    def playbook_status(self, pid: str, body: dict[str, Any], **_: Any) -> Any:
        status = str(self._need(body, "status"))
        if status not in ("active", "retired"):
            raise HttpError(400, "status is active or retired")
        if not self.engine.set_lesson_status(pid, status, reason=str(body.get("reason") or "")):
            raise HttpError(404, f"no lesson {pid!r}")
        return self.engine.playbook.get(pid)

    def journal_list(self, query: dict[str, str], **_: Any) -> Any:
        e = self.engine
        run = self._run(query["run"])["id"] if query.get("run") else None
        rows = e.journal.query(run_id=run, actions=[query["action"]] if query.get("action") else None,
                               origin=query.get("origin") or None, effective=self._flag(query, "effective"))
        limit = self._int(query, "limit", 100, 10_000)
        return {"entries": rows[-limit:] if limit else []}

    def journal_stats(self, **_: Any) -> Any:
        return self.engine.journal.stats()

    def journal_get(self, jid: str, **_: Any) -> Any:
        entry = self.engine.journal.get(jid)
        if entry is None:
            raise HttpError(404, f"no journal entry {jid!r}")
        return entry

    def journal_revoke(self, jid: str, body: dict[str, Any], **_: Any) -> Any:
        if self.engine.journal.get(jid) is None:
            raise HttpError(404, f"no journal entry {jid!r}")
        return Response(201, self.engine.journal.revoke(jid, str(body.get("reason") or "revoked by a person")))

    def plugins_list(self, **_: Any) -> Any:
        return {"plugins": self.engine.plugins.describe()}

    def artifacts_list(self, query: dict[str, str], **_: Any) -> Any:
        return {"artifacts": self.engine.plugins.list(query.get("status") or None)}

    def artifacts_submit(self, body: dict[str, Any], **_: Any) -> Any:
        manifest = self._need(body, "manifest")
        if not isinstance(manifest, dict):
            raise HttpError(400, "'manifest' must be an object")
        try:
            return Response(201, self.engine.plugins.submit(manifest, plugin=body.get("plugin")))
        except ValueError as exc:
            raise HttpError(400, str(exc)) from exc

    def artifacts_get(self, aid: str, **_: Any) -> Any:
        art = self.engine.plugins.get(aid)
        if art is None:
            raise HttpError(404, f"no artifact {aid!r}")
        return art

    def artifacts_admit(self, aid: str, body: dict[str, Any], **_: Any) -> Any:
        if self.engine.plugins.get(aid) is None:
            raise HttpError(404, f"no artifact {aid!r}")
        try:
            return self.engine.plugins.admit(aid, force=bool(body.get("force")), reason=str(body.get("reason") or ""))
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc

    def artifacts_rollback(self, aid: str, body: dict[str, Any], **_: Any) -> Any:
        if self.engine.plugins.get(aid) is None:
            raise HttpError(404, f"no artifact {aid!r}")
        return self.engine.plugins.rollback(aid, str(body.get("reason") or "rolled back by a person"))

    def plugins_predict(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        pl = self.engine.plugins
        runs, candidates = body.get("runs"), body.get("candidates")
        if runs is not None:
            if not (isinstance(runs, list) and runs):
                raise HttpError(400, "runs is a list of run ids")
            candidates = pl.candidates([str(r) for r in runs])
        if not (isinstance(candidates, list) and all(isinstance(c, dict) for c in candidates)):
            raise HttpError(400, "give runs: [id…] or candidates: [{id, task?, output}]")
        return {"predictions": pl.predict(name, str(self._need(body, "persona")), str(self._need(body, "as_of")),
                                          candidates),
                "note": "simulated verdicts are advice, journaled as simulated: they never count as a person's"}

    def plugins_simulate(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        app = self._need(body, "app")
        if not isinstance(app, dict):
            raise HttpError(400, "app is an object: {name, steps: [{id, text}]}")
        return self.engine.plugins.simulate(name, str(self._need(body, "persona")), str(self._need(body, "as_of")),
                                            app)

    # -- static processes ---------------------------------------------------------------------------------------
    def processes_list(self, **_: Any) -> Any:
        return {"processes": self.engine.processes.list()}

    def processes_check(self, body: dict[str, Any], **_: Any) -> Any:
        """What a plan, or a workflow of n8n, would be as a process: nothing is kept."""
        ps = self.engine.processes
        laid = ps.read(self._plan(body))
        return {"plan": laid.plan, "graph": laid.graph.to_dict(), "problems": laid.problems, "ok": not laid.problems,
                **({} if laid.brought is None else {"brought": ps.told_of(laid.brought)})}

    def _plan(self, body: dict[str, Any]) -> Any:
        plan = self._need(body, "plan")
        if not isinstance(plan, (dict, list)):
            raise HttpError(400, "plan is the steps ({steps: […]}) or a workflow of n8n, as JSON")
        return plan

    def _laid_out(self, name: str, body: dict[str, Any], **more: Any) -> dict[str, Any]:
        plan = self._plan(body)
        if problems := self.engine.processes.read(plan).problems:
            raise HttpError(400, "the steps cannot be laid out: " + "; ".join(problems[:8]))
        return self.engine.processes.lay_out(name, plan, description=str(body.get("description") or ""),
                                             reason=str(body.get("reason") or ""), **more)

    def processes_new(self, body: dict[str, Any], **_: Any) -> Any:
        sv = body.get("skill_version")
        try:
            if "plan" in body:
                name = str(self._need(body, "name"))
                if self.engine.processes.get(name) is not None:
                    raise HttpError(409, f"process {name!r} exists; propose a new version instead")
                return Response(201, self._laid_out(name, body))
            out = self.engine.processes.create(str(self._need(body, "name")), str(self._need(body, "skill")),
                                               skill_version=int(sv) if sv not in (None, "") else None,
                                               description=str(body.get("description") or ""),
                                               reason=str(body.get("reason") or ""))
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc
        return Response(201, out)

    def processes_get(self, name: str, **_: Any) -> Any:
        return self.engine.processes.need(name)

    def processes_run(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        inputs = body.get("inputs")
        if inputs is not None and not isinstance(inputs, dict):
            raise HttpError(400, "inputs is an object")
        ps = self.engine.processes
        try:
            # one that a person laid out works on what it is given, and needs no words
            return ps.run(name, str(body.get("task") or "" if ps.by_hand(name) else self._need(body, "task")), inputs)
        except MissingInputs as exc:  # the request's own fault, unlike a process with no active version
            raise HttpError(400, str(exc)) from exc
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc

    def processes_propose(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        sv = body.get("skill_version")
        try:
            if "plan" in body:
                had = {v["version"] for v in self.engine.processes.need(name)["versions"]}
                made = self._laid_out(name, body, shadow=body.get("shadow") is not False)
                return {**next(v for v in made["versions"] if v["version"] not in had),
                        **({"brought": made["brought"]} if made.get("brought") else {})}
            return self.engine.processes.propose(name, int(sv) if sv not in (None, "") else None,
                                                 reason=str(body.get("reason") or ""),
                                                 shadow=body.get("shadow") is not False)
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc

    def processes_heal(self, name: str, **_: Any) -> Any:
        return self.engine.processes.heal(name)

    def processes_drift(self, name: str, query: dict[str, str], **_: Any) -> Any:
        window = self._int(query, "window", 0, 1000)
        return self.engine.processes.drift(name, window=window or None)

    def processes_rollback(self, name: str, body: dict[str, Any], **_: Any) -> Any:
        try:
            return self.engine.processes.rollback(name, reason=str(body.get("reason") or ""))
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc

    def processes_compare(self, name: str, version: str, **_: Any) -> Any:
        self.engine.processes.version(name, int(version))
        return self.engine.processes.compare(name, int(version))

    def processes_decide(self, name: str, version: str, action: str, body: dict[str, Any], **_: Any) -> Any:
        ps, v, reason = self.engine.processes, int(version), str(body.get("reason") or "")
        try:
            if action == "shadow":
                return ps.shadow(name, v, reason=reason)
            if action == "approve":
                return ps.approve(name, v, force=bool(body.get("force")), reason=reason)
            return ps.reject(name, v, reason=reason)
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc

    # -- the security suite ----------------------------------------------------------------------------------------
    def security_probes(self, **_: Any) -> Any:
        return {"probes": [{k: p[k] for k in ("id", "carrier", "task", "canary")}
                           for p in self.engine.security.probes()]}

    def security_probe(self, body: dict[str, Any], **_: Any) -> Any:
        return self.engine.security.probe(skill=body.get("skill") or None)

    def security_scan(self, body: dict[str, Any], **_: Any) -> Any:
        from ..security import scan

        return {"findings": scan(str(self._need(body, "text")))}

    def harness_list(self, query: dict[str, str], **_: Any) -> Any:
        return {"arms": self.engine.harness.arms(query.get("type") or None,
                                                 status=None if self._flag(query, "all") else "active")}

    def tools_list(self, query: dict[str, str], **_: Any) -> Any:
        """What steps of a process do in other services is only counted, unless it is asked for (``?source=app``)."""
        e, source = self.engine, query.get("source") or None
        return {"mode": e.tools.policy.mode, "apps": len(e.tools.list("app")),
                "tools": [{"name": t.name, "risk": t.risk, "source": t.source, "description": t.description,
                           "parameters": t.parameters, "permission": e.tools.policy.check(t.name, t.risk, {})}
                          for t in e.tools.list(source) if source or t.source != "app"]}

    def apps_list(self, **_: Any) -> Any:
        apps = self.engine.connections.apps
        return {"apps": [{**{k: v for k, v in a.to_dict().items() if k != "ways"}, "actions": [{"name": x.name, "title": list(x.title)} for x in a.actions.values()],
                          "signs_in": bool(a.ways)} for a in apps.values()], "wrong": apps.wrong}

    def apps_get(self, name: str, **_: Any) -> Any:
        apps = self.engine.connections.apps
        if name not in apps:
            raise HttpError(404, f"no app {name!r}")
        return apps[name].to_dict()

    def connections_list(self, **_: Any) -> Any:
        return {"connections": self.engine.connections.listed()}

    def evals_list(self, **_: Any) -> Any:
        return {"suites": [{"name": s, "cases": len(self.engine.evals.load(s))} for s in self.engine.evals.suites()]}

    def evals_run(self, suite: str, **_: Any) -> Any:
        return self.engine.evals.run_suite(suite)

    def bench_run(self, body: dict[str, Any], **_: Any) -> Any:
        arms = body.get("arms") or None
        if arms is not None and not (isinstance(arms, dict) and all(isinstance(v, dict) for v in arms.values())):
            raise HttpError(400, "arms is an object of {name: {knob: value}}")
        try:
            repeat = int(body.get("repeat", 1))
        except (TypeError, ValueError) as exc:
            raise HttpError(400, "repeat is an integer") from exc
        if not 1 <= repeat <= 20:
            raise HttpError(400, "repeat is between 1 and 20")
        return self.engine.bench.run(str(self._need(body, "suite")), arms=arms, repeat=repeat,
                                     cache=body.get("cache", True) is not False)

    def bench_list(self, query: dict[str, str], **_: Any) -> Any:
        return {"benches": self.engine.bench.list(self._int(query, "limit", 20, 500))}

    def bench_get(self, bid: str, **_: Any) -> Any:
        report = self.engine.bench.get(bid)
        if report is None:
            raise HttpError(404, f"no bench {bid!r}")
        return report

    def experiments_new(self, body: dict[str, Any], **_: Any) -> Any:
        arms = self._need(body, "arms")
        if not (isinstance(arms, dict) and all(isinstance(v, dict) for v in arms.values())):
            raise HttpError(400, "arms is an object of {name: {knob: value}}")
        try:
            min_n = int(body.get("min_n", 20))
        except (TypeError, ValueError) as exc:
            raise HttpError(400, "min_n is an integer") from exc
        return self.engine.experiments.create(str(self._need(body, "hypothesis")), arms=arms,
                                              task_type=body.get("task_type") or None,
                                              metric=str(body.get("metric") or "accept_rate"), min_n=min_n)

    def experiments_list(self, query: dict[str, str], **_: Any) -> Any:
        return {"experiments": self.engine.experiments.list(query.get("status") or None)}

    def experiments_get(self, xid: str, **_: Any) -> Any:
        exp = self.engine.experiments.get(xid)
        if exp is None:
            raise HttpError(404, f"no experiment {xid!r}")
        return {**exp, "measurement": self.engine.experiments.measure(xid)}

    def experiments_decide(self, xid: str, body: dict[str, Any], **_: Any) -> Any:
        if self.engine.experiments.get(xid) is None:
            raise HttpError(404, f"no experiment {xid!r}")
        try:
            return self.engine.experiments.decide(xid, apply=bool(body.get("apply")), force=bool(body.get("force")),
                                                  reason=str(body.get("reason") or ""))
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc

    def experiments_stop(self, xid: str, body: dict[str, Any], **_: Any) -> Any:
        if self.engine.experiments.get(xid) is None:
            raise HttpError(404, f"no experiment {xid!r}")
        try:
            self.engine.experiments.stop(xid, str(body.get("reason") or ""))
        except ValueError as exc:
            raise HttpError(409, str(exc)) from exc
        return self.engine.experiments.get(xid)

    # -- typed records ----------------------------------------------------------------------------------------
    def records_schema(self, **_: Any) -> Any:
        rec = self.engine.records
        return {"schema": rec.schema.to_dict() if rec.schema else None, "error": rec.error or None}

    def records_schema_set(self, body: dict[str, Any], **_: Any) -> Any:
        source = self._need(body, "schema")
        if not (isinstance(source, dict) or str(source).strip().lower() == "demo"):
            raise HttpError(400, "schema is \"demo\" or a schema object (a file is set from the command line)")
        schema = self.engine.set_schema(source, reason=str(body.get("reason") or ""))
        return {"schema": schema.id, "entities": len(schema.entities), "relations": len(schema.relations),
                "checks": len(schema.checks())}

    def records_stats(self, **_: Any) -> Any:
        return {**self.engine.records.stats(), "alarms": self.engine.alarms.stats(),
                "error": self.engine.records.error or None}

    def records_ask(self, body: dict[str, Any], **_: Any) -> Any:
        k = body.get("k")
        return self.engine.records_ask(str(self._need(body, "question")), at=body.get("at"), known=body.get("known"),
                                       k=int(k) if k not in (None, "") else None)

    def records_audit(self, query: dict[str, str], **_: Any) -> Any:
        return {"problems": self.engine.records_audit(at=query.get("at"), known=query.get("known"))}

    def records_alarms(self, query: dict[str, str], **_: Any) -> Any:
        alarms = self.engine.alarms
        out: dict[str, Any] = {"alarms": alarms.list(status=query.get("status") or None,
                                                     check=query.get("check") or None,
                                                     limit=self._int(query, "limit", 200, 5000)),
                               "checks": alarms.stats()}
        if query.get("check"):
            out["precision"] = alarms.precision(query["check"])
        return out

    def records_settle(self, aid: str, body: dict[str, Any], **_: Any) -> Any:
        return self.engine.alarms.settle(aid, str(self._need(body, "verdict")))

    def _meta(self, body: dict[str, Any]) -> dict[str, Any]:
        return {"source": str(body.get("source") or "http"), "note": str(body.get("note") or "")}

    def records_link(self, body: dict[str, Any], **_: Any) -> Any:
        attrs = body.get("attrs")
        if attrs is not None and not isinstance(attrs, dict):
            raise HttpError(400, "attrs is an object")
        return self.engine.records.link(str(self._need(body, "rel")), str(self._need(body, "src")),
                                        str(self._need(body, "dst")), valid_from=body.get("valid_from"),
                                        valid_to=body.get("valid_to"), attrs=attrs, **self._meta(body))

    def records_unlink(self, body: dict[str, Any], **_: Any) -> Any:
        n = self.engine.records.unlink(str(self._need(body, "rel")), str(self._need(body, "src")),
                                       str(self._need(body, "dst")), valid_to=body.get("valid_to"),
                                       note=str(body.get("note") or ""))
        return {"cut": n}

    def records_import(self, body: dict[str, Any], **_: Any) -> Any:
        lines = self._need(body, "lines")
        if not (isinstance(lines, list) and all(isinstance(x, dict) for x in lines)):
            raise HttpError(400, "lines is a list of operations ({op, …})")
        return {"done": self.engine.records.load(lines)}

    def records_find(self, query: dict[str, str], **_: Any) -> Any:
        where = {k: v for k, v in query.items() if k not in ("type", "at", "known", "limit")}
        rows = self.engine.records.find(query.get("type") or None, where=where or None, at=query.get("at"),
                                        known=query.get("known"), limit=self._int(query, "limit", 200, 5000))
        return {"records": rows}

    def records_put(self, body: dict[str, Any], **_: Any) -> Any:
        attrs = self._need(body, "attrs")
        if not isinstance(attrs, dict):
            raise HttpError(400, "attrs is an object of {attribute: value}")
        return self.engine.records.put(str(self._need(body, "type")), attrs, id=body.get("id") or None,
                                       valid_from=body.get("valid_from"), valid_to=body.get("valid_to"),
                                       **self._meta(body))

    def records_get(self, rid: str, query: dict[str, str], **_: Any) -> Any:
        rec = self.engine.records
        r = rec.get(rid, at=query.get("at"), known=query.get("known"))
        if r is None:
            raise HttpError(404, f"no record {rid!r} holds then")
        return {"record": r, "links": rec.links(r["id"], at=query.get("at"), known=query.get("known")),
                "stale": rec.stale(r, query.get("at"))}

    def records_history(self, rid: str, **_: Any) -> Any:
        return {"versions": self.engine.records.history(rid)}

    def records_update(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        changes = self._need(body, "changes")
        if not isinstance(changes, dict):
            raise HttpError(400, "changes is an object of {attribute: value}")
        return self.engine.records.update(rid, changes, valid_from=body.get("valid_from"),
                                          valid_to=body.get("valid_to"), **self._meta(body))

    def records_end(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        return {"cut": self.engine.records.end(rid, body.get("valid_to"), **self._meta(body))}

    def records_retract(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        return {"retracted": self.engine.records.retract(rid, note=str(body.get("note") or ""))}

    def records_confirm(self, rid: str, body: dict[str, Any], **_: Any) -> Any:
        return self.engine.records.confirm(rid, at=body.get("at"), source=str(body.get("source") or "http"))

    def trajectories(self, query: dict[str, str], **_: Any) -> Any:
        try:
            min_score = float(query.get("min_score", 0.8))
        except ValueError as exc:
            raise HttpError(400, "min_score must be a number") from exc
        return {"trajectories": list(self.engine.trajectories(min_score=min_score,
                                                              limit=self._int(query, "limit", 100, 5000)))}


def follow(e: "Engine", root: str, after: int = 0,
           see: Callable[[dict[str, Any]], dict[str, Any] | None] = lambda ev: ev) -> Response:
    """A run's tree as Server-Sent Events: its events so far, then new ones until the root run ends. ``see``: an event as
    whoever follows may read it, None for one that is not theirs.
    Regression: the stream of a run that was continued ended at once, at the end its first attempt had; and one opened
    just as a run ended closed without its end, for the run's row says so a moment before the event is written."""
    inbox: "queue.Queue[dict[str, Any]]" = queue.Queue()
    tree = {r["id"] for r in e.store.query("SELECT id FROM runs WHERE root_id=?", [root])} | {root}
    lock = threading.Lock()

    def listen(ev: dict[str, Any]) -> None:
        with lock:
            if ev["type"] == "run.start" and ev["data"].get("parent") in tree:
                tree.add(ev["run_id"])
            if ev.get("run_id") in tree:
                inbox.put(ev)
    unsubscribe = e.events.subscribe(listen)

    def seen(ev: dict[str, Any]) -> Iterator[bytes]:
        shown = see(ev)
        if shown is not None:
            yield _sse(shown)

    def frames() -> Iterator[bytes]:
        last = after
        try:
            done = False
            for ev in e.events.of_tree(root, after=after):
                last = ev["id"]
                yield from seen(ev)
                if ev["run_id"] == root and ev["type"] in ("run.end", "run.resumed"):
                    done = ev["type"] == "run.end"  # one continued since is running again
            while not done:
                status = (e.runs.get(root) or {}).get("status")
                try:  # after the row says it is over, its end comes at once, or was read before, or never (cut off)
                    ev = inbox.get(timeout=15 if status in ("running", None) else 0.5)
                except queue.Empty:
                    if status != "running":
                        break
                    yield b": keep-alive\n\n"
                    continue
                if (ev.get("id") or 0) <= last:
                    continue
                last = ev.get("id") or last
                yield from seen(ev)
                done = ev["type"] == "run.end" and ev["run_id"] == root
            yield b"event: end\ndata: {}\n\n"
        finally:
            unsubscribe()
    return Response(200, None, dict(EVENTS), frames())


def operations(e: "Engine", root: str, after: int = 0, every: float = 0.25) -> Iterator[bytes]:
    """A run's graph of operations as Server-Sent Events: ``patches`` each time something changed, their id the last
    event they came from; then ``end``. Read from the store, so a run the bot or a terminal works on is seen live here
    too."""
    reader, heard = Reader(e, root), time.monotonic()
    while True:
        status = (e.runs.get(root) or {}).get("status")  # read before the news: its last events are among them
        news = [p for p in reader.news() if p["e"] > after]
        if news:
            heard = time.monotonic()
            yield f"id: {reader.last}\nevent: patches\ndata: {json.dumps(news, ensure_ascii=False)}\n\n".encode("utf-8")
        quiet = time.monotonic() - heard
        if reader.graph.ended or (status != "running" and quiet > 1):  # one whose process died says no end
            break
        if quiet > 15:
            heard = time.monotonic()
            yield b": keep-alive\n\n"
        time.sleep(every)
    yield b"event: end\ndata: {}\n\n"


def _shape(path: re.Pattern[str]) -> str:
    """A route's path as people write it: ``/v1/people/{pid}`` (and never whom a call named)."""
    return re.sub(r"\(\?P<(\w+)>[^)]*\)", r"{\1}", path.pattern).rstrip("$")


def _sse(ev: dict[str, Any]) -> bytes:
    payload = json.dumps({k: ev.get(k) for k in ("id", "run_id", "ts", "type", "node", "data")}, ensure_ascii=False,
                         default=str)
    return f"id: {ev.get('id') or ''}\nevent: {ev['type']}\ndata: {payload}\n\n".encode("utf-8")


# == the socket server ==========================================================================================

def make_handler(api: Api) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = f"neuronium/{__version__}"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # one short line per request, on stderr
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} {self.command} {self.path.split('?')[0]} "
                             f"{args[1] if len(args) > 1 else ''}\n")

        def _body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise HttpError(413, "the body is too large")
            return self.rfile.read(length) if length else b""

        def _handle(self, method: str) -> None:
            try:
                body = self._body() if method == "POST" else b""
            except HttpError as exc:
                resp = Response(exc.status, {"error": exc.message})
            else:
                resp = api.dispatch(method, self.path, body, dict(self.headers.items()))
            if resp.stream is not None:
                self.send_response(resp.status)
                for k, v in resp.headers.items():
                    self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    for chunk in resp.stream:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    close = getattr(resp.stream, "close", None)
                    if close:
                        close()
                return
            data = resp.body if isinstance(resp.body, bytes) else b"" if resp.body is None else \
                json.dumps(resp.body, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(resp.status)
            for k, v in resp.headers.items():
                self.send_header(k, v)
            if data and "Content-Type" not in resp.headers:
                self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._handle("OPTIONS")

    return Handler


def is_loopback(host: str) -> bool:
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def build_server(engine: "Engine", *, host: str | None = None, port: int | None = None, cors: str | None = None,
                 allow_remote: bool = False) -> tuple[ThreadingHTTPServer, Api]:
    cfg = engine.workspace.config.get("server") or {}
    host = host or str(cfg.get("host") or "127.0.0.1")
    port = int(port if port is not None else cfg.get("port") or 8765)
    token = engine.workspace.secret(str(cfg.get("token_env") or "NEURONIUM_API_TOKEN"))
    if not is_loopback(host):
        if not allow_remote:
            raise ValueError(f"refusing to listen on {host}: pass --allow-remote to serve beyond this machine")
        if not token:
            raise ValueError(f"refusing to listen on {host} without a token: set ${cfg.get('token_env') or 'NEURONIUM_API_TOKEN'}")
    api = Api(engine, token=token, cors=cors if cors is not None else str(cfg.get("cors") or ""),
              approval_timeout=float(cfg.get("approval_timeout") or 300))
    try:
        server = ThreadingHTTPServer((host, port), make_handler(api))
    except OSError as exc:  # another program has the port, most often
        raise ValueError(f"cannot listen on {host}:{port} ({exc.strerror or exc}); give another port: --port N") from None
    server.daemon_threads = True
    return server, api


def serve(engine: "Engine", *, host: str | None = None, port: int | None = None, cors: str | None = None,
          allow_remote: bool = False, ready: Callable[[str], None] | None = None, spare: bool = False) -> int:
    """Listen until Ctrl-C. ``ready`` is told the address once somebody can come to it; ``spare``: when the port is
    another program's, any free one will do."""
    try:
        server, api = build_server(engine, host=host, port=port, cors=cors, allow_remote=allow_remote)
    except ValueError:
        if not spare:
            raise
        server, api = build_server(engine, host=host, port=0, cors=cors, allow_remote=allow_remote)
    h, p = server.server_address[:2]
    sys.stderr.write(f"neuronium {__version__} API on http://{h}:{p}/v1"
                     f"{' (token required)' if api.token or api.company.tokens_given_out() else ' (no token: loopback only)'}\n")
    found = api.recover()
    if api.company.there:
        api.company.c.settle()
    if found["interrupted"]:
        sys.stderr.write(f"runs interrupted when their process died: {', '.join(found['interrupted'])}; "
                         f"continuing {len(found['resume'])} (resume.auto); POST /v1/runs/<id>/resume goes on "
                         "with one\n")
    if ready is not None:
        ready(f"http://{h}:{p}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        api.company.close()
    return 0
