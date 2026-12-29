"""The company over HTTP (NG-1318; docs/API.md, "The company"): employees and their work, people and access, and each
person's own preferences.

Each route names the right it needs, and ``Api.dispatch`` looks at it before the handler runs. Those that name none
(``KNOWN``) are for anybody the company knows, and the company's own rules decide: which employees are open to them, whose
runs they may read. Whoever calls acts for themselves: a request never says for whom it is made, its token does.
"""
from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

from ..channels.common import phrase
from ..company import Company, book, has_company, words
from ..company.access import RIGHTS, Action, Employee, Person, limits_of
from ..company.desk import OWN, Answered
from ..company.models import HOLD_OUT
from ..company.staff import KIT_NOTES, KITS, kits_of, public
from ..company.talks import Talks
from ..tools.base import ToolError
from ..tools.builtin import confine, hide_secrets
from ..util import clip, short_hash

if TYPE_CHECKING:  # pragma: no cover
    from .http import Api

SURFACE = "api"
TASK = ("task", "context", "mode", "conversation", "wait")  # what a task for an employee is given with
# What somebody follows of a run without the right to its trace: what it is doing, with which tool. Never a prompt, the
# employee's instructions, or what a tool gave back.
SEEN: dict[str, tuple[str, ...]] = {
    "run.start": (), "run.end": ("status",), "run.resumed": (), "run.interrupted": (), "solve.mode": ("mode",),
    "graph.resumed": ("ops", "done"), "op.start": ("kind", "name"), "op.end": ("kind", "status", "seconds"),
    "op.unfinished": ("tool", "said"), "tool.call": ("tool",),
    "tool.result": ("tool", "ok"), "tool.denied": ("tool", "reason"), "tool.dry_run": ("tool",),
    "approval.request": ("id", "kind", "tool", "risk", "prompt", "by"), "approval.expired": ("id",),
    "person.said": ("n",), "person.heard": (), "budget.exceeded": ("error",), "verify": ("passed", "score")}
SHOWN = ("run_id", "status", "output", "score", "error", "issues", "notes", "mode", "checklist")  # of a result


class CompanyApi:
    """The handlers. ``c`` is opened when it is first needed: a workspace without a company does not get one."""

    def __init__(self, api: "Api") -> None:
        self.api = api
        self._company: Company | None = None
        self._lock = threading.Lock()

    @property
    def c(self) -> Company:
        with self._lock:
            if self._company is None:
                self._company = Company(self.api.engine)
            return self._company

    @property
    def there(self) -> bool:
        return self._company is not None or has_company(self.api.engine.workspace.home)

    def close(self) -> None:
        with self._lock:
            if self._company is not None:
                self._company.close()
                self._company = None

    # -- who calls ------------------------------------------------------------------------------------------------
    def of_token(self, secret: str) -> Person | None:
        return self.c.token_person(secret) if self.there else None

    def tokens_given_out(self) -> bool:
        """Whether a named token was ever made here: from then on nobody is let in for merely being on this computer."""
        return self.there and bool(self.c.tokens())

    def need(self, who: Person, right: str, path: str) -> None:
        self.c.check(who, Action(right), surface=SURFACE, target=path)

    def add_routes(self, r: Callable[..., None]) -> None:
        known = "known"
        one, run = "/v1/employees/(?P<eid>[^/]+)", "/v1/employees/(?P<eid>[^/]+)/runs/(?P<rid>[^/]+)"
        r("GET", "/v1/me", self.me, "who the token stands for: role, rights, limits, what was used today", right=known)
        r("GET", "/v1/me/preferences", self.wishes, "how you like answers, and what waits for your word", right=known)
        r("POST", "/v1/me/preferences", self.wish_add, "keep a wish: {text, kind?}", right=known)
        r("POST", "/v1/me/preferences/(?P<wid>[^/]+)", self.wish_change,
          "other words {text}, or {undo: true}, or {remove: true}", right=known)
        r("POST", "/v1/me/proposals/(?P<wid>[^/]+)", self.wish_answer, "keep a proposed wish or not: {accept: true|false}",
          right=known)
        r("POST", "/v1/me/forget", self.me_forget, "delete what is kept of your words: {sure: true}", right=known)
        r("GET", "/v1/employees", self.staff, "the employees open to you; whole, for who may manage them", right=known)
        r("POST", "/v1/employees", self.staff_add, "make an employee: {name, does, instructions, tools, …}",
          right="employees")
        r("POST", "/v1/employees/draft", self.staff_draft, "an employee drafted from words, not made: {words, previous?, "
          "language?}", right="employees")
        r("GET", one, self.employee, "an employee", right=known)
        r("POST", one, self.employee_change, "change the fields named: {does?, tools?, talk?, mode?, on?, …}",
          right="employees")
        r("POST", f"{one}/remove", self.employee_remove, "remove an employee: {purge?}", right="employees")
        r("POST", f"{one}/runs", self.run_start, "give a task: {task, context?, conversation?, mode?, wait?}", right=known)
        r("GET", f"{one}/runs", self.run_list, "your runs with it; everybody's, with the right to: ?person=&limit=",
          right=known)
        r("GET", run, self.run_get, "a run: its task, answer and state", right=known)
        r("GET", f"{run}/stream", self.run_stream, "what it is doing, as Server-Sent Events: ?after=<event id>",
          right=known)
        r("POST", f"{run}/say", self.run_say, "add words to your running task: {text}", right=known)
        r("POST", f"{run}/cancel", self.run_cancel, "stop a running task", right=known)
        r("POST", f"{run}/feedback", self.run_feedback, "your verdict: {rating, comment?, correction?}", right=known)
        r("POST", f"{one}/read", self.employee_read, "documents into its memory: {text, title?}, {path} in its folder, "
          "or {} for the whole folder", right="teach")
        r("POST", f"{one}/export", self.employee_export, "its accepted work as training data: {personal?: mask|keep|skip, "
          "plain_only?}", right="export")
        r("POST", f"{one}/compare", self.employee_compare, "its model and another on its own cases: {model, limit?}",
          right="employees")
        r("POST", f"{one}/model", self.employee_model, "put it on another model: {model, force?, reason?}",
          right="employees")
        r("POST", f"{one}/rollback", self.employee_rollback, "back to the model before: {reason?}", right="employees")
        r("GET", "/v1/company/approvals", self.approvals, "actions that wait for you, or that you asked for: ?all=1",
          right=known)
        r("POST", "/v1/company/approvals/(?P<aid>[^/]+)", self.approval_answer, "{answer: yes | no}, or words to a "
          "question", right=known)
        r("GET", "/v1/company/usage", self.usage, "runs and tokens by employee and person: ?days=30", right="runs")
        r("GET", "/v1/company/export", self.company_export, "the company as one file: ?people=1", right="employees")
        r("POST", "/v1/company/load", self.company_load, "bring the company to what such a file says", right="employees")
        r("GET", "/v1/people", self.people, "who may use the employees", right="people")
        r("POST", "/v1/people", self.person_add, "add somebody: {name, role?, groups?, handles?, limits?}", right="people")
        r("GET", "/v1/people/(?P<pid>[^/]+)", self.person, "a person", right="people")
        r("GET", "/v1/people/(?P<pid>[^/]+)/can", self.person_can, "what would be decided: ?employee=&tool=&subject=",
          right="people")
        r("POST", "/v1/people/(?P<pid>[^/]+)", self.person_change, "change: {name?, role?, groups?, active?, handles?, "
          "limits?}", right="people")
        r("POST", "/v1/people/(?P<pid>[^/]+)/remove", self.person_remove, "remove somebody: {forget?}", right="people")
        r("POST", "/v1/people/(?P<pid>[^/]+)/forget", self.person_forget, "delete what is kept of their words",
          right="people")
        r("GET", "/v1/invites", self.invites, "invitations that wait", right="people")
        r("POST", "/v1/invites", self.invite, "a code that lets one person in, shown once: {role?, groups?, name?, days?, "
          "person?}", right="people")
        r("POST", "/v1/invites/(?P<iid>[^/]+)/cancel", self.invite_cancel, "cancel an invitation", right="people")
        r("GET", "/v1/roles", self.roles, "roles with their rights and limits, and what each right means", right="people")
        r("POST", "/v1/roles", self.role_set, "make or change a role: {name, rights?, limits?, note?}", right="people")
        r("POST", "/v1/roles/(?P<name>[^/]+)/remove", self.role_remove, "remove a role nobody has", right="people")
        r("GET", "/v1/tokens", self.tokens, "the named tokens of this API, without the tokens themselves", right="tokens")
        r("POST", "/v1/tokens", self.token_add, "a token, shown once: {name, role | person, days?}", right="tokens")
        r("POST", "/v1/tokens/(?P<tid>[^/]+)/revoke", self.token_revoke, "end a token now", right="tokens")
        r("GET", "/v1/audit", self.audit, "the record of access: ?who=&action=&target=&denied=1&since=&after=&limit=",
          right="audit")

    # == one's own ==================================================================================================
    def me(self, who: Person, **_: Any) -> Any:
        role = self.c.roles().get(who.role)
        return {"id": who.id, "name": who.name, "role": who.role, "groups": list(who.groups),
                "rights": [r for r in RIGHTS if role is not None and r in role.rights],
                "limits": {k: v for k, v in limits_of(who, role).items() if v}, "today": self.c.used_today(who.id)}

    def wishes(self, who: Person, **_: Any) -> Any:
        return {"preferences": self.c.preferences(who), "proposals": self.c.proposals(who)}

    def wish_add(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        return self.c.keep_preference(who, str(self._need(body, "text")), kind=str(body.get("kind") or "other"),
                                      surface=SURFACE)

    def wish_change(self, who: Person, wid: str, body: dict[str, Any], **_: Any) -> Any:
        if body.get("remove") is True:
            return {"removed": self.c.drop_preference(who, wid, surface=SURFACE)}
        if body.get("undo") is True:
            return {"undone": self.c.undo_preference(who, wid, surface=SURFACE)}
        return self.c.change_preference(who, wid, str(self._need(body, "text")), surface=SURFACE)

    def wish_answer(self, who: Person, wid: str, body: dict[str, Any], **_: Any) -> Any:
        if not isinstance(body.get("accept"), bool):
            raise ValueError("'accept' is true or false")
        return {"kept": self.c.answer_proposal(who, wid, body["accept"], surface=SURFACE)}

    def me_forget(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        if body.get("sure") is not True:
            raise ValueError("this deletes your preferences, conversations, runs and files: send {\"sure\": true}")
        return {"forgotten": self.c.forget(who, surface=SURFACE)}

    # == the employees ==============================================================================================
    def _one(self, who: Person, eid: str) -> Employee:
        """An employee ``who`` may know of: one open to them, or any, for whoever manages them."""
        e = self.c.find_employee(eid)
        if not self.c.may(who, "employees") and e.id not in {x.id for x in self.c.open_to(who)}:
            raise KeyError(f"no employee {eid!r}")
        return e

    def _shown(self, who: Person, e: Employee) -> dict[str, Any]:
        if self.c.may(who, "employees"):
            return public(e)
        kits, left = kits_of(e.tools)
        return {"id": e.id, "name": e.name, "does": e.does, "tools": [*kits, *left], "mode": e.mode}

    def staff(self, who: Person, **_: Any) -> Any:
        shown = self.c.employees() if self.c.may(who, "employees") else self.c.open_to(who)
        out: dict[str, Any] = {"employees": [self._shown(who, e) for e in shown]}
        if self.c.may(who, "employees"):  # what an employee can be made of
            out["kits"] = {k: {"tools": list(v), "note": KIT_NOTES[k]} for k, v in KITS.items()}
            out["models"] = sorted(self.c.presets())
        return out

    def staff_add(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        return public(self.c.add_employee(who, body, surface=SURFACE))

    def staff_draft(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        previous = body.get("previous")
        if previous is not None and not isinstance(previous, dict):
            raise ValueError("'previous' is the draft that is changed")
        return {"draft": self.c.draft_employee(who, str(self._need(body, "words")), previous=previous,
                                               language=str(body.get("language") or ""), surface=SURFACE)}

    def employee(self, who: Person, eid: str, **_: Any) -> Any:
        return self._shown(who, self._one(who, eid))

    def employee_change(self, who: Person, eid: str, body: dict[str, Any], **_: Any) -> Any:
        return public(self.c.change_employee(who, eid, body, surface=SURFACE))

    def employee_remove(self, who: Person, eid: str, body: dict[str, Any], **_: Any) -> Any:
        return {"removed": self.c.remove_employee(who, eid, purge=body.get("purge") is True, surface=SURFACE).id}

    def employee_read(self, who: Person, eid: str, body: dict[str, Any], **_: Any) -> Any:
        if body.get("text") is not None:
            return self.c.read_documents(who, eid, text=str(body["text"]), title=str(body.get("title") or ""),
                                         surface=SURFACE)
        folder = self.c.folder_of(self.c.find_employee(eid))
        try:  # over the API a file is named within the employee's folder, whoever asks
            paths = [confine(folder, str(body["path"]))] if body.get("path") else []
            return self.c.read_documents(who, eid, paths, surface=SURFACE)
        except ToolError as exc:
            raise PermissionError(str(exc)) from exc
        except OSError as exc:  # a name no file can have
            raise ValueError(f"it could not be read: {exc.strerror or exc}") from exc

    def employee_export(self, who: Person, eid: str, body: dict[str, Any], **_: Any) -> Any:
        """The three files of ``neuronium employee export``, in the answer: nothing is left on the server's disk."""
        given = _typed(body, hold_out=float)
        with tempfile.TemporaryDirectory(prefix="neuronium-export-") as tmp:
            about = self.c.export_work(who, eid, tmp, personal=str(body.get("personal") or "mask"),
                                       plain_only=body.get("plain_only") is True,
                                       hold_out=given.get("hold_out", HOLD_OUT), surface=SURFACE)
            rows = {name: [json.loads(line) for line in (Path(tmp) / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
                    for name in ("journal", "trajectories")}
        return {**{k: v for k, v in about.items() if k not in ("folder", "files")}, **rows}

    def employee_compare(self, who: Person, eid: str, body: dict[str, Any], **_: Any) -> Any:
        return self.c.compare_models(who, eid, str(self._need(body, "model")), surface=SURFACE,
                                     limit=int(_typed(body, limit=float).get("limit") or 20),
                                     exported=body.get("exported") is True)

    def employee_model(self, who: Person, eid: str, body: dict[str, Any], **_: Any) -> Any:
        return self.c.switch_model(who, eid, str(self._need(body, "model")), force=body.get("force") is True,
                                   reason=str(body.get("reason") or ""), surface=SURFACE)

    def employee_rollback(self, who: Person, eid: str, body: dict[str, Any], **_: Any) -> Any:
        return self.c.roll_back(who, eid, reason=str(body.get("reason") or ""), surface=SURFACE)

    # == their work =================================================================================================
    def run_start(self, who: Person, eid: str, body: dict[str, Any], **_: Any) -> Any:
        from .http import Response

        extra = sorted(set(body) - set(TASK))
        if extra:
            raise ValueError(f"a task for an employee has {', '.join(TASK)}, not {', '.join(extra)}: its model, tools and "
                             "instructions are its own")
        task = str(self._need(body, "task"))
        mode = str(body.get("mode") or "") or None
        if mode not in (None, "auto", "plan", "loop"):
            raise ValueError("mode is auto, plan or loop")
        if eid == OWN:
            raise KeyError("the workspace's own agent is at /v1/runs")
        talks, name = Talks(self.c, f"{SURFACE}:{who.id}"), str(body.get("conversation") or "").strip()
        if len(name) > 200:
            raise ValueError("'conversation' is a name of at most 200 characters")
        # a program speaks for many people with one token: each of its conversations has a memory of its own
        scope = f"{who.id}/{short_hash(name, 16)}" if who.id.startswith("token:") and name else who.id
        work = self.c.begin(who, eid, surface=SURFACE, chat=name, scope=scope)

        def context() -> dict[str, Any]:
            parts = [str(body["context"])] if body.get("context") else []
            if name:
                parts += talks.earlier(name, work.employee, work.engine, who)[0]
            return {"context": "\n\n".join(parts) or None}

        def go() -> Any:
            result = self.c.carry_out(work, task, mode=mode, prepare=context)
            if name:
                talks.keep_turn(name, employee=work.employee, person=who.id, question=task, run_id=work.run_id,
                                answer=result.text() or f"({result.status}: {result.error})")
            return result
        if body.get("wait", True) is not False:
            return self._result(go())

        def run() -> None:
            try:
                go()
            except Exception as exc:  # noqa: BLE001 - said in the run's own row where there is one, and here
                # Regression: a server stopped in the middle of a run printed a traceback of its closed store; the next
                # start settles the run
                with contextlib.suppress(sqlite3.ProgrammingError):
                    self.api.engine.events.emit(None, "company.error", where="run", run=work.run_id, error=hide_secrets(
                        f"{type(exc).__name__}: {exc}", self.c.engine.workspace.env))
            finally:
                self.api.jobs.pop(work.run_id, None)
        thread = threading.Thread(target=run, name=f"run-{work.run_id}", daemon=True)
        self.api.jobs[work.run_id] = thread
        thread.start()
        until = time.monotonic() + 5  # its row is there before its id is given out
        while work.engine.runs.get(work.run_id) is None and thread.is_alive() and time.monotonic() < until:
            time.sleep(0.005)
        return Response(202, {"run_id": work.run_id, "status": "running",
                              "stream": f"/v1/employees/{work.employee}/runs/{work.run_id}/stream"})

    @staticmethod
    def _result(result: Any) -> dict[str, Any]:
        out = result.to_dict()
        return {k: out[k] for k in SHOWN}

    def _work(self, who: Person, eid: str, rid: str) -> tuple[dict[str, Any], Any]:
        """The line of a run of this employee that ``who`` may look at, and the engine it is in."""
        work = self.c.their_run(who, rid, surface=SURFACE)
        e = self.c.employee(work["employee"])
        if e is None or eid.casefold() not in (e.id, e.name.casefold()):
            raise KeyError(f"no run {rid!r}")
        return work, self.c.engine_of(e.id)

    def run_list(self, who: Person, eid: str, query: dict[str, str], **_: Any) -> Any:
        e = self._one(who, eid)
        everybody = self.c.may(who, "runs")
        person = str(query.get("person") or "") if everybody else who.id
        engine = self.c.engine_of(e.id)
        rows = self.c.works(employee=e.id, person=person, limit=self.api._int(query, "limit", 50, 500))
        if any(r["person"] != who.id for r in rows):
            self.c.record(who, "run.read", e.id, surface=SURFACE, data={"runs": len(rows)})
        return {"runs": [self._line(r, engine.runs.get(r["run_id"]) or {}) for r in rows]}

    @staticmethod
    def _line(work: Mapping[str, Any], run: Mapping[str, Any]) -> dict[str, Any]:
        return {"run_id": work["run_id"], "employee": work["employee"], "person": work["person"], "status": work["status"],
                "conversation": work["chat"] if work["surface"] == SURFACE else "", "surface": work["surface"],
                "started": work["started"], "ended": work["ended"], "tokens": work["tokens"], "task": run.get("task") or ""}

    def run_get(self, who: Person, eid: str, rid: str, **_: Any) -> Any:
        work, engine = self._work(who, eid, rid)
        run = engine.runs.get(work["run_id"]) or {}
        verdicts = [{"rating": f.get("rating"), "comment": f.get("comment"), "ts": f.get("ts")}
                    for f in engine.feedbacks.of_run(work["run_id"])]
        return {**self._line(work, run), "output": run.get("output") or "", "error": run.get("error") or "",
                "score": run.get("score"), "running": work["run_id"] in self.c.live, "feedback": verdicts,
                "approvals": [self._asked(a) for a in self.c.approvals(who) if a["run_id"] == work["run_id"]]}

    def run_stream(self, who: Person, eid: str, rid: str, query: dict[str, str], **_: Any) -> Any:
        from .http import follow

        work, engine = self._work(who, eid, rid)
        env = self.api.engine.workspace.env

        def see(ev: dict[str, Any]) -> dict[str, Any] | None:
            fields, data = SEEN.get(str(ev.get("type"))), ev.get("data") or {}
            if ev.get("type") == "plan":  # the names of its steps, as a chat's status lists them
                ops = [o for o in (data.get("graph") or {}).get("ops") or [] if isinstance(o, dict)]
                return {**ev, "data": {"steps": [{"id": o.get("id"), "name": hide_secrets(clip(
                    str(o.get("name") or o.get("id") or ""), 80), env)} for o in ops]}}
            if ev.get("type") == "loop.steps":  # the tool loop's list, as the status shows it: without why it changed
                return {**ev, "data": {"n": data.get("n"), "of": data.get("of"), "steps": [
                    {"id": s.get("id"), "name": hide_secrets(clip(str(s.get("what") or ""), 80), env), "state": s.get("state")}
                    for s in data.get("steps") or [] if isinstance(s, dict)]}}
            if fields is None:
                return None
            data = {k: v for k, v in data.items() if k in fields}
            said = phrase(ev) if ev["type"] == "tool.call" else None
            if said is not None and said[1].get("what"):  # "prices.xlsx", as a chat's status says it
                data["what"] = hide_secrets(str(said[1]["what"]), env)
            return {**ev, "data": data}
        return follow(engine, work["run_id"], self.api._int(query, "after", 0, 1 << 62),
                      (lambda ev: ev) if self.c.may(who, "workspace") else see)

    def run_say(self, who: Person, eid: str, rid: str, body: dict[str, Any], **_: Any) -> Any:
        from .http import HttpError

        work, engine = self._work(who, eid, rid)
        if work["person"] != who.id:  # words put into somebody's task would be taken for theirs
            raise HttpError(403, "only the person who gave the task adds to it")
        n = engine.steer(work["run_id"], str(self._need(body, "text")))
        if n is None:
            raise HttpError(409, f"run {rid} is not running")
        return {"run_id": rid, "n": n}

    def run_cancel(self, who: Person, eid: str, rid: str, **_: Any) -> Any:
        from .http import HttpError

        work, _engine = self._work(who, eid, rid)
        if not self.c.cancel(who, work["run_id"], surface=SURFACE):
            raise HttpError(409, f"run {rid} is not running in this process")
        return {"run_id": rid, "cancelling": True}

    def run_feedback(self, who: Person, eid: str, rid: str, body: dict[str, Any], **_: Any) -> Any:
        work, _engine = self._work(who, eid, rid)
        out = self.c.rate(who, work["run_id"], body.get("rating"), comment=str(body.get("comment") or ""),
                          correction=str(body.get("correction") or ""), surface=SURFACE,
                          language=words.lang(body.get("language")))
        return {"run_id": rid, "noted": True, "proposal": out["proposal"]}

    # == a yes that is waited for ====================================================================================
    @staticmethod
    def _asked(row: Mapping[str, Any]) -> dict[str, Any]:
        return {k: row.get(k) for k in ("id", "kind", "status", "employee", "run_id", "tool", "risk", "args", "prompt",
                                        "options", "asker", "approvers", "created", "expires", "answer", "answered_by",
                                        "answered")}

    def approvals(self, who: Person, query: dict[str, str], **_: Any) -> Any:
        rows = self.c.approvals(who, waiting=not self.api._flag(query, "all"), limit=self.api._int(query, "limit", 100, 500))
        return {"approvals": [{**self._asked(r), "yours": self.c.may_answer(who, r)} for r in rows]}

    def approval_answer(self, who: Person, aid: str, body: dict[str, Any], **_: Any) -> Any:
        from .http import HttpError

        row = self.c.approval(aid)
        if row is None or not (who.id == row["asker"] or self.c.may_answer(who, row) or self.c.may(who, "runs")):
            raise KeyError(f"nothing {aid!r} waits for an answer")
        said = self._need(body, "answer")
        try:
            if row["kind"] == "question":
                return self._asked(self.c.answer(who, aid, text=str(said), surface=SURFACE))
            if said not in (True, False, "yes", "no"):
                raise HttpError(400, "'answer' is yes or no")
            return self._asked(self.c.answer(who, aid, yes=said in (True, "yes"), surface=SURFACE))
        except Answered as exc:
            raise HttpError(409, str(exc)) from exc

    # == the company as a whole ======================================================================================
    def usage(self, query: dict[str, str], **_: Any) -> Any:
        days = self.api._int(query, "days", 30, 3650)
        return {"days": days, "usage": self.c.usage(days=days)}

    def company_export(self, who: Person, query: dict[str, str], **_: Any) -> Any:
        people = self.api._flag(query, "people")
        if people:
            self.need(who, "people", "/v1/company/export")
        return book.dump(self.c, people=people)

    def company_load(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        return book.load(self.c, who, body, surface=SURFACE)

    # == people and access ===========================================================================================
    def _person(self, p: Person) -> dict[str, Any]:
        return {"id": p.id, "name": p.name, "role": p.role, "groups": list(p.groups), "active": p.active,
                "limits": dict(p.limits), "handles": self.c.handles(p.id), "today": self.c.used_today(p.id)}

    def people(self, **_: Any) -> Any:
        known = {p.id for p in self.c.people()}
        return {"people": [{**self._person(p), "from": "company" if p.id in known else "config"}
                           for p in self.c.everyone()], "groups": self.c.groups()}

    def _found(self, pid: str) -> Person:
        return next((p for p in self.c.everyone() if p.id == pid), None) or self.c.find(pid)

    def person(self, pid: str, **_: Any) -> Any:
        return self._person(self._found(pid))

    def person_can(self, pid: str, query: dict[str, str], **_: Any) -> Any:
        who = self._found(pid)
        subject, tool = str(query.get("subject") or ""), str(query.get("tool") or "")
        key = "url" if "://" in subject else "command" if tool == "shell" else "path"
        d = self.c.would(who, str(self._need(query, "employee")), tool, {key: subject} if subject else {})
        return {"verdict": d.verdict, "reason": d.reason, "about": d.detail, "by": list(d.by),
                "says": "" if d.verdict != "deny" else words.reason("en", d)}

    @staticmethod
    def _of_a_person(body: Mapping[str, Any], allowed: tuple[str, ...]) -> dict[str, Any]:
        extra = sorted(set(body) - set(allowed))
        if extra:
            raise ValueError(f"a person has {', '.join(allowed)}, not {', '.join(extra)}")
        return _typed(body, groups=list, handles=dict, limits=dict, active=bool, name=str, role=str)

    def person_add(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        return self._person(self.c.add_person(who, surface=SURFACE, **self._of_a_person(
            body, ("name", "role", "groups", "handles", "limits"))))

    def person_change(self, who: Person, pid: str, body: dict[str, Any], **_: Any) -> Any:
        p = self.c.change_person(who, pid, surface=SURFACE, **self._of_a_person(
            body, ("name", "role", "groups", "active", "handles", "limits")))
        return {**self._person(p), "tokens_they_made": self.c.tokens_made_by(p.id) if not p.active else []}

    def person_remove(self, who: Person, pid: str, body: dict[str, Any], **_: Any) -> Any:
        p = self.c.find(pid)
        forgotten = self.c.forget(who, p.id, surface=SURFACE) if body.get("forget") is True else None
        self.c.remove_person(who, p.id, surface=SURFACE)
        return {"removed": p.id, "forgotten": forgotten, "tokens_they_made": self.c.tokens_made_by(p.id)}

    def person_forget(self, who: Person, pid: str, **_: Any) -> Any:
        return {"forgotten": self.c.forget(who, pid, surface=SURFACE)}

    def invites(self, **_: Any) -> Any:
        return {"invites": self.c.invites()}

    def invite(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        given = _typed(body, groups=list, days=float)
        row, code = self.c.invite(who, role=str(body.get("role") or "member"), groups=given.get("groups") or [],
                                  name=str(body.get("name") or ""), person=str(body.get("person") or ""),
                                  days=given.get("days") or 7, surface=SURFACE)
        return {**row, "code": code}

    def invite_cancel(self, who: Person, iid: str, **_: Any) -> Any:
        self.c.cancel_invite(who, iid, surface=SURFACE)
        return {"cancelled": iid}

    def roles(self, **_: Any) -> Any:
        return {"roles": [self._role(r) for r in self.c.roles().values()], "rights": RIGHTS}

    @staticmethod
    def _role(role: Any) -> dict[str, Any]:
        return {"name": role.name, "rights": [r for r in RIGHTS if r in role.rights], "limits": dict(role.limits),
                "note": role.note}

    def role_set(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        return self._role(self.c.set_role(who, str(self._need(body, "name")), surface=SURFACE,
                                          **_typed(body, rights=list, limits=dict, note=str)))

    def role_remove(self, who: Person, name: str, **_: Any) -> Any:
        self.c.remove_role(who, name, surface=SURFACE)
        return {"removed": name}

    def tokens(self, **_: Any) -> Any:
        return {"tokens": self.c.tokens()}

    def token_add(self, who: Person, body: dict[str, Any], **_: Any) -> Any:
        row, secret = self.c.make_token(who, str(self._need(body, "name")), role=str(body.get("role") or ""),
                                        person=str(body.get("person") or ""), days=_typed(body, days=float).get("days", 90),
                                        surface=SURFACE)
        return {**row, "token": secret}

    def token_revoke(self, who: Person, tid: str, **_: Any) -> Any:
        return self.c.revoke_token(who, tid, surface=SURFACE)

    def audit(self, query: dict[str, str], **_: Any) -> Any:
        rows = self.c.audit(who=str(query.get("who") or ""), action=str(query.get("action") or ""),
                            target=str(query.get("target") or ""), verdict="deny" if self.api._flag(query, "denied") else "",
                            since=str(query.get("since") or ""), after=self.api._int(query, "after", 0, 1 << 62),
                            limit=self.api._int(query, "limit", 100, 10_000))
        return {"audit": rows}

    @staticmethod
    def _need(body: Mapping[str, Any], key: str) -> Any:
        value = body.get(key)
        if value in (None, ""):
            raise ValueError(f"{key!r} is required")
        return value


KINDS = {list: "a list", dict: "an object", str: "text", bool: "true or false", float: "a number"}


def _typed(body: Mapping[str, Any], **kinds: type) -> dict[str, Any]:
    """The body's fields of these names, each looked at to be of its kind (``float``: any number there is); what is not
    there, or null, is left out."""
    out = {}
    for key, kind in kinds.items():
        value = body.get(key)
        if value is None:
            continue
        if not (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                if kind is float else isinstance(value, kind)):
            raise ValueError(f"{key!r} is {KINDS[kind]}")
        out[key] = value
    return out
