"""The command line of a company (NG-1301…1353; docs/COMPANY.md): employees, people, roles, tokens, the record of access,
approvals and one's own preferences.

Whoever runs these commands sits at the computer the workspace is on, so they act as its owner (``Company.me``); each
change still goes through ``access.decide`` and into the record, like one made in a chat or through the API.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Sequence

from .util import clip

if TYPE_CHECKING:  # pragma: no cover
    from .cli import App
    from .company import Company
    from .company.access import Employee

SURFACE = "cli"
EMPLOYEE = ("list", "show", "add", "draft", "set", "on", "off", "remove", "run", "runs", "rate", "read", "export", "compare",
            "model", "rollback")
PEOPLE = ("list", "add", "set", "on", "off", "remove", "invite", "invites", "cancel", "can", "me", "forget")
Add = Callable[..., argparse.ArgumentParser]


def add_commands(add: Add) -> None:
    """The parsers, given ``cli.build_parser``'s own way to add one."""
    sp = add("employee", cmd_employee, "AI employees: list | show ID | add NAME | draft \"WORDS\" | set ID | on ID | off ID | "
                                       "remove ID | run ID TASK | runs [ID] | rate RUN +/- | read ID [PATH…] | export ID "
                                       "DIR | compare ID --model NAME | model ID NAME | rollback ID")
    sp.add_argument("what", nargs="?", choices=EMPLOYEE)
    sp.add_argument("args", nargs="*")
    sp.add_argument("--id", help="add: its id (made from the name when absent)")
    sp.add_argument("--name", help="set: another name")
    sp.add_argument("--does", metavar="TEXT", help="what it does, in one line")
    sp.add_argument("--instructions", metavar="TEXT", help="how it works (@file reads a file)")
    sp.add_argument("--model", metavar="NAME", help="an entry of the config's \"models\" (main: the workspace's own)")
    sp.add_argument("--tools", metavar="LIST", help="tools and kits, comma-separated (files.read, files, web, memory, …)")
    sp.add_argument("--deny", metavar="LIST", help="tools it never uses")
    sp.add_argument("--skills", metavar="LIST", help="skills of the workspace it is given")
    sp.add_argument("--mode", choices=["ask", "auto", "read-only"], help="how its actions are allowed (default: ask)")
    sp.add_argument("--no-ask", dest="no_ask", metavar="LIST", help="tools that act without asking in the mode ask")
    sp.add_argument("--folder", help="its folder inside the workspace's (default: staff/<id>)")
    sp.add_argument("--reads", metavar="LIST", help="shared with it: company, company:<folder>, records, employee:<id>")
    sp.add_argument("--talk", metavar="LIST", help="who may use it: team (everyone but guests; as it is when you do not say), "
                                                    "everyone, role:…, group:…, person:…")
    sp.add_argument("--not-talk", dest="not_talk", metavar="LIST", help="who may not, whatever --talk says")
    sp.add_argument("--approvers", metavar="LIST", help="who allows its actions (the same words, and asker)")
    for name, text in (("second-person", "somebody else allows what a person asked for"),
                       ("learns", "it learns for everybody from those who may teach it")):
        sp.add_argument(f"--{name}", dest=name.replace("-", "_"), choices=["yes", "no"], help=text)
    for channel, text in (("telegram", "a Telegram bot of its own: the environment variable with its token"),
                          ("slack", "a Slack app of its own: the variable with its bot token (xoxb-…)"),
                          ("slack-app", "and the one with its app-level token (xapp-…)")):
        sp.add_argument(f"--{channel}-token-env", dest=f"{channel.replace('-', '_')}_token_env", metavar="VAR", help=text)
    sp.add_argument("--from", dest="file", metavar="FILE", help="add, set: the fields from a JSON file")
    sp.add_argument("-m", "--message", help="rate: what was wrong")
    sp.add_argument("--fix", help="rate: the answer as it should have been")
    sp.add_argument("--personal", choices=["mask", "keep", "skip"], default="mask",
                    help="export: what is done with addresses, phones, cards and people's names (default: mask)")
    sp.add_argument("--plain-only", action="store_true", dest="plain_only",
                    help="export: only answers to people with no wishes of their own about their form")
    sp.add_argument("--hold-out", type=float, default=0.2, dest="hold_out", metavar="SHARE",
                    help="export: the share of the accepted answers kept here to compare on (default 0.2; 0: none)")
    sp.add_argument("--exported", action="store_true", help="compare: also on answers that were exported, for a model that "
                                                            "was not trained on them")
    sp.add_argument("--limit", type=int, help="runs, compare: how many")
    sp.add_argument("--force", action="store_true", help="model: without a comparison that allows it (give --reason)")
    sp.add_argument("--reason", help="model, rollback: why")
    sp.add_argument("--purge", action="store_true", help="remove: delete its memory too, not only put it aside")
    sp.add_argument("-y", "--yes", action="store_true", help="draft: make it as drafted; run: allow every action (careful)")

    sp = add("people", cmd_people, "who may use the employees: list | add NAME | set WHO | on WHO | off WHO | remove WHO | "
                                   "invite | invites | cancel ID | can WHO EMPLOYEE [TOOL [SUBJECT]] | me WHO | forget WHO")
    sp.add_argument("what", nargs="?", choices=PEOPLE)
    sp.add_argument("args", nargs="*")
    sp.add_argument("--name")
    sp.add_argument("--role", help="owner, admin, member, guest, or one of your own (neuronium roles)")
    sp.add_argument("--groups", metavar="LIST")
    for channel, what in (("telegram", "a Telegram user id"), ("slack", "TEAM:USER"), ("email", "an address")):
        sp.add_argument(f"--{channel}", metavar="ID", help=what)
    sp.add_argument("--runs-per-day", dest="runs_per_day", type=int, metavar="N", help="a limit of their own (0: none)")
    sp.add_argument("--tokens-per-day", dest="tokens_per_day", type=int, metavar="N")
    sp.add_argument("--days", type=float, help="invite: how long the code holds (default 7)")
    sp.add_argument("--for", dest="person", metavar="WHO", help="invite: a person already here, to add a channel")
    sp.add_argument("--forget", action="store_true", help="remove: with everything they wrote")

    sp = add("roles", cmd_roles, "what people may do: list | set NAME | remove NAME")
    sp.add_argument("what", nargs="?", choices=["list", "set", "remove"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--rights", metavar="LIST")
    sp.add_argument("--runs-per-day", dest="runs_per_day", type=int, metavar="N", help="for a person of this role (0: none)")
    sp.add_argument("--tokens-per-day", dest="tokens_per_day", type=int, metavar="N")
    sp.add_argument("--note")

    sp = add("tokens", cmd_tokens, "tokens for the HTTP API: list | add NAME (--role R | --person WHO) | revoke ID")
    sp.add_argument("what", nargs="?", choices=["list", "add", "revoke"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--role")
    sp.add_argument("--person", metavar="WHO")
    sp.add_argument("--days", type=float, help="how long it holds (default 90; 0: no end)")

    sp = add("audit", cmd_audit, "the record of access: what was changed, by whom, and what was refused")
    sp.add_argument("--who", help="by this person (an id or a name)")
    sp.add_argument("--action", help="person, employee, token, approval, run, …")
    sp.add_argument("--target", help="about this employee, person or token")
    sp.add_argument("--denied", action="store_true", help="only refusals")
    sp.add_argument("--since", metavar="DATE")
    sp.add_argument("--limit", type=int, default=50)
    sp.add_argument("-o", "--output", metavar="FILE", help="write all of it as JSON lines")

    sp = add("approvals", cmd_approvals, "actions that wait for a person: list | yes ID | no ID | answer ID TEXT")
    sp.add_argument("what", nargs="?", choices=["list", "yes", "no", "answer"])
    sp.add_argument("args", nargs="*")

    sp = add("preferences", cmd_preferences, "how you like answers: list | add TEXT | set ID TEXT | undo ID | remove ID | "
                                             "accept ID | decline ID | forget")
    sp.add_argument("what", nargs="?", choices=["list", "add", "set", "undo", "remove", "accept", "decline", "forget"])
    sp.add_argument("args", nargs="*")

    sp = add("company", cmd_company, "the company at a glance: show | usage | load FILE | export")
    sp.add_argument("what", nargs="?", choices=["show", "usage", "load", "export"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--days", type=int, default=30, help="usage: of the last days")
    sp.add_argument("--people", action="store_true", help="export: with the people and their ids (personal data)")
    sp.add_argument("-o", "--output", metavar="FILE")


# == helpers =================================================================================================
class Terminal:
    """Shows an action that waits for a yes at this terminal, and asks for it when whoever sits here may give it."""

    def __init__(self, c: "Company", app: "App") -> None:
        from .cli import Prompter

        self.c, self.app = c, app
        self.ask = Prompter(yes=bool(getattr(app.args, "yes", False)), style=app.style)
        self.answers_questions = self.ask.answers_questions

    def opened(self, row: dict[str, Any]) -> None:
        if not self.c.may_answer(self.c.me, row):
            _err(self.app.style.yellow(f"{row['tool']} waits for somebody else's yes ({row['id']}): "
                                       + ", ".join(_who(self.c, p) for p in row["approvers"])))
            return
        threading.Thread(target=self._ask, args=(row,), daemon=True).start()  # meanwhile it may be answered elsewhere

    def _ask(self, row: dict[str, Any]) -> None:
        from .company.desk import Answered

        answer = self.ask({"kind": row["kind"], "tool": row["tool"], "risk": row["risk"], "args": row["args"],
                           "prompt": row["prompt"]})
        with contextlib.suppress(Answered, ValueError):
            if row["kind"] == "question":
                self.c.answer(self.c.me, row["id"], text=str(answer or "") or "(no answer)", surface=SURFACE)
            else:
                self.c.answer(self.c.me, row["id"], yes=bool(answer), surface=SURFACE)

    def closed(self, row: dict[str, Any]) -> None:
        return None


@contextlib.contextmanager
def _company(app: "App", *, trace: bool = False) -> Iterator["Company"]:
    from .company import Company

    c = Company(app.open(trace=trace))
    c.surfaces.append(Terminal(c, app))
    if trace and not app.args.quiet and not app.args.json:  # an employee's own engine shows its work too
        from .cli import Printer

        printer = Printer(verbose=app.args.verbose, style=app.style)
        c.on_engine.append(lambda e, engine: engine.events.subscribe(printer))
    try:
        yield c
    finally:
        c.close()


def _out(text: Any = "") -> None:
    from .cli import _out as out
    out(text)


def _err(text: Any = "") -> None:
    from .cli import _err as err
    err(text)


def _json(value: Any) -> None:
    from .cli import _json as js
    js(value)


def _need(args: Sequence[str], n: int, usage: str) -> list[str]:
    if len(args) < n:
        raise SystemExit(f"neuronium: {usage}")
    return list(args)


def _list(text: str | None) -> list[str] | None:
    return None if text is None else [x.strip() for x in text.split(",") if x.strip()]


def _limits(a: argparse.Namespace) -> dict[str, int] | None:
    given = {k: v for k in ("runs_per_day", "tokens_per_day") if (v := getattr(a, k)) is not None}
    return given or None


def _who(c: "Company", pid: str) -> str:
    if pid == c.me.id:
        return f"{pid} (this computer)"
    if pid.startswith("token:"):
        return next((f"{pid} ({t['name']})" for t in c.tokens() if t["id"] == pid[6:]), pid)
    p = c.person(pid)
    return f"{p.name} ({pid})" if p is not None and p.name else pid or "somebody unknown"


def _table(rows: Iterable[Sequence[Any]], gap: str = "  ") -> None:
    rows = [[str(x) for x in r] for r in rows]
    if rows:
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        for r in rows:
            _out(gap.join(x.ljust(w) for x, w in zip(r, widths)).rstrip())


def _day(ts: Any) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(float(ts))) if ts else "no end"


# == employees ================================================================================================
def _fields(a: argparse.Namespace) -> dict[str, Any]:
    """The fields of an employee that the command names."""
    data: dict[str, Any] = {}
    if a.file:
        data.update(json.loads(Path(a.file).read_text(encoding="utf-8")))
    if a.instructions is not None:
        data["instructions"] = Path(a.instructions[1:]).read_text(encoding="utf-8") if a.instructions.startswith("@") \
            else a.instructions
    for key in ("name", "does", "mode", "folder", "telegram_token_env", "slack_token_env", "slack_app_token_env"):
        if getattr(a, key) is not None:
            data[key] = getattr(a, key)
    for key in ("tools", "deny", "skills", "no_ask", "reads", "talk", "not_talk", "approvers"):
        if getattr(a, key) is not None:
            data[key] = _list(getattr(a, key))
    for key in ("second_person", "learns"):
        if getattr(a, key) is not None:
            data[key] = getattr(a, key) == "yes"
    if a.model is not None:
        data["model"] = "" if a.model == "main" else a.model
    return data


def cmd_employee(app: "App") -> int:
    a = app.args
    what, args = a.what or "list", list(a.args)
    with _company(app, trace=what == "run") as c:
        if what == "list":
            staff = c.employees()
            if a.json:
                from .company.staff import public
                _json([public(e) for e in staff])
            elif not staff:
                _out("no employees yet: `neuronium employee draft \"I need someone who answers suppliers\"`, or "
                     "`neuronium employee add NAME --does \"…\"`")
            else:
                _table([(e.id, e.name, "on" if e.on else "off", e.mode, e.model or "main", clip(e.does, 60)) for e in staff])
            return 0
        if what == "draft":
            return _draft(app, c, " ".join(_need(args, 1, "employee draft \"what it is for\"")))
        if what == "add":
            data = _fields(a)
            if args:
                data["name"] = " ".join(args)
            if a.id:
                data["id"] = a.id
            return _shown(app, c, c.add_employee(c.me, data, surface=SURFACE), "added")
        if what == "runs":
            return _runs(app, c, c.find_employee(args[0]).id if args else "", a.limit or 20)
        if what == "rate":
            return _rate(app, c, _need(args, 2, "employee rate RUN +|- [-m \"why\"] [--fix \"the right answer\"]"))
        ref = _need(args, 1, f"employee {what} ID")[0]
        if what == "show":
            return _shown(app, c, c.find_employee(ref))
        if what in ("on", "off"):
            return _shown(app, c, c.change_employee(c.me, ref, {"on": what == "on"}, surface=SURFACE), f"switched {what}")
        if what == "set":
            data = _fields(a)
            if not data:
                raise SystemExit("neuronium: employee set ID with what to change (--does, --tools, --mode, …)")
            return _shown(app, c, c.change_employee(c.me, ref, data, surface=SURFACE), "changed")
        if what == "remove":
            e = c.remove_employee(c.me, ref, purge=a.purge, surface=SURFACE)
            _out(f"removed {e.id}" + (" with its memory" if a.purge else " (its memory is put aside in the workspace's staff/ "
                                                                         "folder; its files stay)"))
            return 0
        if what == "run":
            return _run(app, c, ref, args[1:])
        if what == "read":
            return _read(app, c, ref, args[1:])
        if what == "export":
            return _export(app, c, ref, _need(args, 2, "employee export ID DIR")[1])
        if what == "compare":
            return _compare(app, c, ref, a.model or (args[1] if len(args) > 1 else ""))
        if what == "model":
            name = _need(args, 2, "employee model ID NAME (or main)")[1]
            out = c.switch_model(c.me, ref, name, force=a.force, reason=a.reason or "", surface=SURFACE)
        else:
            out = c.roll_back(c.me, ref, reason=a.reason or "", surface=SURFACE)
        if a.json:
            _json(out)
        else:
            _out(f"{out['employee']} works on {out['to']} now (it was {out['from']}): {out['reason']}")
            if what == "model":
                _err(app.style.dim(f"  back again: `neuronium employee rollback {out['employee']}`"))
        return 0


def _shown(app: "App", c: "Company", e: Any, done: str = "") -> int:
    from .company.staff import public

    if app.args.json:
        _json(public(e))
        return 0
    _out((f"{done}: " if done else "") + f"{e.name} ({e.id})")
    for line in c.card(e, "en", full=True):
        _out(f"  {line}")
    if e.instructions and not done:
        _out("  Instructions:")
        for line in e.instructions.splitlines():
            _out(f"    {line}")
    if done == "added":
        _err(app.style.dim(f"  try it: `neuronium employee run {e.id} \"your question\"`; let people in: `neuronium people "
                           "invite`"))
        if bare := c.unshared(e):
            _err(app.style.dim(f"  share with it: `neuronium employee set {e.id} --reads {','.join([*e.reads, *bare])}`"))
    return 0


def _draft(app: "App", c: "Company", said: str) -> int:
    """An employee from words: shown, changed in words, made by a yes."""
    from .company.staff import shape

    a = app.args
    app.offline_hint()
    draft = c.draft_employee(c.me, said, surface=SURFACE)
    talking = sys.stdin.isatty() and not a.json
    while True:
        if a.json and not a.yes:
            _json(draft)
            return 0
        if a.yes:
            return _shown(app, c, c.add_employee(c.me, draft, surface=SURFACE), "added")
        e = shape(draft)
        _out(f"{e.name} ({e.id})")
        for line in c.card(e, "en"):
            _out(f"  {line}")
        for line in e.instructions.splitlines():
            _out(f"    {line}")
        if not talking:
            _err("not made yet: run it again with -y to make it as it is, or --json to keep the draft in a file "
                 "(`neuronium employee add --from FILE`)")
            return 0
        _err("make it? [y]es / [n]o / or say what to change:")
        answer = sys.stdin.readline().strip()
        if answer.lower() in ("y", "yes"):
            return _shown(app, c, c.add_employee(c.me, draft, surface=SURFACE), "added")
        if answer.lower() in ("", "n", "no"):
            _out("not made")
            return 0
        draft = c.draft_employee(c.me, answer, previous=draft, surface=SURFACE)


def _run(app: "App", c: "Company", ref: str, words: Sequence[str]) -> int:
    from .cli import _report, _task_text

    task = _task_text(words)
    started = time.time()
    eid = c.staffed(ref).id
    if c.engine_of(eid).router.offline:  # an employee may have a model where the workspace has none
        app.offline_hint()
    result = c.run(c.me, eid, task, surface=SURFACE)
    main, app.engine = app.engine, c.engine_of(eid)  # its usage is in the employee's own memory
    quiet, app.args.quiet = app.args.quiet, True
    try:
        _report(app, result, started)
    finally:
        app.engine, app.args.quiet = main, quiet
    if not quiet and not app.args.json:
        tokens = (c.work_of(result.run_id) or {}).get("tokens") or 0
        _err(app.style.dim(f"  {result.status} · {result.run_id} · {tokens} tokens · {time.time() - started:.1f}s"
                           + (f" · {result.error}" if result.error else "")))
        if result.ok:
            _err(app.style.dim(f"  rate it: `neuronium employee rate {result.run_id} +` (or `- -m \"what was wrong\"`, "
                               "`- --fix \"the right answer\"`)"))
    return 0 if result.ok else 1


def _runs(app: "App", c: "Company", eid: str, limit: int) -> int:
    rows = []
    for w in c.works(employee=eid, limit=limit):
        run = c.engine_of(w["employee"]).runs.get(w["run_id"]) if w["employee"] == "own" or c.employee(w["employee"]) else None
        rows.append({**w, "task": (run or {}).get("task") or ""})
    if app.args.json:
        _json(rows)
    else:
        _table([(w["run_id"], w["started"][:16].replace("T", " "), w["employee"], _who(c, w["person"]), w["status"],
                 f"{w['tokens']} tok", clip(" ".join(w["task"].split()), 60)) for w in rows])
        if not rows:
            _out("no runs yet")
    return 0


def _rate(app: "App", c: "Company", args: list[str]) -> int:
    a = app.args
    out = c.rate(c.me, args[0], args[1], comment=a.message or "", correction=a.fix or "", surface=SURFACE)
    if a.json:
        _json(out)
        return 0
    _out(f"noted on {args[0]}")
    if out["proposal"]:
        _out(f"You said this before. Keep it for all answers to you? “{out['proposal']['text']}”")
        _out(f"  `neuronium preferences accept {out['proposal']['id']}` or `decline {out['proposal']['id']}`")
    return 0


def _read(app: "App", c: "Company", ref: str, paths: Sequence[str]) -> int:
    """Documents into an employee's memory: its own folder, or the files named (given to it on purpose)."""
    out = c.read_documents(c.me, ref, [Path(p) for p in paths], surface=SURFACE)
    if app.args.json:
        _json(out)
        return 0
    _out(f"{out['employee']} has read {out['files']} file(s), {out['chunks']} passage(s)"
         + (f"; {out['unchanged']} it knew already" if out["unchanged"] else "")
         + ": memory_search and memory_ask find them")
    for note in out["skipped"]:
        _err(app.style.dim(f"  not read: {note}"))
    return 0


def _export(app: "App", c: "Company", ref: str, folder: str) -> int:
    from .company.models import AT_LEAST

    a = app.args
    out = c.export_work(c.me, ref, folder, personal=a.personal, plain_only=a.plain_only, hold_out=a.hold_out, surface=SURFACE)
    if a.json:
        _json(out)
        return 0
    _out(f"{out['runs']} accepted answer(s) and {out['verdicts']} verdict(s) of {out['employee']} → {folder}")
    if out["held_out"]:
        _out(f"  {out['held_out']} accepted question(s) stay here, to compare the trained model on (--hold-out 0 gives them too)")
    if out["to_compare"] < AT_LEAST:
        _out(f"  a comparison has {out['to_compare']} question(s) no model was trained on, and needs {AT_LEAST}: what people "
             "accept from now on counts")
    if out["masked"] or out["skipped"]:
        _out(f"  personal data: {out['masked']} line(s) masked, {out['skipped']} left out (read the files before you share "
             "them: only what has a known shape or a known name is found)")
    if out["with_wishes"]:
        _out(f"  {out['with_wishes']} run(s) were answers to people with wishes of their own about the form"
             + (", left out" if a.plain_only else ": the wishes are taken out, the form of the answer stays (--plain-only "
                                                  "leaves those runs out)"))
    if not out["whole_calls"]:
        _out("  trace.full is off in this workspace: only the beginnings of the model calls were kept, too little to train on")
    if out["runs"]:
        _err(app.style.dim(f"  next (docs/OWN-MODELS.md): syntropy build --role reflex --journal {folder}/journal.jsonl "
                           f"--trajectories {folder}/trajectories.jsonl -o {folder}/data"))
    return 0


def _compare(app: "App", c: "Company", ref: str, model: str) -> int:
    a, s = app.args, app.style
    if not model:
        raise SystemExit("neuronium: employee compare ID --model NAME [--limit N] [--exported]")
    told = None if a.quiet or a.json else (lambda line: _err(s.dim(f"  {line}")))
    r = c.compare_models(c.me, ref, model, limit=a.limit or 20, exported=a.exported, surface=SURFACE, told=told)
    if a.json:
        _json(r)
    else:
        shown = {k: "—" if v is None else f"{v:.2f}" for k, v in r["score"].items()}
        _out(f"{r['old']}: {shown['old']}   {r['new']}: {shown['new']}   ({r['judged']} of {r['cases']} cases judged; better "
             f"on {r['better']}, worse on {r['worse']})")
        by = "by the words they share with the accepted ones: there is no model here to judge them" \
            if r["judged_by"] == "offline" else f"by {r['judged_by']}"
        for name, how, own in (("answers people accepted", by, False), ("cases of your own", "by their checks", True)):
            rows = [x for x in r["rows"] if bool(x["wanted"]) != own and None not in (x["old"]["score"], x["new"]["score"])]
            if rows:
                old, new = (sum(x[side]["score"] for x in rows) / len(rows) for side in ("old", "new"))
                _out(f"  {name}: {old:.2f} → {new:.2f} on {len(rows)}, judged {how}")
        for row in r["rows"]:
            if (row["new"]["score"] or 0) < (row["old"]["score"] or 0):
                _out(f"  worse: {clip(row['task'], 90)}" + (f" — {clip(row['new']['note'], 120)}" if row["new"]["note"] else ""))
        mark = s.green(r["verdict"]) if r["verdict"] == "not worse" else s.yellow(r["verdict"])
        _out(f"{mark}: {r['reason']}")
        if r["verdict"] == "not worse":
            _err(s.dim(f"  put it to work: `neuronium employee model {r['employee']} {r['new']}`"))
    return 0 if r["verdict"] == "not worse" else 1


# == people ===================================================================================================
def cmd_people(app: "App") -> int:
    a = app.args
    what, args = a.what or "list", list(a.args)
    with _company(app) as c:
        if what == "list":
            return _people(app, c)
        if what == "invite":
            row, code = c.invite(c.me, role=a.role or "member", groups=_list(a.groups) or (), name=a.name or " ".join(args),
                                 person=a.person or "", days=a.days if a.days is not None else 7, surface=SURFACE)
            if a.json:
                _json({**row, "code": code})
            else:
                _out(code)
                _err(app.style.dim(f"  one person, once, as {row['role']}, until {_day(row['expires'])}: they send it to the "
                                   f"bot in a private chat. Shown this once. (`neuronium people cancel {row['id']}`)"))
            return 0
        if what == "invites":
            rows = c.invites()
            if a.json:
                _json(rows)
            else:
                _table([(r["id"], r["name"] or "—", r["role"], ",".join(r["grps"]) or "—", f"until {_day(r['expires'])}")
                        for r in rows])
                if not rows:
                    _out("no invitation waits")
            return 0
        if what == "cancel":
            c.cancel_invite(c.me, _need(args, 1, "people cancel ID")[0], surface=SURFACE)
            _out("cancelled")
            return 0
        handles = {ch: v for ch in ("telegram", "slack", "email") if (v := getattr(a, ch)) is not None}
        if what == "add":
            p = c.add_person(c.me, name=a.name or " ".join(args), role=a.role or "member", groups=_list(a.groups) or (),
                             handles=handles, limits=_limits(a), surface=SURFACE)
            return _one_person(app, c, p, "added")
        ref = _need(args, 1, f"people {what} WHO")[0]
        if what == "set":
            p = c.change_person(c.me, ref, name=a.name, role=a.role, groups=_list(a.groups), handles=handles or None,
                                limits=_limits(a), surface=SURFACE)
            return _one_person(app, c, p, "changed")
        if what in ("on", "off"):
            p = c.change_person(c.me, ref, active=what == "on", surface=SURFACE)
            _one_person(app, c, p, f"switched {what}")
            return _their_tokens(app, c, p.id) if what == "off" else 0
        if what == "remove":
            p = c.find(ref)
            if a.forget:
                c.forget(c.me, p.id, surface=SURFACE)
            c.remove_person(c.me, p.id, surface=SURFACE)
            _out(f"removed {p.name or p.id}" + (" with what they wrote" if a.forget else
                                                " (what they wrote stays: --forget deletes it)"))
            return _their_tokens(app, c, p.id)
        if what == "forget":
            out = c.forget(c.me, ref, surface=SURFACE)
            _json(out) if a.json else _out(f"forgotten: {out['preferences']} preference(s), {out['runs']} run(s), "
                                           f"{out['files']} file(s); who did what stays in the record under their id")
            return 0
        if what == "me":
            return _me(app, c, ref)
        return _can(app, c, _need(args, 2, "people can WHO EMPLOYEE [TOOL [SUBJECT]]"))


def _people(app: "App", c: "Company") -> int:
    rows = []
    known = {p.id for p in c.people()}
    for p in c.everyone():
        channels = c.handles(p.id) if p.id in known else [{"channel": ch, "ident": i} for (ch, i), q in c.config().items()
                                                         if q.id == p.id]
        used = c.used_today(p.id)
        rows.append({"id": p.id, "name": p.name, "role": p.role, "groups": list(p.groups), "active": p.active,
                     "limits": dict(p.limits), "handles": channels, "today": used, "from": "company" if p.id in known
                     else "config"})
    if app.args.json:
        _json(rows)
        return 0
    if not rows:
        _out("nobody yet: `neuronium people invite` gives a code that lets one person in")
        return 0
    _table([(r["id"], r["name"] or "—", r["role"], ",".join(r["groups"]) or "—", "on" if r["active"] else "off",
             " ".join(f"{h['channel']}:{h['ident']}" for h in r["handles"]) or "—",
             f"{r['today']['runs']} run(s), {r['today']['tokens']} tok today" + ("" if r["from"] == "company" else
                                                                               " (from the config's allow_users)"))
            for r in rows])
    return 0


def _one_person(app: "App", c: "Company", p: Any, done: str) -> int:
    if app.args.json:
        _json({"id": p.id, "name": p.name, "role": p.role, "groups": list(p.groups), "active": p.active,
               "limits": dict(p.limits), "handles": c.handles(p.id)})
    else:
        _out(f"{done}: {p.name or p.id} ({p.id}) · {p.role}" + (f" · {', '.join(p.groups)}" if p.groups else "")
             + "".join(f" · {h['channel']}:{h['ident']}" for h in c.handles(p.id)))
    return 0


def _their_tokens(app: "App", c: "Company", pid: str) -> int:
    for t in c.tokens_made_by(pid):
        _err(app.style.yellow(f"  a token they made still works: {t['name']} ({t['id']}); `neuronium tokens revoke {t['id']}`"))
    return 0


def _me(app: "App", c: "Company", ref: str) -> int:
    """The one at this computer is somebody the company knows: one set of preferences, one name in the journal."""
    p = c.find(ref)
    c.check(c.me, _action("workspace"), surface=SURFACE, target=p.id)
    if p.role != "owner":
        raise ValueError(f"{p.name or p.id} is not an owner: whoever sits at this computer has all of it")
    c.engine.workspace.set("identity.person", p.id)
    c.record(c.me, "person.me", p.id, surface=SURFACE)
    _out(f"the one at this computer is {p.name or p.id} now: their preferences and their verdicts are yours")
    return 0


def _action(kind: str) -> Any:
    from .company.access import Action

    return Action(kind)


def _can(app: "App", c: "Company", args: list[str]) -> int:
    """What would be decided, without doing it: for whoever sets the rules."""
    from .company import words

    who = c.me if args[0] == c.me.id else next((p for p in c.everyone() if p.id == args[0]), None) or c.find(args[0])
    tool, subject = (args[2:] + ["", ""])[:2]
    key = "url" if "://" in subject else "command" if tool in ("shell",) else "path"
    d = c.would(who, args[1], tool, {key: subject} if subject else {})
    if app.args.json:
        _json({"verdict": d.verdict, "reason": d.reason, "by": list(d.by), "detail": d.detail})
    elif d.verdict == "allow":
        _out("yes")
    elif d.verdict == "ask":
        _out("asks: " + ", ".join(_who(c, p) for p in d.by))
    else:
        _out(f"no: {words.reason('en', d)}")
    return 0 if d.verdict != "deny" else 1


# == roles, tokens, the record ==================================================================================
def cmd_roles(app: "App") -> int:
    from .company.access import RIGHTS

    a = app.args
    what, args = a.what or "list", list(a.args)
    with _company(app) as c:
        if what == "set":
            name = _need(args, 1, "roles set NAME --rights talk,act,…")[0]
            c.set_role(c.me, name, rights=_list(a.rights), limits=_limits(a), note=a.note, surface=SURFACE)
        elif what == "remove":
            c.remove_role(c.me, _need(args, 1, "roles remove NAME")[0], surface=SURFACE)
        roles = list(c.roles().values())
        if a.json:
            _json([{"name": r.name, "rights": sorted(r.rights), "limits": dict(r.limits), "note": r.note} for r in roles])
            return 0
        _table([(r.name, "everything" if len(r.rights) == len(RIGHTS) else ", ".join(x for x in RIGHTS if x in r.rights),
                 " ".join(f"{k}={v}" for k, v in r.limits.items()) or "no limit", r.note) for r in roles])
        if what == "list":
            _err(app.style.dim("  rights: " + "; ".join(f"{k}: {v}" for k, v in RIGHTS.items())))
    return 0


def cmd_tokens(app: "App") -> int:
    a = app.args
    what, args = a.what or "list", list(a.args)
    with _company(app) as c:
        if what == "add":
            row, token = c.make_token(c.me, " ".join(_need(args, 1, "tokens add NAME --role ROLE | --person WHO")),
                                      role=a.role or "", person=a.person or "", days=90 if a.days is None else a.days,
                                      surface=SURFACE)
            if a.json:
                _json({**row, "token": token})
            else:
                _out(token)
                _err(app.style.dim(f"  shown this once. Until {_day(row['expires'])}, as "
                                   f"{row['role'] or _who(c, row['person'])}. Send it as `Authorization: Bearer …`."))
            return 0
        if what == "revoke":
            t = c.revoke_token(c.me, _need(args, 1, "tokens revoke ID")[0], surface=SURFACE)
            _out(f"revoked: {t['name']} ({t['id']})")
            return 0
        rows = c.tokens()
        if a.json:
            _json(rows)
        else:
            _table([(t["id"], t["name"], t["role"] or _who(c, t["person"]), "works" if t["works"] else "revoked" if t["revoked"]
                     else "ended", f"until {_day(t['expires'])}", f"used {t['used'][:10] if t['used'] else 'never'}")
                    for t in rows])
            if not rows:
                _out("no tokens")
    return 0


def cmd_audit(app: "App") -> int:
    a = app.args
    with _company(app) as c:
        who = "" if not a.who else a.who if a.who in (c.me.id,) or a.who.startswith("token:") else c.find(a.who).id
        c.check(c.me, _action("audit"), surface=SURFACE)
        rows = c.audit(who=who, action=a.action or "", target=a.target or "", verdict="deny" if a.denied else "",
                       since=a.since or "", limit=10**9 if a.output else a.limit)
        if a.output:
            Path(a.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            c.record(c.me, "audit.exported", surface=SURFACE, data={"lines": len(rows)})
            _err(f"{len(rows)} line(s) → {a.output}")
        elif a.json:
            _json(rows)
        else:
            _table([(r["n"], r["ts"][:16].replace("T", " "), r["surface"] or "—", _who(c, r["who"]), r["action"],
                     r["target"] or "—", "ok" if r["verdict"] == "allow" else f"NO: {r['reason']}"
                     + (f" ×{r['times']}" if r["times"] > 1 else ""),
                     clip(json.dumps(r["data"], ensure_ascii=False), 90) if r["data"] else "") for r in rows])
            if not rows:
                _out("nothing yet")
    return 0


def cmd_approvals(app: "App") -> int:
    a = app.args
    what, args = a.what or "list", list(a.args)
    with _company(app) as c:
        if what == "list":
            rows = c.approvals()
            if a.json:
                _json(rows)
                return 0
            for r in rows:
                _out(f"{r['id']}  {r['employee']} → {r['tool'] or 'a question'}  asked by {_who(c, r['asker'])}; may answer: "
                     + ", ".join(_who(c, p) for p in r["approvers"]))
                _out(f"    {clip(r['prompt'] or json.dumps(r['args'], ensure_ascii=False), 600)}")
            if not rows:
                _out("nothing waits")
            return 0
        aid = _need(args, 1, f"approvals {what} ID")[0]
        if what == "answer":
            row = c.answer(c.me, aid, text=" ".join(_need(args, 2, "approvals answer ID TEXT")[1:]), surface=SURFACE)
        else:
            row = c.answer(c.me, aid, yes=what == "yes", surface=SURFACE)
        _json(row) if a.json else _out(row["status"])
    return 0


# == one's own preferences ==========================================================================================
def cmd_preferences(app: "App") -> int:
    a = app.args
    what, args = a.what or "list", list(a.args)
    with _company(app) as c:
        me = c.me
        if what == "add":
            c.keep_preference(me, " ".join(_need(args, 1, "preferences add TEXT")), surface=SURFACE)
        elif what == "set":
            _need(args, 2, "preferences set ID TEXT")
            c.change_preference(me, args[0], " ".join(args[1:]), surface=SURFACE)
        elif what == "undo":
            c.undo_preference(me, _need(args, 1, "preferences undo ID")[0], surface=SURFACE)
        elif what == "remove":
            c.drop_preference(me, _need(args, 1, "preferences remove ID")[0], surface=SURFACE)
        elif what in ("accept", "decline"):
            c.answer_proposal(me, _need(args, 1, f"preferences {what} ID")[0], what == "accept", surface=SURFACE)
        elif what == "forget":
            c.forget_preferences(me, surface=SURFACE)
        lines, waiting = c.preferences(me), c.proposals(me)
        if a.json:
            _json({"preferences": lines, "proposals": waiting})
            return 0
        _table([(p["id"], p["text"], f"{p['origin']} {p['created'][:10]}" + (f" in {p['surface']}" if p["surface"] else ""))
                for p in lines])
        if not lines:
            _out("no wishes kept: `neuronium preferences add \"Answer in English\"`")
        for p in waiting:
            _out(f"proposed from your remarks: {p['text']}  "
                 f"(`neuronium preferences accept {p['id']}` or `decline {p['id']}`)")
        _err(app.style.dim(f"  these are yours alone ({_who(c, me.id)}); how you write in a chat is another set until "
                           "`neuronium people me WHO` says you are that person"))
    return 0


def my_wishes(app: "App") -> dict[str, Any]:
    """How whoever sits here likes answers, for a run of the workspace's own agent (NG-1341); nothing where there is no
    company file."""
    from .company import has_company

    if not has_company(app.engine.workspace.home):
        return {}
    with _mine(app) as c:
        wishes = c.wishes(c.me)
    return {"_preferences": wishes} if wishes else {}


def heard_wish(app: "App", line: str) -> bool:
    """A standing wish said in ``neuronium chat`` is kept, with a word of it and a way back. True when the line asked for
    nothing else."""
    from .company import has_company

    if not has_company(app.engine.workspace.home):
        return False
    with _mine(app) as c:
        wish = c.wish_in(app.engine, c.me, line)
        if wish is None:
            return False
        kept = [c.keep_preference(c.me, w["text"], kind=w["kind"], origin="said", said=line, surface=SURFACE,
                                  drop=wish.drop if i == 0 else ()) for i, w in enumerate(wish.wishes)]
        for pid in wish.drop if not kept else ():
            c.undo_preference(c.me, pid, surface=SURFACE)
            _err(app.style.dim(f"  taken back: {pid}"))
        for row in kept:
            _err(app.style.dim(f"  kept for all answers to you: {row['text']} "
                               f"(undo: `neuronium preferences undo {row['id']}`)"))
        return wish.only


def own_tokens(c: "Company", channel: str, but: str = "") -> list[tuple["Employee", str]]:
    """The employees with a bot of their own in a messenger, and its token. One whose variable is empty, or holds the token
    of another bot here (``but``: the workspace's), is said and left out."""
    found, seen = [], {but}
    for e in c.employees():
        var = getattr(e, f"{channel}_token_env")
        token = c.engine.workspace.secret(var) if var else ""
        if var and not token:
            _err(f"{e.name or e.id} should have a bot of its own, but {var} is not set: only the workspace's bot serves it")
        elif var and token in seen:
            _err(f"{var} holds the token of another bot here: {e.name or e.id} needs a bot of its own")
        elif var:
            seen.add(token)
            found.append((e, token))
    return found


def first_code(c: "Company", *, fresh: bool = False) -> str:
    """An invitation, for a day, for the company's owner in a messenger where nobody is known yet; an owner known from
    elsewhere stays the same person there. "" while one that was given out waits, unless a ``fresh`` one is wanted."""
    if not fresh and any(i["role"] == "owner" for i in c.invites()):
        return ""
    owners = [p for p in c.everyone() if p.active and p.role == "owner" and p.id != c.me.id]
    return c.invite(c.me, role="owner", person=owners[0].id if len(owners) == 1 else "", days=1, surface=SURFACE)[1]


def in_channel(c: "Company", channel: str) -> list[str]:
    """Who works in a messenger and who may write to them there, for `telegram check` and `slack check`."""
    roles: dict[str, int] = {}
    for p in c.everyone():
        if p.active and c.handle(p.id, channel):
            roles[p.role] = roles.get(p.role, 0) + 1
    names = ", ".join(f"{e.name or e.id}{'' if e.on else ' (off)'}" for e in c.employees())
    return [f"employees:  {names or 'none yet (`neuronium employee draft WORDS`)'}",
            f"people:     {', '.join(f'{n} {role}' for role, n in roles.items()) or 'none yet (`neuronium people invite`)'}"]


@contextlib.contextmanager
def _mine(app: "App") -> Iterator["Company"]:
    """The company over the engine that is open here already."""
    from .company import Company

    c = Company(app.engine)
    try:
        yield c
    finally:
        c.close()


# == the company ======================================================================================================
def cmd_company(app: "App") -> int:
    from .company import book

    a = app.args
    what, args = a.what or "show", list(a.args)
    with _company(app) as c:
        if what == "load":
            data = json.loads(Path(_need(args, 1, "company load FILE")[0]).read_text(encoding="utf-8"))
            out = book.load(c, c.me, data, surface=SURFACE)
            if a.json:
                _json(out)
            else:
                for part, sorts in out.items():
                    said = [f"{len(names)} {sort} ({', '.join(names)})" for sort, names in sorts.items() if names]
                    if said:
                        _out(f"{part}: " + "; ".join(said))
            return 0
        if what == "export":
            text = json.dumps(book.dump(c, people=a.people), ensure_ascii=False, indent=2)
            if a.output:
                Path(a.output).write_text(text + "\n", encoding="utf-8")
                _err(f"→ {a.output}" + (" (with people's ids: personal data)" if a.people else ""))
            else:
                _out(text)
            return 0
        if what == "usage":
            rows = c.usage(days=a.days)
            if a.json:
                _json(rows)
            else:
                _table([(r["employee"] or "(small questions)", _who(c, r["person"]), f"{r['runs']} run(s)", f"{r['tokens']} tok")
                        for r in rows])
                if not rows:
                    _out("no work yet")
            return 0
        staff, people, waiting = c.employees(), c.everyone(), c.approvals()
        if a.json:
            _json({"employees": len(staff), "people": len(people), "roles": sorted(c.roles()), "invitations": len(c.invites()),
                   "tokens": sum(t["works"] for t in c.tokens()), "approvals": len(waiting)})
            return 0
        names = ", ".join(e.id + ("" if e.on else " (off)") for e in staff)
        _out(f"employees:   {names or 'none yet (neuronium employee draft …)'}")
        _out(f"people:      {len(people)}" + (f", {len(c.invites())} invitation(s) wait" if c.invites() else ""))
        _out(f"roles:       {', '.join(c.roles())}")
        _out(f"API tokens:  {sum(t['works'] for t in c.tokens())}")
        _out(f"approvals:   {len(waiting)} wait" if waiting else "approvals:   nothing waits")
    return 0
