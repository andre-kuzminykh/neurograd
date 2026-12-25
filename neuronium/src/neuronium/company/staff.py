"""The AI employees of a company (NG-1301…1303): what each is, checked when it is written, and how one is made from a
manager's words.

An employee is data (``access.Employee``), kept in ``company.db`` with a version that goes up with each change. What it
may do is written as tools, or as kits of them (``files.read``, ``web``): a kit is taken apart when the employee is
saved, so the rule that is read later is the rule that is shown. A model may draft an employee; only a person who may
manage employees makes one.
"""
from __future__ import annotations

import dataclasses
import json
import re
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from .. import prompts
from ..store import loads
from ..util import clip, now
from ..workspace import DIRNAME, ENV_NAME, LEGACY_DIRNAME
from . import words
from .access import ASKER, EVERYONE, KINDS, SAFE, TEAM, Action, Decision, Employee, Person, decide, offered, right_for
from .directory import Directory

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine

# tools that go together, under a word a person can choose
KITS: dict[str, tuple[str, ...]] = {
    "files.read": ("fs_read", "fs_list", "fs_grep"),
    "files": ("fs_read", "fs_list", "fs_grep", "fs_write", "fs_edit"),
    "send": ("send_file",),
    "web": ("web_search", "http_get"),
    "memory": ("memory_search", "memory_ask", "memory_entity", "remember"),
    "company": ("company_search",),
    "records": ("records_ask", "records_find", "records_get", "records_history"),
    "skills": ("skill_search", "skill_inspect"),
    "calc": ("calc",),
    "exec": ("shell", "python"),
    "agents": ("claude_code", "codex"),
}
KIT_NOTES = {
    "files.read": "read and search the files of its folder", "files": "read, write and change the files of its folder",
    "send": "send a file of its folder into the chat", "web": "search the web and open pages",
    "memory": "remember what a person told it and find it again", "company": "search the company's documents it is given",
    "records": "read the company's typed business records", "skills": "use the methods it learned",
    "calc": "exact arithmetic", "exec": "run commands and programs on the computer (not sandboxed)",
    "agents": "hand work to coding agents (not sandboxed)"}
ORDER = {t: i for i, t in enumerate(dict.fromkeys(t for tools in KITS.values() for t in tools))}
DEFAULT_KITS = ("files.read", "memory", "company", "skills", "calc", "send")
DRAFT_KITS = ("files.read", "files", "send", "web", "memory", "company", "records", "calc")  # never the unsandboxed
SHARED = ("company", "records")  # kits that read what ``reads`` shares: without it an employee has them in name only
MODES = ("ask", "auto", "read-only")
ID = re.compile(r"[a-z][a-z0-9-]{1,31}")
RESERVED = {"main", "own", "me", "all", "company", "people", "everyone", "team", "new", "none"}
MAX = {"name": 60, "does": 300, "instructions": 20_000}
LISTS = ("tools", "deny", "skills", "no_ask", "reads", "talk", "not_talk", "approvers")
FLAGS = ("second_person", "on", "learns")
TOKENS = ("telegram_token_env", "slack_token_env", "slack_app_token_env")
FIELDS = tuple(f.name for f in dataclasses.fields(Employee) if f.name not in ("id", "version"))
LATIN = dict(zip("абвгдеёзийклмнопрстуфхцыэ", "a b v g d e e z i y k l m n o p r s t u f h c y e".split())) | {
    "ж": "zh", "ч": "ch", "ш": "sh", "щ": "sch", "ю": "yu", "я": "ya", "ъ": "", "ь": ""}


def make_id(name: str) -> str:
    """An id from a name: Latin letters, digits and dashes (it names a folder, and is written in a command)."""
    text = "".join(LATIN.get(ch, ch) for ch in name.lower())
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    text = text if text[:1].isalpha() else f"e-{text}".strip("-")
    text = text[:32].strip("-")
    return text if ID.fullmatch(text) and text not in RESERVED else f"{text[:22] or 'employee'}-ai".strip("-")


def unpack(patterns: Iterable[Any], what: str = "tools") -> tuple[str, ...]:
    """Tools and kits as tools, each once: those of the kits in the kits' order (so the same set is the same employee,
    in whatever order it was written), then the others as they were given."""
    out: list[str] = []
    for raw in patterns:
        text = str(raw or "").strip()
        if not text:
            continue
        if any(ch.isspace() for ch in text.partition(":")[0]) or len(text) > 300:
            raise ValueError(f"{what}: a tool's name or a kit ({', '.join(KITS)}): {clip(text, 80)!r}")
        out += [t for t in KITS.get(text, (text,)) if t not in out]
    return tuple(sorted(out, key=lambda t: ORDER.get(t, len(ORDER))))


def kits_of(tools: Iterable[str]) -> tuple[list[str], list[str]]:
    """The kits a set of tools holds whole, and the tools left over: how an employee is shown. A bigger kit stands for
    the smaller one inside it."""
    left, kits = list(tools), []
    for kit, names in sorted(KITS.items(), key=lambda kv: -len(kv[1])):
        if set(names) <= set(left):
            kits.append(kit)
            left = [t for t in left if t not in names]
    return sorted(kits, key=list(KITS).index), left


def shape(data: Mapping[str, Any], old: Employee | None = None) -> Employee:
    """The fields of an employee as they are kept, from what a person, a file or a model gave; what is not named stays
    as it was. ``ValueError`` says what is wrong in words. It knows nothing of the workspace (``Staff._fit`` does)."""
    if not isinstance(data, Mapping):
        raise ValueError("an employee is an object: {\"name\": …, \"does\": …, \"instructions\": …}")
    unknown = sorted(set(data) - set(FIELDS) - {"id", "version"})
    if unknown:
        raise ValueError(f"an employee has no {', '.join(map(repr, unknown))}; it has: id, {', '.join(FIELDS)}")
    values: dict[str, Any] = {}
    for key, limit in MAX.items():
        if key in data:
            raw = data[key]
            if key == "instructions" and isinstance(raw, (list, tuple)):  # a file may give them line by line
                raw = "\n".join(str(line) for line in raw)
            text = str(raw or "").strip()
            text = text if key == "instructions" else " ".join(text.split())
            if len(text) > limit:
                raise ValueError(f"{key} is too long: {len(text)} characters, {limit} at most")
            values[key] = text
    for key in LISTS:
        if key in data:
            raw = data[key]
            raw = [] if raw is None else [x for x in raw.split(",")] if isinstance(raw, str) else raw
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"{key} is a list")
            values[key] = unpack(raw, key) if key in ("tools", "deny", "no_ask") else \
                tuple(dict.fromkeys(str(x).strip() for x in raw if str(x).strip()))
    for key in FLAGS:
        if key in data:
            if not isinstance(data[key], bool):
                raise ValueError(f"{key} is true or false")
            values[key] = data[key]
    for key in ("model", "folder", *TOKENS):
        if key in data:
            values[key] = str(data[key] or "").strip()
    if "mode" in data:
        values["mode"] = str(data["mode"] or "ask").strip().lower()
        if values["mode"] not in MODES:
            raise ValueError(f"mode is one of {', '.join(MODES)}: {values['mode']!r}")
    for key in TOKENS:
        # the name of a variable, never the token: Telegram's holds ":", Slack's "-", and neither is in a name
        if values.get(key) and not (ENV_NAME.fullmatch(values[key]) and values[key].upper() == values[key]):
            raise ValueError(f"{key} names an environment variable (like SUPPLIERS_BOT_TOKEN), it never holds the "
                             "token itself")
    if old is None:
        name = values.get("name") or ""
        if not name:
            raise ValueError("an employee needs a name")
        eid = str(data.get("id") or "").strip().lower() or make_id(name)
        if not ID.fullmatch(eid) or eid in RESERVED:
            raise ValueError(f"an id is 2 to 32 letters, digits and dashes, from a letter, and not {eid!r}")
        values.setdefault("tools", unpack(DEFAULT_KITS))
        return Employee(id=eid, **values)
    if "name" in values and not values["name"]:
        raise ValueError("an employee needs a name")
    return dataclasses.replace(old, **values)


class Staff(Directory):
    """The employees, over the company's file. ``engine``: the workspace's own, whose models, documents and skills
    may be given to them."""

    engine: "Engine"

    def _employee(self, row: Mapping[str, Any] | None) -> Employee | None:
        if row is None:
            return None
        data = loads(row["data"], {}) or {}
        kept = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items() if k in FIELDS}
        return Employee(id=row["id"], version=int(row["version"] or 1), **kept)

    def employee(self, eid: str) -> Employee | None:
        return self._employee(self.db.one("SELECT * FROM employees WHERE id=?", [str(eid or "")]))

    def employees(self) -> list[Employee]:
        return [e for e in map(self._employee, self.db.query("SELECT * FROM employees ORDER BY created, rowid")) if e]

    def find_employee(self, ref: str) -> Employee:
        """An employee by id or name; ``KeyError`` otherwise."""
        ref = str(ref or "").strip()
        found = self.employee(ref.lower()) or next((e for e in self.employees()
                                                    if e.name.casefold() == ref.casefold()), None)
        if found is None or not ref:
            raise KeyError(f"no employee {ref!r}")
        return found

    # -- making and changing -------------------------------------------------------------------------------------
    def add_employee(self, who: Person, data: Mapping[str, Any], *, surface: str = "") -> Employee:
        employee = shape(data)
        self.check(who, Action("employees"), surface=surface, target=employee.id)
        employee = self._fit(employee, None, who, surface)
        ts = now()
        row = {"id": employee.id, "data": kept_form(employee), "version": 1, "created": ts, "updated": ts}
        if self.db.execute("INSERT OR IGNORE INTO employees (id, data, version, created, updated) VALUES (?,?,?,?,?)",
                           [row["id"], _json(row["data"]), 1, ts, ts]).rowcount != 1:
            raise ValueError(f"there is an employee {employee.id!r} already: give this one another id")
        self.folder_of(employee).mkdir(parents=True, exist_ok=True)
        self.record(who, "employee.added", employee.id, surface=surface, data=self._told(None, employee))
        return employee

    def change_employee(self, who: Person, ref: str, data: Mapping[str, Any], *, surface: str = "",
                        reason: str = "") -> Employee:
        """Changes what ``data`` names and nothing else. A change of somebody else in between is not written over."""
        old = self.find_employee(ref)
        if str(data.get("id") or old.id) != old.id:
            raise ValueError("an employee keeps its id: it names its folder and its memory")
        self.check(who, Action("employees"), surface=surface, target=old.id)
        new = self._fit(shape({k: v for k, v in data.items() if k != "version"}, old), old, who, surface)
        if new == old:
            return old
        new = dataclasses.replace(new, version=old.version + 1)
        done = self.db.execute("UPDATE employees SET data=?, version=?, updated=? WHERE id=? AND version=?",
                               [_json(kept_form(new)), new.version, now(), old.id, old.version])
        if done.rowcount != 1:
            raise ValueError(f"{old.id} was changed by somebody else just now: look at it again")
        self.folder_of(new).mkdir(parents=True, exist_ok=True)
        self.record(who, "employee.changed", old.id, surface=surface, reason=clip(reason, 300) or "ok",
                    data=self._told(old, new))
        return new

    def _fit(self, e: Employee, old: Employee | None, who: Person, surface: str) -> Employee:
        """Whether an employee fits this workspace: its model, folder, the people and employees it names; and whether
        ``who`` may give it all that. An employee acts with the rights of whoever asks it, so somebody who may not run
        commands does not make one that does, nor writes the words of one that runs them without asking: the owner would
        run them by asking it a question. (They may always switch it off.) And what is the workspace's own (a folder of
        it, its documents, a bot's token) is its owner's to give."""
        presets = self.engine.router.presets()
        if e.model and e.model not in presets:
            raise ValueError(f"no model {e.model!r} in the config's \"models\" ({', '.join(sorted(presets)) or 'none'})")
        others = [x for x in self.employees() if x.id != e.id]
        folder = e.folder or f"staff/{e.id}"
        path = PurePosixPath(folder.replace("\\", "/"))
        if len(folder.encode("utf-8", "replace")) > 200 or not folder.isprintable():
            raise ValueError("folder is a short name of a folder, at most 200 bytes, without control characters")
        root = Path(self.engine.workspace.project_root).resolve()
        real = (root / path).resolve()
        if path.is_absolute() or ".." in path.parts or not path.parts or root not in real.parents or \
                {DIRNAME, LEGACY_DIRNAME} & set(path.parts):
            raise ValueError(f"folder is a folder inside the workspace's own, like staff/{e.id}: {folder!r}")
        for other in others:
            theirs = self.folder_of(other).resolve()
            if real == theirs or real in theirs.parents or theirs in real.parents:
                raise ValueError(f"the folder {folder!r} is {other.id}'s: each employee has its own (to share, give it "
                                 f"employee:{other.id} in reads)")
        subjects = {key: tuple(self._subject(s, key) for s in getattr(e, key))
                    for key in ("talk", "not_talk", "approvers")}
        reads = tuple(dict.fromkeys(self._read(r, others) for r in e.reads))
        had = old or Employee(e.id, folder=f"staff/{e.id}")
        if path.as_posix() != had.folder or any(r not in had.reads for r in reads if not r.startswith("employee:")) or \
                any(getattr(e, key) != getattr(had, key) for key in TOKENS):
            self.check(who, Action("workspace"), surface=surface, target=e.id, data={"for": "folder, reads or a bot"})
        if old is None or e != dataclasses.replace(old, on=False):
            given = frozenset(right_for(t.risk) for t in self.engine.tools.list()
                              if t.risk not in SAFE and offered(e, t.name) and not (old and offered(old, t.name)))
            # Regression: an administrator could rewrite an employee the owner had made with commands and no questions
            self.check(who, Action("employees", gives=given, alone=self.alone(e)), surface=surface, target=e.id)
        strange = [p for p in self.not_here(e) if p in e.tools and not (old and p in old.tools)]
        if strange and "code" not in self.role(who.role).rights:
            raise ValueError(f"there is no tool {', '.join(strange)} here now, so nobody can say what it does: connect it "
                             "first, or let somebody who may run commands name it")
        for key in TOKENS:
            var = getattr(e, key)
            if var and any(var == getattr(o, key) for o in others):
                raise ValueError(f"{key}: another employee has {var} already: a bot of one's own is one employee's")
        return dataclasses.replace(e, folder=path.as_posix(), reads=reads, **subjects)

    def alone(self, e: Employee) -> frozenset[str]:
        """The rights an employee uses without asking anybody: all its tools need in the mode ``auto``, what ``no_ask``
        names in the mode ``ask``."""
        free = () if e.mode == "read-only" else ("*",) if e.mode == "auto" else tuple(p.partition(":")[0] for p in e.no_ask)
        return frozenset(right_for(t.risk) for t in self.engine.tools.list()
                         if t.risk not in SAFE and offered(e, t.name) and any(fnmatch(t.name, p) for p in free))

    def steers(self, who: Person, e: Employee) -> Decision:
        """Whether somebody may change an employee as it is, or switch it on, and why not; it leaves no line in the
        record. (To switch it off or remove it, the right ``employees`` is enough.)"""
        return decide(who, None, Action("employees", alone=self.alone(e)), roles=self.roles())

    def _subject(self, subject: str, key: str) -> str:
        kind, _, value = subject.partition(":")
        if subject in (EVERYONE, TEAM, *((ASKER,) if key == "approvers" else ())):
            return subject
        if kind not in KINDS or kind in (EVERYONE, TEAM) or not value:
            raise ValueError(f"{key}: who is {EVERYONE}, {TEAM} (but guests), role:…, group:… or person:…"
                             + (f", or {ASKER}" if key == "approvers" else "") + f", not {subject!r}")
        if kind == "role":
            return f"role:{self.role(value).name}"
        return f"person:{self.find(value).id}" if kind == "person" else f"group:{value.strip().lower()}"

    def _read(self, source: str, others: list[Employee]) -> str:
        """Something shared with an employee on purpose: ``company`` (the documents in the workspace's memory),
        ``company:<folder>`` (those of one folder), ``records`` (its typed business records), ``employee:<id>`` (the
        documents of another employee)."""
        kind, _, value = source.partition(":")
        if source == "records":
            return source
        if kind == "company":
            folder = PurePosixPath(value.strip().strip("/")).as_posix() if value.strip().strip("/") else ""
            if ".." in PurePosixPath(folder).parts:
                raise ValueError(f"reads: a folder of the workspace, not {value!r}")
            return f"company:{folder}" if folder else "company"
        if kind == "employee" and value in {o.id for o in others}:
            return source
        raise ValueError(f"reads: company, company:<folder>, records or employee:<id of another>, not {source!r}")

    def folder_of(self, e: Employee) -> Path:
        return Path(self.engine.workspace.project_root) / (e.folder or f"staff/{e.id}")

    @staticmethod
    def _told(old: Employee | None, new: Employee) -> dict[str, Any]:
        """What the record says of a change: the fields that say who may do what as they are, of the texts only that
        they changed."""
        out: dict[str, Any] = {}
        for key in FIELDS:
            value, before = getattr(new, key), getattr(old, key) if old is not None else None
            if value == before or (old is None and value in ("", (), False)):
                continue
            out[key] = "changed" if key in ("name", "does", "instructions") else \
                (list(value) if isinstance(value, tuple) else value)
        return out

    # -- from words ----------------------------------------------------------------------------------------------
    def draft_employee(self, who: Person, words_: str, *, previous: Mapping[str, Any] | None = None,
                       language: str = "", surface: str = "") -> dict[str, Any]:
        """An employee drafted from what a manager says they need, as ``add_employee`` takes it; nothing is made. The
        model chooses the words and among harmless kits, and shares the company's documents or records only where an
        owner's words name them; what costs more (commands, acting without asking, who may use it) is left for the person
        to say. Without a model: the words themselves, and an employee that only reads."""
        self.check(who, Action("employees"), surface=surface, target="draft")
        said = clip(" ".join(str(words_ or "").split()), 4000)
        if not said:
            raise ValueError("say in a few words what the employee is for")
        kits = [f"{k}: {KIT_NOTES[k]}" for k in DRAFT_KITS]
        before = {k: previous[k] for k in ("name", "does", "instructions", "tools", "reads", "mode") if k in previous} \
            if previous else {}
        ctx = self.engine.open_run("draft an employee", kind="learn", record=False)
        made: Any = None
        try:
            if not ctx.offline("employee.draft"):
                made = ctx.ask_json("employee.draft", *prompts.employee_draft(
                    said, kits, previous=json.dumps(before, ensure_ascii=False) if before else "", language=language))
        except ValueError:  # not JSON: the draft from the words, which the person sees and changes
            made = None
        finally:
            self.engine.close_run(ctx, "ok", output="a draft")
        made = made if isinstance(made, dict) else {}
        name = clip(" ".join(str(made.get("name") or before.get("name") or "").split()), MAX["name"])
        named = [str(t) for t in (made.get("tools") or []) if str(t) in DRAFT_KITS] if isinstance(
            made.get("tools"), list) else []
        draft = {
            "name": name or ("Помощник" if re.search("[а-яё]", said, re.I) else "Assistant"),
            "does": clip(" ".join(str(made.get("does") or before.get("does") or said).split()), MAX["does"]),
            "instructions": clip(str(made.get("instructions") or before.get("instructions") or said).strip(),
                                 MAX["instructions"]),
            "tools": named or (list(before.get("tools") or []) if before else ["files.read", "memory", "calc"]),
            "mode": "ask" if made.get("mode") == "ask" else "read-only" if made else before.get("mode", "read-only")}
        reads = had = [str(r) for r in before.get("reads") or [] if isinstance(before.get("reads"), list)]
        if isinstance(made.get("reads"), list) and self.may(who, "workspace"):  # its documents are its owner's to share
            reads = [r for r in had if r not in SHARED] + [r for r in SHARED if r in made["reads"]]
        if reads:  # (one folder of them was given by hand, and stays)
            draft["reads"] = reads
        if previous and previous.get("id"):
            draft["id"] = previous["id"]
        else:
            draft["id"] = self.free_id(draft["name"])
        return draft

    def free_id(self, name: str) -> str:
        base, taken = make_id(name), {e.id for e in self.employees()}
        return next(i for i in (base, *(f"{base[:28]}-{n}" for n in range(2, 1000))) if i not in taken)

    # -- shown to a person -----------------------------------------------------------------------------------------
    def who_words(self, subjects: Iterable[str], language: str) -> str:
        out = []
        for s in subjects:
            kind, _, value = s.partition(":")
            if kind == "person":
                person = self.person(value)
                value = (person.name if person else "") or value
            out.append(words.say(language, f"who.{kind}", value=value))
        return ", ".join(out)

    def can_words(self, tools: Iterable[str], language: str) -> str:
        """Tools as a person would say them."""
        kits, left = kits_of(tools)
        names = [words.say(language, f"tools.{k}") for k in kits]
        partly = {k for t in left for k, members in KITS.items() if t in members and k not in ("files.read",)}
        names += [words.say(language, f"tools.{k}") for k in KITS if k in partly and k not in kits]
        names += [words.say(language, "tools.other", name=t) for t in left if not any(t in m for m in KITS.values())]
        return ", ".join(dict.fromkeys(names))

    @staticmethod
    def unshared(e: Employee) -> list[str]:
        """The kits of ``SHARED`` an employee was given with nothing to read by them: it does not have their tools."""
        has = {"company": any(r != "records" for r in e.reads), "records": "records" in e.reads}
        return [kit for kit in SHARED if not has[kit] and set(KITS[kit]) & set(e.tools)]

    def not_here(self, e: Employee) -> list[str]:
        """The tools an employee names that there are none of: a typo, or an MCP server's that is not connected."""
        known = {t.name for t in self.engine.tools.list()} | set(ORDER)
        return [p for p in dict.fromkeys((*e.tools, *e.deny, *e.no_ask))
                if not any(fnmatch(t, p.partition(":")[0]) for t in known)]

    def card(self, e: Employee, language: str = "en", *, full: bool = False) -> list[str]:
        """An employee in a few plain lines; ``full``: also who may use it and who allows its actions (for whoever
        manages it)."""
        def say(key: str, **kw: Any) -> str:
            return words.say(language, key, **kw)

        bare = self.unshared(e)  # Regression: a card said "can work with the records" of an employee that has none
        can = self.can_words([t for t in e.tools if not any(t in KITS[kit] for kit in bare)], language)
        lines = [say("card.does", does=e.does)] if e.does else []
        lines += [say("card.tools", tools=can) if can else say("card.tools.none"),
                  *([say("card.unshared", what=", ".join(say(f"reads.{kit}") for kit in bare))] if bare else []),
                  say(f"mode.{e.mode}")]
        if full:
            reads = [say("reads.folder", folder=e.folder or f"staff/{e.id}")]
            for r in e.reads:
                kind, _, value = r.partition(":")
                other = self.employee(value) if kind == "employee" else None
                reads.append(say("reads.employee", name=other.name if other else value) if kind == "employee" else
                             say("reads.company.folder", folder=value) if value else say(f"reads.{kind}"))
            allows = self.who_words(e.approvers, language) or say("card.approvers.own")
            lines += [say("card.reads", reads=", ".join(reads)),
                      *([say("card.deny", deny=self.can_words(e.deny, language))] if e.deny else []),
                      *([say("card.not_here", tools=", ".join(lost))] if (lost := self.not_here(e)) else []),
                      say("card.model", model=e.model or say("card.model.main")),
                      say("card.talk", talk=self.who_words(e.talk, language) or "—"),
                      say("card.approvers", approvers=allows + (f" ({say('card.second')})" if e.second_person else ""))]
        if not e.on:
            lines.append(say("card.off"))
        return lines


def kept_form(e: Employee) -> dict[str, Any]:
    """An employee as it is kept and given out: every field but the id and the version, lists as lists."""
    return {k: list(v) if isinstance(v := getattr(e, k), tuple) else v for k in FIELDS}


def public(e: Employee) -> dict[str, Any]:
    return {"id": e.id, **kept_form(e), "version": e.version}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
