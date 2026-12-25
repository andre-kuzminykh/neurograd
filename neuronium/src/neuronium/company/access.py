"""Who may do what in a company with AI employees: one pure function, ``decide`` (NG-1310).

It is given who asks (``Person``), which employee (``Employee``) and what they want (``Action``), and answers
``allow``, ``ask`` (with the people who may say yes) or ``deny``, always with a reason. It reads nothing else: no
file, no clock, no database. Every surface (Telegram, Slack, the HTTP API, the command line) asks it, so a rule that
holds in one of them holds in all.

The order is the point:

1. somebody unknown, or switched off, gets nothing;
2. a denial wins over any permission, wherever it is written;
3. the role of the person says what they may cause at all;
4. the employee says who may talk to it and which tools it has;
5. limits;
6. what is left is allowed, or asked of a person who may say yes. Nobody there to ask means no.

So an employee never does more than its own tools allow, nor more than the person who asks it may cause.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any, Iterable, Mapping, Sequence

from ..tools.policy import subject_of

# What a role may hold, and what each means to a person.
RIGHTS: dict[str, str] = {
    "talk": "talk to the employees open to them",
    "act": "cause an action that changes something or reaches another system: a file, a record, a web page",
    "code": "cause a command or a program to run on the computer (as good as the computer itself: nothing holds a "
            "command to an employee's folder)",
    "approve_own": "allow an action they asked for themselves",
    "approve": "allow an action somebody else asked for",
    "teach": "change what an employee knows and does for everybody: lessons, skills, shared notes",
    "employees": "create, change, switch and remove employees",
    "people": "add and remove people, give roles and groups, invite",
    "tokens": "create and revoke tokens for the API",
    "audit": "read the record of access: what was changed, what was refused",
    "runs": "read everybody's work with the employees",
    "export": "take an employee's work out as training data",
    "workspace": "everything of the workspace itself: its own agent, memory, skills and settings",
}
MANAGE = tuple(r for r in RIGHTS if r not in ("talk", "act", "code", "approve_own", "approve"))


@dataclass(frozen=True)
class Role:
    """A role: a name, the rights it holds and its limits for a day (``runs_per_day``, ``tokens_per_day``; absent
    or 0: no limit)."""

    name: str
    rights: frozenset[str]
    limits: Mapping[str, int] = field(default_factory=dict)
    note: str = ""


ROLES: dict[str, Role] = {
    "owner": Role("owner", frozenset(RIGHTS), note="everything"),
    "admin": Role("admin", frozenset(RIGHTS) - {"workspace", "code"},
                  note="employees, people and access; not the workspace's own agent and settings, nor commands"),
    "member": Role("member", frozenset({"talk", "act", "approve_own"}),
                   note="works with the employees and allows the actions they asked for"),
    "guest": Role("guest", frozenset({"talk"}), note="asks the employees opened to guests; causes no action"),
}
LIMITS = ("runs_per_day", "tokens_per_day")
EVERYONE = "everyone"  # whoever is known here, guests too
TEAM = "team"  # and without the guests: whom an employee is open to when nothing is said of it
ASKER = "asker"  # among an employee's approvers: the person who asked for the action
KINDS = (EVERYONE, TEAM, "role", "group", "person")
SAFE = ("read", "internal")  # risks that change nothing outside the engine's own memory


@dataclass(frozen=True)
class Person:
    """Somebody the company knows, or a token of the API that stands for one. ``id`` is opaque: it goes into the
    journal and the record of access, a name never does."""

    id: str
    role: str = "guest"
    groups: tuple[str, ...] = ()
    active: bool = True
    name: str = ""
    limits: Mapping[str, int] = field(default_factory=dict)  # their own, instead of the role's


@dataclass(frozen=True)
class Employee:
    """An AI employee: who it is, what it works with, and who may use it.

    ``tools``: patterns of the tools it has (``fs_read``, ``mcp__crm__*``, ``http_get:https://prices.example/*``);
    ``deny`` wins over them. ``mode``: ``ask`` (a person allows each action), ``auto`` (its tools act without asking)
    or ``read-only``; ``no_ask``: tools that act without asking in the mode ``ask``. ``talk`` and ``not_talk``: who may
    use it (``team``, ``everyone``, ``role:admin``, ``group:sales``, ``person:p_1a2b``). ``approvers``: who allows its actions
    (the same words, and ``asker``); none: whoever has the right. ``second_person``: never the one who asked."""

    id: str
    name: str = ""
    does: str = ""
    instructions: str = ""
    model: str = ""
    tools: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    mode: str = "ask"
    no_ask: tuple[str, ...] = ()
    folder: str = ""
    reads: tuple[str, ...] = ()
    talk: tuple[str, ...] = (TEAM,)
    not_talk: tuple[str, ...] = ()
    approvers: tuple[str, ...] = ()
    second_person: bool = False
    on: bool = True
    learns: bool = False
    telegram_token_env: str = ""
    slack_token_env: str = ""
    slack_app_token_env: str = ""
    version: int = 1


@dataclass(frozen=True)
class Action:
    """What is wanted. ``kind``: ``talk`` (see an employee and choose it), ``run`` (give it a task), ``tool`` (a call
    it wants to make: ``tool``, ``risk``, ``args``), ``approve`` (say yes to a call that ``asker`` caused), or one of
    ``MANAGE``. ``gives``: the rights that managing hands over or takes from somebody (a role given, a token made, the
    role of the person who is changed): never more than one's own. ``alone``: the rights that an employee which is
    changed uses without asking anybody."""

    kind: str
    tool: str = ""
    risk: str = ""
    args: Mapping[str, Any] = field(default_factory=dict)
    asker: str = ""
    gives: frozenset[str] = frozenset()
    alone: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Decision:
    """``verdict``: ``allow``, ``ask`` or ``deny``; ``reason``: a word for the code, and a key of ``words.TEXT``;
    ``by``: the ids of the people who may say yes, for ``ask``; ``detail``: what the reason is about."""

    verdict: str
    reason: str = "ok"
    by: tuple[str, ...] = ()
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict == "allow"


ALLOW = Decision("allow")


def deny(reason: str, detail: str = "") -> Decision:
    return Decision("deny", reason, detail=detail)


def decide(who: Person | None, employee: Employee | None, action: Action, *, roles: Mapping[str, Role] = ROLES,
           used: Mapping[str, int] | None = None, people: Sequence[Person] = ()) -> Decision:
    """The one decision. ``roles``: the company's (custom ones among them); ``used``: what the person used today
    (``runs``, ``tokens``); ``people``: who could say yes, read only when somebody has to."""
    if who is None:
        return deny("unknown")
    if not who.active:
        return deny("inactive")
    role = roles.get(who.role)
    if role is None:  # a role that was removed holds nothing
        return deny("no_role", who.role)
    if action.kind in MANAGE:
        if action.kind not in role.rights:
            return deny("no_right", action.kind)
        over = sorted(action.gives - role.rights)  # nobody hands over, or takes away, more than they hold
        if over:
            return deny("more_than_own", ", ".join(over))
        # an employee acts with the rights of whoever asks it: who wrote its words would do so through the next question
        alone = sorted(action.alone - role.rights)
        return deny("acts_alone", ", ".join(alone)) if alone else ALLOW
    if action.kind not in ("talk", "run", "tool", "approve"):
        return deny("no_such_action", action.kind)
    if employee is None:
        return deny("no_employee")
    if not employee.on:
        return deny("off")
    if action.kind == "approve":
        why = cannot_approve(who, employee, action, roles)
        return deny(*why) if why else ALLOW
    if matches(employee.not_talk, who):
        return deny("not_open")
    if "talk" not in role.rights:
        return deny("no_right", "talk")
    if not matches(employee.talk, who):
        return deny("not_open")
    if action.kind == "talk":
        return ALLOW
    over_limit = limit_reached(who, role, used or {}, starting=action.kind == "run")
    if over_limit:
        return over_limit
    if action.kind == "run":
        return ALLOW
    return _tool(who, employee, action, role, roles, people)


def _tool(who: Person, employee: Employee, action: Action, role: Role, roles: Mapping[str, Role],
          people: Sequence[Person]) -> Decision:
    subject = subject_of(dict(action.args or {}))
    if named(employee.deny, action.tool, subject):
        return deny("tool_denied", action.tool)
    if not named(employee.tools, action.tool, subject):
        return deny("tool_not_given", action.tool)
    if action.risk in SAFE:
        return ALLOW
    if employee.mode == "read-only":
        return deny("read_only", action.tool)
    if right_for(action.risk) not in role.rights:
        return deny("no_right", right_for(action.risk))
    if employee.mode == "auto" or named(employee.no_ask, action.tool, subject):
        return ALLOW
    wanted = Action("approve", tool=action.tool, risk=action.risk, asker=who.id)
    if not cannot_approve(who, employee, wanted, roles):  # their own yes is enough: nobody else is troubled
        return Decision("ask", "needs_yes", (who.id,), action.tool)
    by = tuple(p.id for p in people if p.id != who.id and not cannot_approve(p, employee, wanted, roles))
    return Decision("ask", "needs_yes", by, action.tool) if by else deny("no_approver", action.tool)


def cannot_approve(who: Person, employee: Employee, action: Action, roles: Mapping[str, Role] = ROLES
                   ) -> tuple[str, str] | None:
    """Why ``who`` may not say yes to a call that ``action.asker`` caused, as (reason, detail); None when they may.
    The right comes first, then the employee's own list; and nobody allows what they could not cause themselves."""
    role = roles.get(who.role)
    if not who.active or role is None:
        return "inactive", ""
    own = bool(action.asker) and who.id == action.asker
    if own and employee.second_person:
        return "second_person", ""
    if "approve" not in role.rights and not (own and "approve_own" in role.rights):
        return "no_right", "approve"
    if employee.approvers and not (matches(employee.approvers, who) or (own and ASKER in employee.approvers)):
        return "not_approver", ""
    if action.risk not in SAFE and right_for(action.risk) not in role.rights:
        return "no_right", right_for(action.risk)
    return None


def limit_reached(who: Person, role: Role, used: Mapping[str, int], *, starting: bool) -> Decision | None:
    """The refusal of a limit for the day, or None. ``starting``: a new run is one more; within a run only the
    tokens count."""
    limits = limits_of(who, role)
    runs, tokens = limits.get("runs_per_day", 0), limits.get("tokens_per_day", 0)
    if starting and runs and int(used.get("runs", 0)) >= runs:
        return deny("limit_runs", str(runs))
    if tokens and int(used.get("tokens", 0)) >= tokens:
        return deny("limit_tokens", str(tokens))
    return None


def limits_of(who: Person, role: Role | None) -> dict[str, int]:
    """The limits that hold for a person: their own where one is set, else their role's."""
    out = {}
    for key in LIMITS:
        own = who.limits.get(key)
        value = own if own is not None else (role.limits.get(key) if role is not None else None)
        out[key] = max(0, int(value or 0))
    return out


def right_for(risk: str) -> str:
    """The right a call of this risk needs from the person who causes it. An unknown risk counts as the greatest."""
    return "act" if risk in ("write", "network") else "code"


def matches(subjects: Iterable[str], who: Person) -> bool:
    """Whether a person is among ``subjects``: ``everyone`` (that is known), ``team`` (everyone but guests),
    ``role:…``, ``group:…``, ``person:…``."""
    for subject in subjects:
        kind, _, value = str(subject).partition(":")
        if kind == EVERYONE or (kind == TEAM and who.role != "guest") or (kind == "role" and value == who.role) \
                or (kind == "group" and value in who.groups) or (kind == "person" and value == who.id):
            return True
    return False


def named(patterns: Iterable[str], tool: str, subject: str = "") -> bool:
    """Whether a tool is among ``patterns``: ``tool`` or ``tool:subject``, as globs (``tools.policy``'s rules)."""
    for pattern in patterns:
        name, colon, about = str(pattern).partition(":")
        if fnmatch(tool, name) and (not colon or fnmatch(subject, about)):
            return True
    return False


def offered(employee: Employee, tool: str) -> bool:
    """Whether the employee's model is shown a tool at all: given, and not denied whatever it is called with. A
    rule about one subject (``http_get:https://prices.example/*``) shows the tool; the call itself is judged by
    ``decide``."""
    if any(":" not in p and fnmatch(tool, p) for p in employee.deny):
        return False
    return any(fnmatch(tool, p.partition(":")[0]) for p in employee.tools)
