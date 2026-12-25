"""Who may do what in a company with AI employees (NG-1310): the one pure decision, as a table. Every surface asks this
function, so what holds here holds in Telegram, Slack, the HTTP API and the command line."""
from __future__ import annotations

import inspect
import itertools
from dataclasses import replace

import pytest

from neuronium.company import access
from neuronium.company.access import (MANAGE, RIGHTS, ROLES, Action, Employee, Person, Role, cannot_approve, decide,
                                      limits_of, matches, named, offered)

OWNER, ADMIN = Person("p_owner", "owner"), Person("p_admin", "admin")
MEMBER, OTHER = Person("p_member", "member", ("sales",)), Person("p_other", "member", ("support",))
GUEST, GONE = Person("p_guest", "guest"), Person("p_gone", "owner", active=False)
LOST = Person("p_lost", "a-role-nobody-kept")
CHECKER = Person("p_checker", "checker", ("finance",))
PEOPLE = (OWNER, ADMIN, MEMBER, OTHER, GUEST, GONE, LOST, CHECKER)
WHO = {p.id[2:]: p for p in PEOPLE} | {"nobody": None}
# a role of the company's own: allows what others ask for, and asks for nothing that changes anything
CUSTOM = {**ROLES, "checker": Role("checker", frozenset({"talk", "act", "approve"}), {"runs_per_day": 5}),
          "small": Role("small", frozenset({"talk", "act", "approve_own"}), {"runs_per_day": 2, "tokens_per_day": 100})}

ANNA = Employee("anna", "Anna", tools=("fs_*", "calc", "remember", "web_search", "shell",
                                       "http_get:https://prices.example/*", "send_*"),
                deny=("fs_edit", "send_money"))

TALK, RUN = Action("talk"), Action("run")
READ = Action("tool", "fs_read", "read", {"path": "a.txt"})
WRITE = Action("tool", "fs_write", "write", {"path": "a.txt"})
EDIT = Action("tool", "fs_edit", "write", {"path": "a.txt"})
NOTE = Action("tool", "remember", "internal", {"text": "x"})
SHELL = Action("tool", "shell", "exec", {"command": "ls"})
WEB = Action("tool", "web_search", "network", {"query": "x"})
PRICES = Action("tool", "http_get", "network", {"url": "https://prices.example/today"})
ELSEWHERE = Action("tool", "http_get", "network", {"url": "https://elsewhere.example/?q=secret"})
MAIL = Action("tool", "mail", "write", {"to": "x"})
MONEY = Action("tool", "send_money", "write", {"to": "x"})
ODD = Action("tool", "send_odd", "whatever this is", {})


def yes(asker: str, risk: str = "write", tool: str = "fs_write") -> Action:
    return Action("approve", tool, risk, asker=f"p_{asker}")


ALL = {"talk": ("everyone",)}  # open to guests too
# who, what the employee has instead of ANNA's, action, used today, verdict, reason, who may say yes
TABLE = [
    # closed by default: unknown, switched off, or with a role nobody kept
    ("nobody", {}, TALK, {}, "deny", "unknown", ()),
    ("nobody", {"mode": "auto"}, WRITE, {}, "deny", "unknown", ()),
    ("gone", {}, TALK, {}, "deny", "inactive", ()),
    ("gone", {}, Action("people"), {}, "deny", "inactive", ()),
    ("lost", {}, TALK, {}, "deny", "no_role", ()),
    # who may talk to whom: when nothing is said of it, everybody here but guests
    ("member", {}, TALK, {}, "allow", "ok", ()),
    ("checker", {}, RUN, {}, "allow", "ok", ()),  # a role of the company's own is of the team too
    ("guest", {}, TALK, {}, "deny", "not_open", ()),
    ("guest", {"mode": "auto"}, READ, {}, "deny", "not_open", ()),
    ("guest", {"talk": ("team", "group:sales")}, RUN, {}, "deny", "not_open", ()),
    ("guest", {"talk": ("everyone",)}, TALK, {}, "allow", "ok", ()),
    ("guest", {"talk": ("team", "role:guest")}, RUN, {}, "allow", "ok", ()),
    ("guest", {"talk": ("everyone",), "not_talk": ("role:guest",)}, TALK, {}, "deny", "not_open", ()),
    ("member", {"talk": ("group:sales",)}, RUN, {}, "allow", "ok", ()),
    ("other", {"talk": ("group:sales",)}, RUN, {}, "deny", "not_open", ()),
    ("owner", {"talk": ("group:sales",)}, RUN, {}, "deny", "not_open", ()),  # not even the owner, unless let in
    ("other", {"talk": ("group:sales", "person:p_other")}, RUN, {}, "allow", "ok", ()),
    ("member", {"talk": ()}, TALK, {}, "deny", "not_open", ()),
    ("member", {"not_talk": ("person:p_member",)}, TALK, {}, "deny", "not_open", ()),  # a denial wins
    ("member", {"not_talk": ("role:member",), "talk": ("person:p_member",)}, READ, {}, "deny", "not_open", ()),
    ("member", {"on": False}, TALK, {}, "deny", "off", ()),
    ("owner", {"on": False}, WRITE, {}, "deny", "off", ()),
    ("member", None, RUN, {}, "deny", "no_employee", ()),
    # tools: the employee's own, a denial first
    ("member", {}, READ, {}, "allow", "ok", ()),
    ("member", {}, NOTE, {}, "allow", "ok", ()),
    ("owner", {}, MAIL, {}, "deny", "tool_not_given", ()),
    ("owner", {"mode": "auto"}, MAIL, {}, "deny", "tool_not_given", ()),
    ("owner", {}, EDIT, {}, "deny", "tool_denied", ()),
    ("owner", {"mode": "auto", "no_ask": ("*",)}, MONEY, {}, "deny", "tool_denied", ()),
    ("owner", {"tools": ()}, READ, {}, "deny", "tool_not_given", ()),
    ("member", {}, PRICES, {}, "ask", "needs_yes", ("p_member",)),
    ("owner", {"mode": "auto"}, PRICES, {}, "allow", "ok", ()),
    ("owner", {"mode": "auto"}, ELSEWHERE, {}, "deny", "tool_not_given", ()),  # a tool given for one address
    # an employee never does more than the person asking may cause
    ("guest", {**ALL, "mode": "auto"}, READ, {}, "allow", "ok", ()),
    ("guest", {**ALL, "mode": "auto"}, WRITE, {}, "deny", "no_right", ()),
    ("guest", ALL, WRITE, {}, "deny", "no_right", ()),
    ("guest", {**ALL, "no_ask": ("fs_write",)}, WRITE, {}, "deny", "no_right", ()),
    ("guest", {**ALL, "mode": "auto"}, WEB, {}, "deny", "no_right", ()),
    ("member", {"mode": "auto"}, SHELL, {}, "deny", "no_right", ()),
    ("member", {"mode": "auto"}, ODD, {}, "deny", "no_right", ()),  # a risk nobody knows counts as the greatest
    ("admin", {"mode": "auto"}, ODD, {}, "deny", "no_right", ()),
    ("admin", {"mode": "auto"}, SHELL, {}, "deny", "no_right", ()),  # a command is as good as the computer
    ("owner", {"mode": "auto"}, ODD, {}, "allow", "ok", ()),
    ("owner", {"mode": "auto"}, SHELL, {}, "allow", "ok", ()),
    # modes
    ("member", {"mode": "auto"}, WRITE, {}, "allow", "ok", ()),
    ("owner", {"mode": "read-only"}, WRITE, {}, "deny", "read_only", ()),
    ("owner", {"mode": "read-only", "no_ask": ("*",)}, WRITE, {}, "deny", "read_only", ()),
    ("owner", {"mode": "read-only"}, READ, {}, "allow", "ok", ()),
    ("member", {"no_ask": ("fs_write",)}, WRITE, {}, "allow", "ok", ()),
    ("member", {"no_ask": ("fs_write:notes/*",)}, WRITE, {}, "ask", "needs_yes", ("p_member",)),
    # who is asked: the person themselves when their yes is enough, else whoever may say it
    ("member", {}, WRITE, {}, "ask", "needs_yes", ("p_member",)),
    ("owner", {}, SHELL, {}, "ask", "needs_yes", ("p_owner",)),
    ("member", {"approvers": ("role:admin",)}, WRITE, {}, "ask", "needs_yes", ("p_admin",)),
    ("member", {"approvers": ("role:admin", "asker")}, WRITE, {}, "ask", "needs_yes", ("p_member",)),
    ("member", {"approvers": ("group:finance",)}, WRITE, {}, "ask", "needs_yes", ("p_checker",)),
    ("member", {"second_person": True}, WRITE, {}, "ask", "needs_yes", ("p_owner", "p_admin", "p_checker")),
    ("admin", {"second_person": True}, WRITE, {}, "ask", "needs_yes", ("p_owner", "p_checker")),
    ("admin", {"second_person": True, "approvers": ("role:admin",)}, WRITE, {}, "deny", "no_approver", ()),
    ("member", {"approvers": ("person:p_other",)}, WRITE, {}, "deny", "no_approver", ()),  # named, without the right
    ("member", {"approvers": ("person:p_gone",)}, WRITE, {}, "deny", "no_approver", ()),
    ("owner", {"approvers": ("group:finance",)}, SHELL, {}, "deny", "no_approver", ()),  # they may not run code
    ("owner", {"second_person": True}, SHELL, {}, "deny", "no_approver", ()),
    # approving
    ("member", {}, yes("member"), {}, "allow", "ok", ()),
    ("member", {"second_person": True}, yes("member"), {}, "deny", "second_person", ()),
    ("owner", {"second_person": True}, yes("owner"), {}, "deny", "second_person", ()),
    ("other", {}, yes("member"), {}, "deny", "no_right", ()),
    ("admin", {}, yes("member"), {}, "allow", "ok", ()),
    ("admin", {"approvers": ("group:finance",)}, yes("member"), {}, "deny", "not_approver", ()),
    ("checker", {"approvers": ("group:finance",)}, yes("member"), {}, "allow", "ok", ()),
    ("checker", {}, yes("admin", "exec", "shell"), {}, "deny", "no_right", ()),
    ("guest", {"approvers": ("role:guest",)}, yes("member"), {}, "deny", "no_right", ()),
    ("gone", {}, yes("member"), {}, "deny", "inactive", ()),
    ("nobody", {}, yes("member"), {}, "deny", "unknown", ()),
    ("admin", {}, Action("approve", "fs_write", "write"), {}, "allow", "ok", ()),
    ("member", {}, Action("approve", "fs_write", "write"), {}, "deny", "no_right", ()),  # nobody is named as asker
    # managing: the right, and never more than one's own
    ("member", {}, Action("employees"), {}, "deny", "no_right", ()),
    ("admin", {}, Action("employees"), {}, "allow", "ok", ()),
    ("admin", None, Action("people", gives=ROLES["admin"].rights), {}, "allow", "ok", ()),
    ("admin", None, Action("people", gives=ROLES["owner"].rights), {}, "deny", "more_than_own", ()),
    ("admin", None, Action("employees", gives=frozenset({"code"})), {}, "deny", "more_than_own", ()),
    ("admin", None, Action("tokens", gives=ROLES["owner"].rights), {}, "deny", "more_than_own", ()),
    ("admin", {}, Action("employees", alone=frozenset({"act"})), {}, "allow", "ok", ()),
    ("admin", {}, Action("employees", alone=frozenset({"act", "code"})), {}, "deny", "acts_alone", ()),
    ("admin", {}, Action("employees", gives=frozenset({"code"}), alone=frozenset({"code"})), {}, "deny", "more_than_own", ()),
    ("member", {}, Action("employees", alone=frozenset({"act"})), {}, "deny", "no_right", ()),
    ("owner", {}, Action("employees", gives=frozenset({"code"}), alone=frozenset({"code"})), {}, "allow", "ok", ()),
    ("owner", None, Action("people", gives=ROLES["owner"].rights), {}, "allow", "ok", ()),
    ("admin", None, Action("workspace"), {}, "deny", "no_right", ()),
    ("owner", None, Action("no such thing"), {}, "deny", "no_such_action", ()),
]


@pytest.mark.parametrize("who, over, action, used, verdict, reason, by", TABLE,
                         ids=[f"{i}-{r[0]}-{r[2].kind}-{r[5]}" for i, r in enumerate(TABLE)])
def test_ng1310_the_table_of_decisions(who, over, action, used, verdict, reason, by) -> None:
    employee = None if over is None else replace(ANNA, **over)
    d = decide(WHO[who], employee, action, roles=CUSTOM, used=used, people=PEOPLE)
    assert (d.verdict, d.reason, d.by) == (verdict, reason, by)
    assert d.ok is (verdict == "allow")


@pytest.mark.parametrize("role, own, used, run, tool", [
    ("small", {}, {"runs": 1, "tokens": 99}, "ok", "ok"),
    ("small", {}, {"runs": 2, "tokens": 0}, "limit_runs", "ok"),  # the run that is going on goes on
    ("small", {}, {"runs": 0, "tokens": 100}, "limit_tokens", "limit_tokens"),
    ("small", {"runs_per_day": 9}, {"runs": 5, "tokens": 0}, "ok", "ok"),  # their own limit, not the role's
    ("small", {"tokens_per_day": 0}, {"runs": 0, "tokens": 10**9}, "ok", "ok"),
    ("member", {"runs_per_day": 1}, {"runs": 1}, "limit_runs", "ok"),
    ("member", {}, {"runs": 10**6, "tokens": 10**9}, "ok", "ok"),  # no limit set: none
])
def test_ng1311_the_limits_of_a_day(role, own, used, run, tool) -> None:
    who = Person("p_1", role, limits=own)
    assert decide(who, ANNA, RUN, roles=CUSTOM, used=used).reason == run
    assert decide(who, ANNA, READ, roles=CUSTOM, used=used).reason == tool
    assert decide(who, ANNA, TALK, roles=CUSTOM, used=used).ok  # they may still open the list
    assert limits_of(who, None) == {k: own.get(k, 0) for k in access.LIMITS}


def test_ng1310_no_combination_lets_an_employee_do_more_than_its_tools_or_its_asker() -> None:
    """Over every person, mode and rule of asking: a call outside the employee's tools, or one its asker has no right
    to cause, is never allowed and never even asked for."""
    calls = (READ, WRITE, EDIT, SHELL, WEB, PRICES, ELSEWHERE, MAIL, MONEY, ODD, NOTE)
    seen = 0
    for who, mode, no_ask, approvers, second, call in itertools.product(
            PEOPLE, ("ask", "auto", "read-only"), ((), ("*",)), ((), ("role:admin",), ("asker",)), (True, False),
            calls):
        e = replace(ANNA, mode=mode, no_ask=no_ask, approvers=approvers, second_person=second)
        d = decide(who, e, call, roles=CUSTOM, people=PEOPLE)
        if d.verdict == "deny":
            continue
        seen += 1
        subject = access.subject_of(dict(call.args))
        assert named(e.tools, call.tool, subject) and not named(e.deny, call.tool, subject)
        assert who.active and who.role in CUSTOM
        if call.risk not in access.SAFE:
            assert mode != "read-only" and access.right_for(call.risk) in CUSTOM[who.role].rights
        if d.verdict == "ask":
            assert d.by and not (second and who.id in d.by)
            for pid in d.by:  # and whoever is asked may really say yes
                assert decide(WHO[pid[2:]], e, Action("approve", call.tool, call.risk, asker=who.id), roles=CUSTOM).ok
    assert seen > 200


def test_ng1310_the_decision_is_pure() -> None:
    """The same question gets the same answer, nothing it is given changes, and nothing else is read."""
    source = inspect.getsource(access)
    assert not any(word in source for word in ("import os", "open(", "time.", "datetime", "sqlite", "environ"))
    args = {"path": "a.txt"}
    call = Action("tool", "fs_write", "write", args)
    assert decide(MEMBER, ANNA, call, people=PEOPLE) == decide(MEMBER, ANNA, call, people=PEOPLE)
    assert args == {"path": "a.txt"}


def test_ng1310_the_roles_that_come_with_it() -> None:
    assert ROLES["owner"].rights == set(RIGHTS)
    assert ROLES["admin"].rights == set(RIGHTS) - {"workspace", "code"}
    assert ROLES["guest"].rights == {"talk"}
    assert set(MANAGE) < set(RIGHTS) and "talk" not in MANAGE
    # each role holds what the ones below it hold
    assert ROLES["guest"].rights < ROLES["member"].rights < ROLES["admin"].rights < ROLES["owner"].rights


def test_ng1310_names_of_people_and_tools() -> None:
    assert matches(("everyone",), GUEST) and not matches((), OWNER)
    assert matches(("team",), MEMBER) and matches(("team",), CHECKER) and not matches(("team",), GUEST)
    assert not matches(("team",), Person("token:t_1"))  # somebody whose role is not said is a guest
    assert not matches(("role:", "group:", "person:", "anyone", ""), Person("p_1", "member"))  # an empty rule lets
    assert not matches(("Everyone",), GUEST)                                                  # nobody in
    assert offered(ANNA, "http_get") and offered(ANNA, "fs_read")
    assert not offered(ANNA, "fs_edit") and not offered(ANNA, "mail")
    assert offered(replace(ANNA, deny=("http_get:https://prices.example/secret*",)), "http_get")
    assert cannot_approve(ADMIN, ANNA, yes("member")) is None
