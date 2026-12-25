"""The people of a company (NG-1313…1316): ids that a channel vouches for, roles and groups, invitations, tokens of the
API, and the record of access."""
from __future__ import annotations

import os
import re
import sqlite3
import stat

import pytest

from neuronium.company import Company, Refused, has_company
from neuronium.company import words
from neuronium.company.access import ROLES, Person
from neuronium.company.db import VERSION, CompanyDB, CompanyTooNew, company_file, same_secret
from neuronium.company.directory import INVITE, TOKEN, TRIES

from company import employee, last, person


# -- the file ------------------------------------------------------------------------------------------------------------
def test_the_companys_file_is_its_owners_alone_and_out_of_git(make_company) -> None:
    c, _, _ = make_company()
    home = c.engine.workspace.home
    path = company_file(home)
    assert has_company(home) and path.name == "company.db"
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    ignored = (home / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "company.db*" in ignored and "staff/" in ignored


def test_a_workspace_made_before_gets_the_lines_in_its_gitignore(make_engine) -> None:
    e, _ = make_engine()
    ignore = e.workspace.home / ".gitignore"
    ignore.write_text("secrets.env\nmine\n", encoding="utf-8")
    Company(e).db.close()
    Company(e).db.close()
    assert ignore.read_text(encoding="utf-8").splitlines() == ["secrets.env", "mine", "company.db*", "staff/"]


def test_a_file_of_a_newer_version_is_not_touched(tmp_path) -> None:
    path = tmp_path / "company.db"
    db = CompanyDB(path)
    db.set_meta("schema_version", str(VERSION + 1))
    db.close()
    with pytest.raises(CompanyTooNew, match="newer Neuronium"):
        CompanyDB(path)


# -- people --------------------------------------------------------------------------------------------------------------
def test_a_person_is_known_by_the_ids_their_channels_vouch_for(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c, handles={"telegram": "111", "slack": "T0123:U0456", "email": "Anna@Example.com"}, groups=["sales"])
    assert re.fullmatch(r"p_[0-9a-f]{12}", anna.id) and (anna.role, anna.groups, anna.active) == ("member", ("sales",), True)
    assert c.by_handle("telegram", "111") == anna == c.by_handle("slack", "T0123:U0456")
    assert c.by_handle("email", "anna@example.com") == anna and c.by_handle("telegram", "112") is None
    assert c.find("anna") == c.find(anna.id) == c.find("telegram:111") == anna
    assert c.handle(anna.id, "slack") == "T0123:U0456" and c.handle(anna.id, "other") == ""
    for channel, ident in (("telegram", "Anna"), ("telegram", "-5"), ("slack", "U0456"), ("email", "anna"), ("fax", "1")):
        with pytest.raises(ValueError):
            person(c, "X", handles={channel: ident})
    with pytest.raises(ValueError, match="belongs to somebody"):
        person(c, "Another", handles={"telegram": "111"})
    assert [p.name for p in c.people()] == ["Anna"]  # nothing half made is left


def test_two_people_of_one_name_are_told_apart(make_company) -> None:
    c, _, _ = make_company()
    a, b = person(c), person(c)
    with pytest.raises(KeyError, match="2 people are called"):
        c.find("Anna")
    assert c.find(a.id).id != c.find(b.id).id
    with pytest.raises(KeyError):
        c.find("Nobody")


def test_a_person_is_changed_field_by_field(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c, handles={"telegram": "111"}, groups=["sales"], limits={"runs_per_day": 5})
    now = c.change_person(c.me, "Anna", role="admin", handles={"telegram": "112"})
    assert (now.role, now.groups, dict(now.limits)) == ("admin", ("sales",), {"runs_per_day": 5})
    assert c.by_handle("telegram", "111") is None and c.by_handle("telegram", "112").id == anna.id
    assert last(c)["data"] == {"channels": ["telegram"], "role": ["member", "admin"]}
    c.change_person(c.me, "Anna", groups=[], limits={"runs_per_day": 0}, active=False, name="Anna B")
    now = c.person(anna.id)
    assert (now.name, now.groups, dict(now.limits), now.active) == ("Anna B", (), {"runs_per_day": 0}, False)
    assert "Anna" not in str(c.audit())  # the record holds opaque ids, never a name
    c.change_person(c.me, anna.id, handles={"telegram": ""})
    assert c.handles(anna.id) == []


def test_the_last_owner_stays(make_company) -> None:
    c, _, _ = make_company()
    boss = person(c, "Boss", "owner")
    for change in (lambda: c.change_person(c.me, "Boss", role="member"), lambda: c.change_person(c.me, "Boss", active=False),
                   lambda: c.remove_person(c.me, "Boss")):
        with pytest.raises(ValueError, match="only owner"):
            change()
    person(c, "Second", "owner")
    assert c.change_person(c.me, boss.id, role="member").role == "member"


def test_a_person_who_leaves_takes_their_ids_and_tokens_along(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c, handles={"telegram": "111"}, groups=["sales"])
    _, token = c.make_token(c.me, "Anna's laptop", person=anna.id)
    assert c.token_person(token) == anna
    c.remove_person(c.me, "Anna")
    assert c.by_handle("telegram", "111") is None and c.token_person(token) is None and c.groups() == {}
    assert c.audit(action="person")[-1]["action"] == "person.removed"


def test_who_the_config_lets_in_keeps_their_id_when_they_are_added(make_company) -> None:
    """Why: their preferences and their work are kept under that id."""
    c, _, _ = make_company(config={"channels": {"telegram": {"allow_users": [111, 222], "admins": [111]}}})
    before, other = c.by_handle("telegram", "111"), c.by_handle("telegram", "222")
    assert (before.role, other.role) == ("owner", "member") and before.id != other.id and c.people() == []
    assert {p.id for p in c.everyone()} == {before.id, other.id}
    anna = person(c, role="admin", handles={"telegram": "111"})
    assert anna.id == before.id and c.by_handle("telegram", "111").role == "admin"  # the company's word counts now
    assert [p.id for p in c.everyone()].count(anna.id) == 1
    assert not c.engine.workspace.config["channels"]["telegram"].get("x") and c.in_use()


def test_everybody_of_the_config_owns_the_agent_when_no_admin_is_named(make_company) -> None:
    c, _, _ = make_company(config={"channels": {"telegram": {"allow_users": [111, 222]}}})
    assert {c.by_handle("telegram", u).role for u in ("111", "222")} == {"owner"} and not c.in_use()


# -- roles ---------------------------------------------------------------------------------------------------------------
def test_a_company_makes_roles_of_its_own(make_company) -> None:
    c, _, _ = make_company()
    c.set_role(c.me, "Buyer", rights=["talk", "act", "approve"], limits={"runs_per_day": 20}, note="orders things")
    boris = person(c, "Boris", "buyer")
    role = c.roles()["buyer"]
    assert role.rights == {"talk", "act", "approve"} and dict(role.limits) == {"runs_per_day": 20} and boris.role == "buyer"
    c.set_role(c.me, "buyer", limits={"tokens_per_day": 1000})  # what is not named stays
    assert c.roles()["buyer"].rights == role.rights
    with pytest.raises(ValueError, match="people have the role"):
        c.remove_role(c.me, "buyer")
    c.change_person(c.me, "Boris", role="guest")
    c.remove_role(c.me, "buyer")
    assert "buyer" not in c.roles()
    for bad in ({"rights": ["fly"]}, {"limits": {"runs_per_hour": 1}}, {"limits": {"runs_per_day": -1}}):
        with pytest.raises(ValueError):
            c.set_role(c.me, "x", **bad)
    with pytest.raises(ValueError, match="owner's rights"):
        c.set_role(c.me, "owner", rights=["talk"])


def test_a_role_that_came_with_the_engine_can_be_limited_and_put_back(make_company) -> None:
    c, _, _ = make_company()
    c.set_role(c.me, "guest", limits={"runs_per_day": 3})
    assert c.roles()["guest"].limits == {"runs_per_day": 3} and c.roles()["guest"].rights == ROLES["guest"].rights
    c.remove_role(c.me, "guest")
    assert c.roles()["guest"] == ROLES["guest"]
    with pytest.raises(KeyError):
        c.remove_role(c.me, "guest")


def test_nobody_gives_or_takes_more_than_they_hold(make_company) -> None:
    c, _, _ = make_company()
    admin, boss = person(c, "Admin", "admin"), person(c, "Boss", "owner")
    member = person(c, "Member", "member")
    for what in (lambda: c.add_person(admin, name="X", role="owner"), lambda: c.change_person(admin, "Member", role="owner"),
                 lambda: c.change_person(admin, "Boss", role="guest"), lambda: c.change_person(admin, "Boss", active=False),
                 lambda: c.change_person(admin, "Boss", handles={"telegram": "5"}),  # would let them be the boss
                 lambda: c.remove_person(admin, "Boss"), lambda: c.invite(admin, role="owner"),
                 lambda: c.invite(admin, person=boss.id),  # a code that adds a channel to the boss
                 lambda: c.make_token(admin, "t", role="owner"), lambda: c.make_token(admin, "t", person=boss.id),
                 lambda: c.set_role(admin, "strong", rights=["workspace"]), lambda: c.set_role(admin, "owner", limits={})):
        with pytest.raises(Refused) as no:
            what()
        assert no.value.decision.reason == "more_than_own"
    for what in (lambda: c.add_person(member, name="X"), lambda: c.invite(member), lambda: c.make_token(member, "t", role="guest"),
                 lambda: c.set_role(member, "x"), lambda: c.change_person(member, "Member", role="admin")):
        with pytest.raises(Refused) as no:
            what()
        assert no.value.decision.reason == "no_right"
    assert c.person(boss.id) == boss and c.person(member.id) == member and c.invites() == [] and c.tokens() == []
    assert {r["verdict"] for r in c.audit(who=member.id)} == {"deny"} and len(c.audit(who=admin.id, verdict="deny")) >= 5


# -- invitations ---------------------------------------------------------------------------------------------------------
def test_an_invitation_lets_one_person_in_once(make_company) -> None:
    c, _, _ = make_company()
    row, code = c.invite(c.me, role="member", groups=["sales"], name="Anna")
    assert INVITE.fullmatch(code) and "hash" not in row and code not in str(c.db.query("SELECT * FROM invites"))
    anna = c.use_invite(code.lower(), "telegram", "111", name="whatever they are called there")
    assert (anna.name, anna.role, anna.groups) == ("Anna", "member", ("sales",)) and c.by_handle("telegram", "111") == anna
    assert c.use_invite(code, "telegram", "222") is None and c.invites() == [] and c.by_handle("telegram", "222") is None
    assert c.invites(waiting=False)[0]["used_by"] == anna.id
    assert [r["action"] for r in c.audit(who=anna.id)] == ["invite.used"]
    assert code not in str(c.audit())


def test_an_invitation_ends_by_itself_or_by_a_word(make_company) -> None:
    c, _, clock = make_company()
    _, late = c.invite(c.me, days=1)
    row, cancelled = c.invite(c.me)
    clock.add(86400 + 1)
    assert c.use_invite(late, "telegram", "1") is None and [i["id"] for i in c.invites()] == [row["id"]]
    c.cancel_invite(c.me, row["id"])
    assert c.use_invite(cancelled, "telegram", "2") is None and c.people() == []
    with pytest.raises(KeyError):
        c.cancel_invite(c.me, row["id"])
    for days in (0, 91, -1):
        with pytest.raises(ValueError):
            c.invite(c.me, days=days)


def test_an_invitation_adds_a_channel_to_somebody_already_here(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c, handles={"telegram": "111"})
    _, code = c.invite(c.me, person="Anna")
    assert c.use_invite(code, "slack", "T01:U01").id == anna.id == c.by_handle("slack", "T01:U01").id
    assert len(c.people()) == 1
    _, more = c.invite(c.me, role="admin")  # somebody known gains nothing by a code meant for another
    assert c.use_invite(more, "telegram", "111") is None and c.person(anna.id).role == "member" and len(c.invites()) == 1


def test_wrong_codes_are_counted(make_company) -> None:
    c, _, clock = make_company()
    _, code = c.invite(c.me)
    for i in range(TRIES):
        assert c.use_invite("AAAAA-AAAA" + "BCDEF"[i], "telegram", "666") is None
    assert c.use_invite(code, "telegram", "666") is None  # right, but too late for this hour
    assert c.audit(action="invite.used")[-1]["reason"] == "too_many_tries"
    assert c.use_invite("AAAAA-AAAAA", "telegram", "7") is None  # another id has its own tries
    clock.add(3601)
    assert c.use_invite(code, "telegram", "666") is not None


def test_a_code_of_somebody_who_was_let_go_opens_nothing(make_company) -> None:
    """Why: an administrator could make a code for themselves and use it after they were removed."""
    c, _, _ = make_company()
    admin = person(c, "Admin", "admin", handles={"telegram": "9"})
    _, one = c.invite(admin, role="admin")
    _, two = c.invite(admin, role="member")
    c.change_person(c.me, admin.id, role="guest")
    assert c.use_invite(one, "telegram", "10") is None
    c.remove_person(c.me, admin.id)
    assert c.use_invite(two, "telegram", "9") is None and [p.name for p in c.people()] == []


# -- tokens of the API ----------------------------------------------------------------------------------------------------
def test_a_token_is_shown_once_and_kept_as_a_hash(make_company) -> None:
    c, _, clock = make_company()
    row, token = c.make_token(c.me, "nightly report", role="member", days=30)
    assert TOKEN.fullmatch(token) and token.startswith(f"nrn_{row['id']}_")
    kept = str(c.db.query("SELECT * FROM tokens")) + str(c.audit()) + str(c.tokens())
    assert token not in kept and token.split("_", 2)[2] not in kept
    who = c.token_person(token)
    assert (who.id, who.role, who.name) == (f"token:{row['id']}", "member", "nightly report")
    wrong = token[:-1] + ("A" if token[-1] != "A" else "B")
    for bad in (wrong, "", "nrn_", "x", f"nrn_{'0' * 12}_{'a' * 43}", None):
        assert c.token_person(bad) is None
    clock.add(30 * 86400 + 1)
    assert c.token_person(token) is None and c.tokens()[0]["works"] is False


def test_a_token_is_revoked_now(make_company) -> None:
    c, _, _ = make_company()
    row, token = c.make_token(c.me, "bot", role="guest", days=0)
    assert row["expires"] is None and c.token_person(token) is not None
    assert c.revoke_token(c.me, "bot")["works"] is False and c.token_person(token) is None
    with pytest.raises(KeyError):
        c.revoke_token(c.me, "bot")


def test_a_persons_token_follows_the_person(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c, role="admin")
    _, token = c.make_token(c.me, "Anna's script", person="Anna")
    assert c.token_person(token).role == "admin"
    c.change_person(c.me, "Anna", role="guest")
    assert c.token_person(token).role == "guest"
    c.change_person(c.me, "Anna", active=False)
    assert c.token_person(token) is None
    program, _ = c.make_token(c.me, "p", role="member")
    assert [t["id"] for t in c.tokens_made_by(c.me.id)] == [program["id"]] and c.tokens_made_by(anna.id) == []
    for wrong in ({"role": "member", "person": "Anna"}, {}, {"role": "nobody"}):
        with pytest.raises(ValueError):
            c.make_token(c.me, "x", **wrong)
    with pytest.raises(ValueError):
        c.make_token(c.me, " ", role="member")


def test_secrets_are_compared_as_hashes() -> None:
    assert same_secret("a", "") is False


# -- the record of access --------------------------------------------------------------------------------------------------
def test_the_record_is_only_added_to(make_company) -> None:
    c, _, _ = make_company()
    person(c)
    for sql in ("DELETE FROM audit", "UPDATE audit SET who='x'", "UPDATE audit SET verdict='allow'"):
        with pytest.raises(sqlite3.IntegrityError, match="only added to"):
            c.db.execute(sql)
    assert last(c)["action"] == "person.added"


def test_the_same_refusal_again_counts_on_its_line(make_company) -> None:
    c, _, _ = make_company()
    e = employee(c)
    for _ in range(5):
        with pytest.raises(Refused):
            c.run(None, e.id, "hi", surface="telegram")
    lines = c.audit(verdict="deny")
    assert len(lines) == 1 and lines[0]["times"] == 5 and (lines[0]["reason"], lines[0]["surface"]) == ("unknown", "telegram")


def test_the_record_is_read_by_who_what_and_since(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    c.change_person(c.me, "Anna", role="guest")
    n = last(c)["n"]
    employee(c)
    assert [r["action"] for r in c.audit(target=anna.id)] == ["person.added", "person.changed"]
    assert [r["action"] for r in c.audit(action="person")] == ["person.added", "person.changed"]
    assert [r["action"] for r in c.audit(after=n)] == ["employee.added"] and c.audit(since="2999-01-01") == []
    assert [r["n"] for r in c.audit(limit=2)] == [n, n + 1]


def test_whoever_an_id_stands_for_is_read_as_they_are_now(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    row, _ = c.make_token(c.me, "p", role="member")
    assert c.resolve(c.me.id) == c.me and c.resolve(anna.id) == anna and c.resolve(f"token:{row['id']}").role == "member"
    c.revoke_token(c.me, row["id"])
    assert c.resolve(f"token:{row['id']}") is None and c.resolve("token:x") is None and c.resolve("nobody") is None


# -- the words -------------------------------------------------------------------------------------------------------------
def test_both_languages_say_the_same_things() -> None:
    en, ru = words.TEXT["en"], words.TEXT["ru"]
    assert set(en) == set(ru)
    for key, line in en.items():
        assert set(words.FIELD.findall(line)) == set(words.FIELD.findall(ru[key])), key


def test_a_value_with_braces_stays_as_it_is() -> None:
    assert words.say("en", "card.does", does="{tools} {does}") == "Does: {tools} {does}"
    assert words.say("de", "off") == words.TEXT["en"]["off"] and words.lang("ru-RU") == "ru"


def test_every_reason_and_right_has_words() -> None:
    from pathlib import Path
    import neuronium.company.access as access

    source = Path(access.__file__).read_text(encoding="utf-8")
    reasons = set(re.findall(r'deny\("(\w+)"', source)) | set(re.findall(r'return "(\w+)", ', source))
    assert len(reasons) > 12 and not {r for r in reasons if r not in words.TEXT["en"]}
    assert not {r for r in access.RIGHTS if f"right.{r}" not in words.TEXT["en"]}
    assert not {f"mode.{m}" for m in ("ask", "auto", "read-only")} - set(words.TEXT["en"])


def test_an_owner_without_a_line_is_the_one_at_the_computer(make_company) -> None:
    c, _, _ = make_company(config={"identity": {"person": "olga"}})
    assert c.me == Person("olga", "owner") and c.resolve("olga") == c.me
