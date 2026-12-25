"""The people of a company: who they are in each channel, their roles and groups, invitations, tokens of the API,
and the record of access (NG-1313…1316).

Closed by default. A person is known by an id in a channel that the channel itself vouches for (Telegram's user id,
Slack's team and user), never by a name they wrote. An invitation is a code that works once, for a role and until a
day; a token is shown once and kept as a hash. Every change goes through ``Directory.check`` (``access.decide``), and
every change and every refusal is a line of the record.
"""
from __future__ import annotations

import re
import secrets
import time
from typing import Any, Callable, Iterable, Mapping

from ..store import loads
from ..util import canonical_json, clip, new_id, now, short_hash
from . import words
from .access import LIMITS, RIGHTS, ROLES, Action, Decision, Employee, Person, Role, decide
from .db import CompanyDB, hashed, same_secret

CHANNELS = ("telegram", "slack", "email", "other")
CODE_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"  # no 0/O, 1/I/L: a code is read aloud and typed
INVITE = re.compile(r"\b([2-9A-HJ-NP-Z]{5}-[2-9A-HJ-NP-Z]{5})\b")
INVITE_DAYS, TOKEN_DAYS = 7, 90
TRIES, TRIES_WINDOW = 5, 3600.0  # wrong codes one id may send in an hour
REPEAT_WINDOW = 600.0  # seconds: the same refusal again counts on the line it has
NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
TOKEN = re.compile(r"nrn_([0-9a-f]{12})_([A-Za-z0-9_-]{20,})")


class Refused(PermissionError):
    """What was asked is not allowed. ``decision`` says why; ``text(language)`` says it to a person."""

    def __init__(self, decision: Decision, action: str = "") -> None:
        self.decision, self.action = decision, action
        super().__init__(words.reason("en", decision))

    def text(self, language: str = "en") -> str:
        return words.reason(language, self.decision)


class Directory:
    """People, roles, groups, invitations, tokens and the record of access, over ``CompanyDB``."""

    def __init__(self, db: CompanyDB, *, clock: Callable[[], float] = time.time, local: str = "local",
                 config: Callable[[], Mapping[tuple[str, str], Person]] = dict) -> None:
        self.db = db
        self.clock = clock
        self.local = local  # who sits at the computer the workspace is on: its owner, with no line of their own here
        self.config = config  # whom the workspace's config lets in (allow_users), by channel and id

    # == roles =====================================================================================================
    def roles(self) -> dict[str, Role]:
        """The roles that come with the engine, and the company's own. ``owner`` is always whole."""
        out = dict(ROLES)
        for row in self.db.query("SELECT * FROM roles ORDER BY name"):
            rights = frozenset(r for r in loads(row["rights"], []) or [] if r in RIGHTS)
            out[row["name"]] = Role(row["name"], ROLES["owner"].rights if row["name"] == "owner" else rights,
                                    _limits(loads(row["limits"], {})), row["note"] or "")
        return out

    def set_role(self, who: Person, name: str, *, rights: Iterable[str] | None = None,
                 limits: Mapping[str, Any] | None = None, note: str | None = None, surface: str = "") -> Role:
        """Makes a role or changes one. Nobody makes a role with a right they do not hold, nor changes one that has
        such a right; what the owner may do is not changed, only their limits."""
        name = _word(name, "a role's name")
        old = self.roles().get(name)
        wanted = frozenset(_rights(rights)) if rights is not None else (old.rights if old else frozenset({"talk"}))
        if name == "owner" and wanted != ROLES["owner"].rights:
            raise ValueError("the owner's rights are not changed: make another role")
        self.check(who, Action("people", gives=wanted | (old.rights if old else frozenset())), surface=surface,
                   target=f"role:{name}")
        role = Role(name, wanted, _limits(limits) if limits is not None else (dict(old.limits) if old else {}),
                    clip(note, 200) if note is not None else (old.note if old else ""))
        self.db.insert("roles", {"name": name, "rights": sorted(role.rights), "limits": dict(role.limits),
                                 "note": role.note}, replace=True)
        self.record(who, "role.set", f"role:{name}", surface=surface,
                    data={"rights": sorted(role.rights), "limits": dict(role.limits)})
        return role

    def remove_role(self, who: Person, name: str, *, surface: str = "") -> None:
        """Removes one of the company's own roles that nobody holds (one that came with the engine goes back to what
        it was)."""
        role = self.roles().get(name)
        if role is None or not self.db.one("SELECT 1 AS x FROM roles WHERE name=?", [name]):
            raise KeyError(f"no role {name!r} of your own")
        self.check(who, Action("people", gives=role.rights), surface=surface, target=f"role:{name}")
        held = self.db.one("SELECT COUNT(*) AS n FROM people WHERE role=?", [name])
        if name not in ROLES and (held or {}).get("n"):
            raise ValueError(f"{held['n']} people have the role {name!r}: give them another first")
        self.db.execute("DELETE FROM roles WHERE name=?", [name])
        self.record(who, "role.removed", f"role:{name}", surface=surface)

    # == people ====================================================================================================
    def _person(self, row: dict[str, Any] | None) -> Person | None:
        if row is None:
            return None
        groups = tuple(r["grp"] for r in self.db.query("SELECT grp FROM members WHERE person=? ORDER BY grp",
                                                       [row["id"]]))
        return Person(row["id"], row["role"] or "guest", groups, bool(row["active"]), row["name"] or "",
                      _limits(loads(row["limits"], {}), own=True))

    def person(self, pid: str) -> Person | None:
        return self._person(self.db.one("SELECT * FROM people WHERE id=?", [pid]))

    def people(self, *, active: bool | None = None) -> list[Person]:
        rows = self.db.query("SELECT * FROM people" + ("" if active is None else " WHERE active=?") +
                             " ORDER BY created, rowid", [] if active is None else [int(active)])
        groups: dict[str, list[str]] = {}
        for m in self.db.query("SELECT grp, person FROM members ORDER BY grp"):
            groups.setdefault(m["person"], []).append(m["grp"])
        return [Person(r["id"], r["role"] or "guest", tuple(groups.get(r["id"], [])), bool(r["active"]),
                       r["name"] or "", _limits(loads(r["limits"], {}), own=True)) for r in rows]

    def by_handle(self, channel: str, ident: str) -> Person | None:
        """Who writes from this id of a channel: a person of the company, else whom the config lets in."""
        row = self.db.one("SELECT p.* FROM handles h JOIN people p ON p.id=h.person WHERE h.channel=? AND h.ident=?",
                          [channel, _ident(channel, ident)])
        return self._person(row) if row is not None else self.config().get((channel, _ident(channel, ident)))

    def everyone(self) -> list[Person]:
        """The people of the company, and those only the config lets in."""
        known = {(r["channel"], r["ident"]) for r in self.db.query("SELECT channel, ident FROM handles")}
        return self.people() + [p for key, p in self.config().items() if key not in known]

    def resolve(self, pid: str) -> Person | None:
        """Whoever an opaque id stands for as they are now: a person, a program's token, the computer's owner."""
        if pid == self.local:
            return Person(self.local, "owner")
        if pid.startswith("token:"):
            row = self.db.one("SELECT * FROM tokens WHERE id=?", [pid[6:]])
            return Person(pid, row["role"] or "") if row and self._token(row)["works"] and row["role"] else None
        return next((p for p in self.everyone() if p.id == pid), None)

    def handles(self, pid: str) -> list[dict[str, str]]:
        return self.db.query("SELECT channel, ident FROM handles WHERE person=? ORDER BY channel, ident", [pid])

    def handle(self, pid: str, channel: str) -> str:
        """A person's id in a channel ("" when they have none there)."""
        row = self.db.one("SELECT ident FROM handles WHERE person=? AND channel=? ORDER BY added LIMIT 1",
                          [pid, channel])
        return row["ident"] if row else next((ident for (where, ident), p in self.config().items()
                                              if where == channel and p.id == pid), "")

    def find(self, ref: str) -> Person:
        """A person by id, by ``channel:id`` or by a name only one of them has; ``KeyError`` otherwise."""
        ref = str(ref or "").strip()
        found = self.person(ref)
        if found is None and ":" in ref:
            channel, _, ident = ref.partition(":")
            row = self.db.one("SELECT person FROM handles WHERE channel=? AND ident=?",
                              [channel, _ident(channel, ident)]) if channel in CHANNELS and ident else None
            found = self.person(row["person"]) if row else None
        if found is None and ref:
            same = [p for p in self.people() if p.name.casefold() == ref.casefold()]
            if len(same) > 1:
                raise KeyError(f"{len(same)} people are called {ref!r}: use the id ({', '.join(p.id for p in same)})")
            found = same[0] if same else None
        if found is None:
            raise KeyError(f"no person {ref!r}")
        return found

    def add_person(self, who: Person, *, name: str = "", role: str = "member", groups: Iterable[str] = (),
                   handles: Mapping[str, str] | None = None, limits: Mapping[str, Any] | None = None,
                   surface: str = "", pid: str = "", checked: bool = False) -> Person:
        """Adds somebody. ``checked``: an invitation is being used, and who made it was checked then."""
        given = self.role(role)
        if not checked:
            self.check(who, Action("people", gives=given.rights), surface=surface, target="person")
        idents = {c: _ident(c, i) for c, i in (handles or {}).items() if str(i).strip()}
        groups = sorted({_word(g, "a group's name") for g in groups})
        # somebody the config let in keeps the id they had, and with it their preferences and their work
        before = [p.id for key, p in self.config().items() if key in idents.items() and self.person(p.id) is None]
        pid, ts = pid or (before[0] if before else new_id("p")), now()
        with self.db.transaction():
            for channel, ident in idents.items():
                if self.db.one("SELECT 1 AS x FROM handles WHERE channel=? AND ident=?", [channel, ident]):
                    raise ValueError(f"the {channel} id {ident} belongs to somebody already")
            self.db.insert("people", {"id": pid, "name": clip(" ".join(name.split()), 80), "role": given.name,
                                      "active": 1, "limits": _limits(limits, own=True), "created": ts,
                                      "updated": ts})
            for channel, ident in idents.items():
                self.db.insert("handles", {"channel": channel, "ident": ident, "person": pid, "added": ts})
            for group in groups:
                self.db.insert("members", {"grp": group, "person": pid}, replace=True)
        self.record(who, "person.added", pid, surface=surface,
                    data={"role": given.name, "groups": groups, "channels": sorted(idents)})
        return self.person(pid)  # type: ignore[return-value]

    def change_person(self, who: Person, ref: str, *, name: str | None = None, role: str | None = None,
                      active: bool | None = None, groups: Iterable[str] | None = None,
                      handles: Mapping[str, str] | None = None, limits: Mapping[str, Any] | None = None,
                      surface: str = "") -> Person:
        """Changes somebody: the one who does it holds both what the person had and what they get. The last person
        who owns the company stays its owner, and switched on."""
        old = self.find(ref)
        had = self.roles().get(old.role)
        gets = self.role(role) if role is not None else had
        self.check(who, Action("people", gives=(had.rights if had else frozenset()) | (gets.rights if gets else
                                                                                      frozenset())),
                   surface=surface, target=old.id)
        if old.role == "owner" and old.active and ((role is not None and role != "owner") or active is False):
            self._not_the_last_owner(old)
        values: dict[str, Any] = {}
        data: dict[str, Any] = {}
        if name is not None:
            values["name"], data["name"] = clip(" ".join(name.split()), 80), "changed"
        if role is not None and gets is not None:
            values["role"], data["role"] = gets.name, [old.role, gets.name]
        if active is not None:
            values["active"], data["active"] = int(active), bool(active)
        if limits is not None:
            values["limits"] = data["limits"] = _limits(limits, own=True)
        with self.db.transaction():
            if values:
                self.db.update("people", {"id": old.id}, {**values, "updated": now()})
            if groups is not None:
                data["groups"] = sorted({_word(g, "a group's name") for g in groups})
                self.db.execute("DELETE FROM members WHERE person=?", [old.id])
                for group in data["groups"]:
                    self.db.insert("members", {"grp": group, "person": old.id}, replace=True)
            for channel, ident in (handles or {}).items():
                self.db.execute("DELETE FROM handles WHERE person=? AND channel=?", [old.id, channel])
                if str(ident).strip():
                    taken = self.db.one("SELECT person FROM handles WHERE channel=? AND ident=?",
                                        [channel, _ident(channel, ident)])
                    if taken:
                        raise ValueError(f"the {channel} id {ident} belongs to somebody already")
                    self.db.insert("handles", {"channel": channel, "ident": _ident(channel, ident), "person": old.id,
                                               "added": now()})
                data.setdefault("channels", []).append(channel)
        self.record(who, "person.changed", old.id, surface=surface, data=data)
        return self.person(old.id)  # type: ignore[return-value]

    def remove_person(self, who: Person, ref: str, *, surface: str = "") -> Person:
        """Removes somebody with their ids, groups and tokens. (Their work and preferences: ``Company.forget``.)"""
        old = self.find(ref)
        had = self.roles().get(old.role)
        self.check(who, Action("people", gives=had.rights if had else frozenset()), surface=surface, target=old.id)
        if old.role == "owner" and old.active:
            self._not_the_last_owner(old)
        with self.db.transaction():
            for table, column in (("handles", "person"), ("members", "person"), ("people", "id")):
                self.db.execute(f"DELETE FROM {table} WHERE {column}=?", [old.id])
            self.db.execute("UPDATE tokens SET revoked=? WHERE person=? AND revoked IS NULL", [now(), old.id])
        self.record(who, "person.removed", old.id, surface=surface, data={"role": old.role})
        return old

    def _not_the_last_owner(self, person: Person) -> None:
        if not any(p.role == "owner" and p.active and p.id != person.id for p in self.people()):
            raise ValueError("this is the company's only owner: make somebody else an owner first")

    def role(self, name: str) -> Role:
        found = self.roles().get(str(name or "").strip())
        if found is None:
            raise ValueError(f"no role {name!r}; there are: {', '.join(self.roles())}")
        return found

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for m in self.db.query("SELECT grp, person FROM members ORDER BY grp, person"):
            out.setdefault(m["grp"], []).append(m["person"])
        return out

    # == invitations ===============================================================================================
    def invite(self, who: Person, *, role: str = "member", groups: Iterable[str] = (), name: str = "",
               person: str = "", days: float = INVITE_DAYS, surface: str = "") -> tuple[dict[str, Any], str]:
        """A code that lets one person in, once, until a day: (the invitation, the code). Only its hash is kept.
        ``person``: somebody already here, who gets the channel they send it from (Anna from Telegram, now in Slack)."""
        given = self.role(role)
        known = self.find(person) if person else None
        if known is not None:
            given = self.role(known.role)
        self.check(who, Action("people", gives=given.rights), surface=surface, target="invitation")
        if not 0 < float(days) <= 90:
            raise ValueError("an invitation holds from an hour to 90 days")
        code = "-".join("".join(secrets.choice(CODE_ALPHABET) for _ in range(5)) for _ in range(2))
        row = {"id": new_id("inv"), "hash": hashed(code), "role": given.name,
               "grps": sorted({_word(g, "a group's name") for g in groups}), "person": known.id if known else None,
               "name": clip(" ".join(name.split()), 80), "by": who.id, "created": now(),
               "expires": self.clock() + float(days) * 86400}
        self.db.insert("invites", row)
        self.record(who, "invite.made", row["id"], surface=surface,
                    data={"role": given.name, "groups": row["grps"], "days": days,
                          **({"person": known.id} if known else {})})
        return {k: v for k, v in row.items() if k != "hash"}, code

    def invites(self, *, waiting: bool = True) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT id, role, grps, person, name, by, created, expires, used, used_by FROM invites "
                             "ORDER BY created DESC")
        out = [{**r, "grps": loads(r["grps"], []) or []} for r in rows]
        return [r for r in out if not r["used"] and r["expires"] > self.clock()] if waiting else out

    def cancel_invite(self, who: Person, invite_id: str, *, surface: str = "") -> None:
        row = self.db.one("SELECT * FROM invites WHERE id=?", [invite_id])
        if row is None or row["used"]:
            raise KeyError(f"no invitation {invite_id!r} that waits")
        role = self.roles().get(row["role"])
        self.check(who, Action("people", gives=role.rights if role else frozenset()), surface=surface,
                   target=invite_id)
        self.db.execute("UPDATE invites SET used=?, used_by='cancelled' WHERE id=? AND used IS NULL",
                        [now(), invite_id])
        self.record(who, "invite.cancelled", invite_id, surface=surface)

    def use_invite(self, code: str, channel: str, ident: str, *, name: str = "", surface: str = "") -> Person | None:
        """The person an invitation's code lets in from this id of a channel; None for a code that is wrong, used,
        cancelled or past its day (never which), or once an id sent ``TRIES`` wrong ones within an hour."""
        code, ident = str(code or "").strip().upper(), _ident(channel, ident)
        at = self.clock()
        self.db.execute("DELETE FROM tries WHERE at < ?", [at - TRIES_WINDOW])
        tried = self.db.one("SELECT COUNT(*) AS n FROM tries WHERE channel=? AND ident=?", [channel, ident])
        blocked = int((tried or {}).get("n") or 0) >= TRIES
        kept = hashed(code)
        row = next((r for r in self.db.query("SELECT * FROM invites WHERE used IS NULL AND expires > ?", [at])
                    if same_secret(code, r["hash"])), None) if INVITE.fullmatch(code) and not blocked else None
        before = self.db.one("SELECT person FROM handles WHERE channel=? AND ident=?", [channel, ident])
        if row is None or before is not None or not kept:
            if not blocked and before is None:
                self.db.insert("tries", {"channel": channel, "ident": ident, "at": at})
            self.record(None, "invite.used", "", surface=surface or channel, verdict="deny",
                        reason="known" if before is not None else "too_many_tries" if blocked else "wrong_code",
                        data={"channel": channel, "ident": ident})
            return None
        role = self.roles().get(row["role"])
        person = self.person(row["person"]) if row["person"] else None
        maker = self.resolve(str(row["by"] or ""))
        if role is None or (row["person"] and (person is None or not person.active)):
            return None  # the role, or the person, is gone since
        # who made it must still be able to: an administrator who was let go does not come back by their own code
        d = decide(maker, None, Action("people", gives=role.rights), roles=self.roles())
        if not d.ok:
            self.record(maker, "invite.used", row["id"], surface=surface or channel, verdict="deny",
                        reason="maker_" + d.reason, data={"channel": channel, "ident": ident})
            return None
        took = self.db.execute("UPDATE invites SET used=?, used_by=? WHERE id=? AND used IS NULL",
                               [now(), "taken", row["id"]])
        if took.rowcount != 1:  # somebody else was first
            return None
        if person is None:
            person = self.add_person(maker, name=row["name"] or name, role=role.name, surface=surface or channel,
                                     groups=loads(row["grps"], []) or [], handles={channel: ident}, checked=True)
        else:
            self.db.insert("handles", {"channel": channel, "ident": ident, "person": person.id, "added": now()})
            self.record(maker, "person.changed", person.id, surface=surface or channel, data={"channels": [channel]})
        self.db.execute("UPDATE invites SET used_by=? WHERE id=?", [person.id, row["id"]])
        self.record(person, "invite.used", row["id"], surface=surface or channel, data={"channel": channel})
        return person

    # == tokens of the API ==========================================================================================
    def make_token(self, who: Person, name: str, *, role: str = "", person: str = "", days: float = TOKEN_DAYS,
                   surface: str = "") -> tuple[dict[str, Any], str]:
        """A token for the HTTP API: (its line, the token itself, which is shown this once). It stands for a person
        (their role as it is on the day of the call) or for a program, with a role of its own. ``days`` 0: no end."""
        name = clip(" ".join(str(name or "").split()), 80)
        if not name:
            raise ValueError("a token needs a name: what it is for")
        if bool(role) == bool(person):
            raise ValueError("a token is for a person or has a role of its own: give one of the two")
        known = self.find(person) if person else None
        given = self.role(known.role if known else role)
        self.check(who, Action("tokens", gives=given.rights), surface=surface, target="token")
        if not 0 <= float(days) <= 3650:
            raise ValueError("a token holds for up to 3650 days, or 0 for no end")
        tid = secrets.token_hex(6)
        secret = f"nrn_{tid}_{secrets.token_urlsafe(32)}"
        row = {"id": tid, "name": name, "hash": hashed(secret), "role": None if known else given.name,
               "person": known.id if known else None, "by": who.id, "created": now(),
               "expires": self.clock() + float(days) * 86400 if float(days) else None}
        self.db.insert("tokens", row)
        self.record(who, "token.made", f"token:{tid}", surface=surface,
                    data={"role": given.name, "person": row["person"], "days": days})
        return self._token(row), secret

    def tokens(self) -> list[dict[str, Any]]:
        return [self._token(r) for r in self.db.query("SELECT * FROM tokens ORDER BY created DESC")]

    def _token(self, row: Mapping[str, Any]) -> dict[str, Any]:
        out = {k: row.get(k) for k in ("id", "name", "role", "person", "by", "created", "expires", "revoked", "used")}
        out["works"] = not out["revoked"] and not (out["expires"] and out["expires"] <= self.clock())
        return out

    def token_person(self, secret: str) -> Person | None:
        """Who a token stands for, or None: unknown, revoked, past its day, or its person gone or switched off. The
        secret is compared as a hash, in constant time."""
        m = TOKEN.fullmatch(str(secret or ""))
        row = self.db.one("SELECT * FROM tokens WHERE id=?", [m.group(1)]) if m else None
        right = same_secret(str(secret or ""), str((row or {}).get("hash") or hashed("no such token")))
        if row is None or not right or not self._token(row)["works"]:
            return None
        self.db.execute("UPDATE tokens SET used=? WHERE id=? AND (used IS NULL OR used < ?)",
                        [now(), row["id"], now()[:10]])  # the day it was used, not each time
        if row["person"]:
            person = self.person(row["person"])
            return person if person is not None and person.active else None
        return Person(f"token:{row['id']}", row["role"] or "", (), True, row["name"] or "")

    def tokens_made_by(self, pid: str) -> list[dict[str, Any]]:
        """The working tokens of programs that somebody made: they go on when the person goes, so whoever switches a
        person off is told of them."""
        return [t for t in self.tokens() if t["by"] == pid and t["works"] and not t["person"]]

    def revoke_token(self, who: Person, ref: str, *, surface: str = "") -> dict[str, Any]:
        """Ends a token now, by its id or its name (when one token has it)."""
        rows = self.db.query("SELECT * FROM tokens WHERE (id=? OR name=?) AND revoked IS NULL", [ref, ref])
        if len(rows) != 1:
            raise KeyError(f"no token {ref!r} that works" if not rows else f"{len(rows)} tokens are named {ref!r}: "
                           "use the id")
        row = rows[0]
        held = self.person(row["person"]) if row["person"] else None
        role = self.roles().get(held.role if held else row["role"] or "")
        self.check(who, Action("tokens", gives=role.rights if role else frozenset()), surface=surface,
                   target=f"token:{row['id']}")
        self.db.execute("UPDATE tokens SET revoked=? WHERE id=?", [now(), row["id"]])
        self.record(who, "token.revoked", f"token:{row['id']}", surface=surface)
        return self._token({**row, "revoked": now()})

    # == decisions and their record =================================================================================
    def check(self, who: Person | None, action: Action, employee: Employee | None = None, *, surface: str = "",
              target: str = "", data: Mapping[str, Any] | None = None) -> Decision:
        """``decide`` for what a person manages now: the decision when it is allowed, ``Refused`` (recorded) when it is
        not."""
        d = decide(who, employee, action, roles=self.roles())
        if not d.ok:
            self.refuse(who, action.kind, d, surface=surface, target=target or (employee.id if employee else ""),
                        data=data)
        return d

    def may(self, who: Person | None, right: str) -> bool:
        """Whether a person has a right; it leaves no line in the record."""
        return decide(who, None, Action(right), roles=self.roles()).ok

    def refuse(self, who: Person | None, action: str, decision: Decision, *, surface: str = "", target: str = "",
               data: Mapping[str, Any] | None = None) -> None:
        self.record(who, action, target, surface=surface, verdict="deny", reason=decision.reason,
                    data={**({"about": decision.detail} if decision.detail else {}), **dict(data or {})})
        raise Refused(decision, action)

    def record(self, who: Person | None, action: str, target: str = "", *, surface: str = "", verdict: str = "allow",
               reason: str = "ok", data: Mapping[str, Any] | None = None) -> int:
        """Adds a line to the record of access: opaque ids, never a name or a secret. The same refusal again within
        ten minutes counts on its line, so a stranger who writes all day does not fill the record."""
        who_id, ts = who.id if who is not None else "", now()
        data = {k: v for k, v in dict(data or {}).items() if v not in (None, "", [], {})}
        shown = canonical_json(data)  # the form a repeat is found by
        if verdict == "deny":
            last = self.db.one(
                "SELECT n, ts, last FROM audit WHERE who=? AND surface=? AND action=? AND target=? AND reason=? AND "
                "data=? AND verdict='deny' ORDER BY n DESC LIMIT 1", [who_id, surface, action, target, reason, shown])
            if last and _age(last["last"] or last["ts"], ts) <= REPEAT_WINDOW:
                self.db.execute("UPDATE audit SET times=times+1, last=? WHERE n=?", [ts, last["n"]])
                return int(last["n"])
        return int(self.db.execute(
            "INSERT INTO audit (ts, who, surface, action, target, verdict, reason, data, last) VALUES (?,?,?,?,?,?,?,?,?)",
            [ts, who_id, surface, action, target, verdict, reason, shown, ts]).lastrowid or 0)

    def audit(self, *, who: str = "", action: str = "", target: str = "", verdict: str = "", since: str = "",
              limit: int = 100, after: int = 0) -> list[dict[str, Any]]:
        """Lines of the record, the newest ``limit`` of those asked for, oldest first; ``after``: past a line."""
        where, params = ["n > ?"], [int(after)]
        for column, value in (("who", who), ("target", target), ("verdict", verdict)):
            if value:
                where.append(f"{column}=?")
                params.append(value)
        if action:  # a family: "person" finds person.added and person.removed
            where.append("(action=? OR action LIKE ?)")
            params += [action, f"{action}.%"]
        if since:
            where.append("ts >= ?")
            params.append(since)
        rows = self.db.query(f"SELECT * FROM audit WHERE {' AND '.join(where)} ORDER BY n DESC LIMIT ?",
                             [*params, max(1, int(limit))])
        return [{**r, "data": loads(r["data"], {}) or {}} for r in reversed(rows)]


def config_person(channel: str, ident: str, role: str) -> Person:
    """Somebody the workspace's config lets in without a line in the company: their opaque id is always the same."""
    return Person(f"p_{short_hash(f'{channel}:{ident}', 12)}", role)


def _limits(value: Mapping[str, Any] | None, *, own: bool = False) -> dict[str, int]:
    """The limits as they are kept: whole numbers from 0. ``own``: a person's, where 0 says "none for them"."""
    out: dict[str, int] = {}
    for key, number in dict(value or {}).items():
        if key not in LIMITS:
            raise ValueError(f"no limit {key!r}; there are: {', '.join(LIMITS)}")
        if number in (None, ""):
            continue
        try:
            n = int(number)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{key} is a whole number: {number!r}") from None
        if n < 0:
            raise ValueError(f"{key} cannot be below 0")
        if n or own:
            out[key] = n
    return out


def _rights(values: Iterable[str]) -> list[str]:
    out = [str(v).strip() for v in values if str(v).strip()]
    wrong = [v for v in out if v not in RIGHTS]
    if wrong:
        raise ValueError(f"no right {', '.join(wrong)}; there are: {', '.join(RIGHTS)}")
    return out


def _word(value: str, what: str) -> str:
    value = str(value or "").strip().lower()
    if not NAME.fullmatch(value):
        raise ValueError(f"{what} is a short word (letters, digits, - and _): {value!r}")
    return value


def _ident(channel: str, ident: Any) -> str:
    """An id of a channel as it is kept: Telegram's is a number, Slack's ``team:user``, an address in lower case."""
    if channel not in CHANNELS:
        raise ValueError(f"no channel {channel!r}; there are: {', '.join(CHANNELS)}")
    value = str(ident or "").strip()
    if channel == "telegram" and not re.fullmatch(r"[1-9]\d{0,19}", value):
        raise ValueError(f"a Telegram user id is a number: {value!r}")
    if channel == "slack" and not re.fullmatch(r"[A-Z0-9]{2,20}:[A-Z0-9]{2,20}", value):
        raise ValueError(f"a Slack id is TEAM:USER (T0123:U0456): {value!r}")
    if channel == "email":
        value = value.lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError(f"not an e-mail address: {value!r}")
    if not value or len(value) > 200:
        raise ValueError("an id from 1 to 200 characters")
    return value


def _age(earlier: str, later: str) -> float:
    from datetime import datetime

    try:
        return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds()
    except (TypeError, ValueError):
        return float("inf")

