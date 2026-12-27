"""A company in one file (``examples/company.json``): roles, people and employees, to read, keep in git and load again
(NG-1302). Loading adds what is not there and changes what differs; it removes nothing. A person's preferences are never
in the file: they are theirs.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from .access import LIMITS, ROLES, Person
from .staff import kept_form, kits_of

if TYPE_CHECKING:  # pragma: no cover
    from . import Company

FORMAT = "neuronium.company/1"
PARTS = ("roles", "people", "employees")
PERSON_KEYS = {"name", "role", "groups", "handles", "limits", "active"}


def load(c: "Company", who: Person, data: Mapping[str, Any], *, surface: str = "") -> dict[str, dict[str, list[str]]]:
    """Brings the company to what the file says: {roles, people, employees} → {added, changed, same}. The first thing
    that does not fit stops it with a ``ValueError`` that names its place; what came before it stays, and loading the
    corrected file goes on from there."""
    if not isinstance(data, Mapping) or data.get("format") != FORMAT:
        raise ValueError(f"not a company file: its \"format\" is {FORMAT!r}")
    unknown = sorted(set(data) - {"format", "about", *PARTS})
    if unknown:
        raise ValueError(f"a company file has {', '.join(PARTS)}, not {', '.join(unknown)}")
    out: dict[str, dict[str, list[str]]] = {part: {"added": [], "changed": [], "same": []} for part in PARTS}

    def done(part: str, what: str, name: str) -> None:
        out[part][what].append(name)

    for name, role in _items(data, "roles", dict):
        with _place(f"roles.{name}"):
            if not isinstance(role, Mapping) or set(role) - {"rights", "limits", "note"}:
                raise ValueError("a role is {rights: […], limits: {…}, note: \"…\"}")
            old = c.roles().get(str(name))
            what = "added" if old is None else "changed" if _role_differs(old, role) else "same"
            if what != "same":
                c.set_role(who, str(name), rights=role.get("rights"), limits=role.get("limits"), note=role.get("note"),
                           surface=surface)
            done("roles", what, str(name))
    for i, person in _items(data, "people", list):
        with _place(f"people[{i}]"):
            if not isinstance(person, Mapping) or set(person) - PERSON_KEYS or not (person.get("name") or
                                                                                   person.get("handles")):
                raise ValueError(f"a person is {{{', '.join(sorted(PERSON_KEYS))}}}, with a name or a handle")
            done("people", *_person(c, who, person, surface))
    for i, employee in _items(data, "employees", list):
        with _place(f"employees[{i}]"):
            if not isinstance(employee, Mapping):
                raise ValueError("an employee is an object: {\"name\": …, \"does\": …}")
            old = c.employee(str(employee.get("id") or "")) if employee.get("id") else next(
                (e for e in c.employees() if e.name == employee.get("name")), None)
            if old is None:
                done("employees", "added", c.add_employee(who, employee, surface=surface).id)
            else:
                new = c.change_employee(who, old.id, {k: v for k, v in employee.items() if k not in ("id", "version")},
                                        surface=surface)
                done("employees", "same" if new == old else "changed", old.id)
    return out


def dump(c: "Company", *, people: bool = False) -> dict[str, Any]:
    """The company as such a file. ``people``: with the people and their ids in the channels, which are personal data:
    without them an employee's rules still name a person by their id here."""
    names = {p.id: p.name for p in c.people()}
    unique = {i: n for i, n in names.items() if n and list(names.values()).count(n) == 1}

    def subject(s: str) -> str:
        kind, _, value = s.partition(":")
        return f"person:{unique[value]}" if people and kind == "person" and value in unique else s

    employees = []
    for e in c.employees():
        form = {k: v for k, v in kept_form(e).items() if v not in ("", [], False) or k == "on"}
        kits, left = kits_of(e.tools)
        form["tools"] = [*kits, *left]
        form.update({k: [subject(s) for s in form[k]] for k in ("talk", "not_talk", "approvers") if k in form})
        if e.on:
            form.pop("on")
        employees.append({"id": e.id, **form})
    out: dict[str, Any] = {"format": FORMAT, "roles": {
        r.name: {"rights": sorted(r.rights), "limits": dict(r.limits), "note": r.note}
        for r in c.roles().values() if r != ROLES.get(r.name)}}
    if people:
        out["people"] = [{"name": p.name, "role": p.role, "groups": list(p.groups),
                          "handles": {h["channel"]: h["ident"] for h in c.handles(p.id)},
                          **({"limits": dict(p.limits)} if p.limits else {}), **({} if p.active else {"active": False})}
                         for p in c.people()]
    out["employees"] = employees
    return out


def _person(c: "Company", who: Person, data: Mapping[str, Any], surface: str) -> tuple[str, str]:
    """Adds or changes one person of the file, found by an id in a channel, else by a name only they have."""
    handles = {str(k): str(v) for k, v in dict(data.get("handles") or {}).items() if str(v).strip()}
    old = next((p for ch, ident in handles.items() if (p := c.by_handle(ch, ident)) is not None and c.person(p.id)), None)
    if old is None and data.get("name"):
        same = [p for p in c.people() if p.name.casefold() == str(data["name"]).casefold()]
        if len(same) > 1:
            raise ValueError(f"{len(same)} people are called {data['name']!r}: give an id of a channel (handles)")
        old = same[0] if same else None
    if old is None:
        new = c.add_person(who, name=str(data.get("name") or ""), role=str(data.get("role") or "member"),
                           groups=data.get("groups") or (), handles=handles, limits=data.get("limits"), surface=surface)
        if data.get("active") is False:
            c.change_person(who, new.id, active=False, surface=surface)
        return "added", new.name or new.id
    have = {h["channel"]: h["ident"] for h in c.handles(old.id)}
    changes: dict[str, Any] = {}
    for key, now in (("name", old.name), ("role", old.role), ("active", old.active)):
        if key in data and data[key] != now:
            changes[key] = data[key]
    if "groups" in data and sorted(str(g).lower() for g in data["groups"] or ()) != sorted(old.groups):
        changes["groups"] = data["groups"] or ()
    if "limits" in data and {k: int(v) for k, v in dict(data["limits"] or {}).items() if k in LIMITS} != dict(old.limits):
        changes["limits"] = data["limits"] or {}
    if any(have.get(ch) != ident for ch, ident in handles.items()):
        changes["handles"] = {ch: ident for ch, ident in handles.items() if have.get(ch) != ident}
    if changes:
        c.change_person(who, old.id, surface=surface, **changes)
    return ("changed" if changes else "same"), old.name or old.id


def _role_differs(old: Any, new: Mapping[str, Any]) -> bool:
    return ("rights" in new and set(new["rights"] or ()) != set(old.rights)) or \
        ("limits" in new and dict(new["limits"] or {}) != dict(old.limits)) or \
        ("note" in new and str(new["note"] or "") != old.note)


def _items(data: Mapping[str, Any], part: str, kind: type) -> list[tuple[Any, Any]]:
    value = data.get(part) or kind()
    if not isinstance(value, kind):
        raise ValueError(f"{part} is {'an object' if kind is dict else 'a list'}")
    return list(value.items()) if isinstance(value, dict) else list(enumerate(value))


class _place:
    """Says where in the file something did not fit."""

    def __init__(self, where: str) -> None:
        self.where = where

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        if isinstance(exc, (ValueError, KeyError, TypeError)):
            raise ValueError(f"{self.where}: {exc.args[0] if exc.args else exc}") from exc
