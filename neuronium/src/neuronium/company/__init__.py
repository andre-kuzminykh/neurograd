"""AI employees of a company, the people who use them, who may do what, and how each person likes answers (NG-1301…1353;
docs/COMPANY.md).

``Company`` puts it together over one workspace: ``directory`` (people, roles, invitations, tokens, the record of access),
``staff`` (the employees), ``prefs`` (each person's own wishes), ``desk`` (an employee at work: its engine, rights,
approvals) and ``models`` (an employee on a model of the company's own). What may be done is decided in one place,
``access.decide``. Every surface (Telegram, Slack, the HTTP API, the command line) goes through this class.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

from .access import Person
from .db import CompanyDB, company_file, open_company
from .directory import Refused, config_person
from .models import OwnModels

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine

__all__ = ["Company", "Refused", "company_file"]


class Company(OwnModels):
    """The company of a workspace. ``engine``: the workspace's own engine, already open; several processes may each have
    a ``Company`` over the same file at once."""

    def __init__(self, engine: "Engine", *, db: CompanyDB | None = None, clock: Callable[[], float] = time.time) -> None:
        self.engine = engine
        identity = engine.workspace.config.get("identity") or {}
        super().__init__(db or open_company(engine.workspace.home), clock=clock,
                         local=str(identity.get("person") or "local"), config=self._config_people)
        self._at_work()

    @property
    def me(self) -> Person:
        """Whoever sits at the workspace's computer, or calls with its environment's token: the owner."""
        return Person(self.local, "owner")

    def _config_people(self) -> Mapping[tuple[str, str], Person]:
        """Whom ``channels.<name>.allow_users`` of the config lets in: as they always were, the admins among them (all
        of them, when none is named) owners, the others members."""
        out: dict[tuple[str, str], Person] = {}
        channels = self.engine.workspace.config.get("channels") or {}
        for channel in ("telegram", "slack"):
            cfg = channels.get(channel) or {}
            admins = {str(a) for a in cfg.get("admins") or []}
            for user in cfg.get("allow_users") or []:
                ident = str(user).strip()
                out[(channel, ident)] = config_person(channel, ident,
                                                      "owner" if not admins or ident in admins else "member")
        return out

    def in_use(self) -> bool:
        """Whether there is a company here at all: an employee, a person or an invitation. Without one the workspace's
        own agent is all there is, and everything is as it was before there were employees."""
        return any(self.db.one(f"SELECT 1 AS x FROM {t} LIMIT 1") for t in ("employees", "people", "invites"))


def has_company(home: Path) -> bool:
    """Whether a workspace has a company file (nothing makes one until it is needed)."""
    return company_file(Path(home)).is_file()
