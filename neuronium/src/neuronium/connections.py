"""Connections: how the steps of a process sign in to other services (NG-1608).

A connection is an object of its own, in the settings, with a name that steps use::

    "connections": {
      "shop":   {"hosts": ["api.shop.example"], "headers": {"X-Key": "${SHOP_KEY}"}},
      "ledger": {"hosts": ["books.example"], "basic": ["robot", "${LEDGER_PASSWORD}"]},
      "bot":    {"app": "telegram"}
    }

``${NAME}`` is read from the environment (or the workspace's ``secrets.env``): a secret is never in the settings, nor in a
step, nor in what is kept of a run. It goes to the connection's own ``hosts`` and nowhere else: not to an address that a
model or a text from outside put into the request, not to the one that a service sends the request on to. A connection of
an app (``apps``) has its hosts and its way to sign in from the app's description.
"""
from __future__ import annotations

import base64
import hashlib
import re
import urllib.parse
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from .tools.base import ToolError
from .workspace import SECRETS_FILE, read_env_file

if TYPE_CHECKING:  # pragma: no cover
    from .apps import App, Apps
    from .workspace import Workspace

NAMED = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class Signed:
    """What a connection adds to a request, and the hosts that may see it."""

    headers: dict[str, str] = field(default_factory=dict)
    query: dict[str, str] = field(default_factory=dict)
    values: dict[str, str] = field(default_factory=dict)  # what stands in an app's address: a bot's token, a region
    hosts: tuple[str, ...] = ()
    secrets: tuple[str, ...] = ()  # to be hidden in every text that comes back

    def goes_to(self, url: str) -> bool:
        return allowed(url, self.hosts)


def host_of(url: str) -> str:
    try:
        return (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def allowed(url: str, hosts: Iterable[str]) -> bool:
    """Whether an address is one of a connection's: its host by a pattern (``*.shop.example``), over https; over http only
    where the pattern says so (``http://localhost:8080``), for whoever listens on the way would read the secret."""
    host = host_of(url)
    for pattern in hosts:
        pattern = str(pattern).strip().lower()
        if "://" in pattern:
            want, got = urllib.parse.urlsplit(pattern), urllib.parse.urlsplit(url)
            if got.scheme.lower() == want.scheme and fnmatch(host, want.hostname or "") and (
                    want.port is None or want.port == got.port):
                return True
        elif host and fnmatch(host, pattern) and url.lower().startswith("https://"):
            return True
    return False


class Connections:
    """The connections of a workspace."""

    def __init__(self, workspace: "Workspace", apps: "Apps | None" = None) -> None:
        self.workspace, self._apps = workspace, apps
        self.passes: dict[str, tuple[str, float]] = {}  # what services gave to sign in with for an hour or so (``apps.sign``)

    @property
    def apps(self) -> "Apps":
        """The apps there are, read when they are first asked for."""
        if self._apps is None:
            from .apps import apps_of
            self._apps = apps_of(self.workspace.home)
        return self._apps

    def share(self, other: "Connections") -> None:
        """Signs in as another's do: the engine of an AI employee, with the connections of the workspace it works in."""
        self.workspace, self.passes, self._apps = other.workspace, other.passes, other._apps

    def all(self) -> dict[str, dict[str, Any]]:
        self.workspace.reread()
        made = self.workspace.config.get("connections") or {}
        return {str(k): dict(v) for k, v in made.items() if isinstance(v, dict)}

    def get(self, name: str) -> dict[str, Any]:
        found = self.all()
        if name not in found:
            there = f" (there are: {', '.join(sorted(found))})" if found else ""
            raise ToolError(f"there is no connection {name!r}{there}: make it with neuronium connect {_quoted(name)}")
        return found[name]

    def app_of(self, name: str, app: "App | None" = None) -> "App | None":
        """The app that a connection is to: of a house of several (``google``), the one that is asked for, else all of them
        as one."""
        said = str(self.get(name).get("app") or "")
        if not said:
            return None
        if app is not None:
            return app
        house = self.apps.house(said)
        if not house:
            raise ToolError(f"the connection {name!r} is to the app {said!r}, which is not known")
        return house[0] if len(house) == 1 else replace(house[0], hosts=tuple(dict.fromkeys(h for a in house for h in a.hosts)),
                                                        scopes=tuple(dict.fromkeys(s for a in house for s in a.scopes)))

    def named(self, app: "App", name: str = "", *, complete: bool = False) -> str:
        """The connection that a step signs in to an app with: the one it names, else the only one there is to that app."""
        ours = {app.name, app.family} - {""}
        if name:
            if str(self.get(name).get("app") or "") not in ours:
                raise ToolError(f"the connection {name!r} is not to {app.title[0]}")
        else:
            there = [n for n, c in self.all().items() if c.get("app") in ours]
            if not there:
                raise ToolError(f"{app.title[0]} is not connected: neuronium connect {app.of}")
            name = there[0] if len(there) == 1 else next((n for n in (app.name, app.family) if n in there), "")
            if not name:
                raise ToolError(f"there are several connections to {app.title[0]} ({', '.join(sorted(there))}): say which one in \"connection\"")
        if complete:
            self._whole(name, app)
        return name

    def _whole(self, name: str, app: "App | None") -> None:
        if missing := self.missing(name, app):
            raise ToolError(f"the connection {name!r} is not complete: {', '.join(missing)} "
                            f"{'is' if len(missing) == 1 else 'are'} not set (neuronium connect {_quoted(name)})")

    def missing(self, name: str, app: "App | None" = None) -> list[str]:
        """The variables a connection needs that are not set."""
        env, made = self.workspace.env, self.get(name)
        app = self.app_of(name, app)
        texts = _texts({k: v for k, v in made.items() if k != "hosts"})
        if app is not None:
            texts += [_value_of(made, name, v) for v in app.needs(made)]
        return [n for n in dict.fromkeys(n for one in texts for n in NAMED.findall(one)) if not env.get(n)]

    def listed(self) -> list[dict[str, Any]]:
        """The connections as they may be shown: what each is to and what it lacks, and no value of any."""
        out = []
        for name, made in sorted(self.all().items()):
            one: dict[str, Any] = {"name": name, "app": str(made.get("app") or "") or None, "missing": [], "ready": False}
            try:
                one["missing"] = self.missing(name)
                one["ready"] = not one["missing"]
            except ToolError as exc:  # an app that is not known
                one["problem"] = str(exc)
            if not one["app"]:
                one["hosts"] = [str(h) for h in made.get("hosts") or ()]
            out.append(one)
        return out

    def values(self, name: str, app: "App | None" = None) -> dict[str, str]:
        """What an app's connection knows: its values by their names, secrets from the environment."""
        made = self.get(name)
        app = self.app_of(name, app)
        way = app.way(made) if app is not None else None
        wanted = [*(way.ask if way is not None else ()), *(["refresh"] if way is not None and way.oauth2 else []), *(made.get("values") or {})]
        found = {v: self.workspace.expand(_value_of(made, name, v)) for v in dict.fromkeys(wanted)}
        if "refresh" in found:  # a service may change it each time: the last one is in the file, whatever the environment had
            found["refresh"] = read_env_file(self.workspace.home / SECRETS_FILE).get(variable(name, "refresh")) or found["refresh"]
        return found

    def sign(self, name: str, app: "App | None" = None) -> Signed:
        """What the connection adds to a request; ``ToolError`` when it is not complete. ``app``: which one of a house."""
        made = self.get(name)
        app = self.app_of(name, app)
        self._whole(name, app)
        if app is not None:
            return app.sign(self, name, made)
        hosts = tuple(str(h) for h in made.get("hosts") or ())
        if not hosts:
            raise ToolError(f"the connection {name!r} does not say which hosts it is for: name them in its \"hosts\"")
        return self.plain(made, hosts)

    def plain(self, made: Mapping[str, Any], hosts: tuple[str, ...], values: Mapping[str, str] | None = None) -> Signed:
        """The headers and the query of a description, filled in."""
        def filled(text: Any) -> str:
            said = str(text)
            for k, v in (values or {}).items():
                said = said.replace("{" + k + "}", v)
            return self.workspace.expand(said).strip()
        headers = {str(k): filled(v) for k, v in (made.get("headers") or {}).items()}
        if made.get("basic"):
            user, password = (filled(v) for v in [*made["basic"], "", ""][:2])
            headers["Authorization"] = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
        query = {str(k): filled(v) for k, v in (made.get("query") or {}).items()}
        for v in headers.values():
            if "\r" in v or "\n" in v:
                raise ToolError("a header of the connection has a line break in it")
        return Signed(headers, query, dict(values or {}), hosts, self.secrets(made, values))

    def secrets(self, made: Mapping[str, Any], values: Mapping[str, str] | None = None) -> tuple[str, ...]:
        """The values that are not to be shown."""
        named = [self.workspace.env.get(n, "") for one in _texts(made) for n in NAMED.findall(one)]
        return tuple(v for v in {*named, *(values or {}).values()} if len(v) >= 6)


def _value_of(made: Mapping[str, Any], name: str, value: str) -> str:
    """Where a value of an app's connection is: as the connection says (``values``), else in the variable named after it."""
    said = (made.get("values") or {}).get(value)
    return str(said) if said not in (None, "") else "${" + variable(name, value) + "}"


def variable(name: str, value: str) -> str:
    """The environment variable that holds a value of a connection: ``SHOP_KEY`` for ``key`` of ``shop``. A name in other
    letters is told by a short mark, or all such names would share one variable."""
    if not name.isascii():
        name = "C_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:6]
    made = re.sub(r"[^A-Z0-9]+", "_", f"{name}_{value}".upper()).strip("_")
    return made if made[:1].isalpha() else f"C_{made}"


def _texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    inner = value.values() if isinstance(value, Mapping) else value if isinstance(value, (list, tuple)) else ()
    return [t for v in inner for t in _texts(v)]


def _quoted(name: str) -> str:
    return name if re.fullmatch(r"[\w.-]+", name) else f'"{name}"'
