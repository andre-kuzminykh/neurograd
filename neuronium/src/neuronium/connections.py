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
import re
import urllib.parse
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from .tools.base import ToolError

if TYPE_CHECKING:  # pragma: no cover
    from .apps import App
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

    def __init__(self, workspace: "Workspace", apps: "Mapping[str, App] | None" = None) -> None:
        self.workspace, self.apps = workspace, apps or {}

    def all(self) -> dict[str, dict[str, Any]]:
        made = self.workspace.config.get("connections") or {}
        return {str(k): dict(v) for k, v in made.items() if isinstance(v, dict)}

    def get(self, name: str) -> dict[str, Any]:
        found = self.all()
        if name not in found:
            there = f" (there are: {', '.join(sorted(found))})" if found else ""
            raise ToolError(f"there is no connection {name!r}{there}: make it with neuronium connect {_quoted(name)}")
        return found[name]

    def of_app(self, app: str) -> list[str]:
        """The names of the connections to an app."""
        return [n for n, c in self.all().items() if c.get("app") == app]

    def missing(self, name: str) -> list[str]:
        """The variables a connection needs that are not set."""
        env = self.workspace.env
        return [n for n in dict.fromkeys(self._names(self.get(name), name)) if not env.get(n)]

    def _names(self, made: Mapping[str, Any], name: str) -> list[str]:
        app = self.apps.get(str(made.get("app") or ""))
        texts = [_texts({k: v for k, v in made.items() if k != "hosts"})]
        if app is not None:
            texts.append([_value_of(made, name, v) for v in app.needs(made)])
        return [n for t in texts for one in t for n in NAMED.findall(one)]

    def values(self, name: str) -> dict[str, str]:
        """What an app's connection knows: its values by their names, secrets from the environment."""
        made = self.get(name)
        app = self.apps.get(str(made.get("app") or ""))
        wanted = [*(app.values if app is not None else ()), *(made.get("values") or {})]
        return {v: self.workspace.expand(_value_of(made, name, v)) for v in dict.fromkeys(wanted)}

    def sign(self, name: str) -> Signed:
        """What the connection adds to a request; ``ToolError`` when it is not complete."""
        made = self.get(name)
        app = self.apps.get(str(made.get("app") or ""))
        if made.get("app") and app is None:
            raise ToolError(f"the connection {name!r} is to the app {made['app']!r}, which is not known")
        if missing := self.missing(name):
            raise ToolError(f"the connection {name!r} is not complete: {', '.join(missing)} "
                            f"{'is' if len(missing) == 1 else 'are'} not set (neuronium connect {_quoted(name)})")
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
    """The environment variable that holds a value of a connection: ``SHOP_KEY`` for ``key`` of ``shop``."""
    made = re.sub(r"[^A-Z0-9]+", "_", f"{name}_{value}".upper()).strip("_")
    return made if made[:1].isalpha() else f"C_{made}"


def _texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    inner = value.values() if isinstance(value, Mapping) else value if isinstance(value, (list, tuple)) else ()
    return [t for v in inner for t in _texts(v)]


def _quoted(name: str) -> str:
    return name if re.fullmatch(r"[\w.-]+", name) else f'"{name}"'
