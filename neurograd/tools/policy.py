"""Who may call what: permission modes, allow/deny rules and the approval channel.

Every tool declares a risk: ``read`` (look only), ``internal`` (changes only the engine's own memory),
``write`` (changes files or systems), ``network`` (talks to the outside), ``exec`` (runs commands). Modes:

* ``ask`` (default) — reads run; anything else asks a person (the CLI prompt, the API's approval queue);
* ``auto`` — everything runs except what a deny rule names;
* ``read-only`` — only reads run; everything else is refused.

Rules are ``tool`` or ``tool:subject`` glob patterns, e.g. ``fs_write:docs/*``, ``mcp__github__*``,
``shell:git status*``. Deny wins over allow, allow wins over the mode. With nobody to ask, the answer is no.
"""
from __future__ import annotations

from fnmatch import fnmatch
from typing import Any, Iterable

RISKS = ("read", "internal", "write", "network", "exec")
MODES = ("ask", "auto", "read-only")


def subject_of(args: dict[str, Any]) -> str:
    for key in ("path", "command", "url", "file", "name", "query"):
        if isinstance(args.get(key), str):
            return args[key]
    for value in args.values():
        if isinstance(value, str):
            return value
    return ""


class Policy:
    def __init__(self, mode: str = "ask", allow: Iterable[str] = (), deny: Iterable[str] = ()) -> None:
        mode = (mode or "ask").lower()
        if mode in ("plan", "readonly", "deny"):
            mode = "read-only"
        if mode not in MODES:
            raise ValueError(f"unknown permission mode {mode!r}; use one of {', '.join(MODES)}")
        self.mode = mode
        self.allow = list(allow)
        self.deny = list(deny)

    def check(self, tool_name: str, risk: str, args: dict[str, Any]) -> str:
        """``allow``, ``deny`` or ``ask`` for this call."""
        subject = subject_of(args or {})
        if any(_match(p, tool_name, subject) for p in self.deny):
            return "deny"
        if any(_match(p, tool_name, subject) for p in self.allow):
            return "allow"
        if risk in ("read", "internal"):
            return "allow"
        if self.mode == "auto":
            return "allow"
        if self.mode == "read-only":
            return "deny"
        return "ask"


def _match(pattern: str, name: str, subject: str) -> bool:
    if ":" in pattern:
        name_pat, arg_pat = pattern.split(":", 1)
        return fnmatch(name, name_pat) and fnmatch(subject, arg_pat)
    return fnmatch(name, pattern)
