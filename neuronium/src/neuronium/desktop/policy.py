"""Who may do what on the desktop, decided by code with no model: default deny.

The same class runs on both sides of the link. Neuronium's adapter checks a command against the workspace's
``desktop`` policy before sending it; the local runtime checks it again against the session's grant, which is its
own ceiling narrowed by what was asked and what the person allowed on that computer. A model's output, a screen's
text or a server's request can only narrow a grant, never widen it.

Config (``desktop`` in the workspace's ``config.json``)::

    "desktop": {"enabled": true, "mode": "act",
                "apps": {"org.example.forms": "act", "com.apple.mail": "read"},
                "actions": ["desktop.click", "desktop.type_text", "desktop.press_key"],
                "approve": {"labels": ["\\bsend\\b"], "keys": ["Enter"], "apps": []},
                "limits": {"actions": 50, "per_minute": 20, "text": 2000}}

* ``mode``: ``read-only`` (look only), ``dry-run`` (actions are checked and reported as planned, none is done) or
  ``act``.
* ``apps``: the applications the desktop may touch, each ``read``, ``act`` or a list of operations; a list of ids
  means ``act`` for each. None named: none touched.
* ``actions``: the acting operations allowed at all (reads and ``stop`` always are). None named: none.
* ``approve``: what needs the person's yes on the computer itself, every time, bound to that exact action:
  elements whose label matches a pattern (by default: send, submit, publish, confirm, transfer and the like), keys
  (Enter by default: it sends a message as easily as it ends a line), whole applications.
* ``deny``: what is never done, whatever the grant: password fields (by role), and elements whose label speaks of
  paying, deleting or credentials (by default). Typing text that looks like a key or a private key is refused too.
* ``keys``: the keys and shortcuts ``press_key`` may press; ``coordinates``: whether a click may name a point
  (inside its target only) besides the target.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .contract import ACTS, OPERATIONS, READS, operation

MODES = ("read-only", "dry-run", "act")
LEVELS = {"none": 0, "read": 1, "act": 2}
KEYS = ("Tab", "Shift+Tab", "Escape", "Enter", "Return", "Up", "Down", "Left", "Right", "Home", "End", "PageUp",
        "PageDown", "Backspace", "Space")
APPROVE_LABELS = (r"\b(send|submit|post|publish|share|confirm|transfer|order|reply|forward|sign)\b",
                  r"отправ|опублик|подтверд|перевод|переве[сд]|заказ|подпис")
APPROVE_KEYS = ("Enter", "Return")
DENY_LABELS = (r"\b(pay|payment|buy|purchase|checkout|delete|remove|erase|trash|password|passcode|credentials?|"
               r"keychain|api key|token|secret)\b",
               r"оплат|купить|покуп|удал|корзин|парол|ключ|токен|секрет")
DENY_ROLES = ("securetextfield", "secure_text_field", "password", "axsecuretextfield")
SECRET_TEXT = re.compile(r"\b(sk|pk|rk|ghp|gho|ghu|ghs|xox[abpr]|glpat|hf)[-_][A-Za-z0-9_\-]{16,}|-----BEGIN [A-Z ]*"
                         r"PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b")
LIMITS = {"session_minutes": 30, "actions": 50, "per_minute": 20, "text": 2000, "observation_seconds": 30,
          "elements": 150, "scroll": 10, "approval_seconds": 120}
NO_APP = ("desktop.list_windows", "desktop.stop")  # operations that name no application


@dataclass
class Decision:
    verdict: str  # allow | deny | approve | plan
    code: str = ""
    reason: str = ""
    rule: str = ""

    @property
    def allowed(self) -> bool:
        return self.verdict in ("allow", "approve", "plan")

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "code": self.code, "reason": self.reason, "rule": self.rule}


def _levels(apps: Any) -> dict[str, Any]:
    """``apps`` as {app: "read" | "act" | [operations]}."""
    if not apps:
        return {}
    if isinstance(apps, (list, tuple, set)):
        return {str(a): "act" for a in apps}
    if not isinstance(apps, dict):
        raise ValueError("desktop.apps is a list of application ids or {id: read | act | [operations]}")
    out: dict[str, Any] = {}
    for app, level in apps.items():
        if isinstance(level, (list, tuple, set)):
            unknown = [o for o in level if operation(str(o)) is None]
            if unknown:
                raise ValueError(f"desktop.apps.{app}: unknown operation(s) {', '.join(map(str, unknown))}")
            out[str(app)] = sorted({operation(str(o)).name for o in level})  # type: ignore[union-attr]
        elif str(level) in ("read", "act", "none"):
            out[str(app)] = str(level)
        else:
            raise ValueError(f"desktop.apps.{app} must be read, act or a list of operations, not {level!r}")
    return out


def _ops(actions: Any) -> set[str]:
    if actions in ("all", "*"):
        return set(ACTS)
    out = set()
    for name in actions or ():
        op = operation(str(name))
        if op is None:
            raise ValueError(f"desktop.actions: unknown operation {name!r}")
        out.add(op.name)
    return out & set(ACTS)


def _patterns(items: Iterable[str]) -> list[re.Pattern[str]]:
    return [re.compile(str(p), re.IGNORECASE) for p in items or ()]


@dataclass
class DesktopPolicy:
    mode: str = "act"
    apps: dict[str, Any] = field(default_factory=dict)
    actions: set[str] = field(default_factory=set)
    keys: tuple[str, ...] = KEYS
    approve_labels: tuple[str, ...] = APPROVE_LABELS
    approve_keys: tuple[str, ...] = APPROVE_KEYS
    approve_apps: tuple[str, ...] = ()
    deny_labels: tuple[str, ...] = DENY_LABELS
    deny_roles: tuple[str, ...] = DENY_ROLES
    coordinates: bool = False
    limits: dict[str, float] = field(default_factory=lambda: dict(LIMITS))

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"desktop.mode must be one of {', '.join(MODES)}, not {self.mode!r}")
        self._approve = _patterns(self.approve_labels)
        self._deny = _patterns(self.deny_labels)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "DesktopPolicy":
        cfg = cfg or {}
        approve = cfg.get("approve") or {}
        deny = cfg.get("deny") or {}
        limits = {**LIMITS, **{k: float(v) for k, v in (cfg.get("limits") or {}).items() if k in LIMITS}}
        return cls(mode=str(cfg.get("mode") or "act"), apps=_levels(cfg.get("apps")), actions=_ops(cfg.get("actions")),
                   keys=tuple(cfg.get("keys") or KEYS),
                   approve_labels=tuple(approve.get("labels", APPROVE_LABELS)),
                   approve_keys=tuple(approve.get("keys", APPROVE_KEYS)),
                   approve_apps=tuple(str(a) for a in approve.get("apps") or ()),
                   deny_labels=tuple(deny.get("labels", DENY_LABELS)) + tuple(deny.get("more_labels") or ()),
                   deny_roles=tuple(r.lower() for r in deny.get("roles", DENY_ROLES)),
                   coordinates=bool(cfg.get("coordinates", False)), limits=limits)

    # -- what a session asks for, and narrowing ----------------------------------------------------------------
    def grant(self, minutes: float | None = None) -> dict[str, Any]:
        """What this policy allows, as a session request: the ceiling the other side narrows."""
        return {"mode": self.mode, "apps": dict(self.apps), "actions": sorted(self.actions),
                "minutes": float(minutes or self.limits["session_minutes"])}

    def narrowed(self, request: dict[str, Any]) -> "DesktopPolicy":
        """This policy cut down to a request: the stricter mode, the applications both name at the lower level, the
        operations both allow, the shorter session. A request can only narrow, never widen."""
        mode = MODES[min(MODES.index(self.mode), MODES.index(str(request.get("mode") or "act")))]
        asked = _levels(request.get("apps"))
        apps: dict[str, Any] = {}
        for app, level in self.apps.items():
            if app not in asked:
                continue
            mine, theirs = self._set(level), self._set(asked[app])
            both = sorted(mine & theirs)
            if both:
                apps[app] = both
        actions = self.actions & _ops(request.get("actions"))
        limits = dict(self.limits)
        limits["session_minutes"] = min(limits["session_minutes"],
                                        float(request.get("minutes") or limits["session_minutes"]))
        return DesktopPolicy(mode=mode, apps=apps, actions=actions, keys=self.keys, approve_labels=self.approve_labels,
                             approve_keys=self.approve_keys, approve_apps=self.approve_apps,
                             deny_labels=self.deny_labels, deny_roles=self.deny_roles,
                             coordinates=self.coordinates and bool(request.get("coordinates", True)), limits=limits)

    @staticmethod
    def _set(level: Any) -> set[str]:
        if isinstance(level, list):
            return set(level) | set(READS)
        return {"none": set(), "read": set(READS), "act": set(READS) | set(ACTS)}[str(level)]

    def app_ops(self, app: str | None) -> set[str]:
        """The operations allowed in ``app``: its level's, and acting ones only where ``actions`` allows them."""
        if app is None or app not in self.apps:
            return set()
        ops = self._set(self.apps[app])
        return {o for o in ops if o in READS or o in self.actions}

    # -- the decision ---------------------------------------------------------------------------------------------
    def decide(self, op_name: str, *, app: str | None = None, element: dict[str, Any] | None = None,
               args: dict[str, Any] | None = None) -> Decision:
        """allow, deny (with an error code), approve (the person's yes on this computer first) or plan (dry run).
        Anything it cannot place is denied: an unknown operation, an application not named, an element in a denied
        role."""
        op = operation(op_name)
        args = args or {}
        if op is None:
            return Decision("deny", "INVALID_REQUEST", f"unknown operation {op_name!r}", "operations")
        if op.kind == "control":
            return Decision("allow", rule="control")
        if op.kind == "act" and op.name not in self.actions:
            return Decision("deny", "PERMISSION_DENIED", f"{op.name} is not allowed in this workspace", "actions")
        if op.name not in NO_APP:
            if not app:
                return Decision("deny", "PERMISSION_DENIED", "no application is named", "apps")
            if app not in self.apps:
                return Decision("deny", "PERMISSION_DENIED", f"the application {app} is not allowed", "apps")
            if op.name not in self.app_ops(app):
                return Decision("deny", "PERMISSION_DENIED", f"{op.name} is not allowed in {app}", f"apps.{app}")
        if op.kind == "read":
            return Decision("allow", rule="read")
        if self.mode == "read-only":
            return Decision("deny", "PERMISSION_DENIED", "the desktop is read-only here", "mode")
        found = self._element_rule(element or {})
        if found:
            return found
        found = self._args_rule(op.name, args)
        if found:
            return found
        why = self._approval(op.name, app, element or {}, args)
        if self.mode == "dry-run":
            return Decision("plan", reason="dry run" + (f"; it would need the person's yes ({why[1]})" if why else ""),
                            rule="mode")
        if why:
            return Decision("approve", "APPROVAL_REQUIRED", why[1], why[0])
        return Decision("allow", rule="actions")

    def _element_rule(self, element: dict[str, Any]) -> Decision | None:
        role = str(element.get("role") or "").lower()
        if role and role in self.deny_roles or element.get("secure"):
            return Decision("deny", "PERMISSION_DENIED", "a protected field (a password or the like) is never touched",
                            "deny.roles")
        label = str(element.get("label") or "")
        for pattern in self._deny:
            if label and pattern.search(label):
                return Decision("deny", "PERMISSION_DENIED", f"{label!r} is an action this desktop never takes "
                                                             "(paying, deleting, credentials)", "deny.labels")
        if element and element.get("enabled") is False:
            return Decision("deny", "TARGET_NOT_FOUND", f"{label or 'the element'} is disabled", "element")
        return None

    def _args_rule(self, op: str, args: dict[str, Any]) -> Decision | None:
        if op == "desktop.type_text":
            text = str(args.get("text") or "")
            if len(text) > self.limits["text"]:
                return Decision("deny", "PERMISSION_DENIED", f"text longer than {int(self.limits['text'])} characters",
                                "limits.text")
            if SECRET_TEXT.search(text):
                return Decision("deny", "PERMISSION_DENIED", "the text looks like a key or a private key", "secrets")
        allowed_keys = {normal_key(k) for k in self.keys}
        if op == "desktop.press_key" and normal_key(str(args.get("key") or "")) not in allowed_keys:
            return Decision("deny", "PERMISSION_DENIED", f"the key {args.get('key')!r} is not allowed", "keys")
        by_point = args.get("x") is not None or args.get("y") is not None
        if op == "desktop.click" and by_point and not self.coordinates:
            return Decision("deny", "PERMISSION_DENIED", "clicks by coordinates are off; name the target",
                            "coordinates")
        if op == "desktop.scroll":
            try:
                amount = int(args.get("amount") or 1)
            except (TypeError, ValueError):
                amount = 0
            if not 1 <= amount <= self.limits["scroll"]:
                return Decision("deny", "INVALID_REQUEST", f"scroll 1 to {int(self.limits['scroll'])} steps",
                                "limits.scroll")
        return None

    def _approval(self, op: str, app: str | None, element: dict[str, Any], args: dict[str, Any]
                  ) -> tuple[str, str] | None:
        if app and app in self.approve_apps:
            return "approve.apps", f"every action in {app} needs the person's yes"
        if op == "desktop.press_key" and normal_key(str(args.get("key") or "")) in {normal_key(k) for k in
                                                                                     self.approve_keys}:
            return "approve.keys", f"{args.get('key')} may send or submit"
        label = str(element.get("label") or "")
        for pattern in self._approve:
            if label and pattern.search(label) and op in ("desktop.click", "desktop.press_key"):
                return "approve.labels", f"{label!r} may send, submit or publish"
        return None

    def describe(self) -> dict[str, Any]:
        return {"mode": self.mode, "apps": {a: (v if isinstance(v, str) else list(v)) for a, v in self.apps.items()},
                "actions": sorted(self.actions), "coordinates": self.coordinates,
                "limits": {k: (int(v) if float(v).is_integer() else v) for k, v in self.limits.items()}}


def normal_key(key: str) -> str:
    """A key or shortcut in one spelling: parts in a fixed order, case folded (``cmd+S`` → ``cmd+s``)."""
    parts = [p.strip().lower() for p in key.replace("-", "+").split("+") if p.strip()]
    mods = sorted(p for p in parts[:-1])
    return "+".join(mods + parts[-1:])


__all__ = ["Decision", "DesktopPolicy", "MODES", "OPERATIONS", "normal_key"]
