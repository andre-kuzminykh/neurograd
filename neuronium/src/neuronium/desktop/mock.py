"""A fixture desktop: windows and accessibility elements read from JSON, acted on in memory.

It is a stand-in and says so (``name = "mock"``): it shows what the runtime, the policy and the agent do with a
desktop, deterministically, with no screen. It also plays what a real desktop does to an agent, on demand: the
person typing in the middle (``person_types``), a dialog opening, the link dropping before or after an input
reached the system (``fail_next``), an action with no answer (``delay_next``). Nothing here is GUI automation.

A fixture::

    {"scale": 2.0,
     "apps": [{"id": "org.example.forms", "name": "Forms", "windows": [
         {"id": "w1", "title": "New customer", "bounds": [100, 80, 640, 420], "focus": "name",
          "elements": [
            {"id": "name", "role": "textfield", "label": "Name", "bounds": [20, 40, 300, 24]},
            {"id": "save", "role": "button", "label": "Save", "default": true,
             "on_press": {"save": ["name"], "as": "customer", "set": {"status": "Saved"}}},
            {"id": "status", "role": "text", "label": "Status", "value": ""}]}]}]}

``on_press`` may ``set`` values, ``save`` fields as a versioned artifact, open a ``modal`` window, ``close`` its
own window or ``show`` another. Roles are lower case: textfield, securetextfield, button, checkbox, text, link.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

from ..util import canonical_json
from .runtime import BackendError

DEMO = Path(__file__).with_name("demo_desktop.json")


class MockDesktop:
    name = "mock"

    def __init__(self, fixture: dict[str, Any] | str | Path | None = None, *,
                 clock: Callable[[], float] = time.time) -> None:
        if fixture is None:
            fixture = DEMO
        data = json.loads(Path(fixture).read_text(encoding="utf-8")) if isinstance(fixture, (str, Path)) \
            else copy.deepcopy(fixture)
        self.clock = clock
        self.scale = float(data.get("scale", 1.0))
        self.apps: dict[str, dict[str, Any]] = {}
        self.wins: dict[str, dict[str, Any]] = {}
        for app in data.get("apps") or []:
            self.apps[app["id"]] = {"name": app.get("name") or app["id"], "running": app.get("running", True)}
            for w in app.get("windows") or []:
                w = dict(w, app=app["id"], hidden=bool(w.get("hidden", False)))
                w["elements"] = [dict(e) for e in w.get("elements") or []]
                self.wins[w["id"]] = w
        visible = [w for w in self.wins.values() if not w["hidden"] and self.apps[w["app"]]["running"]]
        self.front = data.get("focused") or (visible[0]["id"] if visible else None)
        self.saved: list[dict[str, Any]] = []  # artifacts a Save produced, versioned
        self.log: list[dict[str, Any]] = []  # every input this desktop received (none for a look)
        self.hints: list[dict[str, Any]] = []
        self.human_at = 0.0
        self._fault: dict[str, Any] | None = None
        self._delay = 0.0

    # -- what the runtime reads -------------------------------------------------------------------------------
    def windows(self) -> list[dict[str, Any]]:
        out = []
        for w in self.wins.values():
            if w["hidden"] or not self.apps[w["app"]]["running"]:
                continue
            out.append({"id": w["id"], "app": w["app"], "app_name": self.apps[w["app"]]["name"], "title": w["title"],
                        "bounds": w.get("bounds"), "focused": w["id"] == self.front, "scale": self.scale,
                        "modal": any(m.get("parent") == w["id"] and not m["hidden"] for m in self.wins.values())})
        return out

    def tree(self, window: str) -> list[dict[str, Any]]:
        w = self._win(window)
        return [{"ref": f"{w['id']}/{e['id']}", "role": e.get("role", "text"), "label": e.get("label", ""),
                 "value": e.get("value", ""), "bounds": e.get("bounds"), "enabled": e.get("enabled", True),
                 "focused": w.get("focus") == e["id"], **({"secure": True} if e.get("role") == "securetextfield"
                                                         else {})}
                for e in w["elements"] if not e.get("hidden")]

    def human_input_since(self, t: float) -> bool:
        return self.human_at > t

    def hint(self, window: str, ref: str | None, text: str) -> None:
        self.hints.append({"window": window, "ref": ref, "text": text})

    # -- inputs -----------------------------------------------------------------------------------------------
    def act(self, op: str, window: str, ref: str | None, args: dict[str, Any]) -> dict[str, Any]:
        if self._delay:
            delay, self._delay = self._delay, 0.0
            time.sleep(delay)
        fault, self._fault = self._fault, None
        if fault and not fault["apply"]:
            raise BackendError(fault["code"], fault["message"], sent=fault["sent"])
        self.log.append({"op": op, "window": window, "ref": ref, "args": copy.deepcopy(args)})
        out = self._apply(op, window, ref, args)
        if fault:
            raise BackendError(fault["code"], fault["message"], sent=True)
        return out

    def _apply(self, op: str, window: str, ref: str | None, args: dict[str, Any]) -> dict[str, Any]:
        if op == "desktop.open_app":
            app = str(args.get("app") or "")
            if app not in self.apps:
                raise BackendError("TARGET_NOT_FOUND", f"no application {app}")
            self.apps[app]["running"] = True
            first = next((w for w in self.wins.values() if w["app"] == app and not w.get("parent")), None)
            if first is None:
                raise BackendError("TARGET_NOT_FOUND", f"{app} has no window")
            first["hidden"] = False
            self.front = first["id"]
            return {}
        if op == "desktop.focus_window":
            self.front = self._win(window)["id"]
            return {}
        w = self._win(window)
        el = self._element(w, ref) if ref else None
        if op == "desktop.click":
            if el is None:
                raise BackendError("TARGET_NOT_FOUND", "click needs a target")
            return self._press(w, el)
        if op == "desktop.type_text":
            if el is None or el.get("role") not in ("textfield", "securetextfield"):
                raise BackendError("TARGET_NOT_FOUND", "not a text field")
            text = str(args.get("text") or "")
            el["value"] = text if args.get("replace") else str(el.get("value") or "") + text
            w["focus"] = el["id"]
            return {}
        if op == "desktop.press_key":
            return self._key(w, str(args.get("key") or ""))
        if op == "desktop.scroll":
            w["scrolled"] = int(w.get("scrolled", 0)) + (1 if args.get("direction") in ("down", "right") else -1)
            return {}
        raise BackendError("INVALID_REQUEST", f"the mock cannot {op}")

    def _press(self, w: dict[str, Any], el: dict[str, Any]) -> dict[str, Any]:
        role = el.get("role")
        if role in ("checkbox", "switch"):
            el["value"] = "0" if str(el.get("value") or "0") == "1" else "1"
            return {}
        if role in ("textfield", "securetextfield"):
            w["focus"] = el["id"]
            return {}
        out: dict[str, Any] = {}
        effect = el.get("on_press") or {}
        for key, value in (effect.get("set") or {}).items():
            self._element(w, f"{w['id']}/{key}")["value"] = value
        if effect.get("save"):
            fields = {f: self._element(w, f"{w['id']}/{f}").get("value", "") for f in effect["save"]}
            kind = effect.get("as") or "record"
            version = 1 + sum(1 for a in self.saved if a["kind"] == kind)
            artifact = {"kind": kind, "id": f"{kind}-1", "version": version, "fields": fields,
                        "sha256": hashlib.sha256(canonical_json(fields).encode("utf-8")).hexdigest()[:16]}
            self.saved.append(artifact)
            out["artifact"] = {k: artifact[k] for k in ("kind", "id", "version", "sha256")}
        if effect.get("modal"):
            modal = dict(effect["modal"], app=w["app"], parent=w["id"], hidden=False)
            modal["elements"] = [dict(e) for e in modal.get("elements") or []]
            self.wins[modal["id"]] = modal
            self.front = modal["id"]
        if effect.get("show"):
            self._win(effect["show"], hidden_ok=True)["hidden"] = False
            self.front = effect["show"]
        if effect.get("close"):
            w["hidden"] = True
            self.front = w.get("parent") or self.front
        return out

    def _key(self, w: dict[str, Any], key: str) -> dict[str, Any]:
        k = key.lower()
        focusable = [e for e in w["elements"] if e.get("role") in ("textfield", "securetextfield", "button",
                                                                    "checkbox", "link") and not e.get("hidden")]
        if k in ("tab", "shift+tab") and focusable:
            ids = [e["id"] for e in focusable]
            at = ids.index(w["focus"]) if w.get("focus") in ids else -1
            w["focus"] = ids[(at + (1 if k == "tab" else -1)) % len(ids)]
            return {}
        if k in ("enter", "return"):
            target = next((e for e in w["elements"] if e.get("default")), None)
            return self._press(w, target) if target else {}
        if k == "escape" and w.get("parent"):
            w["hidden"] = True
            self.front = w["parent"]
            return {}
        if k == "backspace" and w.get("focus"):
            el = self._element(w, f"{w['id']}/{w['focus']}")
            el["value"] = str(el.get("value") or "")[:-1]
        return {}

    # -- the world playing its part (tests and the demo) ------------------------------------------------------
    def person_types(self, window: str, element: str, text: str) -> None:
        """The person types into a field themselves, in the middle of a task."""
        el = self._element(self._win(window), f"{window}/{element}")
        el["value"] = str(el.get("value") or "") + text
        self.human_at = self.clock() + 1e-6

    def fail_next(self, code: str = "DISCONNECTED", *, sent: bool = False, apply: bool = False,
                  message: str = "") -> None:
        """The next input fails: before it reached the system (``sent`` false), or after (``apply``: it acted)."""
        self._fault = {"code": code, "sent": sent or apply, "apply": apply,
                       "message": message or ("the link dropped after the input was sent" if sent or apply
                                              else "the desktop is not reachable")}

    def delay_next(self, seconds: float) -> None:
        self._delay = seconds

    def artifact(self, kind: str) -> dict[str, Any] | None:
        found = [a for a in self.saved if a["kind"] == kind]
        return found[-1] if found else None

    # -- lookups ---------------------------------------------------------------------------------------------
    def _win(self, window: str, *, hidden_ok: bool = False) -> dict[str, Any]:
        w = self.wins.get(window)
        if w is None or (w["hidden"] and not hidden_ok):
            raise BackendError("TARGET_NOT_FOUND", f"no window {window}")
        return w

    @staticmethod
    def _element(w: dict[str, Any], ref: str | None) -> dict[str, Any]:
        eid = str(ref or "").split("/", 1)[-1]
        el = next((e for e in w["elements"] if e["id"] == eid), None)
        if el is None:
            raise BackendError("TARGET_NOT_FOUND", f"no element {ref}")
        return el
