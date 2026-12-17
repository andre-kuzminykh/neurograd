"""The desktop's operations: one typed contract for every backend, what a command carries, and how it ends.

A command crosses from Neuronium (``adapter.py``) to the local runtime (``runtime.py``) as JSON only, so the same
contract holds in one process and across machines. Three kinds of operation:

* ``read``: look, change nothing (``list_windows``, ``observe``, ``inspect_target``, and ``show_hint``, which draws
  a note over the screen and touches no application);
* ``act``: change one thing in one allowed window, on a target named in the latest observation of it;
* ``control``: steer the session itself (``stop``, always allowed).

There is no "run anything" operation, no shell, no script and no file access here: those stay with the tools that
own them, under their own permissions.

A command ends in one status: ``planned`` (a dry run: checked, not done), ``attempted`` (sent, no answer yet),
``executed`` (done, nothing to verify it by), ``verified`` (done, and a fresh observation shows the expected
effect), ``failed``, ``cancelled`` (refused or stopped before it acted) or ``unknown`` (it may have acted: observe
before anything else). A failure names one error code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VERSION = "neuronium.desktop/1"

STATUSES = ("planned", "attempted", "executed", "verified", "failed", "cancelled", "unknown")
DONE = ("executed", "verified")
ERRORS = (
    "PERMISSION_DENIED",    # the policy, the session's grant or its limits refuse it
    "APPROVAL_REQUIRED",    # it needs the person's yes on this device, and did not get it
    "STALE_OBSERVATION",    # the window changed since the observation it was made from, or none was made
    "USER_INTERVENED",      # the person used the computer since that observation: their input comes first
    "TARGET_NOT_FOUND",     # no element, or more than one, answers to the target
    "DISCONNECTED",         # the runtime or the desktop is not reachable
    "TIMEOUT",              # no answer in time
    "UNKNOWN_EFFECT",       # it may or may not have acted: never repeated before a fresh observation
    "VERIFICATION_FAILED",  # it acted, and the expected effect is not there
    "STOPPED",              # the session was stopped; nothing more runs in it
    "INVALID_REQUEST",      # malformed: an unknown operation, a missing or wrong argument
)

TARGET = {"type": "string", "description": "an element id from the latest observation of the window (e.g. e4)"}
OBSERVATION = {"type": "string", "description": "the id of the observation the target comes from"}
EXPECT = {"type": "object", "description": "optional: what the window shows after the action, checked on a fresh "
                                           "observation: {target, value} (the element's value), {target, "
                                           "contains}, {label: words} (an element's label), {text: words} (a "
                                           "label or a value), each with exists: true|false, {focused: target}"}


@dataclass(frozen=True)
class Operation:
    name: str
    kind: str  # read | act | control
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    target: bool = False  # acts on one element of an observation

    @property
    def tool(self) -> str:
        """The tool's name for a model: providers allow no dots in a function's name."""
        return self.name.replace(".", "_")

    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": dict(self.params), "required": list(self.required)}


def _ops(*ops: Operation) -> dict[str, Operation]:
    return {op.name: op for op in ops}


OPERATIONS = _ops(
    Operation("desktop.list_windows", "read",
              "List the windows of the applications this desktop session allows (id, application, title, focus)."),
    Operation("desktop.observe", "read",
              "Observe one allowed window: its accessibility elements (role, label, value, focus) with ids to act "
              "on, and the observation's id. Observe again after anything changes; every action names the "
              "observation it was made from.",
              {"window": {"type": "string", "description": "a window id from desktop_list_windows; none: the "
                                                           "focused allowed window"},
               "query": {"type": "string", "description": "optional: only elements whose label or value has these "
                                                          "words"}}),
    Operation("desktop.inspect_target", "read",
              "Describe one element of an observation: role, label, value, bounds, whether it can be acted on.",
              {"target": TARGET, "observation": OBSERVATION}, ("target", "observation"), target=True),
    Operation("desktop.focus_window", "act", "Bring an allowed window to the front.",
              {"window": {"type": "string"}}, ("window",)),
    Operation("desktop.open_app", "act", "Open (or bring forward) an application this session allows.",
              {"app": {"type": "string", "description": "the application's id as the session lists it"}}, ("app",)),
    Operation("desktop.click", "act",
              "Press one element (a button, a checkbox, a field to focus) of the latest observation.",
              {"target": TARGET, "observation": OBSERVATION, "expect": EXPECT,
               "x": {"type": "number", "description": "only where the session allows coordinates: a point inside "
                                                      "the target, in the observation's window points"},
               "y": {"type": "number"}},
              ("target", "observation"), target=True),
    Operation("desktop.type_text", "act",
              "Type text into one field of the latest observation (replace: the field's text is replaced, else "
              "added at its end). Never into a password field.",
              {"target": TARGET, "observation": OBSERVATION, "text": {"type": "string"},
               "replace": {"type": "boolean"}, "expect": EXPECT},
              ("target", "observation", "text"), target=True),
    Operation("desktop.press_key", "act",
              "Press one key or shortcut the session allows (e.g. Tab, Escape, Enter) in an observed window.",
              {"key": {"type": "string"}, "window": {"type": "string"}, "observation": OBSERVATION,
               "expect": EXPECT},
              ("key", "observation")),
    Operation("desktop.scroll", "act", "Scroll an observed window or one element of it.",
              {"observation": OBSERVATION, "target": TARGET,
               "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
               "amount": {"type": "integer", "description": "1 to 10 steps"}},
              ("observation", "direction")),
    Operation("desktop.show_hint", "read",
              "Show the person a note next to an element, without acting (guide mode).",
              {"target": TARGET, "observation": OBSERVATION, "text": {"type": "string"}},
              ("target", "observation", "text"), target=True),
    Operation("desktop.stop", "control", "Stop the desktop session now: nothing more runs in it.",
              {"reason": {"type": "string"}}),
)
ACTS = tuple(name for name, op in OPERATIONS.items() if op.kind == "act")
READS = tuple(name for name, op in OPERATIONS.items() if op.kind == "read")
BY_TOOL = {op.tool: op for op in OPERATIONS.values()}


def operation(name: str) -> Operation | None:
    """The operation by its name (``desktop.click``) or its tool's name (``desktop_click``)."""
    return OPERATIONS.get(name) or BY_TOOL.get(name)


def failure(code: str, message: str) -> dict[str, str]:
    if code not in ERRORS:  # pragma: no cover - a programming error
        raise ValueError(f"unknown desktop error {code!r}")
    return {"code": code, "message": message}
