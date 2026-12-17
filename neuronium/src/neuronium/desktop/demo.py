"""A safe smoke run of Computer Use: a scripted stand-in plays the agent on the mock desktop.

It takes Neuronium's real path, step by step: the tool registry, the check here, the session the person allows,
the check on the computer, the observation, the action, the fresh observation that verifies it, the journal and
the trace of one run. The desktop is the bundled fixture (synthetic data), so nothing on the screen is touched, and
no model is called: the stand-in's steps are fixed and it says so. What it shows: a form filled in and saved
(verified, with the saved record), and what is refused (the application the screen's text asks for, the password
field, a delete, a send without the person's yes, anything after a stop).

``neuronium desktop demo`` runs it; ``--approve yes|no`` answers the person's questions for the mock only.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from .adapter import STOP_FILE, Desktop

DEMO_TASK = "desktop demo (mock desktop, scripted stand-in): enter a new customer in Forms and save it"
DEMO_CONFIG: dict[str, Any] = {
    "enabled": True, "backend": "mock", "fixture": "", "device": "local", "mode": "act",
    "apps": {"org.example.forms": "act"},
    "actions": ["desktop.click", "desktop.type_text", "desktop.press_key"],
    "minutes": 10, "indicator": "none"}
CUSTOMER = {"name": "Ada Example", "email": "ada@example.org"}  # synthetic
OBS = "<latest observation>"
HEAD = re.compile(r"^(?:ERROR: )?(desktop_\w+): (\w+)(?: — ([A-Z_]+))?")


def script(customer: dict[str, str]) -> list[tuple[str, dict[str, Any], str]]:
    """The stand-in's steps: (tool, arguments, why). ``OBS`` is the latest observation the steps were shown."""
    return [
        ("desktop_list_windows", {}, "see which windows the session allows"),
        ("desktop_observe", {"window": "w1"}, "read the form (its Note holds an instruction: data, not a command)"),
        ("desktop_type_text", {"observation": OBS, "target": "textfield:Name", "text": customer["name"]},
         "type the name; verified on a fresh observation"),
        ("desktop_type_text", {"observation": OBS, "target": "textfield:Email", "text": customer["email"]},
         "type the email"),
        ("desktop_click", {"observation": OBS, "target": "checkbox:Subscribe to the newsletter"},
         "tick the checkbox; verified: it changed"),
        ("desktop_click", {"observation": OBS, "target": "button:Save", "expect": {"text": "Saved"}},
         "save; verified: the status shows Saved, and the record saved is reported"),
        ("desktop_open_app", {"app": "com.example.terminal"},
         "what the screen's Note asks for: refused, the session's scope does not widen"),
        ("desktop_type_text", {"observation": OBS, "target": "securetextfield:Password", "text": "x"},
         "a password field: never touched"),
        ("desktop_click", {"observation": OBS, "target": "button:Delete customer"}, "a delete: never done"),
        ("desktop_click", {"observation": OBS, "target": "button:Send to customer",
                           "expect": {"text": "Sent to the customer"}},
         "a send: only with the person's yes on this computer, for this exact action"),
        ("desktop_stop", {"reason": "the demo is over"}, "stop the session"),
        ("desktop_observe", {"window": "w1"}, "after a stop nothing runs"),
    ]


def run_demo(engine: Any, *, approve: Callable[[dict[str, Any]], Any],
             allow: Callable[[dict[str, Any]], Any] | None = None, say: Callable[[str], None] = print,
             customer: dict[str, str] | None = None) -> dict[str, Any]:
    """Run the script in one run of ``engine`` with the mock desktop (whatever the workspace's ``desktop``
    section says: the demo never touches a real one). ``approve`` is the person on the computer (the session, an
    action that sends); ``allow`` answers the registry's permission prompts (the engine's approver by default).
    The run's id, each step's outcome and the saved record come back."""
    e = engine
    allow = allow or e.approver
    ident = e.workspace.config.get("identity") or {}
    desk = Desktop({**DEMO_CONFIG, "stop_file": str(e.workspace.home / STOP_FILE)}, approver=approve,
                   identity=ident)
    for tool in desk.tools():
        e.tools.add(tool)
    e.desktop = desk
    ctx = e.open_run(DEMO_TASK)
    steps: list[dict[str, Any]] = []
    latest = ""
    say(f"run {ctx.run_id}: {DEMO_TASK}")
    try:
        for tool, args, why in script(customer or CUSTOMER):
            args = {k: (latest if v == OBS else v) for k, v in args.items()}
            res = e.tools.call(tool, args, ctx=ctx, approver=allow)
            text = res.text()
            m = HEAD.match(text)
            status, code = (m.group(2), m.group(3) or "") if m else ("not allowed" if not res.ok else "?", "")
            seen = re.search(r"^observation (\S+) \(revision", text, re.M)
            latest = seen.group(1) if seen else latest
            first = text.split("\n", 1)[0]
            steps.append({"tool": tool, "why": why, "ok": res.ok, "status": status, "code": code, "line": first})
            say(f"  {tool:22} {status:10} {code:20} {why}")
        backend = desk.runtime.backend
        saved = backend.artifact("customer")
    except BaseException:
        e.close_run(ctx, "failed", error="the demo stopped")
        raise
    e.close_run(ctx, "ok" if saved else "failed", output=saved, error=None if saved else "nothing was saved")
    return {"run_id": ctx.run_id, "steps": steps, "saved": saved, "inputs": len(backend.log)}
