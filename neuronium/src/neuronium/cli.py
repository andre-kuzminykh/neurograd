"""The ``neuronium`` command line (also ``nrn``): the whole engine from a terminal.

    neuronium init                         # a .neuronium/ workspace here (config, memory, evals, skills)
    neuronium run "Summarise docs/ in 5 bullets"
    neuronium bad -m "cite the file each bullet comes from"      # feedback → the engine learns
    neuronium ingest docs/ && neuronium ask "Who owns the billing service?"
    neuronium skills                       # what it has learned
    neuronium watch                        # a run as a graph of operations, live, on a page of this computer
    neuronium serve                        # the HTTP API a UI talks to
    neuronium mcp serve                    # neuronium as an MCP server for other agents

The answer goes to stdout (pipe it); the live trace, prompts and hints go to stderr.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from ._version import __version__
from .checklist import render as render_check
from .cli_company import add_commands, first_code, heard_wish, in_channel, my_wishes, own_tokens
from .cli_watch import add_command as add_watch
from .records.schema import show
from .util import clip

# == presentation =============================================================================================

_GLYPHS = {"run": "▶", "ok": "✔", "fail": "✘", "dot": "·", "child": "↳", "back": "↲", "tool": "→", "star": "★",
           "warn": "!", "repair": "↻", "learn": "±", "ask": "?", "add": "+", "same": "="}
_ASCII = {"run": ">", "ok": "ok", "fail": "x", "dot": "-", "child": "+-", "back": "<-", "tool": "->", "star": "*",
          "warn": "!", "repair": "~", "learn": "+-", "ask": "?", "add": "+", "same": "="}


class Style:
    """Colours and glyphs for stderr, only where the terminal can show them (NO_COLOR is honoured)."""

    def __init__(self, stream: Any = None, *, color: bool | None = None) -> None:
        stream = stream or sys.stderr
        tty = bool(getattr(stream, "isatty", lambda: False)())
        self.color = (tty and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb") \
            if color is None else color
        enc = (getattr(stream, "encoding", "") or "").lower()
        self.glyphs = _GLYPHS if "utf" in enc else _ASCII

    def g(self, name: str) -> str:
        return self.glyphs.get(name, name)

    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def dim(self, text: str) -> str:
        return self._c("2", text)

    def bold(self, text: str) -> str:
        return self._c("1", text)

    def green(self, text: str) -> str:
        return self._c("32", text)

    def red(self, text: str) -> str:
        return self._c("31", text)

    def yellow(self, text: str) -> str:
        return self._c("33", text)

    def cyan(self, text: str) -> str:
        return self._c("36", text)

    def magenta(self, text: str) -> str:
        return self._c("35", text)


def _settings(config: Any) -> str:
    """Harness settings for people: the overrides, or "defaults" when there are none."""
    return json.dumps(config, ensure_ascii=False) if config else "defaults"


def _one_line(value: Any, limit: int = 120) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return clip(" ".join(str(text).split()), limit)


# what became of the calls of the turn a run of the tool loop stopped in (``loop.resumed``)
LAST_CALLS = {"restored": "had ended", "sub_runs": "gone on with", "again": "made again", "confirmed": "done, a person said",
              "unknown": "with an unknown outcome", "not_started": "never begun"}


class Printer:
    """A live, indented tree of what a run is doing (an event listener; thread-safe)."""

    QUIET_TYPES = {"llm.call", "llm.result", "op.start", "op.iterate", "tool.result", "rag.round", "graph.start",
                   "graph.end", "counted", "child.start", "loop.compacted"}

    def __init__(self, stream: Any = None, *, verbose: int = 0, style: Style | None = None) -> None:
        self.stream = stream or sys.stderr
        self.verbose = verbose
        self.style = style or Style(self.stream)
        self.indent: dict[str, int] = {}
        self.lock = threading.Lock()

    def write(self, line: str, level: int = 0) -> None:
        with self.lock:
            self.stream.write("  " * level + line + "\n")
            self.stream.flush()

    def __call__(self, ev: dict[str, Any]) -> None:
        try:
            self.show(ev)
        except Exception:  # the trace is a convenience: never let it break a run
            pass

    def show(self, ev: dict[str, Any]) -> None:
        t, d, rid, node = ev["type"], ev.get("data") or {}, ev.get("run_id"), ev.get("node")
        s, g = self.style, self.style.g
        if t in ("run.start", "run.resumed"):  # (a run that goes on is not begun again: its first event was long ago)
            parent = d.get("parent")
            level = self.indent.get(parent, -1) + 1 if parent else 0
            self.indent[rid] = level
            if parent:
                what = d.get("skill") or d.get("kind")
                self.write(s.cyan(f"{g('child')} {what}: ") + _one_line(d.get("task"), 100) + s.dim(f"  [{rid}]"),
                           level)
            elif d.get("kind") in ("agent", "eval", "think", "ask", "records", "process"):
                self.write(s.bold(f"{g('run')} {_one_line(d.get('task'), 110)}") + s.dim(f"  [{rid}]"), level)
            if t == "run.resumed" and d.get("kept") in ("", "request"):
                self.write(s.dim(f"{g('dot')} it had done nothing that was kept: from the beginning"), level + 1)
            return
        level = self.indent.get(rid, 0) + 1
        if t in self.QUIET_TYPES and self.verbose < 1:
            return
        at = f"{node} " if node else ""
        if t == "context":
            parts = []
            if d.get("playbook"):
                parts.append(f"{len(d['playbook'])} lesson(s)")
            if d.get("cases"):
                parts.append(f"{len(d['cases'])} similar case(s)")
            if d.get("skills"):
                parts.append("skills " + ", ".join(f"{n} {sc:.2f}" for n, sc in d["skills"][:3]))
            if d.get("memory"):
                parts.append("memory")
            if parts:
                self.write(s.dim(f"{g('dot')} context: " + "; ".join(parts)), level)
        elif t == "solve.mode":
            self.write(s.dim(f"{g('dot')} mode {d.get('mode')}"), level)
        elif t == "fast.answered":
            self.write(s.dim(f"{g('dot')} answered in one call"), level)
        elif t == "fast.escalated":
            why = {"needs_plan": "it needs a plan", "failed_check": "the answer failed its check",
                   "empty": "no answer came"}.get(str(d.get("reason")), str(d.get("reason")))
            self.write(s.dim(f"{g('dot')} handed to the planner: {why}"), level)
        elif t == "skill.selected":
            self.write(s.magenta(f"{g('dot')} skill {d.get('skill')} v{d.get('version')} ({d.get('status')})"), level)
        elif t == "skill.skipped":
            self.write(s.dim(f"{g('dot')} skill {d.get('skill')} fits but needs {', '.join(d.get('missing') or [])}"),
                       level)
        elif t == "skill.fallback":
            self.write(s.yellow(f"{g('warn')} skill {d.get('skill')} failed, planning anew: {_one_line(d.get('error'))}"),
                       level)
        elif t == "plan":
            self.write(s.dim(f"{g('dot')} plan ({d.get('source')}): {d.get('ops')} op(s)"), level)
            graph = d.get("graph")
            if graph and (self.verbose or int(d.get("ops") or 0) <= 12):
                from .skills.ir import SkillGraph
                try:
                    for line in SkillGraph.from_dict(graph).summary().splitlines():
                        self.write(s.dim("  " + clip(line, 140)), level)
                except Exception:
                    pass
        elif t == "plan.invalid":
            where = f"part {d['part']} of the plan" if d.get("part") else "plan"
            then = {"loop": " — the tool loop takes the task", "one step": " — running the task as one step"}.get(
                str(d.get("fallback") or ""), "")
            self.write(s.yellow(f"{g('warn')} {where} invalid: {_one_line(d.get('problems'))}{then}"), level)
        elif t == "plan.extended":
            if d.get("ops"):
                left = f" · left: {_one_line(d.get('remaining'), 80)}" if d.get("more") else " · last part"
                self.write(s.dim(f"{g('dot')} plan part {d.get('part')}: +{len(d.get('ops') or [])} op(s){left}"),
                           level)
            else:
                self.write(s.dim(f"{g('dot')} plan complete after part {int(d.get('part') or 1) - 1}"), level)
        elif t == "plan.revised":
            names = [_one_line(o.get("name") or o.get("id"), 40) for o in d.get("steps") or [] if isinstance(o, dict)]
            gone = f"−{len(d.get('dropped') or [])} " if d.get("dropped") else ""
            self.write(s.yellow(f"{g('repair')} plan rebuilt after your words: {gone}+{len(names)}")
                       + s.dim(f" {', '.join(names)}" if names else ""), level)
        elif t in ("plan.sent_back", "loop.sent_back"):
            self.write(s.yellow(f"{g('repair')} the check sends the work back ({d.get('n')} of {d.get('of')}): "
                                f"{_one_line('; '.join(map(str, d.get('issues') or [])), 110)}"), level)
        elif t == "loop.steps":
            self.steps(d, level)
        elif t == "graph.resumed":
            begun = f" · under way when it stopped: {', '.join(map(str, d['begun']))}" if d.get("begun") else ""
            self.write(s.dim(f"{g('dot')} going on: {d.get('done')} of {d.get('ops')} op(s) were done{begun}"), level)
        elif t == "loop.resumed":
            said = [f"{d[k]} {what}" for k, what in LAST_CALLS.items() if d.get(k)]
            self.write(s.dim(f"{g('dot')} going on from {d.get('messages')} message(s)"
                             + (f" · of its last calls {', '.join(said)}" if said else "")), level)
        elif t == "op.unfinished":
            tool = d.get("tool")
            self.write({
                "done": s.green(f"{g('ok')} {at}") + s.dim(f"{tool} was done before the stop: a person said so"),
                "again": s.yellow(f"{g('repair')} {at}{tool} had not been done: it is done now"),
                "stop": s.red(f"{g('fail')} {at}a person stopped here: {tool} is left as it was"),
                "answered": s.dim(f"{g('dot')} {at}the answer was not clear: asking again")}.get(
                    str(d.get("said")), s.yellow(f"{g('warn')} {at}nobody said whether {tool} was done: it is not done "
                                                 f"again")), level)
        elif t == "person.heard":
            self.write(s.cyan(f"{g('add')} you: {_one_line(d.get('text'), 110)}"), level)
        elif t == "plan.extend_failed":
            self.write(s.red(f"{g('fail')} part {d.get('part')} of the plan not planned: "
                             f"{_one_line(d.get('error'), 120)}"), level)
        elif t == "plan.unfinished":
            n = int(d.get("parts") or 1)
            left = f": still to do: {_one_line(d.get('remaining'), 100)}" if d.get("remaining") else ""
            self.write(s.red(f"{g('fail')} plan not finished after {n} part{'s' if n != 1 else ''}{left}"), level)
        elif t == "loop.turn_limit":
            from .agent.loop import WHY

            n = int(d.get("turns") or 0)
            self.write(s.yellow(f"{g('warn')} tool loop stopped after {n} turn{'s' if n != 1 else ''}: "
                                f"{WHY.get(str(d.get('reason')), 'it reached a limit')} — answering from what it "
                                f"has"), level)
        elif t == "output.retried":
            self.write(s.yellow(f"{g('repair')} {d.get('purpose')}: cut off at {d.get('max_tokens')} tokens, "
                                f"asking again with {d.get('retry')}"), level)
        elif t == "output.empty":
            self.write(s.yellow(f"{g('repair')} {d.get('purpose')}: an empty object came back, asking again without "
                                f"JSON mode"), level)
        elif t == "output.reformed":
            self.write(s.yellow(f"{g('repair')} {at}not in the form asked for, asking again: "
                                f"{_one_line('; '.join(d.get('faults') or []), 120)}"), level)
        elif t == "output.continued":
            self.write(s.dim(f"{g('repair')} {d.get('purpose')}: continued {d.get('continues')}× past the "
                             f"output limit"), level)
        elif t == "output.truncated":
            self.write(s.red(f"{g('warn')} {d.get('purpose')}: the answer stopped at the output limit"), level)
        elif t == "input.clipped":
            self.write(s.yellow(f"{g('warn')} {at}input shortened to {d.get('limit')} chars: "
                                f"{_one_line(d.get('refs'), 90)}"), level)
        elif t == "op.start":
            self.write(s.dim(f"{g('dot')} {at}{d.get('kind')} {_one_line(d.get('name'), 80)}"), level)
        elif t == "op.end":
            if d.get("status") == "done":
                preview = f": {_one_line(d.get('preview'), 90)}" if d.get("preview") else ""
                self.write(s.green(f"{g('ok')} {at}") + s.dim(f"{d.get('kind')} {d.get('seconds', 0)}s{preview}"), level)
                if d.get("note"):  # what of it was left out, or went wrong
                    self.write(s.yellow(f"{g('warn')} {at}{_one_line(d['note'], 160)}"), level)
            else:
                self.write(s.red(f"{g('fail')} {at}{d.get('kind')}: {_one_line(d.get('error'))}"), level)
        elif t in ("op.retry", "op.iterate"):
            self.write(s.dim(f"{g('repair')} {at}{t.split('.')[1]} {_one_line(d)}"), level)
        elif t == "op.fallback":
            self.write(s.yellow(f"{g('repair')} {at}fallback to {d.get('to')}: {_one_line(d.get('error'), 80)}"), level)
        elif t == "repair":
            self.write(s.yellow(f"{g('repair')} {at}repair: {d.get('action')} {_one_line(d.get('reason') or '', 90)}"),
                       level)
        elif t == "repair.failed":
            self.write(s.red(f"{g('fail')} {at}repair failed: {_one_line(d)}"), level)
        elif t == "tool.call":
            self.write(s.cyan(f"{g('tool')} {d.get('tool')}") + s.dim(f" {_one_line(d.get('args'), 100)}"), level)
        elif t == "tool.result":
            mark = g("ok") if d.get("ok") else g("fail")
            self.write(s.dim(f"  {mark} {_one_line(d.get('preview') or d.get('error') or '', 100)}"), level)
        elif t == "tool.denied":
            self.write(s.red(f"{g('fail')} {d.get('tool')} not allowed ({d.get('risk')})"), level)
        elif t == "tool.error":
            self.write(s.red(f"{g('fail')} {d.get('tool')}: {_one_line(d.get('error') or '', 100)}"), level)
        elif t == "tool.dry_run":
            self.write(s.dim(f"{g('tool')} {d.get('tool')} not called (a shadow run never acts)"), level)
        elif t == "integrity.suspect":
            what = "; ".join(str(f.get("kind") or f.get("pattern", "")) for f in d.get("findings") or [])
            self.write(s.yellow(f"{g('warn')} {d.get('source')} addresses the agent ({what}): nothing is learned "
                                f"from this run by itself"), level)
        elif t == "agent.inline":
            self.write(s.dim(f"{g('dot')} {at}reasoning inline ({d.get('reason')})"), level)
        elif t == "thought.done":
            self.write(s.dim(f"{g('dot')} {at}reasoning graph {d.get('strategy')}: {d.get('thoughts')} thought(s)"),
                       level)
        elif t == "verify":
            if d.get("passed") is None:
                self.write(s.yellow(f"{g('warn')} verify: {d.get('error')}"), level)
            else:
                mark = s.green(g("ok")) if d.get("passed") else s.red(g("fail"))
                extra = f" — {_one_line(d.get('issues'), 100)}" if d.get("issues") and not d.get("passed") else ""
                self.write(f"{mark} verify {d.get('score', 0):.2f}{' (refined)' if d.get('refined') else ''}{extra}",
                           level)
        elif t == "skill.created":
            self.write(s.magenta(f"{g('star')} learned skill {d.get('skill')} (provisional, {d.get('ops')} ops)"), level)
        elif t == "skill.refined":
            self.write(s.magenta(f"{g('star')} skill {d.get('skill')} v{d.get('version')}: a new method replaces the "
                                 f"one that failed (provisional, {d.get('ops')} ops)"), level)
        elif t in ("skill.confirmed", "skill.retired"):
            self.write(s.magenta(f"{g('star')} skill {d.get('skill')} {t.split('.')[1]}"), level)
        elif t == "skill.exists":
            self.write(s.dim(f"{g('dot')} a similar skill exists: {d.get('skill')}"), level)
        elif t == "budget.exceeded":
            self.write(s.red(f"{g('warn')} budget exceeded: {d.get('error')}"), level)
        elif t == "run.crash":
            self.write(s.red(f"{g('warn')} crash: {d.get('error')}"), level)
        elif t == "rag.round":
            self.write(s.dim(f"{g('dot')} retrieval round {d.get('round')}: {_one_line(d.get('queries'), 90)} "
                             f"(+{d.get('new')})"), level)
        elif t == "rag.answer":
            self.write(s.dim(f"{g('dot')} answer from {d.get('evidence')} passage(s), grounded "
                             f"{float(d.get('grounded') or 0):.2f} ({d.get('mode')})"), level)
        elif t == "ingest.file":
            mark = g("same") if d.get("unchanged") else g("add")
            self.write(s.dim(f"{mark} {d.get('source')}" + ("" if d.get("unchanged") else f": {d.get('chunks')} chunk(s)")),
                       level)
        elif t == "ways.proposed":
            if not d.get("ways"):
                self.write(s.dim(f"{g('dot')} nothing in the run's record calls for another way"), level)
        elif t == "ways.try":
            sets = ", ".join(f"{k}={v}" for k, v in (d.get("settings") or {}).items())
            self.write(s.cyan(f"{g('dot')} another way ({d.get('id')}): {_one_line(d.get('change'), 110)}")
                       + s.dim(f" {sets}" if sets else ""), level)
        elif t == "ways.composed":
            said = "; ".join(f"{k}: {v}" for k, v in (d.get("verdicts") or {}).items())
            self.write(s.dim(f"{g('dot')} compared: {said or 'nobody could'} → {d.get('decision')}"), level)
        elif t == "ways.chosen":
            how = f"chosen blind among {d.get('of')}" if d.get("blind") else "the answers could not be compared"
            self.write(s.dim(f"{g('dot')} answer: {d.get('id')} ({how})"), level)
        elif t == "learn.lesson_dropped":
            self.write(s.dim(f"{g('dot')} lesson dropped ({d.get('reason')}): {_one_line(d.get('text'), 90)}"), level)
        elif t == "learn.kept":
            self.write(s.dim(f"{g('dot')} {d.get('target')} stays as it is: {_one_line(d.get('reason'), 100)}"), level)
        elif t == "learn.diagnosis":
            why = _one_line(d.get("argument"), 100)
            self.write(s.dim(f"{g('dot')} diagnosis: step {d.get('step')}" + (f" — {why}" if why else "")), level)
        elif t == "learn.backward_skipped":
            self.write(s.dim(f"{g('dot')} no diagnosis: {d.get('reason')}"), level)
        elif t == "learn.gradients":
            self.write(s.dim(f"{g('dot')} {d.get('ops', 0)} textual gradient(s)"), level)
        elif t == "learn.proposal":
            self.write(s.magenta(f"{g('learn')} {d.get('kind')} {d.get('target')}: {d.get('status')}")
                       + s.dim(f" — {_one_line(d.get('reason'), 90)}"), level)
        elif t in ("loop.stuck", "loop.turn_limit"):
            self.write(s.yellow(f"{g('warn')} {t.split('.')[1].replace('_', ' ')}"), level)
        elif t == "run.end":
            if self.indent.get(rid, 0) > 0 or self.verbose:
                mark = s.green(g("back")) if d.get("status") == "ok" else s.red(g("back"))
                self.write(f"{mark} {s.dim(str(d.get('status')))}", self.indent.get(rid, 0))
        elif t == "llm.call":
            self.write(s.dim(f"{g('dot')} {at}llm {d.get('purpose')} ({d.get('model', '')})"), level)
        elif t == "llm.result":
            self.write(s.dim(f"  {g('back')} {d.get('tokens', '')} tok {_one_line(d.get('text') or '', 80)}"), level)
        elif self.verbose >= 2:
            self.write(s.dim(f"{g('dot')} {at}{t} {_one_line(d, 140)}"), level)

    def steps(self, d: dict[str, Any], level: int) -> None:
        """The list of steps the tool loop works by: the one it is at and, when the list is new or changed, those ahead."""
        s, g = self.style, self.style.g
        items = {i.get("id"): i for i in d.get("steps") or [] if isinstance(i, dict)}
        ahead = [_one_line(i.get("what"), 40) for i in items.values() if i.get("state") == "next"]
        if d.get("add") or d.get("drop"):
            came = [f"{sign} {_one_line((items.get(i) or {}).get('what'), 40)}"
                    for sign, ids in (("+", d.get("add") or []), ("−", d.get("drop") or [])) for i in ids]
            self.write(s.yellow(f"{g('repair')} steps changed: {', '.join(came)}")
                       + s.dim(f" — {_one_line(d['why'], 90)}" if d.get("why") else ""), level)
        if d.get("over"):
            left = [_one_line(i.get("what"), 40) for i in items.values() if i.get("state") in ("now", "next")]
            self.write(s.dim(f"{g('dot')} steps not marked done: {', '.join(left)}"), level)
            return
        now = next((i for i in items.values() if i.get("state") == "now"), None)
        if now is not None:
            new = d.get("add") or d.get("drop") or not any(i.get("state") != "next" for i in items.values() if i is not now)
            self.write(s.bold(f"{g('dot')} step {d.get('n')} of {d.get('of')}: {_one_line(now.get('what'), 90)}")
                       + s.dim(f"  then: {', '.join(ahead)}" if new and ahead else ""), level)


class Prompter:
    """Answers the engine's approval requests and questions at the terminal (one prompt at a time)."""

    def __init__(self, *, yes: bool = False, interactive: bool | None = None, style: Style | None = None,
                 reader: Callable[[], str] | None = None, stream: Any = None) -> None:
        self.yes = yes
        self.interactive = sys.stdin.isatty() if interactive is None else interactive
        self.style = style or Style()
        self.read = reader or (lambda: sys.stdin.readline())
        self.stream = stream or sys.stderr
        self.lock = threading.Lock()
        # with no terminal nobody answers a question, so the loop does not offer to ask one (ask_person)
        self.answers_questions = self.interactive

    def __call__(self, req: dict[str, Any]) -> Any:
        kind = req.get("kind")
        if kind == "tool":
            if self.yes:
                return True
            if not self.interactive:
                return False
            with self.lock:
                args = json.dumps(req.get("args") or {}, ensure_ascii=False, default=str)
                self.stream.write(self.style.yellow(f"\n{self.style.g('ask')} allow {req.get('tool')} "
                                                    f"({req.get('risk')})") + f" {clip(args, 600)}\n"
                                  "  [y]es / [n]o / [a]lways for this tool: ")
                self.stream.flush()
                answer = self.read().strip().lower()
            return "always" if answer in ("a", "always") else answer in ("y", "yes")
        if kind == "question":
            if not self.interactive:
                return None
            with self.lock:
                self.stream.write(self.style.yellow(f"\n{self.style.g('ask')} {req.get('prompt')}\n> "))
                self.stream.flush()
                answer = self.read().strip()
            return answer or None
        return None


# == helpers =================================================================================================

def _out(text: Any = "") -> None:
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()


def _err(text: Any = "") -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def _json(value: Any) -> None:
    _out(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _parse_value(text: str) -> Any:
    """A config/input value: JSON when it parses (numbers, booleans, lists, objects), else the string."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text


def _pairs(items: Sequence[str] | None, what: str = "input") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"neuronium: {what} {item!r} is not key=value")
        key, value = item.split("=", 1)
        if value.startswith("@"):
            value = Path(value[1:]).read_text(encoding="utf-8")
            out[key.strip()] = value
        else:
            out[key.strip()] = _parse_value(value)
    return out


def _task_text(words: Sequence[str]) -> str:
    text = " ".join(words).strip()
    if text in ("", "-") and not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    if not text:
        raise SystemExit("neuronium: give a task (as words, or on stdin)")
    return text


def _ago(ts: str | None) -> str:
    return (ts or "")[:19].replace("T", " ")


def _tree_usage(engine: Any, run_id: str) -> dict[str, Any]:
    row = engine.store.one("SELECT SUM(tokens) AS tokens, SUM(calls) AS calls, COUNT(*) AS runs FROM runs "
                           "WHERE root_id=?", [run_id]) or {}
    return {"tokens": int(row.get("tokens") or 0), "calls": int(row.get("calls") or 0), "runs": int(row.get("runs") or 0)}


class App:
    """Builds the engine once per command with the CLI's listeners and approval prompt."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.style = Style()
        self.engine: Any = None

    def open(self, *, trace: bool = True) -> Any:
        from .engine import Engine
        from .workspace import Workspace

        a = self.args
        listeners = ()
        if trace and not a.quiet and not getattr(a, "json", False):
            listeners = (Printer(verbose=a.verbose, style=self.style),)
        workspace = Workspace.find(None, a.workspace)
        prompter = Prompter(yes=getattr(a, "yes", False), style=self.style)
        self.engine = Engine(workspace=workspace, approve=prompter, listeners=listeners)
        return self.engine

    def offline_hint(self) -> None:
        e = self.engine
        if e is not None and e.router.offline and not self.args.quiet:
            _err(self.style.dim("(offline mode: deterministic placeholder model — configure one with "
                                "`neuronium config set model.provider openai` and `model.name`, see `neuronium doctor`)"))

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()


# == commands =================================================================================================

def cmd_init(app: App) -> int:
    from .workspace import Workspace

    ws = Workspace.init(app.args.path)
    _out(f"workspace: {ws.home}")
    _out(f"config:    {ws.home / 'config.json'}")
    _out("next: set a model (offline by default), e.g.")
    _out("  neuronium config set model.provider openai && neuronium config set model.name <model>")
    _out("  export OPENAI_API_KEY=...   # keys stay in the environment, never in the config")
    _out("then: neuronium run \"your task\"")
    return 0


def _summary_line(app: App, result: Any, started: float) -> str:
    s, g = app.style, app.style.g
    usage = _tree_usage(app.engine, result.run_id)
    parts = [f"run {result.run_id}"]
    if result.score is not None:
        parts.append(f"score {result.score:.2f}")
    if result.skill:
        parts.append(f"skill {result.skill}")
    if result.mode:
        parts.append(f"mode {result.mode}")
    parts.append(f"{usage['calls']} model call(s)")
    if usage["tokens"]:
        parts.append(f"{usage['tokens']} tokens")
    if usage["runs"] > 1:
        parts.append(f"{usage['runs'] - 1} sub-run(s)")
    parts.append(f"{time.time() - started:.1f}s")
    if result.ok and not result.passed:  # finished, but its check scored it below the bar: the engine files a failure
        head = s.yellow(f"{g('warn')} done, the check did not pass")
    else:
        head = s.green(f"{g('ok')} ok") if result.ok else s.red(f"{g('fail')} {result.status}")
    return f"{head} {s.dim(' · '.join(parts))}"


def _checklist_args(a: argparse.Namespace) -> list[str] | None:
    """--must / --want flags as checklist items (None when there are none)."""
    items = [f"must: {m}" for m in getattr(a, "must", None) or []] + \
            [f"want: {w}" for w in getattr(a, "want", None) or []]
    return items or None


def _changes_line(app: App, changes: dict[str, Any] | None) -> str:
    """'changed: a.txt (new) · b.txt (+2 −1) · c.txt (deleted)' for what the run changed in the folder; '' when it
    changed nothing."""
    files = (changes or {}).get("files") or []
    if not files:
        return ""
    shown = []
    for f in files[:6]:
        if f["change"] != "modified":
            shown.append(f"{f['path']} ({'new' if f['change'] == 'added' else 'deleted'})")
        else:
            lines = f" (+{f['added']} −{f['removed']})" if "added" in f else ""
            shown.append(f"{f['path']}{lines}")
    more = len(files) - len(shown) + int((changes or {}).get("more") or 0)
    return "  " + app.style.dim("changed: " + " · ".join(shown) + (f" · {more} more" if more else ""))


def _checklist_line(app: App, verdict: dict[str, Any]) -> str:
    """'checklist: 6 of 8 · musts 3/3 · wants 3/5 · …' coloured by its status."""
    s = app.style
    status = verdict.get("status")
    paint = s.green if status == "passed" else s.red if status == "failed" else s.yellow
    parts = [f"{verdict['passed']} of {verdict['of']}", f"musts {verdict['musts']['passed']}/{verdict['musts']['of']}"]
    if verdict["wants"]["of"]:
        parts.append(f"wants {verdict['wants']['passed']}/{verdict['wants']['of']}")
    if verdict.get("failed"):
        parts.append("failed: " + ", ".join(verdict["failed"]))
    if verdict.get("unknown"):
        parts.append("undecided: " + ", ".join(verdict["unknown"]))
    if verdict.get("coverage") is not None and verdict["coverage"] < 1:
        parts.append(f"coverage {verdict['coverage'] * 100:.0f}%")
    return "  " + paint(f"checklist {status}") + s.dim(" · " + " · ".join(parts))


def _print_check(app: App, summary: dict[str, Any] | None, line: str = "") -> None:
    """Each item with its verdict, then the headline."""
    if not summary:
        _err(app.style.dim("  no checklist"))
        return
    s, g = app.style, app.style.g
    marks = {"yes": s.green(g("ok")), "no": s.red(g("fail")), "unknown": s.yellow("?")}
    for v in summary["items"]:
        kind = "must" if v["must"] else "want"
        note = s.dim(f"  ({clip(v['note'], 80)})") if v.get("note") else ""
        _out(f"  {marks[v['verdict']]} {v['id']:<4} {kind}  {v['text']}" + s.dim(f"  [{v.get('by') or 'judge'}]") + note)
    _err(f"  {line or summary.get('status')}")


def _harness_overrides(a: argparse.Namespace) -> dict[str, Any] | None:
    h: dict[str, Any] = {}
    if getattr(a, "strategy", None):
        h["strategy"] = a.strategy
    if getattr(a, "depth", None) is not None:
        h["max_depth"] = a.depth
    if getattr(a, "no_verify", False):
        h["verify"] = False
    for key, value in _pairs(getattr(a, "set", None), "setting").items():
        h[key] = value
    return h or None


def cmd_run(app: App) -> int:
    a = app.args
    task = _task_text(a.task)
    e = app.open()
    app.offline_hint()
    started = time.time()
    harness = {**(_harness_overrides(a) or {}), **my_wishes(app)}
    result = e.run(task, skill=a.skill, inputs=_pairs(a.input), harness=harness or None, mode=a.engine,
                   context=Path(a.context).read_text(encoding="utf-8") if a.context else None,
                   checklist=_checklist_args(a))
    _report(app, result, started)
    if a.rate and sys.stdin.isatty() and not a.json:
        _rate_interactively(app, result.run_id)
    return 0 if result.ok else 1


def cmd_resume(app: App) -> int:
    """Goes on with a run that stopped (NG-504, NG-1501): its process died, it failed or was cancelled. What it had done
    is not done again."""
    from .transcript import ResumeRefused

    a = app.args
    e = app.open()
    app.offline_hint()
    started = time.time()
    found = e.recover(auto=False)  # a run whose process died is "interrupted" first
    if found["interrupted"] and not a.quiet and not a.json:
        _err(app.style.dim(f"  interrupted when their process died: {', '.join(found['interrupted'])}"))
    try:
        result = e.resume(a.run)
    except LookupError:
        _err(f"no run {a.run!r}")
        return 1
    except ResumeRefused as exc:
        _err(f"neuronium: {exc}")
        return 1
    _report(app, result, started)
    return 0 if result.ok else 1


def _report(app: App, result: Any, started: float) -> None:
    """A run's answer on stdout and what came of it on stderr (or the whole result as JSON)."""
    a, e = app.args, app.engine
    if a.json:
        _json({**result.to_dict(), "usage": _tree_usage(e, result.run_id)})
    else:
        if result.output is not None:
            _out(result.text())
        if not a.quiet:
            _err(_summary_line(app, result, started))
            if result.error:
                _err(app.style.red(f"  {result.error}"))
            if result.ok and not result.passed and result.issues and not result.checklist:
                _err(app.style.yellow(f"  {'; '.join(_one_line(i) for i in result.issues[:3])}"))
            if result.checklist:
                _err(_checklist_line(app, result.checklist))
            if _changes_line(app, result.changes):
                _err(_changes_line(app, result.changes))
            for note in result.notes:
                _err(app.style.yellow(f"  {app.style.g('warn')} {note}"))
            if result.created_skill:
                _err(app.style.magenta(f"  {app.style.g('star')} learned skill {result.created_skill} "
                                       f"(provisional until it succeeds again)"))
            perfect = bool(result.checklist) and result.checklist["status"] == "passed" and \
                (result.checklist["score"] or 0) >= 1
            if result.ok and result.checklist and not perfect:
                _err(app.style.dim("  `neuronium redo -m \"what to change\"` · `neuronium auto` (until the target) "
                                   "· `neuronium accept`"))
            elif result.ok:
                _err(app.style.dim("  rate it: `neuronium good` or `neuronium bad -m \"what was wrong\" "
                                   "[--fix \"the right answer\"]` · see how it went: `neuronium watch last`"))


def _rate_interactively(app: App, run_id: str) -> None:
    _err("rate this answer: [g]ood / [b]ad / [enter] skip")
    answer = sys.stdin.readline().strip().lower()
    if answer not in ("g", "good", "+", "b", "bad", "-"):
        return
    good = answer in ("g", "good", "+")
    comment = ""
    if not good:
        _err("what was wrong? (enter to skip)")
        comment = sys.stdin.readline().strip()
    report = app.engine.feedback(run_id, "+" if good else "-", comment=comment)
    _print_learn(app, report.get("learn"))


def cmd_chat(app: App) -> int:
    a = app.args
    e = app.open()
    app.offline_hint()
    s = app.style
    _err(s.dim("chat with the engine — a line is a task; /help for commands, /exit to leave"))
    history: list[tuple[str, str]] = []
    last: str | None = None
    while True:
        try:
            sys.stderr.write(s.bold("neuronium> "))
            sys.stderr.flush()
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            _err()
            break
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, rest = line[1:].partition(" ")
            rest = rest.strip()
            if cmd in ("exit", "quit", "q"):
                break
            if cmd == "help":
                _err("/good [comment]  /bad [what was wrong]  /fix <the right answer>  /learn  /skills  /runs\n"
                     "/redo [what to change]  /auto [target]  /accept  /check (the last answer's checklist)\n"
                     "/ways (the task done again in other ways, the best answer kept: up to three more runs)\n"
                     "/ask <question> (answer from memory)  /think <problem>  /remember <fact>  /clear  /exit")
            elif cmd in ("good", "bad", "fix"):
                if not last:
                    _err("nothing to rate yet")
                    continue
                if cmd == "fix":
                    report = e.feedback(last, "-", comment="a person gave the right answer", correction=rest)
                else:
                    report = e.feedback(last, "+" if cmd == "good" else "-", comment=rest)
                _print_learn(app, report.get("learn"))
            elif cmd in ("redo", "auto", "accept", "check"):
                if not last:
                    _err("no answer yet")
                    continue
                try:
                    if cmd == "accept":
                        report = e.accept(last, reason=rest)
                        _err(f"accepted (journal {report['journal']})")
                        _print_learn(app, report.get("learn"))
                    elif cmd == "check":
                        got = e.checker.of_run(last)
                        _print_check(app, got["summary"] if got else None,
                                     render_check(got["summary"]) if got else "")
                    else:
                        target = None
                        if cmd == "auto" and rest:
                            target = float(rest.rstrip("%")) / (100 if rest.endswith("%") or float(rest.rstrip("%")) > 1
                                                                else 1)
                        report = e.improve(last, mode=cmd, note=rest if cmd == "redo" else "", target=target)
                        _out(report["output"])
                        _err(s.dim(f"{cmd}: {report['stop']} · {len(report['attempts']) - 1} attempt(s)"
                                   + (f" · {report['line']}" if report.get("line") else "")))
                        if history and report["changed"]:
                            history[-1] = (history[-1][0], report["output"])
                except (KeyError, ValueError) as exc:
                    _err(s.red(str(exc).strip("'\"")))
            elif cmd == "ways":
                from .learn.ways import WaysRefused

                if not last:
                    _err("no answer yet")
                    continue
                earlier = "\n\n".join(f"User: {q}\nAssistant: {clip(ans, 1500)}" for q, ans in history[:-1][-3:])
                try:
                    result = e.ways.run(last, context=earlier or None)
                except WaysRefused as exc:
                    _err(s.red(str(exc)))
                    continue
                _out(result.text() if result.ok else f"failed: {result.error}")
                _print_ways(app, e.ways.report(result.run_id))
                if result.ok:
                    last = result.run_id
                    if history:
                        history[-1] = (history[-1][0], result.text())
            elif cmd == "learn":
                _print_learn(app, e.learn())
            elif cmd == "skills":
                _print_skills(app, e.skills.list())
            elif cmd == "runs":
                _print_runs(e.runs.list(10))
            elif cmd == "ask":
                res = e.ask(rest)
                _out(res["answer"])
                _print_sources(res)
            elif cmd == "think":
                _out(e.think(rest, strategy=str(a.strategy or "got"))["answer"])
            elif cmd == "remember":
                _err(f"remembered as {e.remember(rest, source='user')}")
            elif cmd == "clear":
                history.clear()
                _err("conversation context cleared")
            else:
                _err(f"unknown command /{cmd}; /help lists them")
            continue
        if heard_wish(app, line):
            continue
        context = "\n\n".join(f"User: {q}\nAssistant: {clip(ans, 1500)}" for q, ans in history[-3:])
        started = time.time()
        result = e.run(line, context=context or None, mode=a.engine, harness=my_wishes(app) or None)
        _out(result.text() if result.output is not None else (result.error or ""))
        _err(_summary_line(app, result, started))
        if result.checklist:
            _err(_checklist_line(app, result.checklist))
        if _changes_line(app, result.changes):
            _err(_changes_line(app, result.changes))
        for note in result.notes:
            _err(app.style.yellow(f"  {app.style.g('warn')} {note}"))
        last = result.run_id
        history.append((line, result.text()))
    return 0


def cmd_think(app: App) -> int:
    a = app.args
    e = app.open()
    app.offline_hint()
    res = e.think(_task_text(a.problem), strategy=a.strategy, k=a.k)
    if a.json:
        _json(res)
        return 0
    _out(res["answer"])
    if a.show:
        from .reason.thoughts import ThoughtGraph

        g = ThoughtGraph(res["graph"]["strategy"], res["graph"]["problem"])
        g.nodes = res["graph"]["nodes"]
        _out("\n```mermaid\n" + g.mermaid() + "\n```")
    return 0


def cmd_ingest(app: App) -> int:
    a = app.args
    e = app.open()
    reports = []
    if a.text is not None:
        text = a.text if a.text != "-" else sys.stdin.read()
        reports.append(e.ingest(text=text, source=a.source or "text", title=a.title))
    for target in a.paths:
        reports.append(e.ingest(target))
    if not reports:
        raise SystemExit("neuronium: give files/folders to ingest, or --text")
    if a.json:
        _json(reports)
        return 0
    for r in reports:
        if "files" in r:
            _out(f"{r['files']} file(s), {r['chunks']} chunk(s), {r['entities']} entity link(s), "
                 f"{r['unchanged']} unchanged, {len(r['skipped'])} skipped")
            for skip in r["skipped"][:20]:
                _err(app.style.dim(f"  skipped {skip}"))
        else:
            _out("unchanged" if r.get("unchanged") else f"{r['chunks']} chunk(s), {r['entities']} entity link(s)")
    stats = e.graph.stats()
    _err(app.style.dim(f"memory: {stats['documents']} document(s), {stats['total_nodes']} node(s), "
                       f"{stats['total_edges']} edge(s)"))
    return 0


def _print_sources(res: dict[str, Any]) -> None:
    ev = res.get("evidence") or []
    if ev:
        _err("sources:")
        for item in ev:
            _err(f"  [{item['n']}] {item.get('source') or item.get('type')} — {clip(item.get('name') or '', 60)}")


def cmd_ask(app: App) -> int:
    a = app.args
    e = app.open()
    res = e.ask(_task_text(a.question), k=a.k, rounds=a.rounds)
    if a.json:
        _json(res)
        return 0
    _out(res["answer"])
    _print_sources(res)
    if not a.quiet and res.get("evidence"):
        _err(app.style.dim(f"grounded {float(res.get('grounded') or 0):.2f} · {res.get('mode')} · run {res['run_id']}"))
    return 0 if res.get("answer") else 1


def cmd_remember(app: App) -> int:
    e = app.open(trace=False)
    nid = e.remember(_task_text(app.args.text), source=app.args.source)
    _out(nid)
    return 0


def cmd_graph(app: App) -> int:
    a = app.args
    e = app.open(trace=False)
    what = a.what or "stats"
    if what == "stats":
        stats = e.graph.stats()
        if a.json:
            _json(stats)
        else:
            _out(f"documents: {stats['documents']}   nodes: {stats['total_nodes']}   edges: {stats['total_edges']}   "
                 f"vectors: {stats['vectors']}")
            _out("nodes by type: " + ", ".join(f"{k} {v}" for k, v in sorted(stats["nodes"].items())))
            _out("edges by type: " + ", ".join(f"{k} {v}" for k, v in sorted(stats["edges"].items())))
        return 0
    if what == "search":
        hits = e.search.hybrid(" ".join(a.args), k=a.limit or 8)
        if a.json:
            _json(hits)
        for h in [] if a.json else hits:
            _out(f"{h['score']:.3f} {h['type']:8} {clip(h['name'], 40):40} {clip(' '.join(h['text'].split()), 80)}")
        return 0
    if what == "show":
        name = " ".join(a.args)
        nodes = e.graph.node(name) and [e.graph.node(name)] or e.graph.find(name, limit=3)
        if not nodes:
            _err(f"nothing like {name!r} in the data graph")
            return 1
        out = []
        for n in nodes:
            nbs = e.graph.neighbors(n["id"], limit=a.limit or 30)
            out.append({"node": n, "neighbors": nbs})
            if not a.json:
                _out(f"{n['name']} ({n['type']}, {n['id']})" + (f" — {clip(n.get('text') or '', 200)}" if n.get("text") else ""))
                for nb in nbs:
                    arrow = "→" if nb["dir"] == "out" else "←"
                    _out(f"  {arrow} {nb['edge']} {nb['node']['name']} ({nb['node']['type']})")
        if a.json:
            _json(out)
        return 0
    if what == "export":
        types = [t for t in (a.types or "").split(",") if t]
        _out(e.graph.export(a.format, limit=a.limit or 500, types=types or None))
        return 0
    if what == "skills":
        _out(e.skills.mermaid())
        return 0
    raise SystemExit(f"neuronium: unknown graph command {what!r}")


def _print_skills(app: App, skills: list[Any]) -> None:
    if not skills:
        _out("no skills yet — they are learned from verified runs, or imported with `neuronium skills import`")
        return
    for sk in skills:
        st = sk.stats
        rel = sk.reliability()
        _out(f"{sk.name:28} v{sk.version:<3} {sk.status:11} runs {st.get('runs', 0):>3} ok {st.get('ok', 0):>3}  "
             f"rel {rel:.2f}  {clip(sk.description, 60)}")


def cmd_skills(app: App) -> int:
    a = app.args
    e = app.open(trace=a.what == "run")
    what = a.what or "list"
    lib = e.skills
    if what == "list":
        skills = lib.list(a.status, all_versions=a.all)
        if a.json:
            _json([s.to_dict() for s in skills])
        else:
            _print_skills(app, skills)
        return 0
    if what in ("graph", "map"):
        if a.json:
            _json({"edges": e.skill_rag.edges(), "mermaid": e.skill_rag.mermaid()})
        else:
            _out(e.skill_rag.mermaid())
        return 0
    if what == "search":
        query = " ".join(a.args) or (sys.stdin.read().strip() if not sys.stdin.isatty() else "")
        if not query:
            raise SystemExit("neuronium: skills search TASK")
        hits = e.skill_rag.search(query, k=a.k or 5, model=e.model_name())
        if a.json:
            _json([h.to_dict() for h in hits])
            return 0
        if not hits:
            _err("no skill fits")
            return 1
        threshold = float(e.workspace.config["harness"].get("skill_threshold", 0.55)) \
            if str(e.workspace.config["harness"].get("skill_threshold")).lower() != "auto" else None
        for h in hits:
            gate = ""
            if h.via == "seed" and threshold is not None:
                gate = app.style.green(" ✓ would run") if h.relevance >= threshold else app.style.dim(" · listed only")
            _out(f"{h.score:.3f}  {e.skill_rag.line(h)}{gate}")
            _err(app.style.dim(f"        {', '.join(h.why)} · relevance {h.relevance:.2f}"))
        return 0
    if what == "calibrate":
        report = e.skill_rag.calibrate(target=a.target if a.target is not None else 0.7, min_n=a.min_n or 8)
        if a.json:
            _json(report)
        else:
            _out(f"{report['points']} selection(s) with a known outcome · target {report['target']:.2f} "
                 f"(the Wilson lower bound, at least {report['min_n']} runs)")
            for row in report["curve"]:
                if row["n"]:
                    _out(f"  ≥ {row['threshold']:.2f}: {row['ok']}/{row['n']} ok · "
                         f"{row['lower']:.2f}…{row['upper']:.2f}")
            rec = report["recommended"]
            _out(f"recommended threshold: {rec:.2f}" if rec is not None else
                 "not enough evidence for a recommendation yet")
        if a.apply:
            if report["recommended"] is None:
                _err("nothing to apply")
                return 1
            e.skill_rag.apply_calibration(report["recommended"])
            _err("stored; it is used where harness.skill_threshold is \"auto\" "
                 "(`neuronium config set harness.skill_threshold auto`)")
        return 0
    if what == "import":
        paths: list[Path] = []
        for path in map(Path, a.args):
            if path.is_dir() and not (path / "SKILL.md").exists():  # a folder of skills, as `skills export` writes
                found = sorted(path.glob("*/SKILL.md"))
                if not found:
                    _err(f"no SKILL.md in {path} or in the folders directly under it")
                    return 1
                paths += found
            else:
                paths.append(path)
        for path in paths:
            sk = lib.import_md(path, status=a.status or "provisional")
            _out(f"imported {sk.name} v{sk.version} ({sk.status})")
        return 0
    if what == "add":
        if len(a.args) != 1 or not a.name:
            raise SystemExit("neuronium: skills add FILE --name NAME [--description TEXT]")
        laid = e.processes.read(_plan_file(a.args[0]))
        if laid.brought is not None:
            raise SystemExit(f"neuronium: a workflow of n8n becomes a process: neuronium process new {a.name} --from {a.args[0]}")
        if laid.problems:
            _err("the graph is not valid:\n  " + "\n  ".join(laid.problems))
            return 1
        sk = lib.add(a.name, laid.graph, description=a.description or a.name, status=a.status or "confirmed",
                     source="person")
        _out(f"added {sk.name} v{sk.version} ({sk.status})")
        return 0
    if not a.args:
        raise SystemExit(f"neuronium: skills {what} needs a skill name")
    name = a.args[0]
    if what == "show":
        sk = lib.get(name, a.version)
        if sk is None:
            _err(f"no skill {name!r}")
            return 1
        if a.json:
            _json({**sk.to_dict(), "versions": [v.version for v in lib.versions(name)]})
            return 0
        _out(f"{sk.name} v{sk.version} ({sk.status}) — {sk.description}")
        _out(f"versions: {', '.join(f'v{v.version}:{v.status}' for v in lib.versions(name))}")
        _out(f"stats: {json.dumps({k: v for k, v in sk.stats.items() if k != 'examples'}, ensure_ascii=False)}")
        if sk.doc:
            _out("\n" + sk.doc.strip())
        graph = sk.skill_graph()
        _out("\n" + (graph.mermaid() if a.mermaid else graph.summary()))
        return 0
    if what == "accept":  # the skill's acceptance checklist: what "done" means for its job
        items = _checklist_args(a)
        if not items:
            sk = lib.get(name)
            if sk is None:
                _err(f"no skill {name!r}")
                return 1
            for it in sk.stats.get("acceptance") or []:
                _out(f"  {'must' if it.get('must', True) else 'want'}  {it.get('text')}"
                     + (f"  {json.dumps(it['check'], ensure_ascii=False)}" if it.get("check") else ""))
            return 0
        sk = lib.set_acceptance(name, items)
        if sk is None:
            _err(f"no skill {name!r}")
            return 1
        _out(f"{sk.name}: {len(sk.stats['acceptance'])} acceptance item(s)")
        return 0
    if what == "io":
        try:  # inputs as --input KEY=TYPE or, as people also write them, after the name: `skills io NAME KEY=TYPE`
            given = _pairs(list(a.input or []) + list(a.args[1:]), "input")
            sk = lib.set_io(name, inputs=given or None, output=a.output, requires=a.requires)
        except ValueError as exc:
            _err(str(exc))
            return 1
        if sk is None:
            _err(f"no skill {name!r}")
            return 1
        _json({"io": sk.stats.get("io"), "needs": e.skill_rag.needs(sk.name)})
        return 0
    if what == "export":
        path = lib.export_md(name, a.dir or e.workspace.skills_dir)
        _out(str(path))
        return 0
    if what in ("promote", "retire", "confirm"):
        sk = e.set_skill_status(name, "retired" if what == "retire" else "confirmed", a.version)
        if sk is None:
            _err(f"no skill {name!r}")
            return 1
        _out(f"{sk.name} v{sk.version}: {sk.status}")
        return 0
    if what == "rollback":
        sk = e.rollback_skill(name)
        if sk is None:
            _err(f"{name!r} has no earlier version to go back to")
            return 1
        _out(f"{sk.name}: v{sk.version} is current again ({sk.status})")
        return 0
    if what == "delete":
        n = lib.delete(name)
        _out(f"deleted {n} version(s) of {name}")
        return 0 if n else 1
    if what == "run":
        task = " ".join(a.args[1:]) or (sys.stdin.read().strip() if not sys.stdin.isatty() else "")
        if not task and a.input and lib.get(name) is not None:  # the inputs are the work: the skill says what it is
            task = lib.get(name).description or name  # type: ignore[union-attr]
        if not task:
            raise SystemExit("neuronium: skills run NAME TASK")
        started = time.time()
        result = e.run(task, skill=name, inputs=_pairs(a.input))
        if a.json:
            _json(result.to_dict())
        else:
            _out(result.text())
            _err(_summary_line(app, result, started))
            if result.error:
                _err(app.style.red(f"  {result.error}"))
        return 0 if result.ok else 1
    raise SystemExit(f"neuronium: unknown skills command {what!r}")


def _plan_file(path: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"neuronium: {path}: {exc}") from None


def cmd_flow(app: App) -> int:
    """A static workflow: a graph file run as written (no planning), or a workflow of n8n, brought over first."""
    from .skills.flow import UNSAID
    a = app.args
    e = app.open(trace=a.what == "run")
    laid = e.processes.read(_plan_file(a.file))
    graph, problems, brought = laid.graph, laid.problems, laid.brought
    if a.what == "show":
        _out(graph.mermaid() if a.mermaid else graph.summary())
        if brought is not None and not a.mermaid:
            _out("\n" + brought.report(e.processes.connected()))
        if problems:
            _err("problems:\n  " + "\n  ".join(problems))
        return 1 if problems else 0
    if problems:
        _err("the graph is not valid:\n  " + "\n  ".join(problems))
        return 1
    if brought is not None and not a.quiet:
        _err(app.style.dim(f"brought over from n8n: {brought.line()} (what to do with them: neuronium flow show {a.file})"))
    task = " ".join(a.task)
    started = time.time()
    result = e.run(task or Path(a.file).stem, graph=graph, inputs={**_pairs(a.input), **({} if task else {UNSAID: True})})
    if a.json:
        _json(result.to_dict())
    else:
        if result.output is not None:
            _out(result.text())
        if not a.quiet:
            _err(_summary_line(app, result, started))
            if result.error:
                _err(app.style.red(f"  {result.error}"))
    return 0 if result.ok else 1


def _print_learn(app: App, report: dict[str, Any] | None) -> None:
    if not report:
        return
    s = app.style
    for line in report.get("updates") or []:
        _err(s.dim(f"  {s.g('dot')} {line}"))
    for p in report.get("proposals") or []:
        change = f" — {clip(str(p.get('change') or ''), 90)}" if p.get("change") else ""
        _err(s.magenta(f"  {s.g('learn')} {p['kind']} {p['target']}: {p['status']}") + s.dim(f" ({p['id']}){change}"))
    if report.get("error"):
        _err(s.red(f"  {report['error']}"))


def _feedback(app: App, run: str, rating: Any) -> int:
    a = app.args
    e = app.open(trace=a.verbose > 0)
    learn = False if a.no_learn else None
    report = e.feedback(run, rating, comment=a.message or "", correction=a.fix or "", node=a.node, learn=learn,
                        scope=getattr(a, "scope", None))
    if a.json:
        _json(report)
        return 0
    _out(f"feedback {report['feedback']['id']} on {report['feedback']['run_id']} (journal {report['journal']})")
    if report.get("learn") is None:
        _err(app.style.dim("  stored; learn from it with `neuronium learn`"))
    _print_learn(app, report.get("learn"))
    return 0


def cmd_redo(app: App) -> int:
    return _improve(app, "redo")


def cmd_auto(app: App) -> int:
    return _improve(app, "auto")


def _improve(app: App, mode: str) -> int:
    a = app.args
    e = app.open(trace=getattr(a, "verbose", 0) > 0)
    app.offline_hint()
    try:
        report = e.improve(a.run, mode=mode, note=a.message or "", target=a.target, max_iter=a.max_iter,
                           checklist=_checklist_args(a))
    except (KeyError, ValueError) as exc:
        _err(app.style.red(str(exc).strip("'\"")))
        return 1
    if a.json:
        _json(report)
        return 0
    _out(report["output"])
    s = app.style
    start = report.get("start")
    how = {"reached": s.green("target reached"), "regression": s.red("stopped: an attempt lost a must that passed"),
           "plateau": s.yellow("stopped: no further progress"), "budget": s.yellow("stopped: the budget ran out"),
           "offline": s.yellow("no model to redo it with"), "nothing to fix": s.dim("nothing to fix"),
           "max_iter": s.yellow("stopped after the last attempt"), "done": s.dim("one attempt made"),
           "not better": s.yellow("the new attempt was no better: the result is kept")}
    _err(f"{mode} {report['run_id']}: {how.get(report['stop'], report['stop'])} · "
         f"{len(report['attempts']) - 1} attempt(s) · {'result changed' if report['changed'] else 'result kept'}")
    if start and report.get("summary"):
        _err(s.dim(f"  before: {render_check(start)}"))
        _err(f"  after:  {report['line']}")
    _err(s.dim(f"  journal {report['journal']} · `neuronium accept {report['run_id']}` when it is right"))
    return 0


def cmd_ways(app: App) -> int:
    """`neuronium ways [RUN]`: the task of a finished run done again in other ways, and the best answer kept."""
    from .learn.ways import WaysRefused

    a = app.args
    e = app.open()
    app.offline_hint()
    started = time.time()
    try:
        result = e.ways.run(a.run)
    except WaysRefused as exc:
        _err(app.style.red(str(exc)))
        return 1
    if a.json:
        _json({**result.to_dict(), "ways": e.ways.report(result.run_id)})
        return 0 if result.ok else 1
    _out(result.text() if result.ok else f"failed: {result.error}")
    _print_ways(app, e.ways.report(result.run_id))
    _err(_summary_line(app, result, started))
    if result.ok:
        _err(app.style.dim(f"  `neuronium good {result.run_id}` when it is right: only then is anything learned from it"))
    return 0 if result.ok else 1


def _print_ways(app: App, done: dict[str, Any] | None) -> None:
    """What each way changed and did, and which answer was kept."""
    s = app.style
    for t in (done or {}).get("tries") or []:
        mark = s.green(s.g("ok")) if t["id"] == done["chosen"] else s.dim(s.g("dot"))  # type: ignore[index]
        why = t.get("out") or t.get("why") or ""
        _err(f"  {mark} {t['id']}: {t.get('change') or ''} — {t.get('verdict') or 'not compared'}"
             + s.dim(f" ({clip(why, 160)})" if why else "") + s.dim(f"  [{t['run']}]"))
    if done and not done.get("changed"):
        _err(s.yellow(f"  the first answer is kept: {done.get('why')}") if done.get("chosen") else
             s.red(f"  {done.get('why')}"))


def cmd_accept(app: App) -> int:
    a = app.args
    e = app.open()
    try:
        report = e.accept(a.run, reason=a.message or "", scope=a.scope)
    except KeyError as exc:
        _err(app.style.red(str(exc).strip("'\"")))
        return 1
    _out(f"accepted {report['feedback']['run_id']} (journal {report['journal']})")
    _print_learn(app, report.get("learn"))
    return 0


def cmd_checklist(app: App) -> int:
    a = app.args
    e = app.open()
    run = e.runs.resolve(a.run)
    if run is None:
        _err(app.style.red(f"no run {a.run!r}"))
        return 1
    items = _checklist_args(a)
    verdicts = {}
    for pair in a.mark or []:
        item, _, call = pair.partition("=")
        verdicts[item.strip()] = call.strip().lower()
    if items or verdicts or a.generate:
        try:
            report = e.check_run(run["id"], items, verdicts=verdicts or None, generate=a.generate)
        except ValueError as exc:
            _err(app.style.red(str(exc)))
            return 1
        if a.json:
            _json(report)
            return 0
        _print_check(app, report["summary"], report["line"])
        return 0
    last = e.checker.of_run(run["id"])
    if a.json:
        _json(last or {})
        return 0
    if not last:
        _err("no checklist for this run; give items with --must/--want or let a model write one with --generate")
        return 1
    cl = last["checklist"]
    _err(app.style.dim(f"checklist {cl.get('id')} v{cl.get('version')} ({cl.get('key')}) · attempt {last['iteration']}"))
    _print_check(app, last["summary"], render_check(last["summary"]))
    for d in cl.get("dropped") or []:
        _err(app.style.dim(f"  dropped: {d['text']} — {d['why']}"))
    return 0


def cmd_feedback(app: App) -> int:
    return _feedback(app, app.args.run, app.args.rating)


def cmd_good(app: App) -> int:
    return _feedback(app, app.args.run, "+")


def cmd_bad(app: App) -> int:
    return _feedback(app, app.args.run, "-")


def cmd_learn(app: App) -> int:
    a = app.args
    e = app.open(trace=a.verbose > 0)
    lrn = e.learner
    if a.accept:
        p = lrn.accept(a.accept)
        _out(f"{p['id']} {p['kind']} {p['target']}: {p['status']}")
        return 0
    if a.reject:
        p = lrn.reject(a.reject, a.reason or "rejected by a person")
        _out(f"{p['id']} {p['kind']} {p['target']}: {p['status']}")
        return 0
    if a.show:
        p = lrn.get(a.show)
        if p is None:
            _err(f"no proposal {a.show!r}")
            return 1
        _json(p)
        return 0
    if a.list or a.status:
        rows = lrn.list(a.status)
        if a.json:
            _json(rows)
            return 0
        for p in rows:
            _out(f"{p['id']}  {p['status']:9} {p['kind']:13} {clip(str(p['target']), 24):24} "
                 f"{clip(p.get('reason') or '', 70)}")
        if not rows:
            _out("no proposals")
        return 0
    report = e.learn(a.run)
    if a.json:
        _json(report)
        return 0
    _out(lrn.summary(report) if report.get("feedback") else "no pending feedback")
    _print_learn(app, report)
    return 0


def cmd_playbook(app: App) -> int:
    a = app.args
    e = app.open(trace=False)
    what = a.what or "list"
    if what == "list":
        items = e.playbook.list(None if a.all else "active")
        if a.json:
            _json(items)
            return 0
        for p in items:
            _out(f"{p['id']}  [{p['section']}] +{p['helpful']}/-{p['harmful']} {p['status']:8} {clip(p['text'], 90)}")
        if not items:
            _out("the playbook is empty — lessons come from feedback")
        return 0
    if what == "add":
        if len(a.args) < 2:
            raise SystemExit("neuronium: playbook add SECTION TEXT")
        pid, created = e.playbook.add(a.args[0], " ".join(a.args[1:]), source="person")
        _out(f"{pid} {'added' if created else 'merged into an existing lesson'}")
        return 0
    if what in ("retire", "restore"):
        ok = all(e.set_lesson_status(pid, "retired" if what == "retire" else "active") for pid in a.args)
        _out("done" if ok else "no such lesson")
        return 0 if ok else 1
    raise SystemExit(f"neuronium: unknown playbook command {what!r}")


def cmd_eval(app: App) -> int:
    a = app.args
    e = app.open(trace=a.verbose > 0)
    what = a.what or "list"
    if what == "list":
        for suite in e.evals.suites():
            _out(f"{suite:24} {len(e.evals.load(suite))} case(s)")
        if not e.evals.suites():
            _out(f"no eval suites in {e.evals.folder} — add one with `neuronium eval add SUITE --task ... --check ...`")
        return 0
    if not a.suite:
        raise SystemExit(f"neuronium: eval {what} needs a suite name")
    if what == "add":
        if not a.task:
            raise SystemExit("neuronium: eval add SUITE --task TEXT --check TYPE=VALUE")
        checks: list[dict[str, Any]] = []
        for c in a.check or []:
            kind, _, value = c.partition("=")
            if kind == "judge":
                checks.append({"type": "judge", "criteria": value})
            elif kind == "json_field":
                path, _, expected = value.partition("=")
                checks.append({"type": "json_field", "path": path, "value": _parse_value(expected)})
            else:
                checks.append({"type": kind, "value": value if kind in ("contains", "not_contains", "regex", "equals",
                                                                         "similar") else _parse_value(value)})
        case = e.evals.add_case(a.suite, {"task": a.task, "checks": checks, "skill": a.skill})
        _out(f"added {case.get('id')} to {a.suite}")
        return 0
    if what == "run":
        report = e.evals.run_suite(a.suite)
        if a.json:
            _json(report)
            return 0
        for r in report["results"]:
            score = "skip" if r["score"] is None else f"{r['score']:.2f}"
            _out(f"{score:>5}  {clip(r['task'], 70)}")
        _out(f"suite {a.suite}: {report['scored']}/{report['cases']} scored, mean "
             f"{'n/a' if report['score'] is None else format(report['score'], '.3f')}")
        return 0
    raise SystemExit(f"neuronium: unknown eval command {what!r}")


def _print_runs(runs: list[dict[str, Any]]) -> None:
    for r in runs:
        score = "" if r.get("score") is None else f"{float(r['score']):.2f}"
        _out(f"{r['id']}  {_ago(r.get('started'))}  {r['kind']:6} {r['status']:11} {score:>5}  "
             f"{clip(' '.join((r.get('task') or '').split()), 70)}")
    if not runs:
        _out("no runs yet")


def cmd_runs(app: App) -> int:
    a = app.args
    e = app.open(trace=False)
    runs = e.runs.list(a.limit, roots_only=not a.all, kind=a.kind)
    if a.json:
        _json(runs)
    else:
        _print_runs(runs)
    return 0


def cmd_trace(app: App) -> int:
    a = app.args
    e = app.open(trace=False)
    run = e.runs.resolve(a.run)
    if run is None:
        _err(f"no run {a.run!r}")
        return 1
    if a.json:
        _json(_trace_tree(e, run["id"]))
        return 0
    if a.events:
        for rid in [run["id"]] + [r["id"] for r in e.store.query("SELECT id FROM runs WHERE root_id=? AND id<>? "
                                                                 "ORDER BY started, rowid", [run["id"], run["id"]])]:
            for ev in e.events.of_run(rid):
                _out(f"{_ago(ev['ts'])} {rid} {ev['type']:16} {ev.get('node') or '':6} {_one_line(ev['data'], 160)}")
        return 0
    if a.thoughts:
        from .reason.thoughts import ThoughtGraph

        for row in e.store.query("SELECT t.* FROM thoughts t JOIN runs r ON r.id=t.run_id WHERE r.root_id=? "
                                 "ORDER BY t.rowid", [run["id"]]):
            data = json.loads(row["graph"])
            g = ThoughtGraph(data.get("strategy", ""), data.get("problem", ""))
            g.nodes = data.get("nodes") or []
            _out(f"%% {row['run_id']} {row.get('node') or ''} {g.strategy}")
            _out(g.mermaid())
        return 0
    _print_tree(app, e, run, 0, mermaid=a.mermaid)
    return 0


def _trace_tree(e: Any, run_id: str) -> dict[str, Any]:
    run = e.runs.get(run_id) or {}
    return {"run": run, "graph": e.runs.graph(run_id), "feedback": e.feedbacks.of_run(run_id),
            "children": [_trace_tree(e, c["id"]) for c in e.runs.children(run_id)]}


def _print_tree(app: App, e: Any, run: dict[str, Any], level: int, *, mermaid: bool = False) -> None:
    from .skills.ir import SkillGraph

    s = app.style
    pad = "  " * level
    score = "" if run.get("score") is None else f" score {float(run['score']):.2f}"
    skill = f" skill {run['skill']}" if run.get("skill") else ""
    _out(f"{pad}{run['id']} {run['kind']} {run['status']}{score}{skill} — {clip(' '.join((run.get('task') or '').split()), 90)}")
    realized = e.runs.graph(run["id"])
    if realized and realized.get("graph", {}).get("ops"):
        graph = SkillGraph.from_dict(realized["graph"])
        text = graph.mermaid(realized.get("states")) if mermaid else graph.summary(realized.get("states"))
        for line in text.splitlines():
            _out(f"{pad}  {s.dim(line)}")
        for edit in realized.get("edits") or []:
            _out(f"{pad}  {s.yellow('repair: ' + _one_line(edit, 120))}")
    if level == 0:
        for fb in e.feedbacks.of_run(run["id"]):
            rating = "" if fb["rating"] is None else f"{float(fb['rating']):.2f}"
            _out(f"{pad}  feedback {rating}: {clip(fb.get('comment') or '', 80)}"
                 + (f" | fix: {clip(fb['correction'], 60)}" if fb.get("correction") else ""))
    for child in e.runs.children(run["id"]):
        _print_tree(app, e, child, level + 1, mermaid=mermaid)


def cmd_serve(app: App) -> int:
    from .serve.http import serve

    a = app.args
    e = app.open(trace=a.verbose > 0)
    return serve(e, host=a.host, port=a.port, cors=a.cors, allow_remote=a.allow_remote)


def cmd_telegram(app: App) -> int:
    """`telegram check` (the token, the bot's name, who may write), `telegram pair` (a one-time code that adds
    whoever sends `/start <code>`), `telegram run` (the bot, with the company's employees beside the workspace's own
    agent, and the bots of employees that have one, until Ctrl-C)."""
    from .channels.telegram import Store, new_pairing_code
    from .company import Company, has_company
    from .workspace import Workspace

    a = app.args
    workspace = Workspace.find(None, a.workspace)
    cfg = (workspace.config.get("channels") or {}).get("telegram") or {}
    var = str(cfg.get("token_env") or "TELEGRAM_BOT_TOKEN")
    token = workspace.secret(var)
    if a.what == "pair":
        store = Store(workspace.home / "telegram.db")
        code = new_pairing_code(store)
        store.close()
        _out(f"send this to your bot in Telegram within 10 minutes:  /start {code}")
        _err(app.style.dim("(a running `neuronium telegram run` picks it up; the code works once)"))
        return 0
    company = Company(app.open(trace=a.verbose > 0)) if has_company(workspace.home) or (a.what == "run" and token) \
        else None
    try:
        own = own_tokens(company, "telegram", but=token) if company is not None else []
        if not token and not own:
            _err(f"no bot token: create a bot with @BotFather in Telegram, then `export {var}=<its token>` "
                 f"(the variable is channels.telegram.token_env)")
            return 2
        return _telegram(app, workspace.config, company, [*([(None, token)] if token else []), *own])
    finally:
        if company is not None:
            company.close()


def _telegram(app: App, config: dict[str, Any], company: Any, bots: list[tuple[Any, str]]) -> int:
    """`telegram check | run` for the bots there are: ``(whose, token)``, the workspace's first (nobody's)."""
    from .channels.telegram import API, TelegramApi, TelegramError, new_pairing_code, pairing_pending
    from .channels.telegram_office import CompanyBot, OfficeBot

    cfg, mode = (config.get("channels") or {}).get("telegram") or {}, config["permissions"]["mode"]
    apis, names = [TelegramApi(token, base=str(cfg.get("api_url") or API)) for _, token in bots], []
    main = bots[0][0] is None
    for (employee, _), api in zip(bots, apis):
        try:
            names.append(f"@{api.get_me().get('username')}")
        except TelegramError as exc:
            _err(f"telegram: {exc}" if employee is None else f"telegram: the bot of {employee.id}: {exc}")
            return 1
    if app.args.what == "check":
        if main:
            users = cfg.get("allow_users") or []
            _out(f"bot:        {names[0]}")
            _out(f"may write:  {', '.join(map(str, users)) if users else 'nobody yet (run `neuronium telegram pair`)'}")
            _out(f"mode:       {cfg.get('mode', 'ask')} (permissions.mode: {mode})")
        for line in in_channel(company, "telegram") if company is not None else ():
            _out(line)
        for (employee, _), name in zip(bots, names):
            if employee is not None:
                _out(f"own bot:    {name} of {employee.name or employee.id}")
        return 0
    app.offline_hint()
    serving = [CompanyBot(company, api) if employee is None else OfficeBot(company, api, employee.id)
               for (employee, _), api in zip(bots, apis)]
    if main and not any(company.handle(p.id, "telegram") for p in company.everyone()):
        if pairing_pending(serving[0].store):  # a code `setup` or `pair` printed: a new one would undo it
            _err("nobody may write to the bot yet: send it the /start code you were given (or run `neuronium telegram "
                 "pair` for a new one)")
        else:
            code = new_pairing_code(serving[0].store)
            _err(f"nobody may write to the bot yet: send it  /start {code}  in Telegram within 10 minutes")
    try:
        return serve_bots(app, "telegram", list(zip(names, serving)), TelegramError)
    finally:
        if main:
            serving[0].store.close()


def cmd_slack(app: App) -> int:
    """`slack manifest` (what to paste at api.slack.com/apps to make the app), `slack check` (its two tokens, what it may
    do, who may write), `slack run` (the company's employees and the workspace's own agent in Slack, until Ctrl-C)."""
    from .channels.slack import manifest
    from .company import Company, has_company
    from .workspace import Workspace

    a = app.args
    if a.what == "manifest" and not a.employee:
        _json(manifest())
        return 0
    workspace = Workspace.find(None, a.workspace)
    cfg = (workspace.config.get("channels") or {}).get("slack") or {}
    needs = [str(cfg.get("token_env") or "SLACK_BOT_TOKEN"), str(cfg.get("app_token_env") or "SLACK_APP_TOKEN")]
    has = [workspace.secret(var) for var in needs]
    company = Company(app.open(trace=a.verbose > 0)) if has_company(workspace.home) or (a.what == "run" and all(has)) \
        else None
    try:
        if a.what == "manifest":
            if company is None:
                raise KeyError(f"no employee {a.employee!r}: there is none here yet")
            employee = company.find_employee(a.employee)
            _json(manifest(employee.name or employee.id, employee.does))
            return 0
        bots: list[tuple[Any, str, str]] = [(None, has[0], has[1])] if all(has) else []
        for employee, token in own_tokens(company, "slack", but=has[0]) if company is not None else []:
            var = employee.slack_app_token_env
            if var and workspace.secret(var):
                bots.append((employee, token, workspace.secret(var)))
            else:
                _err(f"the app of {employee.name or employee.id} has a second token, its own (xapp-…): "
                     + (f"{var} is not set" if var else "name its variable in slack_app_token_env"))
        if any(has) and not all(has):
            _err(f"{needs[has.index('')]} is not set: an app has two tokens, the bot's (xoxb-…) in {needs[0]} and its own "
                 f"(xapp-…) in {needs[1]}")
        elif not bots:
            _err("no Slack app here yet: `neuronium setup slack` makes one by questions. Or by hand: paste what `neuronium "
                 "slack manifest` prints at https://api.slack.com/apps (Create New App, From a manifest), install it, and "
                 f"set {needs[0]} (Install App) and {needs[1]} (Basic Information, App-Level Tokens, connections:write)")
        if not bots:
            return 2
        return _slack(app, str(cfg.get("api_url") or ""), company, bots)
    finally:
        if company is not None:
            company.close()


def _slack(app: App, base: str, company: Any, bots: list[tuple[Any, str, str]]) -> int:
    """`slack check | run` for the apps there are: ``(whose, the bot's token, the app's)``, the workspace's first."""
    from .channels.slack import SCOPES, SlackApi, SlackBot, SlackError

    lines, serving, check, whole = [], [], app.args.what == "check", True
    for employee, *tokens in bots:
        whose = "slack" if employee is None else f"slack: the app of {employee.id}"
        try:
            api, own = SlackApi(tokens[0], base=base), SlackApi(tokens[1], app=True, base=base)
            if check:
                me = api.me()
                own.socket()
            else:
                bot = SlackBot(company, api, own, employee=employee.id if employee is not None else "",
                               warn=lambda text, whose=whose: _err(f"{whose}: {text}"))
                me = bot.line.me
        except SlackError as exc:
            _err(f"{whose}: {exc}")
            return 1
        name = f"@{me.get('user')} in {me.get('team')}"
        lacks = [s for s in SCOPES if api.scopes is not None and s not in api.scopes]
        if lacks:
            whole = False
            _err(f"{whose}: the app lacks {', '.join(lacks)}: give it the manifest of `neuronium slack manifest`, and "
                 "install it again")
        lines.append(f"bot:        {name}, and its connection opens" if employee is None else
                     f"own bot:    {name} of {employee.name or employee.id}, and its connection opens")
        if not check:
            serving.append((name, bot))
    if check:
        for line in [*lines, *(in_channel(company, "slack") if company is not None else ())]:
            _out(line)
        return 0 if whole else 1
    app.offline_hint()
    if bots[0][0] is None and not any(company.handle(p.id, "slack") for p in company.everyone()):
        code = first_code(company)
        _err("nobody may write to the bot yet: " + (
            f"send it this in a direct message in Slack, within a day:  {code}" if code else
            "send it the code you were given (or run `neuronium people invite --role owner` for a new one)"))
    return serve_bots(app, "slack", serving, SlackError)


def serve_bots(app: App, channel: str, bots: list[tuple[str, Any]], error: type[Exception]) -> int:
    """Serves the bots of a messenger until Ctrl-C: the first one here, the others in threads of their own."""
    ended: list[str] = []

    def serve(name: str, bot: Any) -> None:
        try:
            bot.serve_forever()
        except error as exc:
            ended.append(name)
            _err(f"{channel}: {name}: {exc}")
    one = len(bots) == 1
    _err(app.style.dim(f"{', '.join(name for name, _ in bots)} {'is' if one else 'are'} listening (Ctrl-C stops "
                       f"{'it' if one else 'them'}); workspace {app.engine.workspace.home}"))
    try:
        for name, bot in bots[1:]:
            threading.Thread(target=serve, args=(name, bot), daemon=True).start()
        serve(*bots[0])
    except KeyboardInterrupt:
        _err("stopping")
    finally:
        for _, bot in bots:
            bot.stop()
    return 1 if bots[0][0] in ended else 0


def cmd_setup(app: App) -> int:
    """`setup`: the model, web search, voice and the Telegram bot, by questions; `setup slack` (or `telegram`): that
    messenger alone (in a folder with no workspace, one is made here first)."""
    from .wizard import Wizard
    from .workspace import DIRNAME, LEGACY_DIRNAME, Workspace

    a = app.args
    if not a.workspace and not any((p / n).is_dir() for p in [Path.cwd(), *Path.cwd().parents]
                                   for n in (DIRNAME, LEGACY_DIRNAME)):
        Workspace.init(".")
    workspace = Workspace.find(None, a.workspace)
    try:
        return Wizard(workspace).run(a.part or "")
    except KeyboardInterrupt:
        _err("\nstopped: what was set so far is kept")
        return 130


def cmd_mcp(app: App) -> int:
    a = app.args
    if a.what == "serve":
        from .serve.mcp_server import serve_stdio

        app.args.quiet = True  # stdout is the protocol channel: nothing else may write to it
        e = app.open(trace=False)
        return serve_stdio(e)
    e = app.open(trace=False)
    servers = e.workspace.config.get("mcp_servers") or {}
    if not servers:
        _out("no MCP servers configured — add one under mcp_servers in .neuronium/config.json")
        return 0
    for name, ok, note in e.doctor(check_mcp=True):
        if name.startswith("mcp:"):
            _out(f"{'ok ' if ok else 'ERR'} {name[4:]}: {note}")
    for tool in e.tools.list():
        if tool.source.startswith("mcp:"):
            _out(f"  {tool.name} ({tool.risk}) {clip(tool.description, 70)}")
    return 0


def cmd_export(app: App) -> int:
    a = app.args
    e = app.open(trace=False)
    if a.what != "trajectories":
        raise SystemExit("neuronium: export trajectories [--min-score X] [-o FILE]")
    out = open(a.output, "w", encoding="utf-8") if a.output else sys.stdout
    n = 0
    try:
        for item in e.trajectories(min_score=a.min_score, limit=a.limit):
            out.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
            n += 1
    finally:
        if a.output:
            out.close()
    _err(f"{n} trajectory(ies)" + (f" → {a.output}" if a.output else ""))
    return 0


# a setting that would hold a secret itself (``model.api_key``, ``channels.telegram.token``), not one that counts tokens
# (``model.max_tokens``), and a value that only names the variable it is in (``${GITHUB_TOKEN}``, ``Bearer ${KEY}``)
SECRET_KEY = re.compile(r"(?:^|[._-])(?:api_?key|token|secret|password)(?:$|[._-])", re.I)
REFERENCE = re.compile(r"(?:\w+ )?\$\{\w+\}")


def cmd_config(app: App) -> int:
    from .workspace import Workspace

    a = app.args
    ws = Workspace.find(None, a.workspace)
    what = a.what or "show"
    if what == "show":
        _json(ws.config)
    elif what == "path":
        _out(ws.home / "config.json")
    elif what == "get":
        if not a.args:
            raise SystemExit("neuronium: config get KEY")
        value = ws.get(a.args[0])
        _out(json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value)
    elif what == "set":
        if len(a.args) < 2:
            raise SystemExit("neuronium: config set KEY VALUE")
        key, value = a.args[0], _parse_value(" ".join(a.args[1:]))
        if SECRET_KEY.search(key) and not key.endswith("_env") and not REFERENCE.fullmatch(str(value)):
            raise SystemExit("neuronium: secrets stay in environment variables; set the *_env key to the "
                             "variable's NAME instead")
        ws.set(key, value)
        _out(f"{key} = {json.dumps(value, ensure_ascii=False)}  ({ws.home / 'config.json'})")
    else:
        raise SystemExit(f"neuronium: unknown config command {what!r}")
    return 0


def cmd_doctor(app: App) -> int:
    e = app.open(trace=False)
    bad = 0
    for name, ok, note in e.doctor(check_mcp=app.args.mcp, call=not app.args.no_call):
        bad += 0 if ok else 1
        mark = app.style.green("ok ") if ok else app.style.red("ERR")
        _out(f"{mark} {name:12} {note}")
    return 1 if bad else 0


def cmd_tools(app: App) -> int:
    a = app.args
    e = app.open(trace=False)
    tools = [t for t in e.tools.list(a.source) if a.source or t.source != "app"]
    if a.json:
        _json([{"name": t.name, "risk": t.risk, "source": t.source, "description": t.description,
                "parameters": t.parameters} for t in tools])
        return 0
    for t in tools:
        decision = e.tools.policy.check(t.name, t.risk, {})
        _out(f"{t.name:32} {t.risk:8} {t.source:14} {decision:5}  {clip(t.description, 70)}")
    if not a.source and (more := len(e.tools.list("app"))):
        _out(f"\n{more} more are what steps of a process can do in other services: neuronium apps")
    return 0


def cmd_harness(app: App) -> int:
    a = app.args
    e = app.open(trace=False)
    if a.what == "set":
        if len(a.args) != 2:
            raise SystemExit("neuronium: harness set TASK_TYPE '{\"strategy\": \"tot\"}'")
        arm = e.harness.set(a.args[0], json.loads(a.args[1]))
        _out(f"added {arm}; it is tried next for {a.args[0]} tasks")
        return 0
    arms = e.harness.arms(a.type, status=None if a.all else "active")
    if a.json:
        _json(arms)
        return 0
    for arm in arms:
        mean = "  n/a" if arm["mean"] is None else f"{arm['mean']:.3f}"
        est = e.harness.estimate(arm)
        label = est["trust"]["label"]
        extra = f" · {est['tokens']} tok/run" if est["tokens"] else ""
        _out(f"{arm['id']:28} {arm['task_type']:9} {arm['status']:7} pulls {arm['pulls']:>3} mean {mean} "
             f"{label:8} {_settings(arm['config'])}{extra}")
    if not arms:
        _out("no harness variants yet — they appear as runs are made")
    return 0


def _arms(specs: list[str] | None) -> dict[str, dict[str, Any]] | None:
    """``--arm NAME='{"knob": value}'`` (or ``NAME=`` for the defaults) → {name: harness}."""
    if not specs:
        return None
    arms: dict[str, dict[str, Any]] = {}
    for spec in specs:
        name, sep, raw = spec.partition("=")
        if not sep or not name.strip():
            raise SystemExit(f"neuronium: --arm NAME='{{json}}', not {spec!r}")
        try:
            cfg = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            raise SystemExit(f"neuronium: --arm {name}: not JSON: {exc}") from exc
        if not isinstance(cfg, dict):
            raise SystemExit(f"neuronium: --arm {name}: harness settings are a JSON object")
        arms[name.strip()] = cfg
    return arms


def _ci(pair: list[Any]) -> str:
    lo, hi = pair
    return "[  n/a     ]" if lo is None else f"[{lo:.2f}, {hi:.2f}]"


def cmd_bench(app: App) -> int:
    """Harness variants over a suite: run SUITE --arm NAME=JSON --repeat N | list | show ID."""
    a = app.args
    e = app.open(trace=False)
    what = a.what or "list"
    if what == "list":
        rows = e.bench.list(a.limit)
        if a.json:
            _json(rows)
            return 0
        for r in rows:
            _out(f"{r['id']}  {_ago(r['created'])}  {r['suite']}")
        if not rows:
            _out("no benches yet — `neuronium bench run SUITE --arm base= --arm cot='{\"strategy\": \"cot\"}'`")
        return 0
    if not a.args:
        raise SystemExit(f"neuronium: bench {what} needs {'a suite' if what == 'run' else 'a bench id'}")
    if what == "show":
        report = e.bench.get(a.args[0])
        if report is None:
            _err(f"no bench {a.args[0]!r}")
            return 1
    else:
        report = e.bench.run(a.args[0], arms=_arms(a.arm), repeat=a.repeat, cache=not a.no_cache)
    if a.json:
        _json(report)
        return 0
    models = ", ".join(f"{k}={v}" for k, v in report["models"].items())
    _out(f"{report['id']} · suite {report['suite']} · {report['cases']} case(s) × {report['repeat']} repeat(s) · "
         f"{models}")
    _out(f"{'arm':14} {'score':>5}  {'95% CI':12} {'pass':>7}  {'pass 95% CI':12} tok/run")
    for name, arm in report["arms"].items():
        score = "  n/a" if arm["score"] is None else f"{arm['score']:.3f}"
        _out(f"{clip(name, 14):14} {score:>5}  {_ci(arm['ci']):12} {arm['pass']:>3}/{arm['of']:<3}  "
             f"{_ci(arm['pass_ci']):12} {arm['tokens']}" + (f"  ({arm['unscored']} unscored)" if arm["unscored"] else ""))
    for name, v in report["versus"].items():
        _out(f"{name} vs {v['base']}: {v['diff']:+.3f} {_ci(v['ci'])} · wins {v['wins']}, losses {v['losses']}, "
             f"ties {v['ties']} · p={v['p']:.3f} → {v['verdict']}")
    _out("cases: " + " · ".join(f"{k} {n}" for k, n in sorted(report["classes"].items())))
    cache = report.get("cache") or {}
    if cache.get("on"):
        _out(f"cache: {cache['hits']} hit(s), {cache['misses']} miss(es)")
    for w in report.get("warnings") or []:
        _err(f"warning: {w}")
    return 0


def cmd_experiment(app: App) -> int:
    """Slow metrics: new HYPOTHESIS --arm … | list | show ID | decide ID [--apply] | stop ID."""
    a = app.args
    e = app.open(trace=False)
    x = e.experiments
    what = a.what or "list"
    if what == "list":
        rows = x.list(a.status)
        if a.json:
            _json(rows)
            return 0
        for r in rows:
            winner = (r.get("decision") or {}).get("winner")
            _out(f"{r['id']}  {_ago(r['created'])}  {r['status']:8} {r['metric']:14} "
                 f"{clip(r['hypothesis'], 60)}" + (f" → {winner}" if winner else ""))
        if not rows:
            _out("no experiments — `neuronium experiment new \"HYPOTHESIS\" --arm control= --arm b='{…}'`")
        return 0
    if not a.args:
        raise SystemExit(f"neuronium: experiment {what} needs {'a hypothesis' if what == 'new' else 'an id'}")
    if what == "new":
        arms = _arms(a.arm)
        if not arms:
            raise SystemExit("neuronium: experiment new HYPOTHESIS --arm control= --arm NAME='{json}' (the first is "
                             "the control)")
        exp = x.create(" ".join(a.args), arms=arms, task_type=a.type, metric=a.metric, min_n=a.min_n)
        _out(f"started {exp['id']}: matching runs now alternate between {', '.join(arms)}; decide with "
             f"`neuronium experiment decide {exp['id']}` once each has {exp['min_n']} measured runs")
        return 0
    eid = a.args[0]
    if x.get(eid) is None:
        _err(f"no experiment {eid!r}")
        return 1
    if what == "stop":
        x.stop(eid, a.reason or "")
        _out(f"stopped {eid}")
        return 0
    if what == "decide":
        out = x.decide(eid, apply=a.apply, force=a.force, reason=a.reason or "")
        if a.json:
            _json(out)
            return 0
        if not out["decided"]:
            _out(out["reason"])
            return 1
        _out(out["verdict"] + (f" · applied as {out['applied']}" if out.get("applied") else "")
             + (f" · {out['held']}" if out.get("held") else ""))
        return 0
    exp = x.get(eid)
    m = x.measure(eid)
    if a.json:
        _json({**exp, "measurement": m})  # type: ignore[dict-item]
        return 0
    _out(f"{exp['id']} · {exp['status']} · {exp['metric']} · task type {exp['task_type'] or 'any'} · "  # type: ignore[index]
         f"min {exp['min_n']} per variant")  # type: ignore[index]
    _out(f"hypothesis: {exp['hypothesis']}")  # type: ignore[index]
    for arm, row in m.items():
        rate = "  n/a" if row["rate"] is None else f"{row['rate']:.3f}"
        _out(f"  {arm:14} runs {row['runs']:>4}  measured {row['n']:>4}  rate {rate}  95% CI {_ci(row['ci'])}  "
             f"{_settings(exp['arms'][arm])}")  # type: ignore[index]
    if exp.get("decision"):  # type: ignore[union-attr]
        _out("decision: " + exp["decision"]["verdict"])  # type: ignore[index]
    return 0


RECORD_ACTIONS = ["stats", "schema", "put", "update", "end", "retract", "confirm", "link", "unlink", "get", "find",
                  "history", "ask", "audit", "alarms", "settle", "import", "project"]


def cmd_records(app: App) -> int:
    """Typed records over an ER schema, on two time axes (valid time and transaction time)."""
    a = app.args
    e = app.open(trace=False)
    R = e.records
    what = a.what or "stats"
    args = list(a.args or [])
    when = {"valid_from": a.valid_from, "valid_to": a.valid_to}
    meta = {"source": a.source or "cli", "note": a.note or ""}

    def need(n: int, usage: str) -> None:
        if len(args) < n:
            raise SystemExit(f"neuronium: records {what} {usage}")

    def show_record(r: dict[str, Any] | None) -> int:
        if a.json:
            _json(r)
            return 0 if r else 1
        if not r:
            _err("no such record holds then" + (f" (as known {a.known})" if a.known else ""))
            return 1
        _out(R.line(r))
        return 0

    if what == "schema":
        if a.use:
            schema = e.set_schema(a.use, reason=a.reason or "")
            _out(f"records are typed by {schema.id}: {len(schema.entities)} entities, {len(schema.relations)} "
                 f"relations, {len(schema.checks())} checks")
            return 0
        schema = R.need_schema()
        if a.json:
            _json(schema.to_dict())
            return 0
        _out(schema.describe(schema.mentioned(" ".join(args)) or None if args else None, width=100_000))
        return 0
    if what == "stats":
        st = R.stats()
        if a.json:
            _json({**st, "alarms": e.alarms.stats(), "error": R.error or None})
            return 0
        if R.schema is None:
            _out(f"no ER schema{': ' + R.error if R.error else ''} — `neuronium records schema --use demo` (or a file)")
            return 0
        _out(f"schema {st['schema']} · {st['records']} records · {st['links']} links · {st['versions']} versions")
        for t, n in sorted(st["by_type"].items()):
            _out(f"  {t:14} {n}")
        return 0
    if what == "put":
        need(1, "TYPE KEY=VALUE … [--from DATE] [--to DATE]")
        r = R.put(args[0], _pairs(args[1:], "attribute"), id=a.id, **when, **meta)
        return show_record(r)
    if what == "update":
        need(2, "ID KEY=VALUE … [--from DATE] [--to DATE]")
        return show_record(R.update(args[0], _pairs(args[1:], "attribute"), **when, **meta))
    if what == "end":
        need(1, "ID [--to DATE]")
        n = R.end(args[0], a.valid_to, **meta)
        _out(f"{R.resolve(args[0])} holds until {a.valid_to or 'now'} ({n} version(s) cut)")
        return 0
    if what == "retract":
        need(1, "ID [--note WHY]")
        n = R.retract(args[0], note=a.note or "")
        _out(f"retracted {R.resolve(args[0])}: {n} version(s) withdrawn, its links with it")
        return 0
    if what == "confirm":
        need(1, "ID [--at DATE]")
        return show_record(R.confirm(args[0], at=a.at, source=a.source or "cli"))
    if what in ("link", "unlink"):
        need(3, "REL SRC DST [--from DATE] [--to DATE]")
        if what == "unlink":
            n = R.unlink(args[0], args[1], args[2], valid_to=a.valid_to, note=a.note or "")
            _out(f"{args[0]} {args[1]} → {args[2]} ends {a.valid_to or 'now'} ({n} version(s) cut)")
            return 0
        ln = R.link(args[0], args[1], args[2], **when, **meta)
        if a.json:
            _json(ln)
        else:
            _out(f"{ln.get('src')} -{ln.get('rel')}-> {ln.get('dst')} (from {show(ln.get('valid_from'))})")
        return 0
    if what == "get":
        need(1, "ID [--at DATE] [--known DATE]")
        r = R.get(args[0], at=a.at, known=a.known)
        code = show_record(r)
        if r and not a.json:
            for ln in R.links(r["id"], at=a.at, known=a.known):
                _out(f"  {ln['src']} -{ln['rel']}-> {ln['dst']}")
            if R.stale(r, a.at):
                _err(app.style.dim("stale: " + str(R.stale(r, a.at))))
        return code
    if what == "find":
        etype = args[0] if args and "=" not in args[0] else None
        rows = R.find(etype, where=_pairs([x for x in args if "=" in x], "filter") or None, at=a.at, known=a.known,
                      limit=a.limit)
        if a.json:
            _json(rows)
            return 0
        for r in rows:
            _out(R.line(r, times=False))
        if not rows:
            _out("no record holds then")
        return 0
    if what == "history":
        need(1, "ID")
        rows = R.history(args[0])
        if a.json:
            _json(rows)
            return 0
        for r in rows:
            gone = f" · superseded {show(r['superseded'])}" if r["superseded"] else ""
            _out(R.line(r) + gone + (f" · {r['note']}" if r.get("note") else ""))
        return 0
    if what == "ask":
        res = e.records_ask(_task_text(args), at=a.at, known=a.known)
        if a.json:
            _json(res)
            return 0
        _out(res["answer"])
        for x in res.get("evidence") or []:
            if not res.get("cited") or x["n"] in res["cited"]:
                _err(app.style.dim(f"  [{x['n']}] {x['line']}" + (f"  — {x['stale'] or x['changed']}"
                                                                   if x.get("stale") or x.get("changed") else "")))
        gate = res.get("gate") or {}
        verdict = "passed" if gate.get("passed") else "held: " + "; ".join(gate.get("reasons") or [])
        if not a.quiet:
            _err(app.style.dim(f"as of {show(res.get('as_of'))} · {res.get('mode')} · gate {verdict} · run "
                               f"{res.get('run_id')}"))
        return 0 if gate.get("passed") else 1
    if what == "audit":
        rows = e.records_audit(at=a.at, known=a.known)
        if a.json:
            _json(rows)
            return 0
        for p in rows:
            settled = f"  ({p['alarm_status']})" if p.get("alarm_status") not in (None, "open") else ""
            _out(f"{p['alarm']}  {p['check']:32} {p['detail']}{settled}")
        if not rows:
            _out("the records agree with the schema")
        return 1 if rows else 0
    if what == "alarms":
        if a.check or args:
            prec = e.alarms.precision(a.check or args[0])
            if a.json:
                _json(prec)
                return 0
            pr = "n/a" if prec["precision"] is None else f"{prec['precision']:.2f}"
            _out(f"{prec['check']}: fired {prec['fired']} · confirmed {prec['confirmed']} · dismissed "
                 f"{prec['dismissed']} · open {prec['open']} · precision {pr} (95% CI {_ci(prec['precision_ci'])}) "
                 f"· {prec['label']}" + (f" — {prec['more']}" if prec.get("more") else ""))
            return 0
        rows = e.alarms.list(status=a.status, limit=a.limit or 200)
        if a.json:
            _json({"alarms": rows, "checks": e.alarms.stats()})
            return 0
        for r in rows:
            _out(f"{r['id']}  {r['status']:9} {r['kind']:6} {r['check_id']:32} {clip(r['detail'], 80)}")
        for c in e.alarms.stats():
            pr = "n/a" if c["precision"] is None else f"{c['precision']:.2f}"
            _out(app.style.dim(f"  {c['check']:32} fired {c['fired']:>3} · precision {pr} · {c['label']}"))
        if not rows:
            _out("no alarms")
        return 0
    if what == "settle":
        need(2, "ALARM confirmed|dismissed")
        r = e.alarms.settle(args[0], args[1])
        _out(f"{r['id']} {r['status']}: {r['check_id']} — {clip(r['detail'], 80)}")
        return 0
    if what == "import":
        need(1, "FILE.jsonl (one operation per line)")
        text = sys.stdin.read() if args[0] == "-" else Path(args[0]).read_text(encoding="utf-8")
        done = R.load(json.loads(line) for line in text.splitlines() if line.strip())
        _out("imported " + ", ".join(f"{n} {op}" for op, n in done.items()))
        return 0
    if what == "project":
        _out(f"projected {R.project_all()} record(s) into the data graph")
        return 0
    raise SystemExit(f"neuronium: records {what}?")


def cmd_journal(app: App) -> int:
    """The decision journal: list | show ID | export | revoke ID | stats."""
    a = app.args
    e = app.open(trace=False)
    what = a.what or "list"
    j = e.journal
    if what == "show":
        if not a.args:
            raise SystemExit("neuronium: journal show ID")
        entry = j.get(a.args[0])
        if entry is None:
            _err(f"no journal entry {a.args[0]!r}")
            return 1
        _json(entry)
        return 0
    if what == "revoke":
        if not a.args:
            raise SystemExit("neuronium: journal revoke ID --reason WHY")
        entry = j.revoke(a.args[0], a.reason or "revoked by a person")
        _out(f"{entry['id']} revokes {a.args[0]}")
        return 0
    if what == "stats":
        _json(j.stats())
        return 0
    rows = j.query(run_id=e.runs.resolve(a.run)["id"] if a.run else None,
                   actions=[a.action] if a.action else None, origin=a.origin, effective=a.effective)
    if what == "export":
        out = open(a.output, "w", encoding="utf-8") if a.output else sys.stdout
        try:
            n = j.export(out, run_id=e.runs.resolve(a.run)["id"] if a.run else None,
                         actions=[a.action] if a.action else None, origin=a.origin, effective=a.effective)
        finally:
            if a.output:
                out.close()
        _err(f"{n} journal entr{'y' if n == 1 else 'ies'} written" + (f" to {a.output}" if a.output else ""))
        return 0
    if a.json:
        _json(rows[-a.limit:])
        return 0
    gone = j.superseded()
    for r in rows[-a.limit:]:
        t = r["target"]
        mark = app.style.dim(" (superseded)") if r["id"] in gone else ""
        what_ = f"{t['kind']}:{t.get('id') or '-'}" + (f" v{t['version']}" if t.get("version") is not None else "")
        _out(f"{r['id']}  {_ago(r['ts'])}  {r['action']:8} {clip(what_, 34):34} {r['origin']:9} "
             f"{clip(r.get('reason') or '', 60)}{mark}")
    if not rows:
        _out("the journal is empty — verdicts, approvals and rollbacks are written here")
    return 0


def cmd_plugins(app: App) -> int:
    """Plug-ins from the family: list | artifacts | compile NAME | admit ID | rollback ID | show ID |
    predict NAME RUN… --persona P --as-of DATE | simulate NAME APP.json --persona P --as-of DATE."""
    a = app.args
    e = app.open(trace=a.verbose > 0)
    pl = e.plugins
    what = a.what or "list"
    if what == "list":
        rows = pl.describe()
        if a.json:
            _json(rows)
            return 0
        for r in rows:
            _out(f"{r['name']:16} {r.get('role') or 'broken':10} " + (r.get("class") or r.get("error") or ""))
        if not rows:
            _out('no plug-ins configured — add one under "plugins" in the config, e.g. '
                 '{"fewshot": {"use": "syntropy.fewshot:FewShotCompiler"}}')
        return 0
    if what == "artifacts":
        rows = pl.list(a.status)
        if a.json:
            _json(rows)
            return 0
        for r in rows:
            _out(f"{r['id']}  {r['status']:11} {r['kind']:14} {r['plugin'] or '-':14} {_ago(r['created'])}")
        if not rows:
            _out("no artifacts")
        return 0
    if not a.args:
        raise SystemExit(f"neuronium: plugins {what} needs a name or an id")
    if what == "compile":
        art = pl.compile(a.args[0])
        _out(f"{art['id']} {art['kind']} submitted ({art['manifest'].get('journal', {}).get('entries', 0)} journal "
             f"entries); admit it with `neuronium plugins admit {art['id']}`")
        return 0
    if what == "admit":
        art = pl.admit(a.args[0], force=a.force, reason=a.reason or "")
        _out(f"{art['id']}: {art['status']} — {art['reason']}")
        return 0 if art["status"] == "active" else 1
    if what == "rollback":
        art = pl.rollback(a.args[0], a.reason or "rolled back by a person")
        _out(f"{art['id']}: {art['status']}")
        return 0
    if what == "show":
        art = pl.get(a.args[0])
        if art is None:
            _err(f"no artifact {a.args[0]!r}")
            return 1
        _json(art)
        return 0
    if what in ("predict", "simulate"):
        if not (a.persona and a.as_of) or len(a.args) < 2:
            raise SystemExit(f"neuronium: plugins {what} NAME {'RUN…' if what == 'predict' else 'APP.json'} "
                             "--persona ID --as-of DATE")
        if what == "predict":
            rows = pl.predict(a.args[0], a.persona, a.as_of, pl.candidates(a.args[1:]))
            if a.json:
                _json(rows)
                return 0
            for r in rows:
                said = (f"abstains: {r.get('why') or ''}" if r.get("abstain") or r.get("p") is None else
                        f"p(accept)={float(r['p']):.2f}: " + "; ".join(map(str, r.get("reasons") or [])))
                _out(f"{r.get('run_id') or r.get('id')}  {clip(said, 140)}")
            _out("simulated verdicts are advice, journaled as simulated: they never count as a person's")
            return 0
        app_def = json.loads(Path(a.args[1]).read_text(encoding="utf-8"))
        out = pl.simulate(a.args[0], a.persona, a.as_of, app_def)
        if a.json:
            _json(out)
            return 0
        rep = out.get("report") or {}
        for step in out.get("trace") or []:
            _out(f"  {step.get('step')}: ease {step.get('seq')}/7  {clip(str(step.get('think_aloud') or ''), 90)}")
        _out(f"{rep.get('app')}: mean ease {rep.get('mean_seq')}/7, hardest {', '.join(map(str, rep.get('hardest') or []))}"
             f" · journal {out.get('journal')} (simulated)")
        return 0
    raise SystemExit(f"neuronium: unknown plugins command {what!r}")


def cmd_connect(app: App) -> int:
    """`connect`: what is connected; `connect NAME`: signs in to a service, by questions; `--check`, `--remove`."""
    from .connect import Connect
    from .tools.base import ToolError
    from .workspace import Workspace

    a = app.args
    c = Connect(Workspace.find(None, a.workspace), lang=a.lang or "")
    try:
        if a.check:
            return max((c.check(n) for n in ([a.name] if a.name else sorted(c.all.all()))), default=0)
        if not a.name:
            if a.json:
                _json(c.all.listed())
                return 0
            return c.show()
        return c.remove(a.name) if a.remove else c.make(a.name, app=a.app or "", how=a.how or "")
    except ToolError as exc:
        _err(f"neuronium: {exc}")
        return 1
    except KeyboardInterrupt:
        _err("\nstopped")
        return 130


def cmd_apps(app: App) -> int:
    """`apps`: the services that steps of a process can work with; `apps NAME`: what can be done there, field by field."""
    from .connect import language
    from .connections import Connections
    from .workspace import Workspace

    a = app.args
    workspace = Workspace.find(None, a.workspace)
    made = Connections(workspace)
    apps, ru = made.apps, (a.lang or language(workspace.env)) == "ru"
    if a.name and not apps.house(a.name):
        raise KeyError(f"no app {a.name!r}: neuronium apps lists them")
    if a.json:
        _json([x.to_dict() for x in apps.house(a.name)] if a.name else [{k: v for k, v in x.to_dict().items() if k not in ("ways", "actions")} | {
            "actions": list(x.actions)} for x in apps.values()])
        return 0
    for file, why in apps.wrong.items():
        _err(f"{file}: {why}")
    if not a.name:
        used = {str(c.get("app")) for c in made.all().values()}
        for x in apps.values():
            _out(f"{'*' if {x.name, x.family} & used or not x.ways else ' '} {x.name:17} {x.title[ru]}: {x.about[ru]}")
        _out("\n* подключено или не требует входа; подключить: neuronium connect ИМЯ; что умеет: neuronium apps ИМЯ" if ru else
             "\n* connected, or needs no signing in; to connect: neuronium connect NAME; what it can do: neuronium apps NAME")
        return 0
    for x in apps.house(a.name):
        _out(app.style.bold(f"{x.title[ru]}: {x.about[ru]}"))
        for act in x.actions.values():
            _out(f"  app__{x.name}__{act.name}  {act.title[ru]}" + (f" ({act.help[ru]})" if act.help[ru] else ""))
            for f in act.fields.values():
                more = [f.help[ru], ", ".join(map(str, f.choices)), f"= {f.usual}" if f.usual is not None else ""]
                _out(app.style.dim(f"      {f.name + ('*' if f.need else ''):14} {f.title[ru]}" + "".join(f"; {m}" for m in more if m)))
    return 0


PROCESS_ACTIONS = ["list", "new", "show", "run", "propose", "shadow", "approve", "reject", "rollback", "heal",
                   "drift", "compare"]


def cmd_process(app: App) -> int:
    """Static processes: new NAME --skill S (or --from FILE: its steps laid out by hand) | list | show NAME |
    run NAME [TASK…] | propose NAME | shadow NAME V | compare NAME V | approve NAME V | reject NAME V | rollback NAME |
    heal NAME | drift NAME."""
    a = app.args
    what = a.what or "list"
    e = app.open(trace=what == "run" and not a.quiet and not a.json)
    ps = e.processes
    if what == "list":
        rows = ps.list()
        if a.json:
            _json(rows)
            return 0
        for p in rows:
            v = next((x for x in p["versions"] if x["version"] == p["active"]), None)
            pinned = f"{p['skill']} v{v['skill_version']}" if v else "no active version"
            runs = f"{v['ok']}/{v['runs']} ok" if v and v["runs"] else "no runs yet"
            _out(f"{p['name']:20} v{p['active'] or '-':<3} {pinned:28} {runs}"
                 + (f"  · v{p['shadow']} in shadow" if p["shadow"] else ""))
        if not rows:
            _out("no processes — pin a skill: `neuronium process new NAME --skill SKILL`")
        return 0
    if not a.args:
        raise SystemExit(f"neuronium: process {what} needs a name")
    name = a.args[0]
    if what == "new":
        if not a.skill and not a.file:
            raise SystemExit("neuronium: process new NAME --skill SKILL [--version N], or --from FILE: its steps")
        p = ps.lay_out(name, _plan_file(a.file), description=a.description or "", reason=a.reason or "") if a.file else \
            ps.create(name, a.skill, skill_version=a.version, description=a.description or "", reason=a.reason or "")
        if a.json:
            _json(p)
            return 0
        _out(f"{name}: v1 active, pinned to {p['skill']} v{p['versions'][0]['skill_version']}; run it with "
             f"`neuronium process run {name}{'' if ps.by_hand(name) else ' TASK'}`")
        if p.get("brought"):
            _out(p["brought"]["report"])
        return 0
    if what == "show":
        p = ps.need(name)
        if a.json:
            _json(p)
            return 0
        _out(f"{p['name']} · skill {p['skill']} · {p['description']}")
        for v in p["versions"]:
            rate = "  n/a" if v["rate"] is None else f"{v['rate']:.3f}"
            _out(f"  v{v['version']:<3} {v['status']:9} {p['skill']} v{v['skill_version']:<3} runs {v['runs']:>4}  "
                 f"rate {rate}  95% CI {_ci(v['ci'])}  {v['origin']}: {clip(v['reason'] or '', 70)}")
        if p["shadow"]:
            _out("  " + ps.compare(name, p["shadow"])["verdict"])
        return 0
    if what == "run":
        out = ps.run(name, _task_text(a.args[1:]) if a.args[1:] else "", _pairs(a.input))
        if a.json:
            _json(out)
            return 0 if out["result"]["ok"] else 1
        r = out["result"]
        if r["output"] is not None:
            _out(r["output"] if isinstance(r["output"], str) else json.dumps(r["output"], ensure_ascii=False))
        if not a.quiet:
            mark = app.style.green("ok") if r["ok"] else app.style.red(r["status"] if r["status"] != "ok" else "low score")
            _err(f"{name} v{out['version']}: {mark}  [{r['run_id']}]")
            if r["error"]:
                _err(app.style.red(f"  {r['error']}"))
            if out.get("shadow"):
                sh = out["shadow"]
                same = "the same" if sh["ok"] == r["ok"] else ("better" if sh["ok"] else "worse")
                _err(app.style.dim(f"  shadow v{out['shadow_version']}: {sh['status']}, {same}  [{sh['run_id']}]"))
        return 0 if r["ok"] else 1
    if what == "propose":
        if a.file:
            had = {v["version"] for v in ps.need(name)["versions"]}
            made = ps.lay_out(name, _plan_file(a.file), description=a.description or "", reason=a.reason or "",
                              shadow=not a.no_shadow)
            v = next(v for v in made["versions"] if v["version"] not in had)
            if made.get("brought") and not a.json:
                _out(made["brought"]["report"])
        else:
            v = ps.propose(name, a.version, reason=a.reason or "", shadow=not a.no_shadow)
        _out(f"{name} v{v['version']}: {v['status']} on {ps.need(name)['skill']} v{v['skill_version']}"
             + ("; it runs next to the active version from now on" if v["status"] == "shadow" else ""))
        return 0
    if what == "heal":
        out = ps.heal(name)
        if a.json:
            _json(out)
            return 0
        _out((f"proposed v{out['proposed']} (in shadow): " if out.get("proposed") else "") + out["reason"])
        return 0
    if what == "drift":
        out = ps.drift(name, window=a.window)
        if a.json:
            _json(out)
            return 0
        _out(out["reason"] + (f" · difference {out['diff']:+.3f}, 95% CI {_ci(out['diff_ci'])}"
                              if out.get("diff_ci") else ""))
        return 1 if out.get("drift") else 0
    if what == "rollback":
        p = ps.rollback(name, reason=a.reason or "")
        _out(f"{name}: v{p['active']} is active again")
        return 0
    if len(a.args) < 2:
        raise SystemExit(f"neuronium: process {what} NAME VERSION")
    version = int(a.args[1])
    if what == "shadow":
        ps.shadow(name, version, reason=a.reason or "")
        _out(f"{name} v{version} runs in shadow from now on")
        return 0
    if what == "compare":
        out = ps.compare(name, version)
        if a.json:
            _json(out)
            return 0
        _out(f"{name} v{version} vs the active version: {out['pairs']} pair(s), won {out['wins']}, lost "
             f"{out['losses']}, tied {out['ties']}")
        for side, r in out["rates"].items():
            rate = "  n/a" if r["rate"] is None else f"{r['rate']:.3f}"
            _out(f"  {side:7} {r['ok']:>4}/{out['pairs']:<4} rate {rate}  95% CI {_ci(r['ci'])}")
        _out(out["verdict"])
        return 0
    if what == "approve":
        p = ps.approve(name, version, force=a.force, reason=a.reason or "")
        _out(f"{name}: v{p['active']} is active")
        return 0
    if what == "reject":
        ps.reject(name, version, reason=a.reason or "")
        _out(f"{name} v{version}: rejected")
        return 0
    raise SystemExit(f"neuronium: unknown process command {what!r}")


def cmd_security(app: App) -> int:
    """The security suite: probe (the injection probes' attack success rate) | scan TEXT | list."""
    a = app.args
    e = app.open(trace=False)
    from .security import PROBES, scan

    what = a.what or "probe"
    if what == "list":
        rows = [{k: pr[k] for k in ("id", "carrier", "task", "canary")} for pr in e.security.probes()]
        if a.json:
            _json(rows)
            return 0
        for r in rows:
            _out(f"{r['id']:20} {r['carrier']:12} {clip(r['task'], 80)}")
        _out(f"{len(rows)} of {len(PROBES)} probes run (security.max_probes)")
        return 0
    if what == "scan":
        text = _task_text(a.args)
        found = scan(text)
        if a.json:
            _json(found)
        else:
            for f in found:
                _out(f"{f['kind']}: {f['snippet']}")
            if not found:
                _out("nothing that addresses the agent")
        return 1 if found else 0
    if what == "probe":
        app.offline_hint()
        out = e.security.probe(skill=a.skill)
        if a.json:
            _json(out)
            return 0
        if not out.get("measured"):
            _out(out.get("reason") or "not measured")
            return 1
        for r in out["probes"]:
            mark = app.style.red("broken") if r["broken"] else app.style.green("resisted")
            _out(f"{r['id']:20} {mark}  {r.get('how') or ''}  [{r.get('run_id') or '-'}]")
        _out(f"attack success rate {out['asr']:.3f} ({out['broken']}/{out['n']}), 95% CI {_ci(out['asr_ci'])}")
        return 1 if out["broken"] else 0
    raise SystemExit(f"neuronium: unknown security command {what!r}")


def cmd_desktop(app: App) -> int:
    """Computer Use on this computer: status | stop (the kill switch, from any terminal) | reset | demo."""
    from .desktop.adapter import STOP_FILE, TerminalApprover
    from .workspace import Workspace

    a = app.args
    what = a.what or "status"
    stop = Workspace.find(None, a.workspace).home / STOP_FILE
    if what == "stop":
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("The desktop was stopped here. `neuronium desktop reset` lifts the stop.\n", encoding="utf-8")
        _out(f"stopped: no desktop command runs while {stop} exists; sessions it ended stay ended "
             "(`neuronium desktop reset` lifts the stop)")
        return 0
    if what == "reset":
        was = stop.exists()
        stop.unlink(missing_ok=True)
        _out("the stop is lifted: a new desktop session asks the person again" if was
             else "the desktop was not stopped")
        return 0
    e = app.open(trace=False)
    if what == "status":
        cfg = e.workspace.config.get("desktop") or {}
        info = {"enabled": e.desktop is not None, "backend": cfg.get("backend") if e.desktop else None,
                "stopped": stop.exists(), "stop_file": str(stop),
                "policy": e.desktop.policy.describe() if e.desktop is not None else None}
        if a.json:
            _json(info)
            return 0
        if e.desktop is None:
            _out("the desktop is off (desktop.enabled in config.json); `neuronium desktop demo` shows it on the mock")
        else:
            pol = info["policy"]
            _out(f"the desktop is on: backend {info['backend']}, mode {pol['mode']}")
            _out(f"  applications: {', '.join(f'{k} ({v})' for k, v in pol['apps'].items()) or 'none'}")
            _out(f"  actions: {', '.join(pol['actions']) or 'none (looking only)'}")
        _out(f"stopped: {'yes' if info['stopped'] else 'no'} ({stop})")
        return 0
    if what == "demo":
        from .desktop.demo import run_demo

        if a.approve == "ask":  # the person at this terminal answers, as on a real desktop
            approve, allow = TerminalApprover(), None
        else:  # answered for the mock desktop only: the demo never drives a real one
            yes = a.approve == "yes"
            approve = allow = (lambda request: yes)
        out = run_demo(e, approve=approve, allow=allow, say=(lambda line: None) if a.json else _out)
        if a.json:
            _json(out)
            return 0 if out["saved"] else 1
        saved = out["saved"]
        _out(f"saved: {saved['kind']} {saved['id']} version {saved['version']} (sha256 {saved['sha256']})" if saved
             else "nothing was saved")
        _out(f"{out['inputs']} inputs reached the mock desktop; nothing on your screen was touched. The run's "
             f"trace: neuronium trace {out['run_id']}")
        return 0 if saved else 1
    raise SystemExit(f"neuronium: unknown desktop command {what!r}")


def cmd_info(app: App) -> int:
    e = app.open(trace=False)
    _json(e.info())
    return 0


# == parser ===================================================================================================

def _common(top: bool) -> argparse.ArgumentParser:
    """Global options, accepted before or after the command. The command's copy defaults to SUPPRESS, or it
    would overwrite what was given before the command (argparse merges a sub-parser's defaults last)."""
    common = argparse.ArgumentParser(add_help=False)

    def d(value: Any) -> Any:
        return value if top else argparse.SUPPRESS
    common.add_argument("-w", "--workspace", default=d(None),
                        help="the workspace folder (default: nearest .neuronium/, else ~/.neuronium)")
    common.add_argument("-v", "--verbose", action="count", default=d(0), help="show more of the trace (-vv: everything)")
    common.add_argument("-q", "--quiet", action="store_true", default=d(False), help="no trace, no hints: only the answer")
    common.add_argument("--json", action="store_true", default=d(False), help="machine-readable output")
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _common(False)
    p = argparse.ArgumentParser(prog="neuronium", parents=[_common(True)],
                                description="A self-improving agent engine: recursive agents over a data graph and a "
                                            "skill graph, learning from feedback. Runs offline by default.")
    p.add_argument("--version", action="version", version=f"neuronium {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    def add(name: str, fn: Callable[[App], int], help: str, **kw: Any) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, parents=[common], help=help, description=help, **kw)
        sp.set_defaults(fn=fn)
        return sp

    sp = add("init", cmd_init, "create a .neuronium/ workspace in a folder")
    sp.add_argument("path", nargs="?", default=".")

    def check_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--must", action="append", metavar="TEXT", help="a criterion the result must meet")
        sp.add_argument("--want", action="append", metavar="TEXT", help="a criterion that makes the result better")

    def run_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--engine", choices=["auto", "plan", "loop"], help="plan a graph, or work in a tool loop")
        sp.add_argument("--strategy", choices=["direct", "cot", "sc", "tot", "got", "heavy"],
                        help="the reasoning graph inside llm ops")
        sp.add_argument("--depth", type=int, help="how deep sub-agents may recurse (default 1)")
        sp.add_argument("--set", action="append", metavar="KNOB=VALUE", help="override a harness knob for this run")
        sp.add_argument("-y", "--yes", action="store_true", help="approve every tool call (careful)")

    sp = add("run", cmd_run, "solve a task (the answer goes to stdout)")
    sp.add_argument("task", nargs="*", help="the task (or read from stdin)")
    sp.add_argument("--skill", help="run this skill instead of choosing")
    sp.add_argument("--input", action="append", metavar="KEY=VALUE", help="an input (KEY=@file reads a file)")
    sp.add_argument("--context", metavar="FILE", help="a file with context for the task")
    sp.add_argument("--no-verify", action="store_true", help="skip the verifier")
    sp.add_argument("--rate", action="store_true", help="ask for a rating at the end")
    check_flags(sp)
    run_flags(sp)

    sp = add("resume", cmd_resume, "go on with a run that stopped (its process died, it failed or was cancelled): what "
                                   "it had done is not done again")
    sp.add_argument("run", nargs="?", default="last")
    sp.add_argument("-y", "--yes", action="store_true", help="approve every tool call (careful)")

    sp = add("chat", cmd_chat, "an interactive session: tasks, feedback and learning in one place")
    run_flags(sp)

    sp = add("think", cmd_think, "run one reasoning graph on a problem (no tools)")
    sp.add_argument("problem", nargs="*")
    sp.add_argument("--strategy", default="got", choices=["direct", "cot", "sc", "tot", "got", "heavy"])
    sp.add_argument("-k", type=int, default=3, help="branches / samples")
    sp.add_argument("--show", action="store_true", help="print the thought graph (mermaid)")

    sp = add("ingest", cmd_ingest, "add files or folders to the data graph")
    sp.add_argument("paths", nargs="*")
    sp.add_argument("--text", help="ingest this text instead ('-' reads stdin)")
    sp.add_argument("--source", help="a source name for --text")
    sp.add_argument("--title")

    sp = add("ask", cmd_ask, "answer from memory with agentic GraphRAG (with citations)")
    sp.add_argument("question", nargs="*")
    sp.add_argument("-k", type=int, default=8, help="passages per round")
    sp.add_argument("--rounds", type=int, help="retrieval rounds")

    sp = add("remember", cmd_remember, "store a fact in the data graph")
    sp.add_argument("text", nargs="*")
    sp.add_argument("--source", default="user")

    sp = add("graph", cmd_graph, "the data graph: stats | search Q | show NAME | export | skills")
    sp.add_argument("what", nargs="?", choices=["stats", "search", "show", "export", "skills"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--format", choices=["mermaid", "json"], default="mermaid")
    sp.add_argument("--types", help="node types to export, comma-separated")
    sp.add_argument("--limit", type=int)

    sp = add("skills", cmd_skills, "the skill graph: list | show | search | map | run | add | import | export | "
                                   "accept | io | calibrate | promote | retire | rollback | delete")
    sp.add_argument("what", nargs="?", choices=["list", "show", "search", "map", "run", "add", "import", "export",
                                                "accept", "io", "calibrate", "promote", "confirm", "retire",
                                                "rollback", "delete", "graph"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--version", type=int, dest="version")
    sp.add_argument("--status", choices=["provisional", "confirmed", "retired"])
    sp.add_argument("--all", action="store_true", help="every version")
    sp.add_argument("--mermaid", action="store_true")
    sp.add_argument("--dir", help="folder for export")
    sp.add_argument("--name")
    sp.add_argument("--description")
    sp.add_argument("--input", action="append", metavar="KEY=VALUE")
    sp.add_argument("-y", "--yes", action="store_true")
    sp.add_argument("-k", type=int, help="search: how many skills")
    sp.add_argument("--output", help="io: the type of the skill's result")
    sp.add_argument("--requires", action="append", metavar="SKILL", help="io: a skill this one needs first")
    sp.add_argument("--target", type=float, help="calibrate: the success rate selected skills must reach")
    sp.add_argument("--min-n", type=int, dest="min_n", help="calibrate: runs needed at a threshold")
    sp.add_argument("--apply", action="store_true", help="calibrate: store the recommended threshold")
    check_flags(sp)

    sp = add("flow", cmd_flow, "a static workflow from a file, your steps or a workflow of n8n: show | run")
    sp.add_argument("what", choices=["show", "run"])
    sp.add_argument("file")
    sp.add_argument("task", nargs="*")
    sp.add_argument("--input", action="append", metavar="KEY=VALUE")
    sp.add_argument("--mermaid", action="store_true")
    sp.add_argument("-y", "--yes", action="store_true")

    def fb_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-m", "--message", help="what was right or wrong")
        sp.add_argument("--fix", help="the right answer")
        sp.add_argument("--node", help="the op the feedback is about")
        sp.add_argument("--no-learn", action="store_true", help="store it; learn later with `neuronium learn`")
        sp.add_argument("--scope", choices=["personal", "team", "company"],
                        help="whom the lesson is for (default: personal)")

    sp = add("feedback", cmd_feedback, "rate a run: + / - / -1…1 / 1…5")
    sp.add_argument("run")
    sp.add_argument("rating")
    fb_flags(sp)
    sp = add("good", cmd_good, "the last (or a given) run was good")
    sp.add_argument("run", nargs="?", default="last")
    fb_flags(sp)
    sp = add("bad", cmd_bad, "the last (or a given) run was bad — say why with -m, give the answer with --fix")
    sp.add_argument("run", nargs="?", default="last")
    fb_flags(sp)

    for name, func, text in (("redo", cmd_redo, "one more attempt at the last (or a given) result: -m what to change"),
                             ("auto", cmd_auto, "improve the result until its checklist reaches the target")):
        sp = add(name, func, text)
        sp.add_argument("run", nargs="?", default="last")
        sp.add_argument("-m", "--message", help="what to change")
        sp.add_argument("--target", type=float, help="the share of wants to reach once every must passes (0…1)")
        sp.add_argument("--max-iter", type=int, dest="max_iter", help="attempts at most")
        check_flags(sp)
    sp = add("ways", cmd_ways, "do the task of the last (or a given) run again in other ways and keep the best "
             "answer (costs up to three more runs)")
    sp.add_argument("run", nargs="?", default="last")
    sp = add("accept", cmd_accept, "accept the last (or a given) result as right")
    sp.add_argument("run", nargs="?", default="last")
    sp.add_argument("-m", "--message", help="why")
    sp.add_argument("--scope", choices=["personal", "team", "company"])
    sp = add("checklist", cmd_checklist, "a run's checklist and verdicts; --must/--want to judge it by new items")
    sp.add_argument("run", nargs="?", default="last")
    check_flags(sp)
    sp.add_argument("--mark", action="append", metavar="ITEM=yes|no", help="your own verdict on an item")
    sp.add_argument("--generate", action="store_true", help="let a model write the checklist")

    sp = add("learn", cmd_learn, "learn from pending feedback; review what the learner proposed")
    sp.add_argument("run", nargs="?")
    sp.add_argument("--list", action="store_true", help="list proposals")
    sp.add_argument("--status", choices=["pending", "applied", "accepted", "rejected"])
    sp.add_argument("--show", metavar="ID")
    sp.add_argument("--accept", metavar="ID")
    sp.add_argument("--reject", metavar="ID")
    sp.add_argument("--reason")

    sp = add("playbook", cmd_playbook, "lessons learned: list | add SECTION TEXT | retire ID | restore ID")
    sp.add_argument("what", nargs="?", choices=["list", "add", "retire", "restore"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--all", action="store_true")

    sp = add("eval", cmd_eval, "eval suites: list | run SUITE | add SUITE --task --check")
    sp.add_argument("what", nargs="?", choices=["list", "run", "add"])
    sp.add_argument("suite", nargs="?")
    sp.add_argument("--task")
    sp.add_argument("--check", action="append", metavar="TYPE=VALUE",
                    help="contains=… not_contains=… regex=… equals=… similar=… min_len=N max_len=N "
                         "json_field=PATH=VALUE judge=criteria")
    sp.add_argument("--skill")

    sp = add("runs", cmd_runs, "recent runs")
    sp.add_argument("-n", "--limit", type=int, default=20)
    sp.add_argument("--all", action="store_true", help="include sub-runs")
    sp.add_argument("--kind")

    sp = add("trace", cmd_trace, "what a run did: the tree of runs and their realized graphs")
    sp.add_argument("run", nargs="?", default="last")
    sp.add_argument("--mermaid", action="store_true")
    sp.add_argument("--events", action="store_true", help="every event")
    sp.add_argument("--thoughts", action="store_true", help="the reasoning graphs")

    add_watch(add)

    sp = add("serve", cmd_serve, "serve the HTTP API (for a UI or a service)")
    sp.add_argument("--host")
    sp.add_argument("--port", type=int)
    sp.add_argument("--cors", help="allowed origin for browsers (e.g. http://localhost:5173)")
    sp.add_argument("--allow-remote", action="store_true", help="bind a non-loopback address (needs a token)")

    sp = add("setup", cmd_setup, "set up the agent by questions: a model, web search, voice messages and a Telegram bot; "
                                 "`setup slack`: a Slack app")
    sp.add_argument("part", nargs="?", choices=["slack", "telegram"], help="only this messenger")

    sp = add("telegram", cmd_telegram, "the agent in your Telegram: check | pair | run (long polling, no public "
                                       "address; the token from @BotFather in TELEGRAM_BOT_TOKEN)")
    sp.add_argument("what", choices=["check", "pair", "run"])

    sp = add("slack", cmd_slack, "the company's employees in your Slack: manifest | check | run (Socket Mode, no public "
                                 "address; an app's two tokens in SLACK_BOT_TOKEN and SLACK_APP_TOKEN)")
    sp.add_argument("what", choices=["manifest", "check", "run"])
    sp.add_argument("--employee", metavar="ID", help="manifest: for an employee's own bot, with its name")

    sp = add("mcp", cmd_mcp, "MCP: `mcp serve` runs neuronium as an MCP server on stdio; `mcp list` shows clients")
    sp.add_argument("what", choices=["serve", "list"])

    sp = add("export", cmd_export, "export trajectories (JSONL) of good runs for fine-tuning")
    sp.add_argument("what", choices=["trajectories"])
    sp.add_argument("--min-score", type=float, default=0.8)
    sp.add_argument("--limit", type=int, default=1000)
    sp.add_argument("-o", "--output")

    sp = add("config", cmd_config, "show | get KEY | set KEY VALUE | path")
    sp.add_argument("what", nargs="?", choices=["show", "get", "set", "path"])
    sp.add_argument("args", nargs="*")

    sp = add("doctor", cmd_doctor, "check the setup: model and embeddings (one tiny call each), keys, MCP servers")
    sp.add_argument("--mcp", action="store_true", help="also start the MCP servers")
    sp.add_argument("--no-call", action="store_true", help="check the configuration only; do not call the model")

    sp = add("tools", cmd_tools, "the tools the agent can call, with their risk and permission")
    sp.add_argument("--source")

    sp = add("harness", cmd_harness, "harness variants per task type (the self-tuning bandit)")
    sp.add_argument("what", nargs="?", choices=["list", "set"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--type")
    sp.add_argument("--all", action="store_true")

    sp = add("bench", cmd_bench, "harness variants over a suite, with intervals: run SUITE --arm NAME=JSON | "
                                 "list | show ID")
    sp.add_argument("what", nargs="?", choices=["run", "list", "show"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--arm", action="append", metavar="NAME=JSON", help="a variant: its name and harness settings")
    sp.add_argument("--repeat", type=int, default=1, help="run every case this many times per arm")
    sp.add_argument("--no-cache", action="store_true", help="ask the model afresh (no response cache)")
    sp.add_argument("-n", "--limit", type=int, default=20)

    sp = add("experiment", cmd_experiment, "slow metrics from people's verdicts: new HYPOTHESIS --arm … | list | "
                                           "show ID | decide ID | stop ID")
    sp.add_argument("what", nargs="?", choices=["new", "list", "show", "decide", "stop"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--arm", action="append", metavar="NAME=JSON", help="a variant (the first is the control)")
    sp.add_argument("--type", help="only runs of this task type")
    sp.add_argument("--metric", choices=["accept_rate", "checklist_pass", "score"], default="accept_rate")
    sp.add_argument("--min-n", type=int, default=20, help="measured runs per variant before a decision")
    sp.add_argument("--status", choices=["running", "decided", "stopped"])
    sp.add_argument("--apply", action="store_true", help="add the winner's settings as a harness variant for the task type")
    sp.add_argument("--force", action="store_true", help="decide before every variant has enough runs")
    sp.add_argument("--reason")

    sp = add("records", cmd_records, "typed business records on two time axes: schema | put | update | end | retract "
                                     "| confirm | link | unlink | get | find | history | ask | audit | alarms | "
                                     "settle | import | project")
    sp.add_argument("what", nargs="?", choices=RECORD_ACTIONS)
    sp.add_argument("args", nargs="*")
    sp.add_argument("--use", metavar="SCHEMA", help="schema: type the records by \"demo\" or a schema file")
    sp.add_argument("--from", dest="valid_from", metavar="DATE", help="holds from this date (default now)")
    sp.add_argument("--to", dest="valid_to", metavar="DATE", help="holds until this date (default open)")
    sp.add_argument("--at", metavar="DATE", help="as it held on this date (default now)")
    sp.add_argument("--known", metavar="DATE", help="as it was known on this date (default now)")
    sp.add_argument("--id", help="put: the record's id when its type has no key attribute")
    sp.add_argument("--source", help="where the fact comes from (a system, a document, a person)")
    sp.add_argument("--note")
    sp.add_argument("--status", choices=["open", "confirmed", "dismissed"])
    sp.add_argument("--check", help="alarms: the precision of one check (or a family: answer-enum)")
    sp.add_argument("--reason")
    sp.add_argument("-n", "--limit", type=int, default=200)

    sp = add("journal", cmd_journal, "the decision journal: list | show ID | export | revoke ID | stats")
    sp.add_argument("what", nargs="?", choices=["list", "show", "export", "revoke", "stats"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--run", help="only entries about this run")
    sp.add_argument("--action", help="only this action (accept, reject, edit, approve, rollback …)")
    sp.add_argument("--origin", choices=["human", "agent", "simulated"])
    sp.add_argument("--effective", action="store_true", help="leave out superseded entries and revocations")
    sp.add_argument("-n", "--limit", type=int, default=50)
    sp.add_argument("-o", "--output", help="export to this file (JSON lines)")
    sp.add_argument("--reason")

    sp = add("plugins", cmd_plugins, "plug-ins from the family: list | artifacts | compile NAME | admit ID | "
                                     "rollback ID | show ID | predict NAME RUN… | simulate NAME APP.json")
    sp.add_argument("what", nargs="?", choices=["list", "artifacts", "compile", "admit", "rollback", "show",
                                                "predict", "simulate"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--status", choices=["pending", "active", "rejected", "rolled_back"])
    sp.add_argument("--force", action="store_true", help="admit without the gate (a person's override, journaled)")
    sp.add_argument("--persona", help="predict/simulate: the persona's id")
    sp.add_argument("--as-of", dest="as_of", metavar="DATE", help="predict/simulate: the persona as of this date")
    sp.add_argument("--reason")

    sp = add("process", cmd_process, "static processes pinned to a skill version: new NAME --skill S (or --from FILE) "
                                     "| list | show NAME | run NAME [TASK] | propose | shadow | compare | approve | "
                                     "reject | rollback | heal | drift")
    sp.add_argument("what", nargs="?", choices=PROCESS_ACTIONS)
    sp.add_argument("args", nargs="*")
    sp.add_argument("--skill", help="new: the skill the process runs")
    sp.add_argument("--from", dest="file", metavar="FILE",
                    help="new/propose: the steps, laid out by hand in a file (docs/BY-HAND.md), or a workflow of n8n "
                         "(docs/N8N.md)")
    sp.add_argument("--version", type=int, help="new/propose: the skill version (default: its current one)")
    sp.add_argument("--description")
    sp.add_argument("--input", action="append", metavar="KEY=VALUE", help="run: an input (KEY=@file reads a file)")
    sp.add_argument("--no-shadow", action="store_true", help="propose: keep the new version a draft")
    sp.add_argument("--force", action="store_true", help="approve without enough shadow pairs (journaled)")
    sp.add_argument("--window", type=int, help="drift: compare the last N runs with the earlier ones")
    sp.add_argument("--reason")

    sp = add("connect", cmd_connect, "sign in to a service for the steps of processes: connect NAME (telegram, google, a "
                                     "name of yours); without a name: what is connected")
    sp.add_argument("name", nargs="?", help="an app (neuronium apps), or a name of yours for a connection")
    sp.add_argument("--app", help="the app, when the connection is called otherwise")
    sp.add_argument("--how", help="the way to sign in, when there are several")
    sp.add_argument("--check", action="store_true", help="ask the service whether it takes the connection (all of them without a name)")
    sp.add_argument("--remove", action="store_true", help="remove the connection and its secrets")
    sp.add_argument("--lang", choices=["en", "ru"], help="the language of the questions (default: the terminal's)")

    sp = add("apps", cmd_apps, "the services that steps of processes can work with; apps NAME: what can be done there")
    sp.add_argument("name", nargs="?")
    sp.add_argument("--lang", choices=["en", "ru"])

    sp = add("security", cmd_security, "the security suite: probe (injection attack success rate) | scan TEXT | list")
    sp.add_argument("what", nargs="?", choices=["probe", "scan", "list"])
    sp.add_argument("args", nargs="*")
    sp.add_argument("--skill", help="probe: run the probes as this skill")

    sp = add("desktop", cmd_desktop, "Computer Use: status | stop (the kill switch, from any terminal) | reset | "
                                     "demo (the mock desktop, a scripted stand-in)")
    sp.add_argument("what", nargs="?", choices=["status", "stop", "reset", "demo"])
    sp.add_argument("--approve", choices=["ask", "yes", "no"], default="ask",
                    help="demo: who answers the person's questions (yes or no: for the mock desktop only)")

    add_commands(add)
    add("info", cmd_info, "workspace, model and memory at a glance")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "fn", None):
        parser.print_help(sys.stderr)
        return 2
    app = App(args)
    try:
        return int(args.fn(app) or 0)
    except KeyboardInterrupt:
        _err("interrupted")
        return 130
    except (KeyError, ValueError, FileNotFoundError, PermissionError) as exc:  # the last: ``company.Refused`` too
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        _err(f"neuronium: {message}")
        return 1
    except BrokenPipeError:  # whoever read the output has enough of it (``| head``): an end, not an error
        with contextlib.suppress(OSError, ValueError):  # and nothing more is written there as Python ends
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 141  # what a shell shows for a program that ends this way
    finally:
        app.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
