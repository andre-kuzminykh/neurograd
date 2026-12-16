"""Print the τ²-bench conversations a pilot recorded, to read why a task passed or failed.

For each task and arm: the reward and what it was made of, what the task expected (its actions, what the agent had
to say, its written assertions), the judge's verdict on each assertion (retail), the check before writes' decisions
with what it said to do instead and the turns that failed (Neuronium's row), and every message, with the tool calls
and what they returned. ``--trial k`` shows the k-th run of each task (``--trials`` of the driver; 0, the first, by
default). ``--all`` shows every task the label ran; ``--brief`` puts each tool call on one line in place of the
messages, and ends with each arm's totals, to see a whole pilot's pattern at once. It reads the pilot's files and τ²'s task file only: no
model, no network, no τ² install, so the host's own Python 3.10 runs it.

    python3 -m benchmarks.tau2_show --label ab-gpt-4.1-mini-guard-judge-gpt-5-mini-heldout --tasks 0,3,5,12,40
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from . import ROOT

PILOT = ROOT / "results" / "pilot"


def clip(text: Any, width: int) -> str:
    """One line of at most ``width`` characters (0: whole), saying how much was cut."""
    s = " ".join(str(text if text is not None else "").split())
    return s if not width or len(s) <= width else f"{s[:width]} … [+{len(s) - width} chars]"


def run_name(tid: str, trial: int) -> str:
    """A run's name in the driver's files: the task's id, then the trial's number after the first (as
    ``tau2_agent.run_name``, kept here so this file needs nothing but the standard library)."""
    return tid if not trial else f"{tid}.t{trial}"


def file_name(run: str) -> str:
    """A conversation's file name for its run name, as ``tau2_agent.file_name`` writes it (telecom's ids are not safe
    file names)."""
    if re.fullmatch(r"[\w.-]+", run, re.ASCII):
        return run
    safe = re.sub(r"[^\w.-]+", "_", run, flags=re.ASCII).strip("_")[:120]
    return f"{safe}-{hashlib.sha256(run.encode('utf-8')).hexdigest()[:8]}"


def load_rows(path: Path) -> dict[str, dict[str, Any]]:
    """The arm's rows by run name; a run made again keeps its last row, as the report does."""
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[run_name(str(row.get("id")), int(row.get("trial") or 0))] = row
    return out


def load_tasks(tau2: Path, domain: str) -> dict[str, dict[str, Any]]:
    path = tau2 / "data" / "tau2" / "domains" / domain / "tasks.json"
    return {str(t["id"]): t for t in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}


def expected(task: dict[str, Any] | None, width: int) -> list[str]:
    """What the task's grader looks for."""
    if not task:
        return ["  (not in τ²'s task file: see --tau2 and --domain)"]
    crit = task.get("evaluation_criteria") or {}
    out = [f"  basis: {', '.join(crit.get('reward_basis') or [])}"]
    for a in crit.get("actions") or []:
        out.append(f"  action: {a.get('name')}({clip(json.dumps(a.get('arguments'), ensure_ascii=False), width)})")
    for c in crit.get("communicate_info") or []:
        out.append(f"  must say: {clip(c, width)}")
    for n in crit.get("nl_assertions") or []:
        out.append(f"  assertion: {clip(n, width)}")
    purpose = (task.get("description") or {}).get("purpose")
    if purpose:
        out.append(f"  purpose: {clip(purpose, width)}")
    return out


def messages(sim: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """The conversation in order, with a tool batch's results each on its own."""
    for m in sim.get("messages") or []:
        yield from (m.get("tool_messages") or [m])


def conversation(sim: dict[str, Any], width: int, tool_width: int) -> list[str]:
    out = []
    for i, m in enumerate(messages(sim)):
        role = m.get("role")
        if role == "tool":
            flag = " ERROR" if str(m.get("error")).lower() == "true" else ""
            out.append(f"  [{i}] ← tool{flag}: {clip(m.get('content'), tool_width)}")
            continue
        if m.get("content"):
            out.append(f"  [{i}] {role}: {clip(m.get('content'), width)}")
        for c in m.get("tool_calls") or []:
            args = json.dumps(c.get("arguments"), ensure_ascii=False)
            out.append(f"  [{i}] {role} → {c.get('name')}({clip(args, width)})")
    return out


def calls(sim: dict[str, Any], width: int) -> list[str]:
    """Each tool call of the conversation on one line, marked where the tool answered with an error; the customer's
    own (telecom's phone) marked as theirs."""
    failed = {m["id"] for m in messages(sim) if m.get("role") == "tool" and m.get("id")
              and str(m.get("error")).lower() == "true"}
    return [f"  {'customer ' if m.get('role') == 'user' else ''}call: {c.get('name')}"
            f"({clip(json.dumps(c.get('arguments'), ensure_ascii=False), width)})"
            + (" → ERROR" if c.get("id") and c["id"] in failed else "")
            for m in messages(sim) for c in m.get("tool_calls") or []]


def show(label: str, domain: str, arms: list[str], tids: list[str], tau2: Path, width: int,
         tool_width: int, trial: int = 0, brief: bool = False) -> str:
    base = f"tau2-{domain}-{label}"
    tasks = load_tasks(tau2, domain)
    rows = {arm: load_rows(PILOT / f"{base}-{arm}.jsonl") for arm in arms}
    if not tids:  # every task the label ran in this trial, in τ²'s order
        tids = sorted({str(r.get("id")) for arm_rows in rows.values() for r in arm_rows.values()
                       if int(r.get("trial") or 0) == trial}, key=lambda t: (len(t), t))
    lines: list[str] = []
    totals = {arm: {"runs": 0, "passed": 0, "database as expected": 0, "assertions all met": 0,
                    "checks held back": 0, "checks": 0, "failed turns": 0, "failed calls": 0} for arm in arms}
    for tid in tids:
        run = run_name(tid, trial)
        lines += ["", f"=== task {tid}" + (f", trial {trial}" if trial else "") + " ===", "expected:",
                  *expected(tasks.get(tid), width)]
        for arm in arms:
            row = rows[arm].get(run)
            path = PILOT / f"{base}-{arm}" / f"{file_name(run)}.json"
            if row is None and not path.exists():
                lines += ["", f"--- {arm}: not run"]
                continue
            row = row or {}
            sim = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            info = sim.get("reward_info") or {}
            t = totals[arm]
            t["runs"] += 1
            t["passed"] += row.get("reward") == 1.0
            t["database as expected"] += (info.get("db_check") or {}).get("db_match") is True
            t["assertions all met"] += bool(info.get("nl_assertions")) and all(
                n.get("met") for n in info["nl_assertions"])
            t["checks"] += len(row.get("guards") or [])
            t["checks held back"] += sum(not g.get("allowed") for g in row.get("guards") or [])
            t["failed turns"] += len(row.get("failed_turns") or [])
            t["failed calls"] += len(row.get("errors") or [])
            lines += ["", f"--- {arm}: reward {row.get('reward')}, {row.get('termination')}, "
                          f"{row.get('model_calls')} model calls, ${row.get('agent_cost')} agent"]
            if info.get("reward_breakdown"):
                lines.append(f"  breakdown: {json.dumps(info['reward_breakdown'])}")
            if brief and row.get("purposes"):
                lines.append("  model calls by purpose: " + ", ".join(
                    f"{k} {v}" for k, v in sorted(row["purposes"].items(), key=lambda kv: (-kv[1], kv[0]))))
            db = info.get("db_check") or {}
            if db:
                lines.append(f"  database as expected: {db.get('db_match')}")
            for x in info.get("env_assertions") or []:  # telecom: the phone's and the records' state at the end
                a = x.get("env_assertion") or {}
                lines.append(f"  state {a.get('env_type')}.{a.get('func_name')}"
                             f"({clip(json.dumps(a.get('arguments') or {}), width)}) == {a.get('assert_value', True)}: "
                             f"{x.get('met')}")
            for c in info.get("communicate_checks") or []:
                lines.append(f"  said {clip(c.get('info'), width)!r}: {c.get('met')}")
            for n in info.get("nl_assertions") or []:  # τ²'s judge, on what the agent said (retail)
                lines.append(f"  judged {clip(n.get('nl_assertion'), width)!r}: {n.get('met')} — "
                             f"{clip(n.get('justification'), width)}")
            for g in row.get("guards") or []:
                verdict = "allowed" if g.get("allowed") else "HELD BACK"
                lines.append(f"  check before write: {verdict} {clip(g.get('action'), width)} — "
                             f"{clip(g.get('reason'), width)}")
                if g.get("instead"):
                    lines.append(f"    instead: {clip(g['instead'], width)}")
                if g.get("error"):
                    lines.append(f"    error: {clip(g['error'], width)}")
            for x in row.get("errors") or []:  # a failed tool call, or a check's model call that failed
                what = f"checklist {x['checklist']}" if x.get("checklist") else f"call {x.get('tool')}"
                lines.append(f"  failed {what}: {clip(x.get('error'), width)}")
            for f in row.get("failed_turns") or []:
                lines.append(f"  failed turn: {clip(f, width)}")
            if row.get("error"):
                lines.append(f"  error: {clip(row['error'], width)}")
            if not sim:
                lines.append("  (no conversation file)")
            else:
                lines += calls(sim, tool_width) if brief else conversation(sim, width, tool_width)
    if brief:
        lines += ["", "=== totals ==="] + [f"{arm}: " + ", ".join(f"{k} {v}" for k, v in t.items())
                                           for arm, t in totals.items()]
    return "\n".join(lines).lstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="the pilot's label, as tau2_ab.sh prints it")
    ap.add_argument("--tasks", default="", help="task ids, comma-separated")
    ap.add_argument("--all", action="store_true", help="every task the label ran")
    ap.add_argument("--brief", action="store_true", help="tool calls on one line each, no messages; totals at the end")
    ap.add_argument("--arms", default="neuronium,standard", help="the arms to show, comma-separated (neuronium, "
                    "standard, checked)")
    ap.add_argument("--domain", default="airline", help="airline, retail or telecom")
    ap.add_argument("--trial", type=int, default=0, help="which run of each task (0: the first)")
    ap.add_argument("--tau2", default=os.path.join(os.environ.get("TAU2_WORK", os.path.expanduser("~/tau2-ab")),
                                                   "tau2-bench"), help="τ²'s checkout, for the tasks' expectations")
    ap.add_argument("--width", type=int, default=600, help="characters of a message shown (0: all)")
    ap.add_argument("--tool-width", type=int, default=300, help="characters of a tool's result shown (0: all)")
    a = ap.parse_args(argv)
    if not a.tasks and not a.all:
        ap.error("give --tasks or --all")
    text = show(a.label, a.domain, [x for x in a.arms.split(",") if x], [x for x in a.tasks.split(",") if x],
                Path(a.tau2), a.width, a.tool_width, a.trial, a.brief)
    print(text, end="")
    return text


if __name__ == "__main__":  # pragma: no cover
    main()
