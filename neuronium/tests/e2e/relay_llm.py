"""Put a live answerer — a person, or an agent such as a coding assistant — behind Neuronium's model API.

A live acceptance run: the engine talks to a real OpenAI-/Anthropic-compatible endpoint (the HTTP layer of
``fake_llm``), but every request is written to a queue folder and answered by whoever reads it. Nothing is
scripted: what comes back is what the answerer wrote. It is slow, and not for CI; the deterministic journeys
are ``test_e2e_*.py``.

    python tests/e2e/relay_llm.py serve Q                  # prints: base_url http://127.0.0.1:PORT/v1
    python tests/e2e/relay_llm.py start Q ask --cwd PROJECT -- python -m neuronium ask "Who founded Acme?"
    python tests/e2e/relay_llm.py next Q                   # the oldest unanswered request, as the model sees it
    python tests/e2e/relay_llm.py answer Q 0001 <<'EOF'
    Jane Roe founded Acme Corp [1].
    EOF
    python tests/e2e/relay_llm.py answer Q 0002 --call fs_read '{"path": "notes.txt"}'
    python tests/e2e/relay_llm.py log Q                    # every request with its answer, for the record

``next`` blocks until a request is waiting or a started job has finished (then it prints the job's exit code
and the end of its output), or until ``--wait`` seconds pass. Point the project at the relay with
``{"model": {"provider": "vllm", "name": "<label>", "base_url": "<base_url>", "timeout": 1800}}``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_llm import JSON_PURPOSES, Call, FakeLLM  # noqa: E402

REPO = Path(__file__).resolve().parents[2] / "src"


class Relay(FakeLLM):
    """The fake model's HTTP layer with a queue folder in place of its scripted brain."""

    def __init__(self, folder: Path, *, wait: float = 1800.0) -> None:
        super().__init__()
        self.folder = folder
        self.wait = wait
        folder.mkdir(parents=True, exist_ok=True)
        self.count = len(list(folder.glob("*.request.json")))

    def think(self, call: Call) -> tuple[str, list[dict[str, Any]]] | None:
        with self.lock:
            self.count += 1
            rid = f"{self.count:04d}"
        request = {"id": rid, "api": call.api, "purpose": call.purpose, "json": call.json, "model": call.model,
                   "system": call.system, "turns": call.turns, "tools": call.specs, "asked": time.time()}
        write(self.folder / f"{rid}.request.json", json.dumps(request, ensure_ascii=False, indent=1))
        answer = self.folder / f"{rid}.answer.json"
        deadline = time.monotonic() + self.wait
        while not answer.exists():
            if time.monotonic() > deadline:
                return None  # the engine sees an error, as from a model that never answered
            time.sleep(0.2)
        data = json.loads(answer.read_text(encoding="utf-8"))
        calls = [{"id": f"call_{rid}_{i}", "name": c["name"], "arguments": c.get("arguments") or {}}
                 for i, c in enumerate(data.get("tool_calls") or [], 1)]
        call.reply, call.tool_calls = str(data.get("text") or ""), calls
        self.record(call)
        return call.reply, calls


def write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)  # atomic: the other side never reads half a file


def render(req: dict[str, Any], folder: Path | str = "Q") -> str:
    """The request as the model sees it, plus how to reply (to the queue ``folder``)."""
    wants_json = req["json"] or req["purpose"] in JSON_PURPOSES
    out = [f"=== request {req['id']} · {req['api']} · model label {req['model']!r} · "
           f"purpose (guessed from the prompt): {req['purpose']}" + (" · reply with ONE JSON object only"
                                                                     if wants_json else "") + " ==="]
    if req["system"]:
        out += ["--- system ---", req["system"]]
    for t in req["turns"]:
        head = f"--- {t['role']} ---"
        if t.get("tool_calls"):
            head += " (tool calls: " + "; ".join(f"{c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}"
                                                for c in t["tool_calls"]) + ")"
        out += [head, t.get("text") or ""]
    if req["tools"]:
        out.append("--- tools you may call (answer with --call NAME 'JSON-ARGS', repeatable; text optional) ---")
        for spec in req["tools"]:  # the whole schema, as a model is sent it: fields, allowed values, required
            params = (spec.get("parameters") or {}).get("properties") or {}
            args = ", ".join(f"{k}: {(v or {}).get('type', 'any')}" for k, v in params.items())
            out.append(f"- {spec['name']}({args}) — {spec.get('description', '')}")
            if _nested(spec.get("parameters") or {}):
                out.append("  parameters: " + json.dumps(spec["parameters"], ensure_ascii=False))
    out.append(f"=== answer: python tests/e2e/relay_llm.py answer {folder} {req['id']} <<'EOF' ... EOF ===")
    return "\n".join(out)


def _nested(schema: dict[str, Any]) -> bool:
    """Whether a parameter schema says more than its top-level names and types (descriptions, items, enums)."""
    props = (schema.get("properties") or {}).values()
    return any(set(v or {}) - {"type"} for v in props) or bool(schema.get("required"))


def pending(folder: Path) -> list[dict[str, Any]]:
    out = []
    for path in sorted(folder.glob("*.request.json")):
        rid = path.name.split(".")[0]
        if not (folder / f"{rid}.answer.json").exists():
            out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def finished_jobs(folder: Path) -> list[str]:
    jobs = folder / "jobs"
    return sorted(p.stem for p in jobs.glob("*.exit") if not (jobs / f"{p.stem}.reported").exists()) \
        if jobs.exists() else []


def reported_jobs(folder: Path) -> list[str]:
    jobs = folder / "jobs"
    return sorted(p.stem for p in jobs.glob("*.reported")) if jobs.exists() else []


def job_report(folder: Path, name: str, lines: int, again: bool = False) -> str:
    """A finished job's exit code and the end of its output. Shown again on every later ``next`` once nothing is
    left to answer: an answerer that cut the first report short (``| head``) lost the result with it, and every
    later ``next`` said only "no request yet" (business benchmarks' pilots)."""
    jobs = folder / "jobs"
    code = (jobs / f"{name}.exit").read_text(encoding="utf-8").strip()
    log = (jobs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    tail = "\n".join(log.splitlines()[-lines:])
    return (f"=== job {name} finished{' earlier' if again else ''}: exit {code} · last {lines} line(s) of its "
            f"output ===\n{tail}")


def running_jobs(folder: Path) -> list[str]:
    jobs = folder / "jobs"
    return sorted(p.stem for p in jobs.glob("*.pid") if not (jobs / f"{p.stem}.exit").exists()) \
        if jobs.exists() else []


def cmd_serve(a: argparse.Namespace) -> int:
    relay = Relay(Path(a.folder), wait=a.timeout).start()
    print(f"base_url {relay.base_url}", flush=True)
    (Path(a.folder) / "base_url").write_text(relay.base_url, encoding="utf-8")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        relay.stop()
    return 0


def cmd_start(a: argparse.Namespace) -> int:
    jobs = Path(a.folder) / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    for suffix in ("exit", "reported", "log"):
        (jobs / f"{a.name}.{suffix}").unlink(missing_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env.update(NO_COLOR="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    local = "127.0.0.1,localhost"
    env["NO_PROXY"] = env["no_proxy"] = ",".join(x for x in (local, env.get("NO_PROXY", "")) if x)
    proc = subprocess.Popen(["sh", "-c", '"$@" > "$JOB_LOG" 2>&1; echo $? > "$JOB_EXIT"', "sh", *a.command],
                            cwd=a.cwd or None, env={**env, "JOB_LOG": str(jobs / f"{a.name}.log"),
                                                    "JOB_EXIT": str(jobs / f"{a.name}.exit")},
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    (jobs / f"{a.name}.pid").write_text(str(proc.pid), encoding="utf-8")
    print(f"started job {a.name} (pid {proc.pid}); now run: next")
    return 0


def cmd_next(a: argparse.Namespace) -> int:
    folder = Path(a.folder)
    deadline = time.monotonic() + a.wait
    while True:
        waiting = pending(folder)
        if waiting:
            print(render(waiting[0], folder))
            if len(waiting) > 1:
                print(f"({len(waiting) - 1} more request(s) waiting after this one)")
            return 0
        done = finished_jobs(folder)
        if done:
            for name in done:
                print(job_report(folder, name, a.lines))
                (folder / "jobs" / f"{name}.reported").write_text("", encoding="utf-8")
            return 0
        if not running_jobs(folder) and reported_jobs(folder):  # all over: say so again, the result with it
            for name in reported_jobs(folder):
                print(job_report(folder, name, a.lines, again=True))
            return 0
        if time.monotonic() > deadline:
            running = running_jobs(folder)
            print(f"no request yet; running job(s): {', '.join(running) or 'none'} — run next again")
            return 0
        time.sleep(0.3)


def piped_text(optional: bool) -> str:
    """stdin's text. With tool calls the text is optional: it is read only when stdin has something to read
    within a second (a here-document, a pipe, /dev/null), so an answer of calls alone, run from a shell whose
    stdin stays open, does not wait for ever (it did, in the business benchmarks' pilots)."""
    if not optional:
        return sys.stdin.read()
    if sys.stdin.isatty():
        return ""
    import select

    ready, _, _ = select.select([sys.stdin], [], [], 1.0)
    return sys.stdin.read() if ready else ""


def cmd_answer(a: argparse.Namespace) -> int:
    folder = Path(a.folder)
    if not (folder / f"{a.id}.request.json").exists():
        print(f"no request {a.id}", file=sys.stderr)
        return 2
    calls = []
    for name, args in a.call or []:
        try:
            calls.append({"name": name, "arguments": json.loads(args)})
        except json.JSONDecodeError as exc:
            print(f"--call {name}: arguments are not JSON ({exc})", file=sys.stderr)
            return 2
    text = piped_text(bool(calls))
    write(folder / f"{a.id}.answer.json", json.dumps({"text": text.strip("\n"), "tool_calls": calls,
                                                     "answered": time.time()}, ensure_ascii=False, indent=1))
    print(f"answered {a.id}")
    return 0


def cmd_log(a: argparse.Namespace) -> int:
    folder = Path(a.folder)
    for path in sorted(folder.glob("*.request.json")):
        req = json.loads(path.read_text(encoding="utf-8"))
        ans_path = folder / f"{req['id']}.answer.json"
        ans = json.loads(ans_path.read_text(encoding="utf-8")) if ans_path.exists() else None
        took = f"{ans['answered'] - req['asked']:.0f}s" if ans else "unanswered"
        reply = (ans or {}).get("text", "")
        calls = "; ".join(f"{c['name']} {json.dumps(c['arguments'])}" for c in (ans or {}).get("tool_calls") or [])
        print(f"{req['id']} {req['purpose']:<18} {took:>6}  {(calls or reply)[:150]!r}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="relay_llm", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve the model API; every request becomes a file in FOLDER")
    s.add_argument("folder")
    s.add_argument("--timeout", type=float, default=1800.0, help="seconds to wait for an answer")
    s = sub.add_parser("start", help="run a command in the background, its output kept in FOLDER/jobs")
    s.add_argument("folder")
    s.add_argument("name")
    s.add_argument("--cwd", help="the folder to run the command in")
    s = sub.add_parser("next", help="print the oldest unanswered request, or a finished job")
    s.add_argument("folder")
    s.add_argument("--wait", type=float, default=100.0)
    s.add_argument("--lines", type=int, default=40)
    s = sub.add_parser("answer", help="answer request ID with stdin's text and/or tool calls")
    s.add_argument("folder")
    s.add_argument("id")
    s.add_argument("--call", nargs=2, action="append", metavar=("NAME", "JSON_ARGS"))
    s = sub.add_parser("log", help="every request with its answer")
    s.add_argument("folder")
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in argv:  # start's command: everything after the first separator, untouched
        cut = argv.index("--")
        argv, command = argv[:cut], argv[cut + 1:]
    a = ap.parse_args(argv)
    a.command = command
    if a.cmd == "start" and not command:
        ap.error("start needs a command after --")
    return {"serve": cmd_serve, "start": cmd_start, "next": cmd_next, "answer": cmd_answer, "log": cmd_log}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
