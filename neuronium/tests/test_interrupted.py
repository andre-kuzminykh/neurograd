"""Runs a restart orphaned: a run left ``running`` by a process that is gone becomes ``interrupted`` when an
engine opens the workspace, with an event that says why and when, and its stream ends instead of idling."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from neuronium import Engine
from neuronium.serve.http import Api

TOKEN = "test-token-123"
SRC = str(Path(__file__).resolve().parents[1] / "src")

# a server that starts a run tree and dies in the middle of it: no close, no run.end, the process just ends
DIES = """
import os, sys
sys.path.insert(0, sys.argv[1])
from neuronium import Engine
e = Engine(sys.argv[2], config={}, env={})
rid = e.runs.start("a long task", kind="agent")
e.runs.start("a step of it", kind="skill", parent_id=rid, depth=1)
e.store.insert("approvals", {"id": "apr_1", "run_id": rid, "node": "w", "kind": "tool", "prompt": "write?",
                             "status": "pending", "created": "2026-01-01T00:00:00+00:00"})
print(rid, flush=True)
os._exit(0)
"""


def _orphan(root: Path) -> str:
    """A run tree a server left behind when its process ended: the rows say ``running``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NEURONIUM_", "NEUROGRAD_"))}
    out = subprocess.run([sys.executable, "-c", DIES, SRC, str(root)], capture_output=True, text=True, env=env,
                         timeout=60, check=True)
    return out.stdout.strip().splitlines()[-1]


def _drain(resp, seconds: float = 3.0) -> tuple[bool, str]:
    """Read an SSE body in a thread; (finished, text). A stream that idles on keep-alive never finishes."""
    out: list[bytes] = []
    t = threading.Thread(target=lambda: out.extend(resp.stream), daemon=True)
    t.start()
    t.join(seconds)
    return not t.is_alive(), b"".join(out).decode()


def test_a_run_orphaned_by_a_restart_is_interrupted_and_its_stream_ends(tmp_path: Path) -> None:
    rid = _orphan(tmp_path)
    e = Engine(tmp_path, config={}, env={})  # the server starts again
    try:
        run = e.runs.get(rid)
        assert run["status"] == "interrupted" and run["ended"]
        assert all(c["status"] == "interrupted" for c in e.runs.children(rid))
        events = e.events.of_tree(rid)
        note = [ev for ev in events if ev["type"] == "run.interrupted" and ev["run_id"] == rid]
        assert len(note) == 1 and "restart" in note[0]["data"]["reason"] and note[0]["ts"]
        assert events[-1]["type"] == "run.end" and events[-1]["run_id"] == rid
        assert events[-1]["data"]["status"] == "interrupted"
        assert e.store.one("SELECT status FROM approvals WHERE id='apr_1'")["status"] == "expired"
        assert e.interrupted == [rid]

        api = Api(e, token=TOKEN)
        resp = api.dispatch("GET", f"/v1/runs/{rid}/stream", b"", {"Authorization": f"Bearer {TOKEN}"})
        finished, text = _drain(resp)
        assert finished, "the stream of an interrupted run idles on keep-alive"
        kinds = [line[7:] for line in text.splitlines() if line.startswith("event: ")]
        assert kinds[-2:] == ["run.end", "end"] and "run.interrupted" in kinds
        last = json.loads([ln[6:] for ln in text.splitlines() if ln.startswith("data: ")][-2])
        assert last["data"]["status"] == "interrupted"
    finally:
        e.close()


def test_a_row_without_an_executor_is_an_orphan(tmp_path: Path) -> None:
    rid = _orphan(tmp_path)
    with Engine(tmp_path, config={}, env={}) as e:
        e.store.execute("UPDATE runs SET status='running', owner=NULL WHERE id=?", [rid])  # a row from before 1.0
        assert e.runs.interrupt_orphans() == [rid]
        note = [ev for ev in e.events.of_tree(rid) if ev["type"] == "run.interrupted" and ev["run_id"] == rid]
        assert note[-1]["data"]["detail"] == "no executor was recorded for it"
        assert e.runs.interrupt_orphans() == []  # only a running run moves, so it is interrupted once


def test_a_run_this_process_executes_is_left_alone(tmp_path: Path) -> None:
    with Engine(tmp_path, config={}, env={}) as first:
        ctx = first.open_run("still working")
        with Engine(tmp_path, config={}, env={}) as second:  # another engine on the workspace, same process
            assert second.interrupted == [] and second.runs.get(ctx.run_id)["status"] == "running"
        first.close_run(ctx, "ok", output="done")
        assert first.runs.get(ctx.run_id)["status"] == "ok"


def test_a_run_of_another_living_process_is_left_alone(tmp_path: Path) -> None:
    with Engine(tmp_path, config={}, env={}) as e:
        rid = e.runs.start("elsewhere", kind="agent")
        host = e.runs.get(rid)["owner"].split(":", 1)[0]
        e.store.execute("UPDATE runs SET owner=? WHERE id=?", [f"{host}:{os.getppid()}:abc123", rid])
        e.runs.end(rid, "ok")  # leaves this process's registry; the row is reset below
        e.store.execute("UPDATE runs SET status='running', ended=NULL WHERE id=?", [rid])
        assert e.runs.interrupt_orphans() == [] and e.runs.get(rid)["status"] == "running"
