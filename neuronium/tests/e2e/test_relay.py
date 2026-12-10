"""The relay that puts a live answerer behind the model API (``relay_llm.py``): what it shows the answerer, how an
answer is taken, and what it reports as usage. Offline: no server is started and nothing leaves the machine."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from fake_llm import usage
from relay_llm import Relay, render

HERE = Path(__file__).resolve().parent


def _request(rid: str = "0001", tools: list | None = None) -> dict:
    return {"id": rid, "api": "openai", "purpose": "loop", "json": False, "model": "relay", "system": "You help.",
            "turns": [{"role": "user", "text": "Book the flight.", "tool_calls": []}], "tools": tools or [],
            "asked": time.time()}


def test_the_usage_a_relay_reports_counts_the_whole_request_and_the_whole_answer(tmp_path: Path) -> None:
    """Regression: the estimate counted the system prompt and the last message only, so a long tool loop, which
    resends every earlier turn and tool result, looked as cheap as its first turn."""
    relay = Relay(tmp_path / "q", wait=5)
    (tmp_path / "q" / "0001.answer.json").write_text(json.dumps(
        {"text": "", "tool_calls": [{"name": "fs_read", "arguments": {"path": "b" * 400}}]}), encoding="utf-8")
    result = "a line of an earlier tool result\n" * 300
    spec = {"name": "fs_read", "description": "Read a file in the project.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
    body = {"model": "relay", "tools": [{"type": "function", "function": spec}], "messages": [
        {"role": "system", "content": "You help."}, {"role": "user", "content": "Summarize a.txt."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "fs_read", "arguments": '{"path": "a.txt"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": result}, {"role": "user", "content": "Go on."}]}
    status, reply = relay.chat_openai(body, {})
    assert status == 200 and reply["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "fs_read"
    got = reply["usage"]
    assert got["prompt_tokens"] > len(result) // 4  # the earlier tool result is part of what is sent
    assert got["completion_tokens"] > 100  # the answer's tool call is written, though its text is empty
    assert got["total_tokens"] == got["prompt_tokens"] + got["completion_tokens"]
    assert usage("", [], [], "", []) == (1, 1)


def test_an_answer_of_tool_calls_alone_does_not_wait_for_an_open_stdin(tmp_path: Path) -> None:
    """Regression: with ``--call`` and no text, ``answer`` read stdin to its end; run from a shell whose stdin
    stayed open (as an agent's shell does), it never returned and the run behind it waited for ever."""
    q = tmp_path / "q"
    q.mkdir()
    (q / "0001.request.json").write_text(json.dumps(_request()), encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(HERE / "relay_llm.py"), "answer", str(q), "0001", "--call",
                             "fs_read", '{"path": "a.txt"}'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        proc.wait(timeout=30)  # stdin is still open: nothing was written to it and it was not closed
    finally:
        proc.stdin.close()
        out, err = proc.stdout.read(), proc.stderr.read()
        proc.stdout.close()
        proc.stderr.close()
    assert proc.returncode == 0, err
    assert "answered 0001" in out
    answer = json.loads((q / "0001.answer.json").read_text(encoding="utf-8"))
    assert answer["text"] == "" and answer["tool_calls"] == [{"name": "fs_read", "arguments": {"path": "a.txt"}}]


def test_a_text_answer_still_reads_the_whole_of_stdin(tmp_path: Path) -> None:
    q = tmp_path / "q"
    q.mkdir()
    (q / "0002.request.json").write_text(json.dumps(_request("0002")), encoding="utf-8")
    done = subprocess.run([sys.executable, str(HERE / "relay_llm.py"), "answer", str(q), "0002"],
                          input="Booked.\nYour confirmation is ABC123.\n", capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    answer = json.loads((q / "0002.answer.json").read_text(encoding="utf-8"))
    assert answer == {**answer, "text": "Booked.\nYour confirmation is ABC123.", "tool_calls": []}


def test_the_answerer_sees_a_tools_whole_schema_where_it_says_more_than_names_and_types() -> None:
    """Regression: only top-level names and types were shown, so the answerer of an airline run never saw a
    nested object's fields, the values a field allows or which fields are required."""
    plain = {"name": "fs_read", "description": "Read a file.",
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
    nested = {"name": "book_reservation", "description": "Book a reservation.", "parameters": {
        "type": "object", "required": ["cabin", "passengers"], "properties": {
            "cabin": {"type": "string", "enum": ["basic_economy", "economy", "business"]},
            "passengers": {"type": "array", "items": {"type": "object", "properties": {
                "first_name": {"type": "string"}, "dob": {"type": "string", "description": "YYYY-MM-DD"}}}}}}}
    shown = render(_request(tools=[plain, nested]))
    assert "- fs_read(path: string) — Read a file." in shown
    lines = shown.splitlines()
    assert not any(line.startswith("  parameters:") and "path" in line for line in lines)  # nothing more to say
    schema = next(line for line in lines if line.startswith("  parameters:") and "cabin" in line)
    assert json.loads(schema.split(":", 1)[1]) == nested["parameters"]


def test_next_shows_a_finished_jobs_result_again_once_nothing_is_left(tmp_path: Path) -> None:
    """Regression: the finished job's report was shown once; an answerer that cut it short (``| head -c 3000``)
    lost the reward line, and every later ``next`` said only "no request yet; running job(s): none"."""
    jobs = tmp_path / "q" / "jobs"
    jobs.mkdir(parents=True)
    (jobs / "job.pid").write_text("1", encoding="utf-8")
    (jobs / "job.exit").write_text("0\n", encoding="utf-8")
    (jobs / "job.log").write_text("step 1\nairline 38: reward 1.0 (user_stop)\n", encoding="utf-8")

    def next_() -> str:
        return subprocess.run([sys.executable, str(HERE / "relay_llm.py"), "next", str(tmp_path / "q"), "--wait", "5"],
                              capture_output=True, text=True, timeout=30, check=False).stdout

    first, again = next_(), next_()
    assert first.startswith("=== job job finished: exit 0") and "reward 1.0" in first
    assert again.startswith("=== job job finished earlier: exit 0") and "reward 1.0" in again
