"""A model of your own on your own server (vLLM, SGLang, llama.cpp, Ollama, TGI…), reached as an OpenAI-compatible
endpoint: tool calls the server left in the text are read from there, reasoning is dropped from the answer, and a
whole task runs against a local stand-in for such a server."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from neuronium.models.base import Message, ModelRequest, ToolSpec, strip_think
from neuronium.models.openai_compat import OpenAICompatModel
from neuronium.models.router import build_model

READ = ToolSpec("fs_read", "read a file", {"type": "object", "properties": {"path": {"type": "string"}},
                                           "required": ["path"]})
LIST = ToolSpec("fs_list", "list a folder", {"type": "object", "properties": {"path": {"type": "string"},
                                                                             "depth": {"type": "integer"}}})


def answer(content: str, tools: list[ToolSpec] | None = None, finish: str = "stop"):
    """What the model makes of a server that answered ``content`` with no parsed tool calls."""
    def send(url, headers, body, timeout):
        return 200, json.dumps({"choices": [{"message": {"role": "assistant", "content": content},
                                             "finish_reason": finish}]}).encode(), {}
    model = OpenAICompatModel("qwen", "http://localhost:8000/v1", transport=send)
    return model.complete(ModelRequest(messages=[Message("user", "hi")], tools=list(tools or [])))


def test_qwen_style_tool_calls_written_as_text_are_read() -> None:
    r = answer('<think>I should read it.</think>\nLet me look.\n<tool_call>\n{"name": "fs_read", "arguments": '
               '{"path": "a.txt"}}\n</tool_call>\n<tool_call>\n{"name": "fs_list", "arguments": "{\\"path\\": \\".\\"}"}'
               '\n</tool_call>', [READ, LIST])
    assert [(c.name, c.arguments) for c in r.tool_calls] == [("fs_read", {"path": "a.txt"}), ("fs_list", {"path": "."})]
    assert r.text == "Let me look." and r.finish == "tool_calls"


def test_qwen3_coder_style_calls_keep_the_types_of_the_tools_schema() -> None:
    r = answer("<tool_call>\n<function=fs_list>\n<parameter=path>\n007\n</parameter>\n<parameter=depth>\n2\n"
               "</parameter>\n</function>\n</tool_call>", [READ, LIST])
    [call] = r.tool_calls
    assert call.name == "fs_list" and call.arguments == {"path": "007", "depth": 2}  # a string stays a string


def test_only_the_requests_tools_are_taken_and_a_plain_answer_is_left_alone() -> None:
    r = answer('<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>', [READ])
    assert r.tool_calls == [] and "rm_rf" in r.text  # not a tool of this request: not a call
    r = answer('{"name": "fs_read", "arguments": {"path": "b"}}', [READ])
    assert [c.name for c in r.tool_calls] == ["fs_read"] and r.text == ""  # an answer that is only the call
    r = answer('{"name": "fs_read", "arguments": {"path": "b"}}')  # no tools asked for: the JSON is the answer
    assert r.tool_calls == [] and r.text.startswith("{")
    r = answer('The JSON {"a": 1} is fine.', [READ])
    assert r.tool_calls == [] and r.text == 'The JSON {"a": 1} is fine.'


def test_reasoning_is_dropped_however_the_server_left_it() -> None:
    assert strip_think("<think>a</think>The answer.") == "The answer."
    assert strip_think("I think the template opened it.\n</think>\n\nThe answer.") == "The answer."  # Qwen3
    assert strip_think("<think>cut off by the output limit") == ""
    assert strip_think("No reasoning here.") == "No reasoning here."


def test_servers_of_your_own_have_their_usual_addresses() -> None:
    for provider, url in (("vllm", "http://localhost:8000/v1"), ("sglang", "http://localhost:30000/v1"),
                          ("llamacpp", "http://localhost:8080/v1"), ("ollama", "http://localhost:11434/v1"),
                          ("lmstudio", "http://localhost:1234/v1")):
        model = build_model({"provider": provider, "name": "qwen"}, lambda name: "")
        assert model.base_url == url and model.api_key == ""  # a local server asks for no key
    model = build_model({"provider": "openai-compatible", "name": "q", "base_url": "http://gpu-box:9000/v1/",
                         "api_key_env": "MY_KEY"}, {"MY_KEY": "k-123"}.get)
    assert model.base_url == "http://gpu-box:9000/v1" and model.api_key == "k-123"
    with pytest.raises(ValueError, match="sglang, llamacpp"):
        build_model({"provider": "tgi-typo", "name": "q"}, lambda name: "")


class Server(BaseHTTPRequestHandler):
    """A vLLM started without its tool-call parser: the model's calls come back as text."""
    replies: list[str] = []
    seen: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Server.seen.append(body)
        if any(not isinstance(m.get("content"), str) for m in body["messages"]):  # as llama-cpp-python's server does
            raw = b'{"detail": "messages: content: Input should be a valid string"}'
            self.send_response(422)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        content = Server.replies.pop(0) if Server.replies else "Done."
        raw = json.dumps({"model": body["model"], "choices": [{"message": {"role": "assistant", "content": content},
                                                               "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args: Any) -> None:
        pass


def test_a_task_runs_on_your_own_server_with_tool_calls_in_the_text(tmp_path: Path) -> None:
    """Regression: the assistant's turn with a tool call was sent with a null content, which llama-cpp-python's
    server refuses (and Qwen's chat template fails on), so a real Qwen's second turn failed the task."""
    from neuronium import Engine

    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Server.seen.clear()
    Server.replies[:] = ['<think>read the note first</think><tool_call>\n{"name": "fs_read", "arguments": '
                         '{"path": "note.txt"}}\n</tool_call>', "</think>The note says: ship on Friday."]
    (tmp_path / "note.txt").write_text("ship on Friday\n")
    try:
        e = Engine(tmp_path, env={}, config={
            "model": {"provider": "vllm", "name": "my-qwen", "base_url": f"http://127.0.0.1:{server.server_port}/v1"},
            "permissions": {"mode": "auto"}, "harness": {"fast_path": False, "verify": False}})
        result = e.run("What does note.txt say?", mode="loop")
        e.feedback(result.run_id, 1.0, learn=False)  # a person rated it: training data
        [trajectory] = list(e.trajectories())
        e.close()
    finally:
        server.shutdown()
    assert result.text() == "The note says: ship on Friday."
    first = next(b for b in Server.seen if b.get("tools"))
    assert first["model"] == "my-qwen" and "fs_read" in {t["function"]["name"] for t in first["tools"]}
    tool_turn = next(m for b in Server.seen for m in b["messages"] if m["role"] == "tool")
    called = next(m for b in Server.seen for m in b["messages"] if m.get("tool_calls"))
    assert called["content"] == ""  # a string, never null
    assert "ship on Friday" in tool_turn["content"]  # the call read from the text ran, and its result went back
    call = next(c for c in trajectory["calls"] if c["tool_calls"])
    assert call["tool_calls"] == [{"name": "fs_read", "arguments": {"path": "note.txt"}}] and "fs_read" in call["tools"]
    assert trajectory["tools"]["fs_read"]["parameters"]["required"] == ["path"]  # what a trainer needs to teach it
