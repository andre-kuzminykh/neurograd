"""The check of a served model before a local series: its name and window, a native tool call, a JSON object."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest

from benchmarks import served_check


class Server(BaseHTTPRequestHandler):
    mode = "native"  # native: calls as tool_calls; text: written out; json_bad: no JSON object
    bodies: list[dict[str, Any]] = []

    def do_GET(self) -> None:
        self.reply({"data": [{"id": "small", "max_model_len": 32768}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        Server.bodies.append(body)
        if body.get("tools"):
            call = {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}
            message = {"role": "assistant", "content": None,
                       "tool_calls": [{"id": "c1", "type": "function", "function": call}]} \
                if self.mode == "native" else \
                {"role": "assistant", "content": f"<tool_call>\n{json.dumps(call)}\n</tool_call>"}
        else:
            message = {"role": "assistant", "content": "<think>easy</think>{\"ok\": true}" if self.mode != "json_bad"
                       else "Sure! ok"}
        self.reply({"choices": [{"index": 0, "message": message}]})

    def reply(self, data: dict[str, Any]) -> None:
        out = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def base() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Server.bodies = []
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    Server.mode = "native"


def test_a_server_that_calls_tools_and_answers_json_passes(base: str) -> None:
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    r = served_check.check(base, "small", extra)
    assert r["problems"] == [] and r["tool_call"] == "native" and r["json"] is True and r["max_model_len"] == 32768
    assert all(b["chat_template_kwargs"] == extra["chat_template_kwargs"] for b in Server.bodies)


def test_a_call_written_as_text_names_the_servers_parser(base: str) -> None:
    Server.mode = "text"
    r = served_check.check(base, "small")
    assert r["tool_call"] == "text" and "--tool-call-parser" in r["problems"][0]


def test_a_wrong_name_and_a_missing_json_object_are_said(base: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert "serves small, not big" in served_check.check(base, "big")["problems"][0]
    Server.mode = "json_bad"
    assert served_check.main(["--server", base, "small"]) == 1
    assert "no JSON object" in capsys.readouterr().out
