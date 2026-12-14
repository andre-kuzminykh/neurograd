"""``web_search``: the web searched through a search API (Tavily, Brave or a SearXNG server of your own), with a
fake transport: what is sent, what comes back, and that the key never shows."""
from __future__ import annotations

import json
from typing import Any

import pytest

from neuronium.tools.base import ToolCtx, ToolError
from neuronium.tools.search import search_tools

KEY = "tvly-secret-0123456789"


class Fake:
    def __init__(self, status: int = 200, body: Any = None) -> None:
        self.status, self.body = status, body
        self.calls: list[tuple[str, Any, dict[str, str]]] = []

    def __call__(self, url, data, headers, timeout):
        self.calls.append((url, json.loads(data) if data else None, headers))
        return self.status, json.dumps(self.body).encode()


def tool(cfg: dict[str, Any], fake: Fake, env: dict[str, str] | None = None):
    [t] = search_tools(cfg, lambda name: (env or {}).get(name, ""), transport=fake)
    return t


def run(t, **args) -> str:
    return t.fn(args, ToolCtx(root=None))  # type: ignore[arg-type]


def test_tavily_sends_the_query_with_the_key_and_lists_the_results() -> None:
    fake = Fake(body={"results": [{"title": "Rates <b>today</b>", "url": "https://bank.example/rates",
                                   "content": "The key rate is 16%."}, {"title": "no address"}]})
    t = tool({"provider": "tavily", "k": 3}, fake, {"TAVILY_API_KEY": KEY})
    out = run(t, query="  central bank   key rate ")
    url, body, headers = fake.calls[0]
    assert url == "https://api.tavily.com/search" and headers["Authorization"] == f"Bearer {KEY}"
    assert body == {"query": "central bank key rate", "max_results": 3, "search_depth": "basic",
                    "include_answer": False}
    assert "1. Rates today\n   https://bank.example/rates\n   The key rate is 16%." in out
    assert "no address" not in out and KEY not in out
    assert t.risk == "network"  # the query leaves the computer: the permissions decide


def test_brave_and_searxng_are_read_their_own_way() -> None:
    fake = Fake(body={"web": {"results": [{"title": "A", "url": "https://a.example", "description": "<strong>x</strong>"}]}})
    out = run(tool({"provider": "brave"}, fake, {"BRAVE_API_KEY": "b-key-123456"}), query="q", k=50)
    url, body, headers = fake.calls[0]
    assert url.startswith("https://api.search.brave.com/res/v1/web/search?q=q&count=10") and body is None
    assert headers["X-Subscription-Token"] == "b-key-123456" and "   x" in out
    fake = Fake(body={"results": [{"title": "S", "url": "https://s.example", "content": "c"}]})
    out = run(tool({"provider": "searxng", "base_url": "http://localhost:8888/"}, fake), query="hello world")
    assert fake.calls[0][0] == "http://localhost:8888/search?q=hello+world&format=json" and "https://s.example" in out


def test_without_a_key_or_on_a_refusal_it_says_what_to_do_and_never_shows_the_key() -> None:
    with pytest.raises(ToolError, match="not set up: the tavily key is not in TAVILY_API_KEY"):
        run(tool({"provider": "tavily"}, Fake()), query="x")
    with pytest.raises(ToolError) as exc:
        run(tool({"provider": "tavily"}, Fake(401, {"detail": f"bad key {KEY}"}), {"TAVILY_API_KEY": KEY}), query="x")
    assert "the key was refused" in str(exc.value) and KEY not in str(exc.value)
    assert run(tool({"provider": "tavily"}, Fake(body={"results": []}), {"TAVILY_API_KEY": KEY}), query="zzz") == \
        "no results for: zzz"


def test_no_provider_no_tool_and_a_wrong_one_is_said(make_engine) -> None:
    assert search_tools({}, lambda n: "") == [] and search_tools({"provider": "none"}, lambda n: "") == []
    with pytest.raises(ValueError, match="unknown search provider"):
        search_tools({"provider": "bing"}, lambda n: "")
    with pytest.raises(ValueError, match="base_url"):
        search_tools({"provider": "searxng"}, lambda n: "")
    e, _ = make_engine({"*": "ok"})
    assert e.tools.get("web_search") is None  # off by default: nothing changes for a workspace that set none
    e, _ = make_engine({"*": "ok"}, {"search": {"provider": "tavily"}})
    assert e.tools.get("web_search").risk == "network"


# -- speech to text, for a voice message ---------------------------------------------------------------------------
def test_speech_is_sent_to_the_transcription_endpoint_and_errors_say_what_to_do() -> None:
    from neuronium.models.speech import SpeechError, transcribe
    seen = []

    def ok(url, data, headers, timeout):
        seen.append((url, data, headers))
        return 200, b'{"text": "hello there"}'
    secret = {"GROQ_API_KEY": "gsk-123456789"}.get
    assert transcribe({"provider": "groq"}, lambda n: secret(n) or "", b"AUDIO", "v.ogg", transport=ok) == "hello there"
    url, body, headers = seen[0]
    assert url == "https://api.groq.com/openai/v1/audio/transcriptions" and b"whisper-large-v3" in body
    assert headers["Authorization"] == "Bearer gsk-123456789" and b'filename="v.ogg"' in body
    local = transcribe({"provider": "local", "base_url": "http://127.0.0.1:8000/v1"}, lambda n: "", b"A",
                       transport=ok)
    assert local == "hello there" and "Authorization" not in seen[1][2]  # a local server asks for no key
    with pytest.raises(SpeechError, match="off"):
        transcribe({}, lambda n: "", b"A", transport=ok)
    with pytest.raises(SpeechError, match="needs a key in OPENAI_API_KEY"):
        transcribe({"provider": "openai"}, lambda n: "", b"A", transport=ok)
    with pytest.raises(SpeechError, match="the key was refused") as exc:
        transcribe({"provider": "openai"}, lambda n: "sk-abc-123456", b"A",
                   transport=lambda *a: (401, b'{"error": "sk-abc-123456 is wrong"}'))
    assert "sk-abc" not in str(exc.value)
    with pytest.raises(SpeechError, match="nothing was heard"):
        transcribe({"provider": "openai"}, lambda n: "k", b"A", transport=lambda *a: (200, b'{"text": " "}'))
