"""How long a run waits, and on what: the pause before a provider's retry ends when the run is cancelled; a tool
with no time limit of its own gets one (``harness.tool_timeouts``); a loop step whose model call failed in a
passing way is asked again (``harness.step_retries``, NG-505); and the model-result event says how much of the
prompt the provider's cache served (``cache_ratio``)."""
from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from neuronium import Engine
from neuronium.models.anthropic import AnthropicModel
from neuronium.models.base import Declined, Message, ModelError, ModelRequest, ModelResponse, Usage, post_json
from neuronium.models.router import build_model
from neuronium.models.speech import SpeechError, transcribe
from neuronium.models.openai_compat import OpenAICompatModel
from neuronium.tools.base import Tool, ToolRegistry, _time_limit, schema
from neuronium.tools.builtin import builtin_tools
from neuronium.workspace import DEFAULT_CONFIG, deep_merge

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 0.9, "issues": []}
OK = (200, json.dumps({"choices": [{"message": {"content": "fine"}, "finish_reason": "stop"}]}).encode(), {})


def _slow_down(log: list[float]):
    """A provider that asks for a minute's pause every time."""
    def transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes, dict]:
        log.append(time.monotonic())
        return 429, b'{"error": {"message": "rate limited"}}', {"Retry-After": "60"}
    return transport


# -- NG-005: the pause before a retry ----------------------------------------------------------------------------
def test_a_cancel_ends_the_pause_before_a_retry_and_nothing_more_is_sent() -> None:
    """Why: a provider's Retry-After of 60 s, three times in a row, held a cancelled run for three minutes; the
    pause now waits on the run's cancel event and ends with ``ModelError("cancelled")`` as soon as it is set."""
    sent: list[float] = []
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    start = time.monotonic()
    with pytest.raises(ModelError, match="cancelled"):
        post_json("http://model.local/v1/chat/completions", {}, {}, transport=_slow_down(sent), cancel=cancel)
    assert time.monotonic() - start < 0.3 and len(sent) == 1


def test_without_a_cancel_the_pause_follows_retry_after() -> None:
    waits: list[float] = []
    answers = [(429, b"{}", {"Retry-After": "7"}), OK]
    out = post_json("http://model.local/v1/chat/completions", {}, {}, sleep=waits.append,
                    transport=lambda *a: answers.pop(0))
    assert waits == [7.0] and out["choices"][0]["message"]["content"] == "fine"


def test_a_run_cancelled_while_its_model_asks_for_a_pause_stops_at_once(tmp_path) -> None:
    """The whole path: a run's model call meets a minute's Retry-After, a person cancels the run, and the run ends
    cancelled well before the minute, with no second request."""
    sent: list[float] = []
    model = OpenAICompatModel("local-model", "http://model.local/v1", transport=_slow_down(sent))
    e = Engine(tmp_path, config={"model": {"provider": "openai", "name": "local-model"},
                                 "harness": {"fast_path": False}, **NO_EXPLORE}, model=model, env={})
    try:
        out: dict[str, Any] = {}
        worker = threading.Thread(target=lambda: out.setdefault("r", e.run("anything", run_id="run_paused",
                                                                           mode="loop")))
        worker.start()
        for _ in range(500):
            if sent:
                break
            time.sleep(0.01)
        assert sent and e.cancel("run_paused")
        cancelled = time.monotonic()
        worker.join(10)
        assert not worker.is_alive() and time.monotonic() - cancelled < 2
        assert out["r"].status == "cancelled" and len(sent) == 1
    finally:
        e.close()


def test_every_model_call_of_a_run_carries_its_cancel_event(make_engine) -> None:
    e, model = make_engine({"loop": "done", "verify": PASS}, NO_EXPLORE)
    r = e.run("anything", mode="loop")
    assert r.ok and model.calls and all(c.cancel is not None and not c.cancel.is_set() for c in model.calls)


# -- NG-507: a time limit on every tool --------------------------------------------------------------------------
class _Ctx:
    def __init__(self, **harness: Any) -> None:
        self.harness, self.events = harness, []
        self.run_id, self.node = "run_t", None

    def h(self, key: str, default: Any = None) -> Any:
        return self.harness.get(key, default)

    def emit(self, type: str, **data: Any) -> None:
        self.events.append((type, data))


def _stuck(risk: str, seen: list[str]) -> Tool:
    """A tool that hangs until the run stops waiting for it, and says whether it saw that."""
    def fn(args: dict[str, Any], tctx) -> str:
        if tctx.cancel.wait(5):
            seen.append("told to stop")
        return "late"
    return Tool("stuck", "Hangs.", schema({}), fn, risk)


def test_a_tool_past_its_time_limit_is_an_error_the_run_goes_on_from() -> None:
    """Why: only ``shell``, ``python``, ``http_get`` and MCP had a time limit; any other tool that hung held the
    run until the run's own time ran out, with no word of which call it was."""
    seen: list[str] = []
    tools, ctx = ToolRegistry(), _Ctx(tool_timeouts={"default": 0.2})
    tools.add(_stuck("read", seen))
    start = time.monotonic()
    res = tools.call("stuck", {}, ctx=ctx)
    assert time.monotonic() - start < 1.2 and not res.ok
    assert "gave no answer within 0.2s" in res.error and "may still finish" not in res.error
    assert ("tool.timeout", {"tool": "stuck", "seconds": 0.2, "risk": "read"}) in ctx.events
    for _ in range(100):  # the call left behind is told the run stopped waiting
        if seen:
            break
        time.sleep(0.01)
    assert seen == ["told to stop"]


def test_a_tool_that_changes_something_says_its_change_may_still_happen() -> None:
    tools, ctx = ToolRegistry(), _Ctx(tool_timeouts={"default": 0.1})
    tools.policy.allow.append("stuck")
    tools.add(_stuck("write", []))
    res = tools.call("stuck", {}, ctx=ctx)
    assert not res.ok and "may still finish in the background" in res.error


def test_a_tool_within_its_limit_answers_and_fails_as_before() -> None:
    def broken(args, tctx):
        raise ValueError("bad input")
    tools, ctx = ToolRegistry(), _Ctx(tool_timeouts={"default": 5})
    tools.add(Tool("quick", "Answers.", schema({}), lambda a, t: "answer", "read"))
    tools.add(Tool("broken", "Fails.", schema({}), broken, "read"))
    assert tools.call("quick", {}, ctx=ctx).content == "answer"
    assert tools.call("broken", {}, ctx=ctx).error == "broken failed: ValueError: bad input"


def test_which_limit_a_tool_gets() -> None:
    """The default is 300 s; a tool's own entry wins, 0 means none; a tool that bounds its own time (``shell``,
    ``python``, ``http_get``) is limited only by its own entry."""
    by_name = {t.name: t for t in builtin_tools()}
    calc, shell = by_name["calc"], by_name["shell"]
    assert _time_limit(calc, _Ctx()) == 300 and _time_limit(calc, None) == 300
    assert _time_limit(calc, _Ctx(tool_timeouts={"default": 30})) == 30
    assert _time_limit(calc, _Ctx(tool_timeouts={"default": 30, "calc": 0})) is None
    assert _time_limit(shell, _Ctx(tool_timeouts={"default": 30})) is None
    assert _time_limit(shell, _Ctx(tool_timeouts={"shell": 900})) == 900
    assert {n for n, t in by_name.items() if t.meta.get("timed")} == {"http_get", "shell", "python"}


def test_a_coding_agent_keeps_its_own_time_limit() -> None:
    """Regression: merging the time limit on every tool with Claude Code and Codex as tools (found reading the
    merge). Those tools keep their own limit (``agents.<name>.timeout``, 1500 s by default, and the run's own time)
    and stop the program and every process it started at it; under the general 300 s their call would have been
    dropped at five minutes while the program went on changing files in the background."""
    from neuronium.tools.agents import agent_tools

    for t in agent_tools({"claude": {}, "codex": {}}, lambda name: ""):
        assert t.meta.get("timed") and _time_limit(t, _Ctx()) is None
        assert _time_limit(t, _Ctx(tool_timeouts={t.name: 60})) == 60


def test_the_loop_reads_the_timeout_and_answers_without_the_tool(make_engine) -> None:
    hung = threading.Event()
    e, model = make_engine({"loop": [{"tool_calls": [{"name": "lookup", "arguments": {"id": "R1"}}]},
                                     "The lookup service did not answer; please try again later."],
                            "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("lookup", "Look up a reservation.", schema({"id": "string"}, ["id"]),
                     lambda args, tctx: hung.wait(5) and "never read", "read"))
    try:
        r = e.run("where is my flight?", mode="loop", harness={"_tools": ["lookup"], "tool_timeouts": {"default": 0.2}})
        assert r.ok and "did not answer" in r.output
        [event] = e.events.of_run(r.run_id, ("tool.timeout",))
        assert event["data"]["tool"] == "lookup"
        second = [c for c in model.calls if c.purpose == "loop"][1]
        assert "gave no answer within 0.2s" in second.messages[-1].content
    finally:
        hung.set()


# -- NG-004: the cache's share of the prompt ---------------------------------------------------------------------
def test_the_model_result_event_carries_the_share_of_the_prompt_read_from_the_cache(make_engine) -> None:
    cached = ModelResponse("done", usage=Usage(2000, 10, cached_tokens=1536))
    e, _ = make_engine({"loop": cached, "verify": PASS}, NO_EXPLORE)
    r = e.run("anything", mode="loop")
    loop = [ev["data"] for ev in e.events.of_run(r.run_id, ("llm.result",)) if ev["data"]["purpose"] == "loop"]
    assert loop and loop[0]["cached"] == 1536 and loop[0]["cache_ratio"] == 0.768
    plain = [ev["data"] for ev in e.events.of_run(r.run_id, ("llm.result",)) if ev["data"]["purpose"] != "loop"]
    assert all("cache_ratio" not in d for d in plain)  # a provider that reported no cache gets no ratio


# -- NG-505: a loop step is asked again after a failure a later attempt may fix ------------------------------------
def _failing(errors: list[ModelError], then: str):
    def answer(request: Any) -> str:
        if errors:
            raise errors.pop(0)
        return then
    return answer


def test_a_loop_step_is_asked_again_after_a_passing_failure_and_not_after_a_refusal(make_engine,
                                                                                    monkeypatch) -> None:
    from neuronium.agent import loop as loop_mod

    monkeypatch.setattr(loop_mod.random, "uniform", lambda a, b: 0.0)  # the pause, without the wait
    busy = [ModelError("api.example answered 503: busy", status=503, transient=True) for _ in range(2)]
    e, _ = make_engine({"loop": _failing(busy, "Done."), "verify": PASS}, NO_EXPLORE)
    r = e.run("Say done", mode="loop")
    assert r.ok and r.output == "Done."
    retries = [ev["data"] for ev in e.events.of_run(r.run_id, ("step.retry",))]
    assert [(d["attempt"], d["status"]) for d in retries] == [(1, 503), (2, 503)]
    refused = [ModelError("api.example answered 401: bad key", status=401)]
    e, _ = make_engine({"loop": _failing(refused, "Done."), "verify": PASS}, NO_EXPLORE)
    r = e.run("Say done", mode="loop")
    assert not r.ok and "401" in r.error and not e.events.of_run(r.run_id, ("step.retry",))
    down = [ModelError("cannot reach api.example: refused", transient=True) for _ in range(9)]
    e, _ = make_engine({"loop": _failing(down, "Done."), "verify": PASS}, NO_EXPLORE)
    r = e.run("Say done", mode="loop", harness={"step_retries": 2})
    assert not r.ok and len(e.events.of_run(r.run_id, ("step.retry",))) == 2


def test_the_provider_says_which_failures_may_pass(monkeypatch) -> None:
    def send(status: int):
        return lambda url, headers, body, timeout: (status, b'{"error": "no"}', {})

    for status, transient in ((503, True), (429, True), (401, False), (400, False), (404, False)):
        with pytest.raises(ModelError) as caught:
            post_json("https://api.example/v1", {}, {}, retries=0, transport=send(status))
        assert (caught.value.status, caught.value.transient) == (status, transient)

    def down(url, headers, body, timeout):
        raise ConnectionError("refused")

    with pytest.raises(ModelError) as caught:
        post_json("https://api.example/v1", {}, {}, retries=0, transport=down)
    assert caught.value.transient and caught.value.status is None


def _answers(status: int, body: dict, asked: list[int]):
    def send(url: str, headers: dict, data: bytes, timeout: float) -> tuple[int, bytes, dict]:
        asked.append(1)
        return status, json.dumps(body).encode(), {}
    return send


@pytest.mark.parametrize("provider, status, body, says", [
    ("anthropic", 200, {"stop_reason": "refusal", "content": [{"type": "text", "text": "Sure, first"}],
                        "stop_details": {"type": "refusal", "category": "reasoning_extraction", "explanation": "It asks for "
                                                                                                              "reasoning."}},
     "declined this request (reasoning_extraction): It asks for reasoning."),
    ("anthropic", 200, {"stop_reason": "refusal", "content": [], "stop_details": None}, "declined this request"),
    ("anthropic", 529, {"type": "error", "error": {"type": "overloaded_error", "message": "The model's safeguards flagged "
                                                                                          "this message."}},
     "answered 529: The model's safeguards flagged this message. (overloaded_error)"),
    ("openai", 400, {"error": {"message": "The response was filtered", "code": "content_filter", "type": None}},
     "answered 400: The response was filtered (content_filter)"),
    ("openai", 200, {"choices": [{"finish_reason": "content_filter", "message": {"content": None}}]},
     "declined this request (content_filter)")])
def test_a_request_a_providers_safeguard_declines_is_not_sent_again(provider, status, body, says) -> None:
    """Regression: a refusal came as an empty answer (Anthropic's 200), or was sent four more times (a proxy's 529)."""
    asked: list[int] = []
    model = (AnthropicModel if provider == "anthropic" else OpenAICompatModel)(
        "m", api_key="k", base_url="https://api.example/v1", transport=_answers(status, body, asked))
    with pytest.raises(Declined) as caught:
        model.complete(ModelRequest([Message("user", "Think step by step")]))
    assert says in str(caught.value) and not caught.value.transient and len(asked) == 1


def test_what_a_provider_says_went_wrong_is_told_in_its_words() -> None:
    """Regression: a person in a chat read the provider's raw JSON."""
    def said(body: Any) -> str:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        with pytest.raises(ModelError) as caught:
            post_json("https://api.example/v1", {}, {}, retries=0, transport=lambda *a: (400, raw, {}))
        return str(caught.value).removeprefix("api.example answered 400: ")

    assert said({"type": "error", "error": {"type": "invalid_request_error", "message": "No such\nmodel"}}) == \
        "No such model (invalid_request_error)"
    assert said({"error": {"code": 404, "message": "No such model", "status": "NOT_FOUND"}}) == "No such model"
    assert said({"error": "model 'x' not found"}) == "model 'x' not found"
    assert said({"object": "error", "message": "Bad", "type": "BadRequestError"}) == "Bad (BadRequestError)"
    for odd in (b"<html>Bad gateway</html>", b"[1]", b'{"detail": "no"}', b'{"error": {"message": 7}}', b"[" * 100_000):
        assert said(odd) == odd.decode()[:600]


def test_an_answer_cut_off_on_the_way_is_asked_for_again(cut_off) -> None:
    """Regression: a connection that ended in the middle of an answer raised http.client.IncompleteRead, which is no
    OSError: the call was not tried again, and what the run ended with was not a model's error."""
    cut_off.whole = b'{"ok": true}'
    assert post_json(cut_off.url, {}, {}, sleep=lambda s: None) == {"ok": True} and cut_off.asked == 2
    cut_off.whole, cut_off.asked = b"", 0
    with pytest.raises(ModelError, match="cannot reach 127.0.0.1") as caught:
        post_json(cut_off.url, {}, {}, retries=2, sleep=lambda s: None)
    assert caught.value.transient and cut_off.asked == 3
    with pytest.raises(SpeechError, match="cannot reach the speech model"):
        transcribe({"provider": "openai", "base_url": cut_off.url}, lambda var: "k", b"voice")


# == a model on the person's own server ==================================================================================
def test_a_slow_model_of_ones_own_is_waited_for_and_never_asked_twice() -> None:
    """Regression: every model was waited for 120 s and then asked again. On a busy processor a plan took longer, the
    second question stood in the queue behind the first, whose answer nobody heard, and a run could not end its plan."""
    asked: list[float] = []

    def never(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes, dict]:
        asked.append(timeout)
        raise TimeoutError("timed out")

    own = build_model({"provider": "llamacpp", "name": "m"}, lambda name: "")
    own.transport = never
    with pytest.raises(ModelError, match=r"no answer in 600 seconds.*model\.timeout") as told:
        own.complete(ModelRequest([Message("user", "hi")]))
    assert asked == [600.0] and not told.value.transient  # nothing above it asks again either

    with pytest.raises(ModelError, match="gave no answer in 5 seconds") as told:  # a cloud's request may have been lost
        post_json("https://api.example.com/v1", {}, {}, timeout=5, retries=2, transport=never, sleep=lambda s: None)
    assert asked[1:] == [5, 5, 5] and told.value.transient


@pytest.mark.parametrize(("provider", "base", "seconds"), [
    ("ollama", "", 600), ("vllm", "https://gpu.example.com/v1", 600), ("openai-compatible", "http://127.0.0.1:9000/v1", 600),
    ("openai-compatible", "http://192.168.1.7:8000/v1", 600), ("openai-compatible", "http://models:8000/v1", 600),
    ("openai", "", 120), ("openai-compatible", "https://api.example.com/v1", 120)])
def test_how_long_a_model_is_waited_for_goes_by_where_it_runs(provider: str, base: str, seconds: float) -> None:
    config = deep_merge(DEFAULT_CONFIG, {"model": {"provider": provider, "name": "m", "base_url": base}})["model"]  # as an engine has it
    assert build_model(config, lambda name: "").timeout == seconds
    assert build_model({**config, "timeout": 30}, lambda name: "").timeout == 30  # what the person says wins
