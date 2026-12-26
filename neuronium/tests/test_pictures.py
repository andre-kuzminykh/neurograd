"""NG-905: pictures to a model that sees them.

A picture is read by ``fs_read`` and shown to the tool loop's model when its role says ``vision: true``; a model
without it is refused with what the file is. Each provider gets the picture in its own format (compared here with
sample JSON), a role that does not see is told the picture's name instead, old pictures give way to a line when the
transcript is shortened, and a continued run shows them again."""
from __future__ import annotations

import base64
import json
import struct
import zlib
from typing import Any

from neuronium import prompts
from neuronium.agent.loop import message_tokens
from neuronium.events import Budget
from neuronium.models.anthropic import AnthropicModel
from neuronium.models.base import Image, Message, ModelRequest, ModelResponse, ToolCall, ToolSpec, Usage, image_of
from neuronium.models.openai_compat import OpenAICompatModel
from neuronium.runctx import Ctx
from neuronium.transcript import Transcript

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 0.9, "issues": []}
SEES = {"model": {"vision": True}, **NO_EXPLORE}


def png(w: int = 2, h: int = 1) -> bytes:
    """A real PNG of ``w``×``h`` black pixels."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\x00" * 3 * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def jpeg(w: int, h: int) -> bytes:
    """The head of a JPEG: start, a JFIF segment, then a baseline frame that names the size."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, h, w, 3) + b"\x01\x22\x00\x02\x11\x01\x03\x11\x01"
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


PIXEL = png()
B64 = base64.b64encode(PIXEL).decode()


def _read(path: str) -> dict:
    return {"tool_calls": [{"name": "fs_read", "arguments": {"path": path}}]}


def _loop(e, task: str = "What does chart.png show?"):
    e.approver = lambda request: True
    return e.run(task, mode="loop", harness={"_tools": ["fs_read"]})


def _of(model, purpose: str):
    return [c for c in model.calls if c.purpose == purpose]


# -- reading a picture's kind and size ------------------------------------------------------------------------------
def test_the_kind_and_size_of_a_picture_are_read_from_its_header() -> None:
    assert (lambda i: (i.media_type, i.width, i.height))(image_of(png(30, 20))) == ("image/png", 30, 20)
    assert (lambda i: (i.media_type, i.width, i.height))(image_of(jpeg(640, 480))) == ("image/jpeg", 640, 480)
    gif = b"GIF89a" + struct.pack("<HH", 7, 5) + b"\x00" * 8
    assert (lambda i: (i.media_type, i.width, i.height))(image_of(gif)) == ("image/gif", 7, 5)
    vp8x = b"RIFF" + b"\x00" * 4 + b"WEBPVP8X" + b"\x00" * 8 + (99).to_bytes(3, "little") + (49).to_bytes(3, "little")
    assert (lambda i: (i.media_type, i.width, i.height))(image_of(vp8x)) == ("image/webp", 100, 50)
    assert image_of(b"plain text") is None and image_of(b"%PDF-1.7") is None
    assert image_of(PIXEL, "a.png").data == B64 and image_of(PIXEL).url() == f"data:image/png;base64,{B64}"


def test_a_picture_counts_in_the_transcripts_size() -> None:
    big = Image("image/png", "", "x", 1920, 1080)
    assert big.tokens == 1600 and Image("image/png", "", "x").tokens == 1600
    assert Image("image/png", "", "x", 2, 1).tokens == 85  # the least a provider bills for one
    assert message_tokens(Message("tool", "ok", images=[big])) == message_tokens(Message("tool", "ok")) + 1600


# -- each provider's format: sample JSON ---------------------------------------------------------------------------
def _conversation() -> list[Message]:
    shown = Image("image/png", B64, "chart.png", 2, 1)
    return [Message("system", "sys"),
            Message("user", "Compare these", images=[Image("image/jpeg", "QUJD", "photo.jpg")]),
            Message("assistant", "", tool_calls=[ToolCall("c1", "fs_read", {"path": "chart.png"}),
                                                 ToolCall("c2", "fs_read", {"path": "notes.txt"})]),
            Message("tool", "chart.png is a PNG picture, shown to you as a picture.", tool_call_id="c1",
                    name="fs_read", images=[shown]),
            Message("tool", "notes", tool_call_id="c2", name="fs_read")]


def test_an_openai_request_carries_pictures_as_image_url_parts_and_a_tools_after_its_answers() -> None:
    body = OpenAICompatModel("m", "http://127.0.0.1:1").payload(ModelRequest(_conversation(), tools=[
        ToolSpec("fs_read", "Read.", {"type": "object", "properties": {}})]))
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "Compare these"},
                                     {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "fs_read", "arguments": '{"path": "chart.png"}'}},
            {"id": "c2", "type": "function", "function": {"name": "fs_read", "arguments": '{"path": "notes.txt"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "chart.png is a PNG picture, shown to you as a picture."},
        {"role": "tool", "tool_call_id": "c2", "content": "notes"},
        {"role": "user", "content": [
            {"type": "text", "text": "The picture chart.png that fs_read returned (call c1):"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{B64}"}}]}]
    json.dumps(body)  # it is sent as JSON


def test_an_anthropic_request_carries_pictures_as_image_blocks_in_the_tools_result() -> None:
    body = AnthropicModel("m", "key", cache=False).payload(ModelRequest(_conversation()))
    assert body["system"] == [{"type": "text", "text": "sys"}]
    assert body["messages"] == [
        {"role": "user", "content": [
            {"type": "text", "text": "Compare these"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "c1", "name": "fs_read", "input": {"path": "chart.png"}},
            {"type": "tool_use", "id": "c2", "name": "fs_read", "input": {"path": "notes.txt"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": [
                {"type": "text", "text": "chart.png is a PNG picture, shown to you as a picture."},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}]},
            {"type": "tool_result", "tool_use_id": "c2", "content": "notes"}]}]


def test_a_request_without_pictures_is_as_it_was() -> None:
    """Regression: the plain conversation's shape must not change for providers or local servers that see none."""
    plain = [Message("user", "hi"), Message("assistant", "", tool_calls=[ToolCall("c1", "f", {})]),
             Message("tool", "out", tool_call_id="c1", name="f")]
    assert OpenAICompatModel("m", "http://x").payload(ModelRequest(plain))["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "out"}]
    assert AnthropicModel("m", "k", cache=False).payload(ModelRequest(plain))["messages"][-1] == {
        "role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "out"}]}


# -- fs_read in the loop -------------------------------------------------------------------------------------------
def test_a_model_that_sees_is_shown_the_picture_fs_read_reads(make_engine) -> None:
    e, model = make_engine({"loop": [_read("chart.png"), "A black pixel."], "verify": PASS}, SEES)
    (e.workspace.project_root / "chart.png").write_bytes(PIXEL)
    r = _loop(e)
    assert r.ok and r.output == "A black pixel."
    [tool] = [m for m in _of(model, "loop")[1].messages if m.role == "tool"]
    assert tool.content == f"chart.png is a PNG picture of 2×1 pixels ({len(PIXEL)} bytes)."
    assert [(i.media_type, i.data, i.name) for i in tool.images] == [("image/png", B64, "chart.png")]
    # the trace names the picture, never its bytes
    sent = [ev["data"] for ev in e.events.of_run(r.run_id, ("llm.call",))][1]["messages"]
    assert sent[-1]["images"] == [{"name": "chart.png", "media_type": "image/png", "width": 2, "height": 1}]
    assert B64 not in json.dumps(sent)


def test_a_model_that_does_not_see_is_refused_with_what_the_file_is(make_engine) -> None:
    e, model = make_engine({"loop": [_read("chart.png"), "I cannot see it."], "verify": PASS}, NO_EXPLORE)
    (e.workspace.project_root / "chart.png").write_bytes(PIXEL)
    assert _loop(e).ok
    [tool] = [m for m in _of(model, "loop")[1].messages if m.role == "tool"]
    assert tool.images == [] and tool.content.startswith("ERROR: chart.png is a PNG picture of 2×1 pixels")
    assert "does not see pictures" in tool.content and "vision: true" in tool.content


def test_a_picture_too_large_to_send_is_refused(make_engine, monkeypatch) -> None:
    from neuronium.tools import builtin

    monkeypatch.setattr(builtin, "MAX_IMAGE_BYTES", 10)
    e, model = make_engine({"loop": [_read("chart.png"), "Too large."], "verify": PASS}, SEES)
    (e.workspace.project_root / "chart.png").write_bytes(PIXEL)
    assert _loop(e).ok
    [tool] = [m for m in _of(model, "loop")[1].messages if m.role == "tool"]
    assert tool.images == [] and "make a smaller copy" in tool.content


def test_a_plans_step_is_told_pictures_are_shown_in_the_loop_only(make_engine) -> None:
    e, _ = make_engine({}, SEES)
    (e.workspace.project_root / "chart.png").write_bytes(PIXEL)
    ctx = Ctx(e, "run_plan", 0, Budget(), {}, record=False)  # a plan's step: not the loop, so ctx.vision is False
    res = e.tools.call("fs_read", {"path": "chart.png"}, ctx=ctx)
    assert not res.ok and "in the tool loop only (mode loop)" in res.error and res.images == []


def test_a_role_that_does_not_see_is_told_the_pictures_name(make_engine) -> None:
    e, model = make_engine({"*": "ok"}, {"model": {"vision": False}, "roles": {"loop": {"vision": True}}})
    ctx = Ctx(e, "run_roles", 0, Budget(), {}, record=False)
    msgs = [Message("user", "look", images=[Image("image/png", B64, "chart.png")])]
    ctx.call("loop", messages=msgs)
    ctx.call("verify", messages=msgs)
    seen, unseen = model.calls
    assert seen.messages[0].images and seen.messages[0].content == "look"
    assert unseen.messages[0].images == []
    assert unseen.messages[0].content == "look\n" + prompts.picture_unseen("chart.png")
    assert msgs[0].images  # the conversation itself keeps the picture


def test_a_subscription_that_rewrites_a_result_takes_its_pictures_out(make_engine) -> None:
    e, model = make_engine({"loop": [_read("chart.png"), _read("p.png"), "done"], "verify": PASS}, SEES)
    for name in ("chart.png", "p.png"):
        (e.workspace.project_root / name).write_bytes(PIXEL)

    class Redact:  # the first result goes through as it is, the second is rewritten
        def after_tool(self, call, result, ctx):
            return "redacted" if call.args.get("path") == "p.png" else None

    e.loop_hooks.add(Redact())
    assert _loop(e).ok
    tools = [m for m in _of(model, "loop")[-1].messages if m.role == "tool"]
    assert [bool(t.images) for t in tools] == [True, False] and tools[1].content == "redacted"


# -- shortened transcripts ------------------------------------------------------------------------------------------
def test_old_pictures_give_way_to_a_line_that_names_them(make_engine) -> None:
    """Pictures of old turns are taken out with the old outputs (elision), each for a line, once the transcript nears
    its limit; recent ones stay, and so do all of them while there is room (NG-1212)."""
    def shown(limit: int) -> list[Message]:
        reads = [_read(f"p{i}.png") for i in range(1, 12)]
        e, model = make_engine({"loop": reads + ["Eleven pictures."], "verify": PASS},
                               {**SEES, "harness": {"context_tokens": limit}})
        for i in range(1, 12):
            (e.workspace.project_root / f"p{i}.png").write_bytes(png(1920, 1080))
        assert _loop(e, "Look at p1.png to p11.png").ok
        return [m for m in _of(model, "loop")[-1].messages if m.role == "tool"]

    last = shown(24_000)  # eleven pictures are 17,600 tokens: over 0.6 of it
    assert len(last) == 11 and all(m.images for m in last[-6:])  # the recent results keep theirs
    gone = [m for m in last if not m.images]
    assert gone and all(m.content.endswith(prompts.picture_left_out(m.content.split(" is a ")[0]))
                        for m in gone)
    assert all(m.images for m in shown(60_000))


def _counted(answer: Any):
    """An answer whose usage counts the whole prompt, pictures too, as a provider's does (the scripted model's own
    count is a token or ten, so the loop's meter, which trusts the provider, would never see the transcript grow)."""
    def handle(request: ModelRequest) -> ModelResponse:
        used = Usage(sum(message_tokens(m) for m in request.messages), 10)
        if isinstance(answer, dict):
            calls = [ToolCall(f"c{len(request.messages)}", c["name"], c["arguments"]) for c in answer["tool_calls"]]
            return ModelResponse(tool_calls=calls, usage=used, finish="tool_calls")
        return ModelResponse(text=answer, usage=used, finish="stop")
    return handle


def test_a_compaction_asks_the_model_to_describe_the_pictures_it_takes_out(make_engine) -> None:
    window = {"model": {"vision": True, "context_window": 9000, "max_tokens": 1000}, **NO_EXPLORE}
    reads = [_counted(_read(f"p{i}.png")) for i in range(1, 9)]
    e, model = make_engine({"loop": reads + [_counted("done")], "compact": "p1 to p8: black pixels.",
                            "verify": PASS}, window)
    for i in range(1, 9):
        (e.workspace.project_root / f"p{i}.png").write_bytes(png(1920, 1080))
    r = _loop(e, "Look at p1.png to p8.png")
    assert r.ok and e.events.of_run(r.run_id, ("loop.compacted",))
    [ask] = _of(model, "compact")
    assert ask.messages[-1].content == prompts.COMPACT_IN_PLACE + prompts.COMPACT_PICTURES
    assert any(m.images for m in ask.messages)  # the model sees what it describes


# -- a continued run -----------------------------------------------------------------------------------------------
def test_a_transcript_keeps_the_pictures_for_a_continued_run(make_engine) -> None:
    e, _ = make_engine({}, SEES)
    messages = [Message("system", "s"), Message("user", "t"),
                Message("assistant", "", tool_calls=[ToolCall("c1", "fs_read", {"path": "a.png"})]),
                Message("tool", "a.png is a picture", tool_call_id="c1", name="fs_read",
                        images=[Image("image/png", B64, "a.png", 2, 1)])]
    Transcript(e.store, "run_pics").sync(messages)
    t, back = Transcript.load(e.store, "run_pics")
    assert back[-1].images == messages[-1].images
    assert t.sync(back) == 0  # read back, it is the same conversation


# -- Telegram ------------------------------------------------------------------------------------------------------
def test_a_photo_in_telegram_goes_to_the_loop_of_a_model_that_sees(make_engine) -> None:
    from test_telegram import ME, FakeTelegram, TelegramApi, TelegramBot, feed, photo, TOKEN

    e, model = make_engine({"*": "a receipt"}, {"channels": {"telegram": {"allow_users": [ME], "status_every": 0.02}},
                                                "harness": {"fast_path": True}, **SEES})
    fake = FakeTelegram()
    bot = TelegramBot(e, TelegramApi(TOKEN, fake, sleep=lambda s: None))
    bot.start()
    try:
        feed(bot, photo(fake, "what is this?"))
        [run] = e.runs.list(limit=1)
        assert "a photo: read it with fs_read to see it" in model.calls[0].messages[-1].content
        assert [ev["data"]["mode"] for ev in e.events.of_run(run["id"], ("solve.mode",))] == ["loop"]
    finally:
        bot.stop()
        bot.store.close()
