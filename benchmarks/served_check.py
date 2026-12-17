"""Whether a model you serve can run τ²'s conversations, asked before a series spends hours on it.

Three questions to each OpenAI-compatible server (vLLM, SGLang, llama.cpp's server, Ollama, LM Studio), with no key:
whether it serves the model under the name given and how long a context it holds (``max_model_len``, vLLM's); whether
it answers a request for a tool call with a call (``tool_calls``), not with the call written out as text, which
τ²'s agent cannot read (vLLM: ``--enable-auto-tool-choice`` and the family's ``--tool-call-parser``); and whether it
answers a request for a JSON object with one, which Neuronium's checks and τ²'s judge parse.

    python3 -m benchmarks.served_check --server http://localhost:8001/v1 small --server http://localhost:8002/v1 big

``--extra`` is a JSON object every request carries (``LOCAL_EXTRA`` of ``tau2_ab.sh``). The exit status is 1 when a
server failed a question; each line says which and what to change. Only the standard library is used, so the host's
own Python runs it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "The weather in a city now.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
THINK = re.compile(r"<think>.*?</think>", re.S)  # a thinking model's thoughts, when no reasoning parser takes them
WRITTEN = re.compile(r"<tool_call>|\"name\"\s*:\s*\"get_weather\"|get_weather\s*\(")


DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # your own server: never through a proxy


def ask(base: str, path: str, body: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    """One request to the server, sent to it directly, not through a proxy the environment names; its JSON answer."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"})
    with DIRECT.open(req, timeout=timeout) as resp:  # the address a person gave
        return json.loads(resp.read().decode("utf-8"))


def check(base: str, model: str, extra: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    """The three answers of one server: ``served``, ``max_model_len``, ``tool_call`` (native, text or none),
    ``json`` and ``problems``, each problem with what to change."""
    out: dict[str, Any] = {"base": base, "model": model, "problems": []}
    try:
        cards = ask(base, "/models", timeout=timeout).get("data") or []
    except (OSError, ValueError, urllib.error.URLError) as exc:
        out["problems"].append(f"no answer from {base}/models ({type(exc).__name__}: {exc}): is the server up?")
        return out
    names = [str(c.get("id")) for c in cards]
    card = next((c for c in cards if c.get("id") == model), None)
    out["served"] = names
    if card is None:
        out["problems"].append(f"the server serves {', '.join(names) or 'nothing'}, not {model}: name the model as "
                               "the server does (vLLM: --served-model-name)")
        return out
    if card.get("max_model_len"):
        out["max_model_len"] = int(card["max_model_len"])
    common = {"model": model, "temperature": 0, "max_tokens": 1024, **(extra or {})}
    started = time.monotonic()
    try:
        msg = (ask(base, "/chat/completions", {**common, "tools": [TOOL], "tool_choice": "auto", "messages": [
            {"role": "user", "content": "What is the weather in Paris now? Use the tool."}]},
            timeout=timeout).get("choices") or [{}])[0].get("message") or {}
    except (OSError, ValueError, urllib.error.URLError) as exc:
        out["tool_call"] = "error"
        out["problems"].append(f"a request with a tool failed ({type(exc).__name__}: {exc}): vLLM needs "
                               "--enable-auto-tool-choice and the family's --tool-call-parser")
        msg = None
    if msg is not None:
        calls = msg.get("tool_calls") or []
        text = THINK.sub("", str(msg.get("content") or ""))
        if calls and (calls[0].get("function") or {}).get("name") == "get_weather":
            out["tool_call"] = "native"
            try:
                args = json.loads((calls[0].get("function") or {}).get("arguments") or "{}")
            except ValueError:
                args = {}
            if not isinstance(args, dict) or not str(args.get("city", "")).strip():
                out["problems"].append(f"the call's arguments are not the city as JSON ({calls[0]['function']})")
        elif WRITTEN.search(text):
            out["tool_call"] = "text"
            out["problems"].append("the call came back written out as text: start vLLM with "
                                   "--enable-auto-tool-choice and the --tool-call-parser of the model's family "
                                   "(Neuronium reads such calls; τ²'s own agent does not)")
        else:
            out["tool_call"] = "none"
            out["problems"].append(f"asked to use the tool, the model answered without it: {text[:120]!r}")
    try:
        msg = (ask(base, "/chat/completions", {**common, "response_format": {"type": "json_object"}, "messages": [
            {"role": "user", "content": 'Reply with a JSON object: {"ok": true}.'}]},
            timeout=timeout).get("choices") or [{}])[0].get("message") or {}
        value = json.loads(THINK.sub("", str(msg.get("content") or "")).strip())
        out["json"] = isinstance(value, dict)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        out["json"] = False
        out["problems"].append(f"no JSON object when asked for one ({type(exc).__name__}): a server that refuses "
                               "response_format needs json_mode false in Neuronium's model section")
    else:
        if not out["json"]:
            out["problems"].append("asked for a JSON object, the model answered something else")
    out["seconds"] = round(time.monotonic() - started, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="served_check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", nargs=2, action="append", required=True, metavar=("BASE", "MODEL"),
                    help="a server's base URL (…/v1) and the model's name there; repeat for each")
    ap.add_argument("--extra", default="", help="a JSON object every request carries")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds for one answer")
    a = ap.parse_args(argv)
    extra = json.loads(a.extra) if a.extra.strip() else None
    if extra is not None and not isinstance(extra, dict):
        raise SystemExit("served_check: --extra is a JSON object")
    failed = 0
    for base, model in a.server:
        r = check(base, model, extra, a.timeout)
        window = f", context {r['max_model_len']} tokens" if r.get("max_model_len") else ""
        state = "ok  " if not r["problems"] else "FAIL"
        print(f"{state} {model} at {base}: tool call {r.get('tool_call', '-')}, JSON {r.get('json', '-')}{window}"
              + (f", {r['seconds']} s" if "seconds" in r else ""), flush=True)
        for p in r["problems"]:
            print(f"     {p}", flush=True)
        failed += bool(r["problems"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
