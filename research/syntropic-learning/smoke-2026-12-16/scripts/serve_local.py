"""A tiny OpenAI-compatible chat server over one local model, for testing Syntropy's loop on CPU.

Model "base" is the base model; any other name is a LoRA adapter given with --adapter NAME=PATH. Tool calls and
reasoning are parsed out of the raw text the way vLLM's parsers do it, using syntropy.verify.as_message's reading.
Not part of the package: a test harness only.
"""
from pathlib import Path
SYNTROPY = Path(__file__).resolve().parents[4] / "syntropy"  # the repository's syntropy/ folder
import argparse, json, re, sys, time, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(SYNTROPY / "src"))
from syntropy import verify, train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapter", action="append", default=[], help="NAME=PATH")
ap.add_argument("--port", type=int, default=8077)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
names = []
if a.adapter:
    from peft import PeftModel
    for i, spec in enumerate(a.adapter):
        name, path = spec.split("=", 1)
        model = PeftModel.from_pretrained(model, path, adapter_name=name) if i == 0 else model
        if i:
            model.load_adapter(path, adapter_name=name)
        names.append(name)
model.eval()
lock = threading.Lock()
stats = {"requests": 0, "tokens": 0, "seconds": 0.0}


def complete(body):
    name = body.get("model", "base")
    if name != "base" and name not in names:
        raise ValueError(f"unknown model {name!r}; have base and {names}")
    kwargs = dict(body.get("chat_template_kwargs") or {})
    msgs = train._plain(body["messages"])
    prompt = tok.apply_chat_template(msgs, tools=body.get("tools") or None, tokenize=False,
                                     add_generation_prompt=True, **kwargs)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    n, temp = int(body.get("n", 1)), float(body.get("temperature", 0.0))
    gen = dict(max_new_tokens=int(body.get("max_tokens", 256)), pad_token_id=tok.pad_token_id or tok.eos_token_id,
               num_return_sequences=n)
    if temp > 0:
        gen.update(do_sample=True, temperature=temp, top_p=0.95)
    else:
        gen.update(do_sample=False)
    torch.manual_seed(int(body.get("seed", 0)))
    t = time.time()
    with lock, torch.no_grad():
        if names:
            if name == "base":
                with model.disable_adapter():
                    out = model.generate(**ids, **gen)
            else:
                model.set_adapter(name)
                out = model.generate(**ids, **gen)
        else:
            out = model.generate(**ids, **gen)
    stats["seconds"] += time.time() - t
    choices = []
    start = ids["input_ids"].shape[1]
    for i, seq in enumerate(out):
        stats["tokens"] += int((seq[start:] != (tok.pad_token_id or -1)).sum())
        raw = tok.decode(seq[start:], skip_special_tokens=False)
        raw = raw.split(tok.eos_token)[0] if tok.eos_token else raw
        raw = raw.replace(tok.pad_token or "\0", "")
        reasoning = ""
        if "</think>" in raw:
            reasoning, _ = raw.split("</think>", 1)
            reasoning = reasoning.replace("<think>", "").strip()
        msg = verify.as_message(raw)
        m = {"role": "assistant", "content": msg["content"] or None}
        if msg["tool_calls"]:
            m["tool_calls"] = [{"id": f"call_{i}_{j}", "type": "function",
                                "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                               for j, c in enumerate(msg["tool_calls"])]
        if reasoning:
            m["reasoning_content"] = reasoning
        choices.append({"index": i, "message": m, "finish_reason": "stop", "raw": raw})
    stats["requests"] += 1
    return {"object": "chat.completion", "model": name, "choices": choices}


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "base"}] + [{"id": n} for n in names], "stats": stats}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data, code = complete(body), 200
        except Exception as exc:
            data, code = {"error": {"message": f"{type(exc).__name__}: {exc}"}}, 400
        out = json.dumps(data).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)


print(f"serving base + {names} on :{a.port}", flush=True)
HTTPServer(("127.0.0.1", a.port), H).serve_forever()
