"""Training recipes: how one Work Model is trained, written down as data before anything runs.

A recipe (``syntropy.recipe/1``) names the Work Model, the base model, the method, the adapter, the data, the
hyperparameters, the seed and how the result is served. ``syntropy.train`` runs it; a person can read it, change
it, and run it again to get the same model from the same data.

* **Methods.** ``sft`` (supervised, on ``sft.jsonl``), ``dpo`` (preference pairs, arXiv 2305.18290), ``kto``
  (unpaired good/bad, arXiv 2402.01306) and ``grpo`` (a group-relative policy optimisation on ``rl.jsonl``, with
  the verifiers as the reward: reinforcement learning with verifiable rewards, arXiv 2402.03300). The usual order is
  supervised first, then preferences or reinforcement learning on top of the adapter it made.
* **Adapters.** ``lora`` (a low-rank adapter in bf16), ``qlora`` (the base loaded in 4-bit NF4 while the adapter
  trains, arXiv 2305.14314: a large base on a smaller GPU) or ``full``. A low-rank adapter learns less of the new
  domain than full fine-tuning and forgets less of everything else (arXiv 2405.09673): the default.
* **Serving, quantized.** ``fp8`` (vLLM quantizes the weights on load; the adapter is served beside the base, and
  cortex and reflex can share one base as two adapters), ``gguf-q4_k_m`` and the other GGUF types (the adapter
  merged, converted and quantized with llama.cpp: a small reflex on a CPU or a small GPU, for cheap decisions and
  steps) or ``bf16`` (as trained). ``syntropy.train`` merges; the quantizing and serving commands are written into
  ``serve.sh``, for the tools that do it best.

**The defaults are a starting point, not a measurement.** The base models below are the newest open-weight Qwen
models when this was written (December 2026): one mixture-of-experts model with about 3B active parameters for
cortex and reflex, which can then be served once with two adapters. Where reflex's steps and decisions must be
cheaper, a small dense base (``--base``) merged and quantized to GGUF serves them on a CPU; that is a way to serve
reflex, not another Work Model. Check each model card before a run: the size, the licence, the chat template's
switch for reasoning (``template``), and that your training stack supports the architecture. The whole loop is
best tried first on a small base (a few billion parameters), where a mistake in the data costs minutes.
"""
from __future__ import annotations

import copy
import json
import shlex
from pathlib import Path
from typing import Any

from .roles import ROLES

RECIPE = "syntropy.recipe/1"
METHODS = ("sft", "dpo", "kto", "grpo")
ADAPTERS = ("lora", "qlora", "full")
SERVING = ("fp8", "gguf-q4_k_m", "gguf-q5_k_m", "gguf-q8_0", "bf16")
DATA_FILE = {"sft": "sft.jsonl", "dpo": "pairs.jsonl", "kto": "binary.jsonl", "grpo": "rl.jsonl"}

# Per Work Model: the base, the chat template's switches, the adapter, the serving. Every value can be overridden.
DEFAULTS: dict[str, dict[str, Any]] = {
    "cortex": {
        "base": "Qwen/Qwen4-35B-A3B",
        "template": {"enable_thinking": True, "reasoning_effort": "high"},
        "adapter": {"kind": "lora", "r": 32, "alpha": 64, "dropout": 0.05, "target_modules": "all-linear"},
        "max_length": 16384, "max_completion": 4096,
        "serve": {"engine": "vllm", "quantization": "fp8", "merge": False, "name": "cortex"},
    },
    "reflex": {
        "base": "Qwen/Qwen4-35B-A3B",
        "template": {"enable_thinking": False, "reasoning_effort": "off"},
        "adapter": {"kind": "lora", "r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"},
        "max_length": 8192, "max_completion": 1024,
        "serve": {"engine": "vllm", "quantization": "fp8", "merge": False, "name": "reflex"},
    },
}

# Every hyperparameter the trainer reads; a recipe with any other key is refused, so a misspelt one is never ignored.
TRAIN_KEYS = ("epochs", "lr", "batch", "grad_accum", "warmup", "max_length", "max_completion", "bf16",
              "completion_only", "beta", "generations", "temperature", "max_steps", "evaluate", "eval_limit",
              "eval_new_tokens")

METHOD_DEFAULTS: dict[str, dict[str, Any]] = {
    "sft": {"epochs": 2, "lr": 1e-4, "completion_only": True},
    "dpo": {"epochs": 1, "lr": 1e-5, "beta": 0.1},
    "kto": {"epochs": 1, "lr": 1e-5, "beta": 0.1},
    "grpo": {"epochs": 1, "lr": 1e-5, "beta": 0.0, "generations": 8, "temperature": 1.0},
}


def recipe(role: str, method: str = "sft", *, data: str | Path = "data", out: str | Path | None = None,
           base: str | None = None, adapter: dict[str, Any] | None = None, start: str | Path | None = None,
           serve: dict[str, Any] | None = None, seed: int = 0, **train: Any) -> dict[str, Any]:
    """A recipe for one Work Model and method, from the defaults; any part can be overridden.

    ``data`` is the folder ``build`` wrote for this role; ``start`` is an adapter to continue from (the
    supervised one, before ``dpo``, ``kto`` or ``grpo``); ``train`` overrides hyperparameters (``epochs``, ``lr``,
    ``batch``, ``grad_accum``, ``max_length``, ``beta``, ``generations`` …)."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    d = copy.deepcopy(DEFAULTS[role])
    folder = Path(data)
    hyper = {"epochs": 1, "lr": 1e-4, "batch": 1, "grad_accum": 16, "warmup": 0.03,
             "max_length": d["max_length"], "max_completion": d["max_completion"], "bf16": True,
             **METHOD_DEFAULTS[method], **train}
    r = {
        "format": RECIPE, "role": role, "method": method, "base": base or d["base"], "seed": int(seed),
        "template": d["template"], "adapter": {**d["adapter"], **(adapter or {})},
        "start": str(start) if start else None,
        "data": {"train": str(folder / DATA_FILE[method]), "eval": str(folder / "eval.jsonl"),
                 "summary": str(folder / "data.json")},
        "train": hyper,
        "out": str(out or Path("runs") / f"{role}-{method}"),
        "serve": {**d["serve"], **(serve or {})},
    }
    problems = check(r)
    if problems:
        raise ValueError("; ".join(problems))
    return r


def check(r: Any) -> list[str]:
    """Problems with a recipe; ``[]`` when it can run."""
    if not isinstance(r, dict) or r.get("format") != RECIPE:
        return [f"not a {RECIPE}"]
    out = []
    if r.get("role") not in ROLES:
        out.append(f"role must be one of {', '.join(ROLES)}")
    if r.get("method") not in METHODS:
        out.append(f"method must be one of {', '.join(METHODS)}")
    if not str(r.get("base") or "").strip():
        out.append("a recipe names its base model")
    a = r.get("adapter") or {}
    if a.get("kind") not in ADAPTERS:
        out.append(f"adapter.kind must be one of {', '.join(ADAPTERS)}")
    elif a["kind"] != "full" and not (isinstance(a.get("r"), int) and a["r"] > 0):
        out.append("a low-rank adapter has a rank r > 0")
    t = r.get("train") or {}
    unknown = sorted(set(t) - set(TRAIN_KEYS))
    if unknown:
        out.append(f"unknown train key(s) {', '.join(unknown)}; known: {', '.join(TRAIN_KEYS)}")
    for key in ("epochs", "batch", "grad_accum", "max_length"):
        if not (isinstance(t.get(key), (int, float)) and t[key] > 0):
            out.append(f"train.{key} must be positive")
    if not (isinstance(t.get("lr"), (int, float)) and 0 < t["lr"] < 1):
        out.append("train.lr must be within (0, 1)")
    if r.get("method") == "grpo" and not (isinstance(t.get("generations"), int) and t["generations"] >= 2):
        out.append("grpo compares a group: train.generations must be at least 2")
    q = (r.get("serve") or {}).get("quantization")
    if q is not None and q not in SERVING:
        out.append(f"serve.quantization must be one of {', '.join(SERVING)} or null")
    if str(q or "").startswith("gguf") and not (r.get("serve") or {}).get("merge"):
        out.append("a GGUF model is a merged one: set serve.merge")
    return out


def load(path: str | Path) -> dict[str, Any]:
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = check(r)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return r


def save(r: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def serve_commands(r: dict[str, Any], *, adapters: dict[str, str] | None = None) -> list[str]:
    """The commands that quantize and serve a trained Work Model, for ``serve.sh``. Not run by Syntropy.

    ``adapters`` maps served names to adapter folders, so cortex and reflex trained on one base can be served by
    one vLLM process. The server is given the chat template's switches the model was trained under (``template``): a
    reflex that learned to answer at once, asked with reasoning on, is asked in a way it never saw."""
    s, out = r["serve"], Path(r["out"])
    q = s.get("quantization")
    name = s.get("name") or r["role"]
    template = r.get("template") or {}
    if str(q or "").startswith("gguf"):
        kind = q.split("-", 1)[1].upper()
        thinks = template.get("enable_thinking")
        mode = "" if thinks is None else f" --reasoning {'on' if thinks else 'off'}"
        return [
            "# needs a checkout of llama.cpp (https://github.com/ggml-org/llama.cpp), built, in $LLAMA_CPP, and for its",
            "# converter this python with the trainer and `pip install sentencepiece`",
            f"python \"$LLAMA_CPP/convert_hf_to_gguf.py\" {out / 'merged'} --outtype bf16 --outfile {out / 'model-bf16.gguf'}",
            f"\"$LLAMA_CPP/build/bin/llama-quantize\" {out / 'model-bf16.gguf'} {out / f'model-{q[5:]}.gguf'} {kind}",
            f"\"$LLAMA_CPP/build/bin/llama-server\" -m {out / f'model-{q[5:]}.gguf'} --alias {name} --port 8081 --jinja"
            + mode,
        ]
    lora = adapters or {name: str(out / "adapter")}
    base = str(out / "merged") if s.get("merge") else r["base"]
    flags = "" if s.get("merge") else (" --enable-lora --max-lora-rank " + str(max(64, int(r["adapter"].get("r") or 0)))
                                       + " --lora-modules " + " ".join(f"{k}={v}" for k, v in sorted(lora.items())))
    quant = " --quantization fp8" if q == "fp8" else ""
    # one default for the whole server: of two Work Models in it, each request says which way (neuronium_roles)
    same = f" --default-chat-template-kwargs {shlex.quote(json.dumps(template))}" if template and len(lora) == 1 else ""
    return [f"vllm serve {base}{quant}{flags}{same} --port 8000"]


def neuronium_roles(urls: dict[str, str] | None = None) -> dict[str, Any]:
    """The ``roles`` block of a Neuronium config that sends each Work Model its calls, served by the commands
    above. A person puts it in; the host's gate does not measure a model routed this way, so measure it first
    (``syntropy eval``) on people's held-out examples. Each request carries the template's switches of its Work Model:
    the two are served as one base, and one of them reasons."""
    u = {"cortex": "http://127.0.0.1:8000/v1", "reflex": "http://127.0.0.1:8000/v1", **(urls or {})}

    def served(name: str) -> dict[str, Any]:
        return {"provider": "vllm", "name": name, "base_url": u[name],
                "extra": {"chat_template_kwargs": dict(DEFAULTS[name]["template"])}}

    # the critic and the learner keep their own models: they are the yardstick and the teacher, not the work
    return {"planner": served("cortex"), "worker": served("reflex"), "writer": served("reflex"),
            "extractor": served("reflex"), "summarizer": served("reflex")}
