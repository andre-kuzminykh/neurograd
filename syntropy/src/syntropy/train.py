"""Running a recipe: one Work Model trained with TRL and PEFT, inside your own perimeter.

This is the one module of Syntropy that needs more than the standard library: PyTorch, Transformers, TRL, PEFT and
Datasets (``pip install 'syntropy-learn[train]'``), and for ``qlora`` bitsandbytes and a CUDA GPU. They are
imported when a recipe runs, never on ``import syntropy``, so the rest of the package stays offline and light.

``run(recipe)``:

1. reads the recipe's data and renders every record with the base model's own chat template (its tools, its
   reasoning switch from ``template``), splitting each into the prompt and the part to learn, so that only the
   answer is trained on; a record the template renders differently with and without its answer is skipped and
   counted, never trained on half-rendered;
2. loads the base (4-bit NF4 for ``qlora``), adds a low-rank adapter or continues from ``start``, and trains with
   the recipe's method: ``sft``, ``dpo``, ``kto`` (good and bad weighted so that neither side dominates) or
   ``grpo``, whose reward is ``syntropy.verify`` on each sampled completion: 1 when the task's verifier passes it,
   0 otherwise;
3. saves the adapter, merges it into the base when ``serve.merge`` asks, and writes ``serve.sh`` with the commands
   that quantize and serve the result;
4. with ``eval`` examples, answers each with the base and with the trained model and compares them pair by pair
   (``syntropy.evaluate``): a model is reported better only when the pairs say so;
5. writes ``train.json``: the recipe, a SHA-256 of every data file, the versions of the libraries, the losses, the
   evaluation and the time it took.

The suite runs it end to end on a tiny random model on a CPU (``tests/test_syntropy_train.py``, skipped when the
libraries are missing). It has also run on Qwen3.5-0.8B on a CPU (SFT, GRPO, the merge; the README's "Tried on a
small Qwen"), not on a GPU and not with QLoRA.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

from . import evaluate, recipes, roles, verify
from ._version import __version__

NEEDS = ("torch", "transformers", "trl", "peft", "datasets")


def _libs() -> dict[str, Any]:
    missing, mods = [], {}
    for name in NEEDS:
        try:
            mods[name] = __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise RuntimeError(f"training needs {', '.join(missing)}: pip install 'syntropy-learn[train]' "
                           "(and a CUDA build of PyTorch for a GPU)")
    return mods


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: str | Path) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


# -- rendering --------------------------------------------------------------------------------------------------------
def _plain(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as chat templates read them: tool-call arguments as objects, nothing but what a template uses."""
    out = []
    for m in messages:
        msg = {"role": m["role"], "content": str(m.get("content") or "")}
        if m.get("reasoning_content"):
            msg["reasoning_content"] = str(m["reasoning_content"])
        if m.get("tool_calls"):
            msg["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in verify.as_message(m)["tool_calls"]]
        for k in ("tool_call_id", "name"):
            if m.get(k):
                msg[k] = m[k]
        out.append(msg)
    return out


def render(tokenizer: Any, record: dict[str, Any], method: str, template: dict[str, Any]) -> dict[str, Any] | None:
    """One record → the strings a trainer reads, or ``None`` when the template cannot split it cleanly."""
    tools = record.get("tools") or None

    def text(msgs: list[dict[str, Any]], gen: bool) -> str:
        return tokenizer.apply_chat_template(_plain(msgs), tools=tools, tokenize=False, add_generation_prompt=gen,
                                             **template)

    def split(prompt_msgs: list[dict[str, Any]], answer: list[dict[str, Any]]) -> tuple[str, str] | None:
        prompt = text(prompt_msgs, True)
        full = text(prompt_msgs + answer, False)
        return (prompt, full[len(prompt):]) if full.startswith(prompt) and len(full) > len(prompt) else None

    if method == "sft":
        msgs = record["messages"]
        parts = split(msgs[:-1], msgs[-1:])
        return {"prompt": parts[0], "completion": parts[1]} if parts else None
    if method == "dpo":
        good, bad = split(record["prompt"], record["chosen"]), split(record["prompt"], record["rejected"])
        return {"prompt": good[0], "chosen": good[1], "rejected": bad[1]} if good and bad else None
    if method == "kto":
        parts = split(record["prompt"], record["completion"])
        return {"prompt": parts[0], "completion": parts[1], "label": bool(record["label"])} if parts else None
    if method == "grpo":
        return {"prompt": text(record["prompt"], True), "verify": json.dumps(record["verify"], ensure_ascii=False)}
    raise ValueError(f"unknown method {method!r}")


def without_reasoning(r: dict[str, Any], rows: list[dict[str, Any]]) -> int:
    """How many answers to learn have no reasoning, for a Work Model that reasons with thinking on (0 otherwise).
    A ``grpo`` run has none to count: the model writes its own."""
    if not (roles.get(r["role"]).reasoning and r["template"].get("enable_thinking")) or r["method"] == "grpo":
        return 0
    side = {"sft": lambda x: x["messages"][-1:], "dpo": lambda x: x["chosen"][-1:],
            "kto": lambda x: x["completion"][-1:] if x.get("label") else []}[r["method"]]
    return sum(1 for x in rows for m in side(x) if not str(m.get("reasoning_content") or "").strip())


def verifier_reward(prompts: list[Any], completions: list[Any], verify: list[str], **_: Any) -> list[float]:
    """GRPO's reward: each completion checked by its task's verifier (``syntropy.verify``), 1.0 or 0.0."""
    out = []
    for completion, spec in zip(completions, verify):
        answer = completion if isinstance(completion, str) else (completion[-1] if completion else "")
        try:
            out.append(_reward(json.loads(spec), answer))
        except Exception:  # a completion the verifier cannot read is a wrong one
            out.append(0.0)
    return out


def _reward(spec: dict[str, Any], answer: Any) -> float:
    return verify.reward(spec, answer)


# -- a local answerer, for the evaluation ------------------------------------------------------------------------------
class LocalModel:
    """A loaded model as a ``sample`` answerer: greedy, one answer, rendered with the recipe's template."""

    def __init__(self, model: Any, tokenizer: Any, template: dict[str, Any], max_new_tokens: int = 256,
                 name: str = "local") -> None:
        self.model, self.tokenizer, self.template = model, tokenizer, template
        self.max_new_tokens, self.name = max_new_tokens, name

    def sample(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, n: int = 1,
               seed: int = 0) -> list[str]:
        import torch

        prompt = self.tokenizer.apply_chat_template(_plain(messages), tools=tools, tokenize=False,
                                                    add_generation_prompt=True, **self.template)
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        return [self.tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)
                .replace(self.tokenizer.eos_token or "\0", "").strip()]


# -- the run ------------------------------------------------------------------------------------------------------------
def run(recipe: dict[str, Any] | str | Path, *, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Train one Work Model as the recipe says; returns the ``train.json`` report (also written to ``out``)."""
    r = recipes.load(recipe) if isinstance(recipe, (str, Path)) else recipe
    problems = recipes.check(r)
    if problems:
        raise ValueError("; ".join(problems))
    libs = _libs()
    torch, transformers, trl, peft, datasets = (libs[n] for n in NEEDS)
    started = time.time()
    out = Path(r["out"])
    out.mkdir(parents=True, exist_ok=True)
    method, t, a = r["method"], r["train"], r["adapter"]
    cuda = torch.cuda.is_available()
    bf16 = bool(t.get("bf16")) and cuda and torch.cuda.is_bf16_supported()

    tokenizer = transformers.AutoTokenizer.from_pretrained(r["base"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = read_jsonl(r["data"]["train"])
    rendered, skipped, too_long = [], 0, 0
    for rec in rows:
        x = render(tokenizer, rec, method, r["template"])
        if x is None:
            skipped += 1
        elif method != "grpo" and len(tokenizer(x["prompt"], add_special_tokens=False)["input_ids"]) >= t["max_length"]:
            too_long += 1  # its answer would be cut away whole: nothing left to learn from it
        else:
            rendered.append(x)
    if not rendered:
        raise RuntimeError(f"nothing to train on in {r['data']['train']} ({len(rows)} record(s): {skipped} the "
                           f"template could not split, {too_long} whose prompt alone fills max_length)")
    log(f"{r['role']} {method}: {len(rendered)} example(s), {skipped} skipped by the template, {too_long} too long")
    bare = without_reasoning(r, rows)
    if bare:
        log(f"warning: {bare} of {len(rows)} answer(s) to learn have no reasoning, and the template renders each with "
            f"an empty think block: that teaches {r['role']} to answer without thinking. Give the teacher's reasoning "
            f"(reasoning_content), or train such tasks with grpo, where the model reasons on its own")
    data = datasets.Dataset.from_list(rendered)

    load: dict[str, Any] = {"dtype": torch.bfloat16 if bf16 else torch.float32}
    if a["kind"] == "qlora":
        if not cuda:
            raise RuntimeError("qlora loads the base in 4 bits with bitsandbytes, which needs a CUDA GPU")
        load["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = transformers.AutoModelForCausalLM.from_pretrained(r["base"], **load)
    peft_config = None
    if r.get("start"):
        model = peft.PeftModel.from_pretrained(model, r["start"], is_trainable=True)
    elif a["kind"] != "full":
        if a["kind"] == "qlora":
            model = peft.prepare_model_for_kbit_training(model)
        peft_config = peft.LoraConfig(r=a["r"], lora_alpha=a.get("alpha", 2 * a["r"]),
                                      lora_dropout=a.get("dropout", 0.0), target_modules=a.get("target_modules"),
                                      task_type="CAUSAL_LM")

    common = {"output_dir": str(out / "checkpoints"), "num_train_epochs": t["epochs"], "learning_rate": t["lr"],
              "per_device_train_batch_size": t["batch"], "gradient_accumulation_steps": t["grad_accum"],
              "warmup_steps": t.get("warmup", 0.0), "logging_steps": 1, "save_strategy": "no", "report_to": "none",
              "seed": r["seed"], "bf16": bf16, "use_cpu": not cuda, "max_steps": int(t.get("max_steps", -1))}
    extra: dict[str, Any] = {}
    if method == "sft":
        cfg = trl.SFTConfig(**common, max_length=t["max_length"], completion_only_loss=bool(t.get("completion_only", True)),
                            packing=False)
        trainer = trl.SFTTrainer(model=model, args=cfg, train_dataset=data, processing_class=tokenizer,
                                 peft_config=peft_config)
    elif method == "dpo":
        cfg = trl.DPOConfig(**common, beta=t["beta"], max_length=t["max_length"])
        trainer = trl.DPOTrainer(model=model, args=cfg, train_dataset=data, processing_class=tokenizer,
                                 peft_config=peft_config)
    elif method == "kto":
        good = sum(1 for x in rendered if x["label"])
        bad = len(rendered) - good
        if not good or not bad:
            raise RuntimeError(f"kto needs good and bad examples; there are {good} good and {bad} bad")
        # the KTO paper keeps λ_D·n_D / (λ_U·n_U) within [1, 4/3]: weight the smaller side up to balance them
        dw, uw = (bad / good, 1.0) if good < bad else (1.0, good / bad)
        extra = {"desirable_weight": round(dw, 4), "undesirable_weight": round(uw, 4)}
        cfg = trl.KTOConfig(**common, beta=t["beta"], max_length=t["max_length"], **extra)
        trainer = trl.KTOTrainer(model=model, args=cfg, train_dataset=data, processing_class=tokenizer,
                                 peft_config=peft_config)
    else:
        cfg = trl.GRPOConfig(**common, beta=t["beta"], num_generations=t["generations"],
                             max_completion_length=t["max_completion"], temperature=t.get("temperature", 1.0))
        trainer = trl.GRPOTrainer(model=model, reward_funcs=[verifier_reward], args=cfg, train_dataset=data,
                                  processing_class=tokenizer, peft_config=peft_config)
    result = trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    rewards = [h["reward"] for h in trainer.state.log_history if "reward" in h]
    flat = [float(h["frac_reward_zero_std"]) for h in trainer.state.log_history if "frac_reward_zero_std" in h]
    flat_share = round(sum(flat) / len(flat), 4) if flat else None
    if flat_share is not None and flat_share >= 0.9:
        log(f"warning: in {flat_share:.0%} of grpo's groups every sample got the same reward, so they taught nothing "
            f"(mean reward {sum(rewards) / len(rewards):.2f}): give tasks the model passes only sometimes — "
            f"rl.jsonl's teacher_pass tells which — or start from a model that still fails some")
    trained = trainer.model
    trained.save_pretrained(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    log(f"adapter saved to {out / 'adapter'}")

    report_eval = None
    held = read_jsonl(r["data"]["eval"])
    limit = int(t.get("eval_limit", 200))
    if held and t.get("evaluate", True):
        trained.eval()
        tmpl, budget = r["template"], int(t.get("eval_new_tokens", r["train"].get("max_completion", 256)))
        labels = evaluate.labels_of(held + [x for x in rows if "messages" in x])  # the set, from all it has seen
        after = evaluate.score(LocalModel(trained, tokenizer, tmpl, budget, "trained"), held, limit=limit,
                               labels=labels)
        if hasattr(trained, "disable_adapter"):
            with trained.disable_adapter():
                before = evaluate.score(LocalModel(trained, tokenizer, tmpl, budget, "base"), held, limit=limit,
                                        labels=labels)
            report_eval = evaluate.compare(before, after)
        else:  # a full fine-tune has no adapter to switch off: the trained model alone
            report_eval = {"trained": {k: after[k] for k in ("scored", "passed", "rate", "low", "high", "unscored")}}
        log(f"held-out: {json.dumps({k: report_eval[k] for k in ('wins', 'losses', 'p', 'verdict') if k in report_eval})}")

    if r["serve"].get("merge") and hasattr(trained, "merge_and_unload"):
        if a["kind"] == "qlora":  # a 4-bit base cannot take a merge: load it again in bf16 and merge there
            base = transformers.AutoModelForCausalLM.from_pretrained(r["base"], dtype=torch.bfloat16)
            merged = peft.PeftModel.from_pretrained(base, str(out / "adapter")).merge_and_unload()
        else:
            merged = trained.merge_and_unload()
        merged.save_pretrained(str(out / "merged"))
        tokenizer.save_pretrained(str(out / "merged"))
        log(f"merged model saved to {out / 'merged'}")
    (out / "serve.sh").write_text("#!/bin/sh\n# written by syntropy.train; quantizing and serving are run by you\n"
                                  "set -e\n" + "\n".join(recipes.serve_commands(r)) + "\n", encoding="utf-8")
    report = {
        "format": "syntropy.train/1", "role": r["role"], "method": method, "recipe": r,
        "data": {k: {"path": v, "sha256": sha256(v)} for k, v in r["data"].items()},
        "examples": len(rendered), "skipped_by_template": skipped, "too_long": too_long,
        "without_reasoning": bare, "method_options": extra,
        "libraries": {n: getattr(libs[n], "__version__", "?") for n in NEEDS}, "syntropy": __version__,
        "device": "cuda" if cuda else "cpu", "steps": int(result.global_step),
        "loss": {"first": losses[0] if losses else None, "last": losses[-1] if losses else None},
        "reward": {"first": rewards[0] if rewards else None, "last": rewards[-1] if rewards else None,
                   "groups_without_signal": flat_share},
        "eval": report_eval, "adapter": str(out / "adapter"),
        "merged": str(out / "merged") if (out / "merged").exists() else None,
        "seconds": round(time.time() - started, 1),
    }
    (out / "train.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                                    encoding="utf-8")
    return report
