# Smoke run, 2026-12-16: the Syntropy loop on Qwen3.5-0.8B on a CPU

**What this is:** a plumbing check. It shows that Syntropy 0.2's loop runs end to end on real weights:
measure → plan → verified synthetic tasks → data → LoRA training → serving → measure again.

**What this is not:** evidence for any hypothesis in [../paper.md](../paper.md). The held-out tasks come from the
same three toy task families as the training tasks, with a different seed, and the rule decides them. There is one
seed, no baseline other than the untrained base, and no people's data. Do not cite these numbers as results.

**Names.** The run came before Syntropy went from three Work Models to two (cortex and reflex). What the files
here call *instinct* is reflex's decision family, `refund_decision`: the same prompts and data, only the role's name
changed. It was trained as an adapter of its own; one reflex adapter on both decisions and tool calls was not
trained. The file names are kept as the run wrote them.

## Setting

* **Machine:** the coding session's cloud container: 4 CPU cores, 15 GB RAM, no GPU.
* **Libraries:** torch 2.15.0 (CPU), transformers 5.27.1, TRL 1.20.0, PEFT 0.22.0, datasets 5.2.0. llama.cpp was
  built from its `master` of 2026-12-16.
* **Base:** Qwen3.5-0.8B from Hugging Face, loaded text-only with `AutoModelForCausalLM`, in fp32.
* **Task families:** `syntropy/examples/business_families.py` as they were before commit cd69705. Two differences
  from the families shipped now:
  * the amount was then rounded the way Python floats round, so 1130.85 less 10% was expected as 1017.76, not
    1017.77;
  * the policy text said "rounded to cents".

  For this run `refund_call` also got a reference call built by the rule (`scripts/families_real.py`). The shipped
  family has none.
* **Serving:** `synth` and `eval` talked to `scripts/serve_local.py`, a throwaway OpenAI-compatible server over
  Transformers that serves the base and LoRA adapters by name; vLLM needs a GPU. The merged instinct model was
  served by `llama-server`, as `runs/instinct-sft.serve.sh` says.

## Steps and files

| Step | Command (abridged) | Files here |
|---|---|---|
| 1. Held-out sets | `scripts/make_sets.py`: own seed per family | `heldout_instinct.jsonl` (60), `heldout_reflex.jsonl` (30) |
| 2. Measure the base | `syntropy eval --model base` | `base_instinct.json` (32/60), `base_reflex.json` (1/30) |
| 3. Plan | `syntropy plan --metrics metrics.jsonl --budget 300` | `metrics.jsonl`, `plan*.json` |
| 4. Synthesize | `syntropy synth`; instinct with the base as teacher (2 samples) | not kept (deterministic from the plan and seed) |
| 5. Build | `syntropy build --min-real 0 --held-out heldout_*.jsonl` | `data/*.data.json`: 6 and 4 tasks dropped as held-out repeats |
| 6. Train | `syntropy recipe … --adapter lora --rank 16`, `syntropy train` | `runs/*.json`, `logs/train_*.log` |
| 7. Compare | `syntropy eval --model <adapter> --base-model base` | `eval_instinct.json`, `eval_reflex_sft.json` |
| 8. Quantize and serve | `convert_hf_to_gguf.py`, `llama-quantize … Q4_K_M`, `llama-server --jinja` | `logs/convert.log`, `logs/quantize.log`, `eval_instinct_gguf.json` |
| 9. Manifest | `syntropy manifest runs/instinct-sft/train.json --data …` | `manifest_instinct.json` |

`eval_instinct.json` was written before `syntropy eval` kept per-example verdicts, so it has the totals only.

## Numbers, as the files record them

| Run | Examples | Steps | Time | Loss or reward | Held-out, base → trained |
|---|---|---|---|---|---|
| instinct SFT (LoRA r16, 2 epochs, batch 4) | 83 | 42 | 648 s | loss 3.88 → 0.59 | 32/60 → 47/60; 19 wins, 4 losses, sign test p = 0.0026 |
| instinct, merged, GGUF Q4_K_M (535 MB) | — | — | — | — | 50/60 (no paired base run) |
| reflex SFT (LoRA r16, 25 steps, batch 4) | 207 (100 seen) | 25 | 1425 s | loss 0.48 → 0.0007 | 1/30 → 27/30 |
| reflex GRPO from the SFT adapter (4 generations) | 207 | 6 | 485 s | reward 1.0 in every group, so no gradient | not measured |
| instinct GRPO from the base (4 generations) | 83 | 10 | 187 s | reward 0.25 → 1.0; 70% of groups without signal | not measured |

The only paired comparison is the first row. The GGUF row is a separate run on the same 60 tasks.

## What the run found (fixed in commit cd69705, with regression tests)

1. The verifier read only JSON tool calls, but Qwen3.5 writes them as XML. Without the fix, every GRPO reward on
   reflex would have been 0.
2. 6 of the 60 instinct held-out tasks (and 4 of 30 reflex ones) had also been drawn for training. `build` now
   leaves out any record whose prompt matches a held-out example.
3. A misspelt hyperparameter was ignored.
4. `eval` did not keep per-example verdicts.
5. The trainer said nothing when a reasoning model was trained on answers without reasoning, or when every
   sample in every GRPO group got the same reward.
6. The example family rounded money the way floats round, not the way people do.

## To reproduce

You need the `train` extra, a local copy of Qwen3.5-0.8B and, for step 8, a built llama.cpp. Run from this
folder. `scripts/make_sets.py` writes the held-out sets with the families as they are now, so its prompts and the
expected amount for 1130.85 differ from the files kept here, and its files are named by family
(`heldout_refund_decision.jsonl`, …); use the kept files to repeat this run exactly.
