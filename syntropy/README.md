# Syntropy

**Learning from people's corrections.** Syntropy reads the decision journal — every result a person accepted,
rejected or corrected, and why — and turns it into something a model can use:

* **A model behind an API** (its weights cannot change): a *few-shot pack*. Corrections and well-rated answers
  become worked examples; each request gets the ones most similar to its task, in its system message.
* **A closed perimeter** (you run your own model): *training data*. Supervised examples, preference pairs and
  binary good/bad examples, as JSON lines for your own fine-tuning stack.

Syntropy is a plug-in ("perk") for [Neuronium](../neuronium/) and also works alone. Pure Python ≥ 3.10, no
dependencies, offline and deterministic. Version 0.1.0 is a **reference implementation**: the similarity is
lexical, nothing is optimized against a metric, and Syntropy trains no model (see [Not yet](#not-yet)).

*[Русская версия](README.ru.md)*

## Install

```bash
pip install syntropy-learn      # the import name is `syntropy`; `syntropy` on PyPI is a different project
```

From a checkout of the family: `pip install -e './syntropy[dev]'`, then `cd syntropy && python -m pytest -q`.

## With Neuronium

Name the plug-in in the workspace's `.neuronium/config.json`:

```json
{"plugins": {"fewshot": {"use": "syntropy.fewshot:FewShotCompiler", "options": {"k": 4}}}}
```

Work as usual and say what was wrong; every verdict is a journal entry:

```bash
neuronium run "Write a greeting for Acme"
neuronium bad -m "too casual for a new client" --fix "Dear Acme team, …"   # an `edit` of the last run
neuronium run "Write a greeting for Initech"
neuronium good                                                           # an `accept` of the last run
neuronium plugins compile fewshot     # the journal → a fewshot-pack, submitted as `pending`
neuronium plugins admit ID            # the gate measures it on your eval cases; only then is it live
neuronium plugins rollback ID         # take it out of service
```

A second verdict on the same run replaces your first (the journal's `supersedes`), so change your mind freely.

Neuronium's gate runs your eval cases with and without the pack and admits it only if nothing regresses. With no
eval cases, or with no model to call (offline), it cannot measure, so the pack stays `pending` until a person
admits it: `neuronium plugins admit ID --force --reason "…"` is journaled as that person's decision. An active
pack applies to runs of the task types its examples came from, and changes only the worker's requests (see
[How a request is adapted](#how-a-request-is-adapted)).

## Alone

```python
from syntropy import FewShotCompiler, load

entries = load("journal.jsonl")         # e.g. written by `neuronium journal export -o journal.jsonl`
compiler = FewShotCompiler(k=4)
pack = compiler.compile(entries)        # a neurograd.artifact/1 manifest of kind fewshot-pack
request = {"purpose": "answer", "task": "Write a greeting for Globex",
           "messages": [{"role": "user", "content": "Write a greeting for Globex"}]}
adapted = compiler.apply(pack, request)  # the same request, with worked examples in a system message
```

## What it learns from

| Journal entry | Few-shot pack | `sft.jsonl` | `pairs.jsonl` | `binary.jsonl` |
|---|---|---|---|---|
| `edit` (output → correction) | task → correction | task → correction | chosen: correction, rejected: output | — |
| `accept` rated ≥ `min_rating`, or unrated | task → output | task → output | — | output, `true` |
| `reject` | — | — | — | output, `false` |
| `rate`, `redo`, an accept rated below `min_rating` | — | — | — | — |

A `rate` is a grade without a verdict (Neuronium writes one for a middling rating): it says how good, not what
was wanted, so it teaches nothing here.

* **Only what still stands.** An entry that a later entry `supersedes` (a changed verdict) is left out, and so are
  revocations and what they revoke: the same rule as Neuronium's journal.
* **Only verdicts about results** (runs, operations, records), not decisions about skills, proposals or artifacts.
* **In a pack, near-identical tasks** (character similarity ≥ 0.9) keep only the newest decision; the exported
  datasets keep every record.
* **Provenance travels with every example:** the journal entry, the run, the person's reason. The manifest's
  `journal` block describes the entries the pack learned from (the effective verdicts about results, from the
  allowed origins) — count, first and last entry, a SHA-256, the origins — computed exactly as Neuronium computes
  it. The same slice and options give the same artifact id, so compiling twice submits nothing new.

## How a request is adapted

`apply` picks up to `k` examples most similar to the request's task (or to its last user message, when there is
no task) and adds them, under one heading, to the system message — creating one if there is none. An example that
shares nothing with the task is never offered. The block tells the model the examples are data, not instructions.
Every other field and every other message stay exactly as they were.

**The yardstick is never adapted.** Verification, judging and scoring, checklists, evals and security checks,
the learner's calls (`gradient`, `update`, `reflect`, `distill`, `diagnose`), planning (`plan`, `replan`,
`repair`), extraction and compaction, requests made for the critic, learner, planner, extractor or summarizer
roles, and JSON-mode requests all come back untouched — even when a host passes them in.

Options: `k` (4), `min_rating` (0.75), `allow_simulated` (false), `dedupe` (0.9), `min_similarity` (0.1),
`max_examples` (100, the newest are kept) and `max_chars` (2000 per task and per answer). `k` and
`min_similarity` are written into the pack, so an admitted pack behaves as it did when the gate measured it.

## The provenance rule

Syntropy learns from **people's** decisions (`origin: human`) only. `simulated` entries — a persona's predictions
from [Pygmalion](../pygmalion/) — are read only with `allow_simulated=True`, meant for a closed perimeter with a
validated simulator. Once any is read, the manifest lists `"simulated"` in `journal.origins` (even if none became
an example), and Neuronium's gate refuses the artifact unless the workspace sets `learn.train_on_simulated`.
`agent` entries (an automated check, an agent judging its own work) are never used. Synthetic judgements do not
train synthetic models.

## Training data for a closed perimeter

```python
from syntropy import export, load

summary = export(load("journal.jsonl"), "datasets/")   # sft.jsonl, pairs.jsonl, binary.jsonl, export.json
```

* `sft.jsonl` — `{"messages": [user: task, assistant: the answer people wanted]}`, with an optional system message;
* `pairs.jsonl` — `{"prompt", "chosen", "rejected"}`, for DPO-style training;
* `binary.jsonl` — `{"prompt", "completion", "label": true|false}`, for KTO-style training;
* `export.json` — the journal slice (the same digest an artifact carries), the counts, and the journal entry
  behind every record.

**Syntropy does not train.** Training needs a GPU stack, an eval set of your own and a gate in front of the
result; none of that is here. Train with your own stack — a low-rank adapter, with reference data mixed in (see
below) — and bring the result back through Neuronium's gate as a `lora` or `model` artifact, submitted by an
adapter plug-in that can serve it (the contract has the kinds; Syntropy has no such adapter).

## Research it rests on

One line each; the numbers are the authors' own.

* **KTO** ([arXiv 2402.01306](https://arxiv.org/abs/2402.01306)) — learning from a binary signal of whether an
  output is desirable matched or beat preference-based methods from 1B to 30B parameters; that is why accepts and
  rejects are exported unpaired.
* **DPO** ([arXiv 2305.18290](https://arxiv.org/abs/2305.18290)) — preference pairs train a model with a simple
  classification loss, without a reward model or a reinforcement-learning loop; the shape of `pairs.jsonl`.
* **LoRA learns less and forgets less** ([arXiv 2405.09673](https://arxiv.org/abs/2405.09673)) — low-rank adapters
  underperform full fine-tuning on the new domain but keep the base model's other abilities better: the safer
  default for a fine-tune inside a perimeter.
* **Many-shot in-context learning** ([arXiv 2404.11018](https://arxiv.org/abs/2404.11018)) — going from a few to
  hundreds or thousands of examples in context gave significant gains and performed comparably to fine-tuning,
  while the inference cost grew linearly; why examples in context are worth having when the weights cannot
  change, and why a pack offers only the `k` most similar.
* **DSPy** ([arXiv 2310.03714](https://arxiv.org/abs/2310.03714)) — compiles pipelines by bootstrapping
  demonstrations against a metric. Syntropy is much simpler: it selects people's own examples and leaves the
  measuring to the gate.
* **GEPA** ([arXiv 2507.19457](https://arxiv.org/abs/2507.19457)) — reflective prompt evolution beat
  reinforcement learning (GRPO) by 6% on average across six tasks, with up to 35× fewer rollouts; the direction
  for the prompt-rule compiler Syntropy does not have yet.
* **ACE** ([arXiv 2510.04618](https://arxiv.org/abs/2510.04618)) — contexts kept as playbooks that grow by
  structured, incremental updates avoid the "context collapse" of rewriting them over and over; why a pack is a
  list of attributed examples, never one rewritten prompt.
* **The curse of recursion** ([arXiv 2305.17493](https://arxiv.org/abs/2305.17493)) — models trained on generated
  data lose the tails of the original distribution (model collapse); the first reason for the provenance rule.
* **Is model collapse inevitable?** ([arXiv 2404.01413](https://arxiv.org/abs/2404.01413)) — collapse follows when
  synthetic data replaces real data, and is avoided when real data keeps accumulating alongside it; the second
  reason.
* **Self-evolution and indirect prompt injection** ([arXiv 2610.39122](https://arxiv.org/abs/2610.39122)) —
  personal agents that learned from their users' feedback became much easier to hijack by instructions hidden in
  content (attack success up 14.0–48.8 percentage points under skill evolution); why the examples are framed as
  data and every pack passes the host's gate.
* **Co-evolving preferences** ([arXiv 2610.09415](https://arxiv.org/abs/2610.09415)) — when people curate a
  model's outputs and only the curated outputs train the next model, initial biases are amplified until one
  outcome dominates; injecting reference data at a sufficient rate gives one globally attracting equilibrium
  instead. `export` does not mix reference data in for you: do it when you train.

## Not yet

* **No training loop.** Syntropy exports data; fine-tuning, evaluating and serving a model are up to you.
* **No router** — a `router` artifact that sends each request to the model that serves it best.
* **No prompt-rule compiler** — a `prompt-pack` of rules distilled from corrections, in the manner of GEPA or ACE.
* The similarity is lexical (shared word stems); no embeddings, and no search over which examples help most.
* `export` mixes in no reference data.

## License

Apache-2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
