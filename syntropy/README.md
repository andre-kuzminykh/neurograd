# Syntropy

**Learning from people's corrections, and the Work Models trained from them.** Syntropy reads the decision
journal — every result a person accepted, rejected or corrected, and why — and turns it into something a model
can use:

* **A model behind an API** (its weights cannot change): a *few-shot pack*. Corrections and well-rated answers
  become worked examples; each request gets the ones most similar to its task, in its system message.
* **A closed perimeter** (you run your own models): **Work Models**. [Neuronium](../neuronium/) builds *Work Graphs*
  — business processes as graphs of model and code calls; Syntropy trains the models those calls run on: **cortex**
  (thinks: plans, re-plans, repairs) and **reflex** (carries out: steps, tool calls, and the decisions inside a
  graph, which are steps without an action). It reads metrics to see where each model falls short, makes synthetic
  tasks there whose right result is computed by code, mixes them with people's data, and writes and runs the
  training — SFT, DPO, KTO or GRPO, on a LoRA or QLoRA adapter, served quantized.

Syntropy is a plug-in ("perk") for Neuronium and also works alone. The core is pure Python ≥ 3.10 with no
dependencies, offline and deterministic; only the trainer needs PyTorch, Transformers, TRL and PEFT (the `train`
extra). Version 0.2.0: the few-shot similarity is lexical, and the trainer has run end to end on a tiny model and
on Qwen3.5-0.8B on a CPU ([Tried on a small Qwen](#tried-on-a-small-qwen)), not yet on a GPU (see
[Not yet](#not-yet)).

*[Русская версия](README.ru.md)*

## Install

```bash
pip install syntropy-learn             # the import name is `syntropy`; `syntropy` on PyPI is a different project
pip install 'syntropy-learn[train]'    # + the trainer: PyTorch, Transformers, TRL, PEFT, Datasets, Accelerate
pip install 'syntropy-learn[qlora]'    # + bitsandbytes, for a 4-bit base on a CUDA GPU
```

From a checkout of the family: `pip install -e './syntropy[dev]'`, then `cd syntropy && python -m pytest -q`.

## Work Models

| Work Model | Does | Serves Neuronium's calls | Answers with | Trained by |
|---|---|---|---|---|
| **cortex** | thinks: plans a Work Graph, re-plans and repairs it, works a problem out | `plan`, `replan`, `repair` (planner) | a reasoning trace, then the plan or answer | SFT, then GRPO |
| **reflex** | carries out: the steps, tool calls with the right arguments, and the decisions inside a graph (a branch, one option of several, allow or hold) | the worker's calls, `writer`, `extract`, `compact` | tool calls; or the answer; or, for a decision, one label from a closed set, then one line why | SFT, then DPO, KTO or GRPO |

A decision is a step without an action: the same model that calls a tool picks a graph's branch, the way the host
already routes by an ordinary step's answer. Whether a separate decision model would do better is a question to
measure (an ablation), not a role to assume. Two of the host's roles belong to no Work Model. **The critic**
(`verify`, `guard`, `checklist`, `eval`, `security` …) is the yardstick: a model trained to do the work must not
also grade it, and Neuronium's gate refuses an artifact aimed at the critic's purposes. **The learner** (`gradient`,
`update`, `reflect`, `distill`, `diagnose`) improves the system; a model trained on its calls would learn to grade
its own lessons. `syntropy roles` prints the map.

### The loop

```
metrics ──plan──▶ where each model is weak ──synth──▶ tasks there, answers verified by code
                                                        │
people's verdicts, trajectories, reference data ──build─┴─▶ sft · pairs · binary · rl · eval (people's only)
                                                        │
                                    recipe ──train──▶ adapter (+ merged, quantized) ──eval──▶ better or not
                                                        │
                                                 manifest ──▶ Neuronium's gate
```

1. **`plan` — metrics → a data plan.** A metric is a measured slice: Work Model, slice (task type, skill,
   checklist item, benchmark domain), passed of total, the rate wanted. Rows come from your evals and benchmarks,
   and from people's verdicts in the journal (`needs.from_journal`). Each slice gets a Wilson interval and a
   status — *met* (no examples: training there risks what works), *weak* (examples in proportion to the gap),
   *near* or *unclear* (a small share, and how many cases more to measure) — and a share of the budget.
2. **`synth` — synthetic tasks where the plan says, verified.** A *task family* is a kind of business task written
   once in Python: a template with slots, the values they draw from, and a function that computes from the drawn
   slots what a right result is, as a verifier. A teacher model (any OpenAI-compatible server: vLLM, llama.cpp,
   Ollama, a provider) proposes answers; the verifier decides each one. A family can also give a right answer by
   construction, with no teacher at all. [`examples/business_families.py`](examples/business_families.py) has
   three on one refund policy: a reflex decision, a reflex tool call, a cortex calculation.
3. **`build` — one Work Model's training files.** People's examples (`real.from_journal`, and
   `real.from_trajectories` for the runs people accepted or corrected, from `neuronium export trajectories`: a
   correction takes the place of the answer it corrects, under the same instructions), reference data
   you vouch for, and the verified synthetic examples become `sft.jsonl`, `pairs.jsonl` (DPO), `binary.jsonl`
   (KTO), `rl.jsonl` (tasks with their verifiers, for GRPO) and `eval.jsonl` (people's examples held out), with
   `data.json` saying what is in each by origin.
4. **`recipe` and `train`.** A recipe (`syntropy.recipe/1`) is the whole training written down: base, method,
   adapter, hyperparameters, seed, serving. `syntropy train` renders every record with the base model's own chat
   template (only the answer is trained on), trains with TRL and PEFT, saves the adapter, merges it when it is to
   be served merged, writes `serve.sh` (quantizing and serving commands) and `train.json` (data hashes,
   library versions, losses, rewards, the held-out comparison).
5. **`eval` — measured on people's held-out examples, by code.** The base and the trained model answer the same
   examples; a verifier made from the answer people wanted decides (tool calls, a label, a number); free text is
   *unscored*, never passed. The two are compared pair by pair with an exact sign test: *better* only when the
   pairs say so.
6. **`manifest`** — the trained model as a `neurograd.artifact/1` (`lora` or `model`) with the journal slice its
   people's examples came from and what its data was, for Neuronium's gate.

### The rules on data

* **A synthetic task may train a model; a synthetic judgement may not.** Every label is a person's verdict, a
  rule a person wrote (a verifier, or a checklist item decided `by: code`), or reference data. A model's opinion
  of an answer never is: there is no `judge` verifier, an LLM judge's checklist verdicts are not training data,
  and Pygmalion's simulated verdicts stay out as before.
* **People's and reference data stay at least `min_real` (20%)** of the supervised, preference and binary files;
  synthetic examples beyond that are left out, deterministically, and `data.json` says how many. Training on
  generated data alone makes a model lose the tails of the real distribution; real data kept alongside avoids it
  (see the research below). `--min-real 0` trains on verified synthetic examples alone and is recorded as
  `synthetic_only`. `rl.jsonl` is not capped: it holds tasks and verifiers, and the model learns from its own
  samples, judged by code.
* **Measured on people's data only.** `eval.jsonl` is a share of people's examples, chosen by a hash of the run each
  came from (all that came of one run is on one side), never synthetic. With none, there is nothing to measure on, and
  `data.json` says so.
* **The teacher's terms.** Some providers forbid training a model on their answers. An open-weight teacher under a
  permissive licence (a larger Qwen model served by vLLM) avoids the question.

### Quick start

```bash
syntropy plan --metrics metrics.jsonl --journal journal.jsonl --budget 2000 -o plan.json
syntropy synth --plan plan.json --families examples/business_families.py:FAMILIES \
    --teacher-url http://127.0.0.1:8000/v1 --teacher-model teacher --samples 4 -o synth.json
syntropy build --role reflex --synthesis synth.json --journal journal.jsonl \
    --trajectories trajectories.jsonl --reference reference.jsonl -o data/reflex
syntropy recipe --role reflex --method sft --data data/reflex -o runs/reflex-sft/recipe.json
syntropy train runs/reflex-sft/recipe.json                     # on the GPU machine, with the train extra
syntropy recipe --role reflex --method dpo --data data/reflex --start runs/reflex-sft/adapter \
    -o runs/reflex-dpo/recipe.json
syntropy eval --data data/reflex/eval.jsonl --url http://127.0.0.1:8000/v1 --model reflex --base-model base
syntropy manifest runs/reflex-sft/train.json --data data/reflex/data.json --journal journal.jsonl -o art.json
```

`journal.jsonl` is `neuronium journal export -o journal.jsonl`; `trajectories.jsonl` is
`neuronium export trajectories -o trajectories.jsonl`.

### Base models and serving

The defaults (`recipes.DEFAULTS`, all overridable with `--base` and `--set`) are the newest open-weight Qwen models
when this was written, December 2026: **Qwen4-35B-A3B** (a mixture of experts, about 3B parameters active per token)
for cortex, with reasoning on, and for reflex, with it off — one base, so vLLM can serve both as two LoRA adapters
(`--enable-lora --lora-modules cortex=… reflex=…`), quantized to FP8 on load. Where reflex's steps and decisions
must cost less, a small dense base (`--base`, e.g. Qwen3.5-4B) trained as QLoRA, merged and quantized to GGUF Q4_K_M
(`syntropy recipe --serve gguf-q4_k_m`) serves them with llama.cpp on a CPU: a way to serve reflex, not another Work
Model. FP8 in vLLM and bf16 training need an Ampere GPU or newer; on an older one (Turing), train in fp16 (`"bf16":
false`) and serve GGUF. Check each model card before a run: size, licence, the chat template's reasoning
switch (the recipe's `template`), and that your stack supports the architecture. Try the loop on a small base first,
where a mistake in the data costs minutes, not a GPU-day. Qwen3.5's linear-attention layers run on slow reference
code unless `flash-linear-attention` and `causal-conv1d` are installed: put them on the GPU machine.

A model is served as it was trained: `serve.sh` gives the server the template's reasoning switch of the recipe
(`--reasoning off` for llama.cpp, `--default-chat-template-kwargs` for vLLM), and where one vLLM serves both Work
Models each request says it.

`recipes.neuronium_roles()` gives the `roles` block of a Neuronium config that sends each Work Model its calls
(planner → cortex; worker, writer, extractor and summarizer → reflex; the critic and the learner stay as they
are). A person puts it in; the gate does
not measure a model routed that way, so run `syntropy eval` first.

**What Neuronium's gate does with a Work Model's manifest today** (checked by `integration/`): it recomputes the
origins of the journal entries the manifest names; cortex and reflex pass those checks and stay `pending`,
because no plug-in of the host can serve a model yet. A manifest aimed at the critic's purposes is refused from the
manifest alone: it would be a model grading the work.


### Tried on a small Qwen

The loop has run once end to end on **Qwen3.5-0.8B on a CPU** (four cores, no GPU) through the `syntropy` command,
with the example families: the base measured, the measurement turned into a plan, tasks drawn and verified, data
built, adapters trained, served and measured again. The held-out tasks come from the same families and are
decided by the rule — synthetic tasks, not people's examples — so the numbers show that the parts work together on
real weights, not what a Work Model will do on your process. The steps are in the family's `HANDOFF.md`.

| Work Model | Data | Training | Base | Trained |
|---|---|---|---|---|
| reflex, a decision (allow or hold)¹ | 83 tasks: the rule's answers and the base's own right ones | SFT, LoRA r16, 2 epochs, 11 min | 32 of 60 (53%) | 47 of 60 (78%): 19 wins, 4 losses, p = 0.003 |
| the same, merged, GGUF Q4_K_M (535 MB), llama-server | | | | 50 of 60 (83%), under half a second an answer |
| reflex, an action (a tool call) | 100 of 207 calls built by the rule | SFT, LoRA r16, 25 steps, 24 min | 1 of 30 (3%) | 27 of 30 (90%) |

¹ Run under the name *instinct*, a third Work Model at the time, since folded into reflex; the family, its prompts
and its data are the same, only the role's name changed. The two rows were trained as two separate adapters; one
reflex adapter on both kinds of step is not measured yet.

GRPO ran too, with the verifier as its reward: on the decision from the base, groups whose samples disagreed gave a
gradient and the reward rose; on reflex after SFT every sample was right, so it had nothing to learn from.

What the run found, now fixed: Qwen3.5 writes tool calls as XML, not JSON, and the verifier read none of them —
GRPO's reward would have been 0 on every reflex task; drawn tasks repeated 6 of the 60 held-out ones — `build` now
leaves out anything with a held-out prompt (`--held-out`); a misspelt hyperparameter was ignored — a recipe now
refuses it; GRPO with no signal ended in silence — the trainer now says so; the example rounded money as floats do,
not as people do.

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

**A model of its own for one AI employee.** Each of Neuronium's AI employees works on a model, and people judge its
answers. `neuronium employee export ID DIR` writes one employee's judged work as `journal.jsonl` and
`trajectories.jsonl`, the two files `syntropy build` reads. The tuned model goes back as an entry of the config's `models`,
is compared with the old one on the employee's own work, and is put to work only when it did no worse. The whole path, with
the commands and what a small Qwen did on a CPU: [OWN-MODELS.md](../neuronium/docs/OWN-MODELS.md).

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
train synthetic models; synthetic *tasks* with a result computed by code may (see [Work Models](#the-rules-on-data)).

## Training data for a closed perimeter

The quick way, from the journal alone (for the Work Models' full loop, see [Work Models](#work-models)):

```python
from syntropy import export, load

summary = export(load("journal.jsonl"), "datasets/")   # sft.jsonl, pairs.jsonl, binary.jsonl, export.json
```

* `sft.jsonl` — `{"messages": [user: task, assistant: the answer people wanted]}`, with an optional system message;
* `pairs.jsonl` — `{"prompt", "chosen", "rejected"}`, for DPO-style training;
* `binary.jsonl` — `{"prompt", "completion", "label": true|false}`, for KTO-style training;
* `export.json` — the journal slice (the same digest an artifact carries), the counts, and the journal entry
  behind every record.

`export` writes plain strings and mixes nothing in; `build` (above) writes conversations with tools, keeps
people's share, holds people's examples out for evaluation, and feeds `syntropy train`.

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
  instead. `export` does not mix reference data in for you; `build` keeps people's and reference data at
  `min_real` or more.

For the Work Models:

* **GRPO** ([arXiv 2402.03300](https://arxiv.org/abs/2402.03300)) — a group-relative policy optimisation that
  needs no value model: each answer is scored against the other answers to the same prompt; the method `grpo`
  runs, with the verifiers as its reward.
* **Reinforcement learning with verifiable rewards** (Tülu 3, [arXiv 2411.15124](https://arxiv.org/abs/2411.15124))
  — rewards from checking an answer against a known result instead of a learned reward model; why every
  synthetic task carries a verifier and no reward comes from a judge.
* **DAPO** ([arXiv 2503.14476](https://arxiv.org/abs/2503.14476)) — groups in which every answer is right, or
  every answer wrong, give no gradient, so prompts are sampled until a group has both; why `rl.jsonl` records the
  teacher's pass rate on each task.
* **QLoRA** ([arXiv 2305.14314](https://arxiv.org/abs/2305.14314)) — a low-rank adapter trained on a base held
  in 4-bit NF4 with little loss against 16-bit fine-tuning; the `qlora` adapter, for a large base on a small GPU.
* **LLM2LLM** ([arXiv 2403.15042](https://arxiv.org/abs/2403.15042)) — a teacher generates new examples from the
  ones a student gets wrong, iteratively; the idea behind making data where the metrics show a gap.
* **APIGen** ([arXiv 2406.18518](https://arxiv.org/abs/2406.18518)) — function-calling data generated and kept only
  after hierarchical checks, format and real execution among them; why a reflex example is kept only when its
  calls are the expected ones.
* **Small trained checkers** (System One, [arXiv 2612.09244](https://arxiv.org/abs/2612.09244), cited in
  Neuronium's research notes) — a small model decided checklist items more accurately than an LLM judge, and far
  more cheaply. Such a checker would be the critic's, not a Work Model, and Syntropy does not train it.

## Not yet

* **Not run on a GPU.** The trainer has run on a tiny random model (every method) and on Qwen3.5-0.8B on a CPU
  (SFT, GRPO, the merge, the GGUF commands of `serve.sh`; [above](#tried-on-a-small-qwen)). bf16 on a GPU, QLoRA
  with bitsandbytes, vLLM with two adapters, DPO and KTO on real weights, and cortex with its reasoning on have not
  been run.
* **No measurement on people's data yet.** The run above measured on rule-labelled synthetic tasks; a manifest
  records a held-out comparison only from people's examples (`eval.jsonl`), so it has none.
* **Neuronium cannot serve a Work Model through its gate.** cortex and reflex manifests stay `pending`. A model is
  put in service by a person, in the config's `roles`, or for one AI employee after a comparison on its own work
  (`neuronium employee model`).
* **One reflex adapter for both kinds of step is not measured.** Decisions and tool calls were trained as separate
  adapters; whether one adapter does both as well, or a separate decision model does better, is to be measured.
* **The trajectory format is not a contract yet.** `real.from_trajectories` reads what `neuronium export
  trajectories` writes today; it should become a versioned `neurograd.trajectory/1` in `contracts/`.
* **Task families are written by hand.** Nothing yet derives a family from a Work Graph's skill and its checklist,
  or writes the rule from a policy; and no family covers a multi-turn conversation with a simulated customer.
* **Free-text answers are unscored** in `eval`: only a person can say two texts mean the same.
* **No router** — a `router` artifact that sends each request to the model that serves it best.
* **No prompt-rule compiler** — a `prompt-pack` of rules distilled from corrections, in the manner of GEPA or ACE.
* The few-shot similarity is lexical (shared word stems); no embeddings, and no search over which examples help
  most.

## License

Apache-2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
