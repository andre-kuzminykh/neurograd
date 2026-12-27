# Changelog

All notable changes to Syntropy are listed here. The project follows [semantic versioning](https://semver.org/);
until 1.0, minor versions may change the pack's payload and the export files, and every such change is listed here.

## Unreleased

### Fixed

* **Runs that used tools can be trained on.** `real.from_trajectories` handed on the names of the tools a call was
  offered, where a chat template takes their schemas: training stopped at the first such run. It now reads the
  descriptions the trajectory carries beside its calls.
* **A correction is learned where it was made.** Of a run whose answer a person corrected, training got the bare task
  and the correction, never the instructions the model works under. With its trajectory, the call that gave the answer
  now makes an example with the correction in its place, and a preference pair. The bare task and answer are left out
  for runs whose calls are there (`real.records`): they taught the model to answer so to everybody, and measured the
  untrained one on what it was never told.
* **What came of one run is on one side of the split.** Its calls were divided between training and evaluation one by
  one, so an answer could be trained on in one record and measured in another.
* **A model is served as it was trained.** `serve.sh` started the server with the chat template's own reasoning, which
  Qwen3's has on, though a reflex is trained with it off. A Qwen3-0.6B tuned on short answers thought aloud before each
  of them: 96 to 186 tokens in place of 19. The recipe's switch now goes to the server (`--reasoning`,
  `--default-chat-template-kwargs`), and into the requests of `neuronium_roles()`, where one server holds two models.
* **Nothing measured is not "no difference".** Where every held-out answer was free text, which code cannot score, the
  report said so all the same.

### Changed

* The README says how one AI employee of Neuronium gets a model of its own, step by step
  ([OWN-MODELS.md](../neuronium/docs/OWN-MODELS.md)), and `serve.sh` what llama.cpp's converter needs.
* The host's new purposes for doing a task in other ways are in the copy of its purpose → role table
  (`ways` → learner, `ways.choose` → critic); no few-shot pack is compiled for them, as for the rest of the yardstick.

## 0.2.0 — Work Models

Syntropy now trains the two models Neuronium's Work Graphs run on — **cortex** (thinks: plans, re-plans, repairs)
and **reflex** (carries out: steps, tool calls, and the decisions inside a graph, which are steps without an action)
— from metrics, people's data and verified synthetic tasks. Checking the work (verify, guard, checklist) stays with
Neuronium's critic, the yardstick, which Syntropy does not train. The core stays standard library only and offline;
the trainer is an optional extra.

### Added

* **`syntropy.roles`** — the two Work Models, the host's purposes each serves (a copy of Neuronium's purpose →
  role table, checked against the host in `integration/`), and none for the critic's or the learner's calls.
* **`syntropy.needs`** — metrics (`syntropy.metric/1`) → a data plan (`syntropy.plan/1`): Wilson intervals,
  statuses *met*, *weak*, *near*, *unclear*, the budget split by the largest remainder; metrics from people's
  verdicts (`from_journal`).
* **`syntropy.verify`** — deterministic verifiers (`exact`, `numeric`, `choice`, `contains`, `regex`, `json`,
  `tool_calls`, `all`, registered `python`), reading messages and raw completions with think and tool-call blocks
  in both formats of the Qwen templates (JSON, and the XML of Qwen3.5 and Qwen3-Coder). A model's verdict is
  refused as a verifier.
* **`syntropy.synth`** — task families (a template, slots, the right result computed by code), fixed cases, a
  teacher protocol with an OpenAI-compatible teacher (stdlib HTTP) and a scripted one; every answer decided by its
  task's verifier; the teacher's pass rate per task; deterministic draws.
* **`syntropy.real`** — people's data per Work Model from the journal (reflex's answers, pairs and good/bad
  examples) and from Neuronium's trajectories of the
  runs people accepted (cortex's plans, reflex's steps and tool calls; never the critic's judgements).
* **`syntropy.build`** — one Work Model's `sft`, `pairs`, `binary`, `rl` and `eval` files and a `data.json`;
  people's and reference data kept at `min_real` (0.2) or more; evaluation on people's held-out examples only;
  nothing whose prompt is a held-out example's (`eval`, or `held_out`: a benchmark kept apart) is trained on.
* **`syntropy.recipes`** — `syntropy.recipe/1`: SFT, DPO, KTO, GRPO; LoRA, QLoRA or full; defaults per Work Model
  on the newest open-weight Qwen bases; quantized serving (FP8 in vLLM with cortex and reflex as two adapters on
  one base, GGUF for llama.cpp); the `roles` block of a Neuronium config. An unknown hyperparameter is refused.
* **`syntropy.train`** (extra `train`, and `qlora`) — runs a recipe with TRL and PEFT: renders with the base's chat
  template and trains on answers only, GRPO rewarded by the verifiers, KTO weighted for balance, adapter, merge,
  `serve.sh`, `train.json`, and the base against the trained model on people's held-out examples; it warns when a
  reasoning model is taught answers without reasoning, and when GRPO's groups gave no signal. Run end to end on a
  tiny random model on a CPU (`tests/test_syntropy_train.py`) and on Qwen3.5-0.8B on a CPU (SFT, GRPO, the merge,
  GGUF Q4_K_M in llama-server: the README's "Tried on a small Qwen"); not on a GPU, not with QLoRA.
* **`syntropy.evaluate`** — held-out scoring by code (free text unscored), paired comparison with an exact sign
  test.
* **`syntropy.artifacts`** — a trained Work Model as a `neurograd.artifact/1` (`lora` or `model`).
* **The `syntropy` command** — `roles`, `plan`, `synth`, `build` (`--held-out`), `recipe` (`--adapter`,
  `--rank`, `--serve`: a small reflex as GGUF), `train`, `eval` (each example's verdict, the base's and the trained model's), `manifest`.
* **`examples/business_families.py`** — three task families on one refund policy: a reflex decision (allow or
  hold), a reflex tool call, a cortex calculation (money rounded half up, as people round it).

### Changed

* **The pack's journal digest lists the ids of the entries it read** (`ids`, in order), as `artifact/1` now
  allows. Neuronium's gate recomputes the entries' origins from those ids instead of trusting the `origins` the
  manifest states, so a pack that claims only people's verdicts but read simulated ones is refused.

## 0.1.0 — 2026-12-09

The first release: a reference implementation, small on purpose.

### Added

* **`FewShotCompiler`** (`syntropy.fewshot`), an Adapter for Neuronium.
  * `compile` turns the decision journal into a `fewshot-pack` artifact (`neurograd.artifact/1`). The manifest
    carries the journal digest, computed exactly as the host computes it, `applies_to.task_types`, the producer
    and its own metrics. Every example names the journal entry, run and reason it came from. The same slice and
    options give the same artifact id.
  * `apply` adds up to `k` similar examples to the worker's system message. Every other field stays unchanged, and
    requests of the yardstick (verification, judging, evals, checklists, security, the learner's and the planner's
    calls, JSON mode) come back untouched.
* **`syntropy.journal`**: reading and checking a `neurograd.journal/1` journal, the effective entries, filtering by
  origin, and the provenance rule (`allow_simulated`, off by default).
* **`syntropy.datasets`**: SFT, preference-pair and binary (KTO-style) exports, with an `export.json` naming the
  journal slice and the entry behind every record. Syntropy does not train.
* **`syntropy.contracts`**: byte-identical copies of the family's `journal/1` and `artifact/1` schemas and a
  stdlib validator.
