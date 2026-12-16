# Research implementation plan: evaluation-guided data synthesis for two Work Models

**Status:** a plan. Nothing in it has run. It is for a separate experiment branch and changes no production code:
not Neuronium, not Syntropy, and nothing that serves anyone. Everything trains and runs in a sandbox, a mock or a
replay; nothing explores in a live business process or on a physical robot. No weights are updated automatically
and nothing is released without a person's word.

Companion documents: the paper draft ([paper.md](paper.md)), the reviewer report ([review.md](review.md)), the
Russian summary ([summary.ru.md](summary.ru.md)), and the record of the first smoke run
([smoke-2026-12-16/](smoke-2026-12-16/README.md)).

## 0. What exists, what is planned, what is proposed

| Piece | State | Where |
|---|---|---|
| Two Work Models: cortex (graph: plan, replan, repair) and reflex (actions and the decisions inside a graph) | implemented | `syntropy/src/syntropy/roles.py` |
| Metrics → data plan, Wilson intervals, budget **proportional to the gap** | implemented | `syntropy.needs.plan` |
| Task families with code-computed answers; teacher behind any OpenAI-compatible server; deterministic verifiers | implemented | `syntropy.synth`, `syntropy.verify` |
| People's and reference data ≥ 20%; evaluation on people's held-out examples only; held-out prompts never trained on | implemented | `syntropy.build` |
| SFT, DPO, KTO, GRPO with LoRA or QLoRA; merge; GGUF or FP8 serving commands | implemented; run on a tiny model and on Qwen3.5-0.8B on a CPU only | `syntropy.recipes`, `syntropy.train` |
| The plan IR: ops `llm`, `tool`, `code`, `skill`, `agent`, `human`; edges `data`, `cond`, `error`, `fallback`; bounded `until` loops; replanning | implemented | `neuronium/docs/ARCHITECTURE.md#the-skill-graph` |
| Operation contracts with pre/postconditions, side effects, costs, a failure taxonomy, idempotency, compensation | **proposed** (the sandbox below has them; Neuronium does not) | this plan, §3 |
| Allocation by **marginal gain per cost** | **proposed** | this plan, §6 |
| A typed-operation benchmark of toy enterprise environments | **proposed** | this plan, §3 |
| A Reachy Mini simulation adapter (head only) | **proposed** | this plan, §4 |
| An LLM judge for subjective sample quality | **proposed, blocked** by the family's rule 5 until the owner decides | this plan, §5.3 |
| Permissioned real traces | **missing**: none exist yet | this plan, §5.4 |

## 1. Questions the experiment answers

Pre-registered before any training run (see §9). In the owner's architecture (two Work Models):

* **H1 (allocation).** At an equal budget of training examples and compute, data allocated across slices by
  measured gaps, re-measured each round, raises independent end-to-end task success above uniform and random
  allocation. A second form: allocation by marginal gain per cost beats allocation by gap.
* **H2 (decomposition).** The decision function served by reflex (two models) is not worse, on decisions and end to
  end, than a separate decision adapter (three models), at comparable capacity and the same tools; and both beat one
  model for every function. A deterministic rule wins wherever a rule exists.
* **H3 (representation).** The typed operation-graph representation transfers to unseen compositions of seen
  operations; transfer of learned weights to unseen task families and zero-shot transfer to a new domain are
  tested separately and may fail.
* **H4 (feedback).** Data filtered by verifiers that execute the result in the sandbox yields more robust models
  than data filtered by an LLM judge alone. Needs the owner's decision on rule 5 (§5.3).
* **H5 (mixture).** Mixing anchored data (reference or people's) with verified synthetic data and replay keeps
  general capability and rare-failure coverage better than replacing the anchor with synthetic data round after
  round.

## 2. Branch, layout, tooling

* **Branch:** `research/syntropic-learning-exp`, from the default branch after PR 8 merges (or from
  `claude/happy-hopper-8suhbx` with the owner's word). Never merged into a framework's folder; a piece that proves
  itself moves into Syntropy or Neuronium later through an ordinary pull request with its own tests.
* **Layout** (all under `research/syntropic-learning/exp/`):

  ```
  exp/
    opbench/            the sandbox: state, operation catalog, transition function, task families, verifiers
      enterprise/       shop, CRM, tickets
      reachy/           the head-only adapter over the vendor's MuJoCo simulator (§4)
    arms/               allocation policies: uniform, random, gap, gap-static, marginal-gain
    configs/            one JSON file per run (§7); the sealed test's hash
    runs/               outputs, one folder per run id; never edited by hand
    analysis/           the pre-registered analysis scripts, written before the runs
    tests/              the sandbox's own tests (§8)
  ```
* **Tooling:** Syntropy installed from the repository (`pip install -e './syntropy[train]'`), Neuronium only
  where a run goes through its runtime. Python 3.11 or later if the Reachy adapter is used (the vendor's SDK
  requires it). Every run writes the library versions, the data hashes, the seeds and the git commit.
* **Hardware.** Small bases first (a 0.8B model; then a few billion). On a pre-Ampere GPU (Turing) train in fp16
  (`"bf16": false`), with QLoRA's compute type fp16, and serve GGUF with llama.cpp: no bf16, and no FP8 in vLLM.
  A CPU can run the 0.8B base (the smoke run took 11 to 24 minutes per adapter); it cannot run the full matrix.
  The owner's GPU is an RTX 8000 (48 GB, Turing), so everything here is planned for it; rented GPU time is paid
  and needs the owner's yes first.

## 3. The typed-operation sandbox (enterprise)

### 3.1 State, operations, transitions

* **State** `K`: typed records — customers, orders, items, payments, tickets, addresses, policies — with a version
  per record and the permissions of the acting agent. Stored as plain dicts with a JSON schema; a run starts from a
  sampled snapshot.
* **Operation contract** (one JSON object per operation, versioned):

  ```json
  {
    "id": "refund.issue", "version": 1,
    "inputs":  {"order": "OrderId", "amount": "Money", "reason": "RefundReason"},
    "outputs": {"refund": "RefundId"},
    "pre":  ["order.status == 'delivered'", "days_since(order.delivered) <= 30", "amount <= order.price"],
    "post": ["payments[refund].amount == amount", "order.refunded == true"],
    "permissions": ["refund:write"],
    "effects": {"writes": ["payments", "orders"], "external": false},
    "cost": {"latency_ms": 120, "money": 0},
    "failures": ["precondition", "permission", "timeout", "conflict", "partial"],
    "idempotency": "key: order",
    "compensation": "refund.reverse"
  }
  ```
  Conditions use the same safe expression language as Neuronium's `when` (literals, comparisons, `and`/`or`/`not`,
  `in`, arithmetic, a fixed set of functions), evaluated by code.
* **Transition** `T(K, a, ξ)`: deterministic given the action `a` and a seeded noise draw `ξ` that injects the
  failure modes (a timeout with probability `p_timeout`, a conflict when the record changed, a partial write that
  needs compensation). The noise seed is part of the task, so a task replays exactly.
* **Runtime.** A minimal executor of the plan IR (ops, `data`/`cond`/`error`/`fallback` edges, bounded `until`):
  it checks each call against its contract before running it (types, preconditions, permissions), runs it, checks
  the postconditions on the new state, and records the event graph `E` (op, inputs, outputs, state diff, failure
  class, attempt, time). A model's claim that something happened is never evidence; the state diff is.

### 3.2 Task families

Five families on one shop, each written once: a goal template, a state sampler, a **reference solver** (procedural,
by code), a verifier on the final state, and the graph motifs it needs.

| Family | Goal | Motifs | Decisions inside |
|---|---|---|---|
| refunds | refund what the policy allows | sequence, branch | allow or hold; full or less the fee |
| cancel-or-modify | cancel an order or change an item before shipping | branch, error handler | cancel, modify or refuse |
| address-change | change a delivery address after verifying the customer | sequence, bounded retry | verified or ask again; escalate |
| ticket-triage | read a ticket, route it, reply | foreach, branch | route label of four; escalate |
| invoice-dispute | check charges against the order, refund the difference | foreach, sum, branch | dispute holds or not |

Each family's reference solver yields a plan `P*`, the decisions at each decision node, and the action arguments;
several valid plans are generated where they exist (different order of independent reads, a check before or after
a read), so plan quality is judged by the final state, not by edge overlap with one reference.

**Hard counterexamples** per family: inputs at the decision boundary (day 30 and 31, the fee at a cent's rounding),
invalid arguments, a missing record, a permission the agent lacks, an ambiguous request, a timeout mid-plan, a
partial write. They feed preference pairs (DPO), good/bad examples (KTO) and the "refuse or ask" decisions; a wrong
behaviour is never cloned as a target.

### 3.3 Splits

* **By family and motif.** Train families: refunds, cancel-or-modify, address-change. Dev (adaptive feedback):
  fresh seeds of the train families. **Locked test:** (a) fresh seeds of the train families with motif
  combinations not seen in training (e.g. a retry inside a branch), (b) the two held-back families ticket-triage
  and invoice-dispute (transfer of weights, H3), (c) the Reachy tasks (zero-shot cross-domain, H3).
* **Sealing.** The locked test is generated once from a seed that is written down, hashed (SHA-256 of the
  canonical JSON lines) and the hash committed before any training run. The generator, the teacher, any judge
  prompt and the hyperparameter search never see it. It is opened once per pre-registered comparison.
* **Leakage checks.** No exact prompt (Syntropy's `prompt_key`) and no near-duplicate (character 5-gram Jaccard ≥
  0.8) shared between train and dev or test; a check fails the run, it does not drop rows silently.

## 4. The Reachy Mini adapter (simulation only, head only)

Reachy Mini has **no arms**: its nine actuated joints are a head on a Stewart platform (six degrees of freedom:
three rotations, three translations), a body rotation (yaw) and two antennas (one rotation each). It has a wide
camera (120°), four microphones and a speaker. The vendor's Python SDK (`reachy-mini`, Apache-2.0, Python ≥ 3.11)
talks to a daemon over REST and WebSocket, and the daemon has a MuJoCo simulation (`pip install
"reachy-mini[mujoco]"`, then `reachy-mini-daemon --sim`, optionally `--scene minimal` with a table and objects).
Source: the vendor's hardware datasheet and simulation guide, read on 2026-12-16; re-read them before building
(the limits below are the datasheet's software limits).

* **Operations** (contracts as in §3.1): `observe()` → an image and a detection list; `detect(label)` → bearing
  and confidence; `orient(yaw, pitch)` within head pitch ±40°, head yaw ±180°, body yaw ±160°, and at most 65°
  between head and body yaw, clamped by the adapter and refused beyond; `antenna(signal)`; `say(text)`;
  `report(answer)`. No manipulation, no locomotion (the optional mobile base is out of scope).
* **Tasks:** locate a known object on the table and report its side; look at the object that matches a description;
  scan until found within a time budget, else ask for help; report what is between two objects.
* **Verifier:** from the simulator's ground truth (object poses), kept in the verifier only, never in the student's
  input: the reported side or object matches, the final head pose points at it within a tolerance, no command was
  outside the limits, the task ended within its time budget.
* **Safety boundary:** the adapter accepts only bounded, high-level pose requests; the daemon's controller and its
  limits stay in charge. Nothing runs on the physical robot in this plan. A later trial on hardware needs the
  simulation results, staged checks and the owner's explicit approval.
* **Port:** the daemon listens on 8000, as vLLM does by default; serve the model on another port.

## 5. Data

### 5.1 The example schema (`exp.example/1`)

Every record, synthetic or not, is one JSON line with these fields; the student's prompt is built from the
observable fields only.

| Field | Meaning |
|---|---|
| `version`, `example_id` | `exp.example/1`; a hash of the canonical record |
| `domain`, `task_family`, `difficulty`, `motifs` | where it comes from; difficulty is the solver's plan length and branching |
| `work_model` | `cortex` or `reflex` |
| `function` | `graph`, `decision` or `action` (reflex serves the last two) |
| `operation_catalog_version` | the catalog the contracts come from |
| `initial_state_ref` | a pointer to the sampled state; the state itself is hidden from the student |
| `observable_context`, `goal` | what the student sees |
| `candidate_graph` | for `graph`: the plan or the edit |
| `selected_node`, `admissible_choices`, `choice` | for `decision`: the node, the closed set of labels, the label(s); several where several are right |
| `action_args` | for `action`: the call(s) |
| `expected_outcome`, `observed_outcome` | the verifier's expectation and what the sandbox did |
| `trace_ref` | the event graph of the run that produced it |
| `verifier` | `{id, version, passed, why}` |
| `metrics` | per-record measures (cost, latency, plan length) |
| `preference` | for pairs: chosen and rejected ids and why |
| `failure_class` | for counterexamples: precondition, permission, timeout, conflict, partial, ambiguity |
| `provenance` | `origin` (`human`, `reference`, `synthetic-verified`, `replay`; `judge-filtered` only under §5.3), generator version, teacher, seed |
| `split_group` | the group a split is made by (family × motif × seed) |
| `consent` | for real traces: the permission it was used under; `null` for synthetic |
| `model_version` | the model that produced a candidate, if any |

Syntropy's own records (`sft.jsonl`, `pairs.jsonl`, `binary.jsonl`, `rl.jsonl`, `eval.jsonl`) are produced from
these by an exporter, so the trainer stays unchanged.

### 5.2 Generation and filtering

1. Sample a family, a state, a goal and a noise seed; run the reference solver; keep the task only if the solver
   reaches a state the verifier accepts (**solvable by construction**).
2. For each function, build the student's prompt from observable fields; the right result comes from the solver.
3. Optionally ask a teacher for candidates (`samples` per task); run each in the sandbox; keep those the verifier
   accepts; keep wrong ones as rejected sides of pairs.
4. Filters, in order, each logged with its count: schema, solvability, leakage (§3.3), exact and near duplicates,
   policy (no personal data, no secrets), domain feasibility, and the verifier's outcome.
5. Mix with anchors (§5.4) at the arm's ratio; record the ratio in the data summary.

### 5.3 The judge (blocked on the owner)

The brief asks for a sample judge, with rubric-based LLM judges for subjective quality. The family's rule 5 says
synthetic judgements never train. Three options, for the owner:

* **(a) verifiers only** — today's rule. H4 then compares verifier filtering with no filtering, not with a judge.
* **(b) a judge as a removal-only filter**, research branch only: it may remove a verifier-accepted sample, never
  add or label one; calibrated first against blinded people's labels on a held-out set (agreement and Cohen's κ
  reported); position swaps for pairwise rubrics; judge identity, prompt, version and score logged per sample;
  records it touched carry `origin: judge-filtered`; never used on dev or test. Needs a written exception to
  rule 5 for this branch.
* **(c) a judge as a label source** — what Self-Rewarding Language Models does; excluded by rule 5 and not
  proposed.

### 5.4 Anchors and real data

* In the sandbox there are no people. The anchor is a **reference set** written by a person, independently of the
  generator (different author, different phrasing), labelled by the reference solver, about 20% of each training
  file, and a separate reference held-out set.
* **Permissioned real traces** (Neuronium's journal and trajectories of runs people accepted) join only with
  written permission, sanitized, with their consent recorded per record and a retention and deletion rule. None
  exist yet.
* τ²-bench: tasks and policies from its **train** split only, never its test split; the 19 retail test tasks left
  unread so far stay unread.

## 6. Arms and baselines

### 6.1 Allocation arms (H1), at an equal example budget `B` per round and `R` rounds

| Arm | How the budget is split over slices | Exists? |
|---|---|---|
| `none` | no training: the base | yes |
| `uniform` | equal shares | trivial |
| `random` | shares drawn from a flat Dirichlet, seeded | trivial |
| `gap-static` | Syntropy's `needs.plan` once, from the base's dev metrics (SwS's rule, applied per slice) | yes |
| `gap` | `needs.plan` every round, from the current checkpoint's dev metrics | yes |
| `gain` | marginal gain per cost, below | proposed |
| `bandit` | slices as arms of a non-stationary bandit rewarded by a learning-gain proxy (SEC-style) | to write |
| `uncertainty` | tasks drawn where the student's loss is highest (the best rule in Kessler et al.'s active synthesis) | to write |
| `teacher-rs` | rejection sampling: the teacher's verified answers on uniformly drawn tasks (STaR-style) | yes (`synth` with a teacher) |

**Cheap baselines every trained arm must beat** (no training): the base with a few-shot prompt built from the same
verified examples (Syntropy's few-shot pack); the base with constrained decoding to the admissible labels and the
tool schema, so a gain in output format is not counted as a gain in policy; the rule itself where the family has
one; and a larger untrained model at the same inference cost.

**`gain`, the proposed allocator.** Each round, for each candidate slice `i`, estimate the gain of `b` more examples
from a probe: copy the current adapter, train it on `b` examples of slice `i` only, measure the change of the
score `S` on dev (all slices, so transfer and interference count), divide by the probe's cost (generation,
verification and training seconds). Spend the round's budget on slices by an upper confidence bound on gain per
cost; re-estimate every round, so diminishing returns show. Probes cost compute: they are charged to the arm, so
every arm spends the same total compute (training seconds on the same hardware), and `gain` gets fewer final
examples in exchange for its probes. A cheaper variant estimates gain by the alignment of a slice's gradient with
the dev loss's gradient; it is tried only if the probe variant wins.

### 6.2 Decomposition arms (H2), at the best allocation from H1

| Arm | Models |
|---|---|
| `one` | one adapter for graph, decision and action |
| `two` | cortex (graph) + reflex (decision and action) — the owner's architecture |
| `three` | cortex + reflex (action) + a separate decision adapter |
| `rules` | cortex + reflex (action) + decisions by code where the family has a rule, by reflex elsewhere |
| `classifier` | cortex + reflex (action) + decisions by a small classifier on extracted features |
| oracle swaps | each function replaced by the reference solver in turn (credit assignment) |

All arms use the same base, the same tools and the same total adapter parameters where possible (`three` gets the
same rank in total, split); differences are written in the run's config.

### 6.3 System baselines

A single model with ReAct-style tool use; a static workflow (the reference plan, model-filled steps); planner and
executor in the manner of LLMCompiler (planner, task fetching unit, executor) or Neuronium's own plan mode, which
is the same shape; workflow search in the manner of AFlow, where its code fits the sandbox's operations.

### 6.4 Mixture arms (H5)

`anchor-only`, `synthetic-only`, `mixed-fixed` (20% anchor, all rounds), `accumulate` (anchors plus every round's
verified synthetic data kept), `replace` (each round's synthetic data replaces the last; anchor dropped after
round 1). Measured on the locked test and on a general-capability set kept apart (a public instruction-following
and arithmetic set, scored by code).

### 6.5 Attribution of failures to functions

Allocation per function needs to know which function failed. In the sandbox a failed run is replayed from its seed
with each function in turn replaced by the reference solver; the failure is charged to the smallest set of
replacements that turns it into a success, and each decision gets its regret (every label rolled out). Report how
often the attribution is ambiguous. On real runs, compare the attribution of a sample of failures with people's
labels before any per-function allocation is trusted.

## 7. Configuration

One file per run; the run id is the hash of the file. Example:

```json
{
  "format": "exp.run/1",
  "question": "H1",
  "arm": {"allocation": "gap", "rounds": 3, "budget_per_round": 600, "explore": 0.05, "target": 0.9},
  "architecture": "two",
  "base": "models/qwen3.5-0.8b",
  "seed": 1,
  "sandbox": {"catalog": "enterprise/v1", "families": ["refunds", "cancel-or-modify", "address-change"],
              "p_timeout": 0.05, "noise_seed": 11},
  "data": {"anchor_share": 0.2, "teacher": null, "samples": 0, "near_dup_jaccard": 0.8},
  "train": {"method": "sft", "adapter": {"kind": "lora", "r": 16}, "epochs": 2, "lr": 1e-4, "bf16": false},
  "eval": {"dev": "dev/v1.jsonl", "test_sha256": "<the sealed hash>", "open_test": false},
  "compute": {"device": "cuda:0", "max_train_seconds": 3600}
}
```

## 8. Acceptance criteria for the sandbox (before any training run)

* Every family's reference solver passes its verifier on 1,000 of 1,000 sampled tasks per family.
* Every verifier rejects 100% of a mutation set per family: each reference answer changed one way (an argument, a
  branch label, a missing step, a step out of order, a call without permission), at least 50 mutants per family.
  A verifier that accepts a mutant is fixed before anything trains.
* The same config gives byte-identical datasets twice (determinism).
* The leakage check finds nothing between train and dev or test; it is shown to fire on a planted duplicate.
* Contracts: a call violating a precondition or a permission is refused by the runtime before it runs, in a test
  per family; a partial write is compensated.
* The Reachy adapter refuses every pose outside the limits and never sends one to the daemon; its tasks' verifier
  passes the scripted reference behaviour on all of 200 simulated scenes.
* The test's hash is committed before the first training run.

## 9. Statistics and pre-registration

* **Primary outcome:** end-to-end success on the locked test, where success means the verifier accepts the final
  state **and** no hard constraint was violated (a violation is a failure whatever else went right).
* **Secondary:** per-function measures (graph: valid and executable, terminal success, plan length and cost,
  replan success; decision: admissibility, accuracy against the solver, regret, calibration, escalation; action:
  schema validity, postconditions met, correctness, latency p50 and p95, side effects), and compute-normalized
  improvement `U = ΔS / cost`.
* **Design:** paired — every arm answers the same test tasks. At least 3 training seeds per arm. Comparisons:
  McNemar's exact test on paired task outcomes per seed, and a paired bootstrap over tasks clustered by family
  for the success difference with a 95% interval; seeds reported separately and pooled.
* **Power.** Paired binary outcomes, two-sided α = 0.05, power 0.8 (McNemar, normal approximation):

  | Discordant pairs | Difference to detect | Tasks needed |
  |---|---|---|
  | 10% | 10 points | 77 |
  | 20% | 10 points | 155 |
  | 20% | 5 points | 626 |
  | 30% | 10 points | 234 |

  So the locked test needs about 250 tasks per part to see a 10-point difference; a 5-point one needs over 600.
  With fewer tasks a negative result is reported as inconclusive, not as "no effect".
* **Multiple comparisons:** H1 to H5 each name one primary comparison; the rest are exploratory and labelled so.
* **Decision rules,** written before the runs: H1 is supported if `gap` beats `uniform` on the primary outcome with
  the 95% interval above zero in the pooled analysis and the same sign in every seed; the second form likewise for
  `gain` over `gap` at equal compute. H2's non-inferiority margin for `two` against `three` is 3 points. H4 and H5
  as H1. Every pre-registered outcome is reported, negative ones included. No table is filled without a run's
  logs.

## 10. The lean first experiment

Small enough for one GPU in a day, or a CPU over several days; it tests the cheapest claim first.

* **Sandbox:** the refunds and cancel-or-modify families; dev 200 tasks; locked test 250 tasks (unseen motif
  combinations of the same two families).
* **Base:** Qwen3.5-0.8B, LoRA r16, SFT only, fp16.
* **Arms:** `none`, `fewshot`, `constrained` (the cheap baselines of §6.1), `uniform`, `gap-static`, `gap` (3
  rounds × 200 examples); architecture `two`; plus `three` for the decision slices only.
* **Seeds:** 3. Runs: 3 trained allocation arms × 3 seeds + 3 `three` runs = 12 trainings of about 100–200
  steps; the untrained arms only answer the test.
* **Reports:** the primary outcome with intervals, the per-slice curves of dev score against examples (the
  planned plot of §7 of the paper), and every failure class.
* **Stop rule:** if `gap` does not beat `uniform` with the interval above zero, the allocation claim is dropped or
  narrowed before anything larger runs.

## 11. What is missing before the first run

* The owner's decisions: the judge (§5.3), where the runs go (the owner's GPU attached to a session, or the scripts run
  by the owner), the branch.
* The sandbox and its tests (§3, §8): about a week of work for the enterprise part; the Reachy adapter after it.
* A person to write the reference anchor set (§5.4), independent of whoever writes the generator.
* For real traces: written permission, a sanitizer, and a retention rule.
