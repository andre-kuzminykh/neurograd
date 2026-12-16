# Reviewer report on "Syntropic Learning" (paper draft and plan, first iteration)

**Reviewed:** [paper.md](paper.md) (a proposal; no results) and [plan.md](plan.md), against the repository as it is
on branch `claude/happy-hopper-8suhbx` (Syntropy 0.2.0 with two Work Models) and the smoke run in
[smoke-2026-12-16/](smoke-2026-12-16/README.md). Written to be hard on the proposal, as a program committee would be.

## 1. What the proposal claims

1. Making target metrics an *input* to data generation — measure the gaps, synthesize verified tasks where the gaps
   are, train, re-measure — beats training on a fixed or uniformly generated dataset at equal budget (H1).
2. Splitting the agent into a graph policy (cortex) and an execution policy that also makes the in-graph decisions
   (reflex) is at least as good as three separate policies and better than one (H2).
3. A typed operation graph is a representation that transfers across task compositions and domains, enterprise
   and a head-only robot (H3).
4. Labels and filters computed by code from executed state beat LLM-judge filtering (H4).
5. Keeping anchored (reference or people's) data in the mix preserves capability better than replacing it (H5).

The proposal says, correctly, that none of this is shown. The only run is a plumbing check.

## 2. What would falsify each claim

| Claim | Falsified if | Notes |
|---|---|---|
| H1 | At equal examples and equal compute, `gap` does not beat `uniform` and `random` on the locked test with the interval above zero; or it wins on dev but not on the locked test (it fitted the measurement, not the capability) | The second failure mode is the likelier one: the allocator sees dev every round |
| H1, second form | `gain` does not beat `gap` once its probes are charged to its compute | Probes are expensive; a tie at equal compute is a loss for the more complex method |
| H2 | `three` beats `two` on decisions by more than the margin, or `one` matches `two` end to end; or `rules`/`classifier` match `two` on every decision slice (then no learned decision policy is needed at all) | The last case is plausible for toy policies that are rules by construction |
| H3 | No gain on unseen compositions over a model trained without graph structure; weights trained on enterprise families do not help the held-back families; anything on the robot tasks beyond chance is from the base model, not from training | Distinguish representation reuse (code), weight transfer and zero-shot; the proposal already does |
| H4 | Judge-filtered data trains models that are as robust as verifier-filtered data on the locked test | Needs the owner's rule-5 decision to run at all |
| H5 | `replace` does not degrade the general-capability set or rare failure classes relative to `accumulate` within the rounds run | Gerstgrasser et al. (COLM 2024) saw collapse over many generations of pretraining; three rounds of LoRA may show nothing either way: inconclusive, not support |

A claim survives only if it survives on the **locked** test, across **at least three seeds**, on **a second model
family** (see §4.6), and against the cheap baselines of §4.5.

## 3. What remains if the word "syntropy" is removed

Everything technical, and nothing is lost. The "syntropy score" `S = 1 − Σ w·d / Σ w` is a weighted, normalized,
one-sided shortfall from targets; it has no thermodynamic or information-theoretic content, and the draft says so.
It is not negentropy, not a free energy and not an information gain, and nothing in the loop reduces anyone's
entropy. The history of the word (Fantappiè, Szent-Györgyi, Fuller) is outside mainstream physics and would invite
exactly the scepticism the brief warns about.

With the word removed, the method is **evaluation-guided, verifier-labelled data synthesis with allocation across
functional policies** — a member of a known family. The closed loop itself exists: DataEnvGym (ICLR 2025) has a
teacher reallocate a data budget across skills from the student's per-skill results over several iterations;
Agent-World (2026 preprint) diagnoses weak environments from failure statistics and generates verified tasks for
them each round, then trains with SFT and GRPO; SwS (NeurIPS 2025) splits a synthesis budget in proportion to each
category's failure rate, which is exactly the rule `needs.plan` implements. Around them: Autodata, learning from
reasoning failures, LLM2LLM, Montessori-Instruct, active synthetic data generation; APIGen, APIGen-MT and ToolACE
for tool data; STaR and rejection sampling; and allocation by learning progress over existing data (Teacher-Student
Curriculum Learning, SEC, Skill-It, DoReMi, ADO). Its possible contributions are specific and testable, and none
needs the name:

* an allocation rule across *functional policies* (graph, decision, action) by measured marginal gain per unit of
  compute, against gap-proportional allocation, a learning-gain bandit and uncertainty selection, at equal compute
  — no work found allocates a *synthesis* budget this way, and Aioli's finding that most mixing methods do not
  beat stratified sampling predicts it will be hard to show;
* a judge-free rule — every label from code, a person or reference data; measured on people's held-out data only —
  stated as a design choice and tested by ablation against judge filtering;
* a sandbox whose operations declare side effects and whose verifiers are mutation-tested to reject unrequested
  changes, a known hole in public benchmark verifiers (a NeurIPS 2026 workshop audit of AppWorld and WorkArena);
* an empirical answer to whether in-graph decisions belong to the executor or to a model of their own.

**Recommendation:** keep "Syntropy" as the framework's name and "Syntropic Learning" as the project's name if the
owner likes them; in the paper's body name the method by what it does. No ML method called "Syntropic Learning" was
found, but "Syntropy" alone is crowded: an LLM-based protocol-synthesis framework of that name (arXiv 2607.27964),
two Python packages that import as `syntropy` (PyPI `syntropy`, and `syntropyx`), and several companies. The
repository's package imports as `syntropy` too; installing it beside either package would break one of them.

## 4. Methodological concerns

### 4.1 The test can come from the same generator as the training data

The smoke run showed it concretely: 6 of 60 held-out decision tasks had also been drawn for training before
`build --held-out` existed. A test generated by the same family code, with a different seed, measures interpolation
inside the generator's distribution. The plan's motif and family splits help; they do not remove the shared
author. **Required:** part of the locked test written by a different person from the policy text alone, without
seeing the generator; and, before any claim about business work, people's held-out examples.

### 4.2 Verifiers are specifications, and specifications have holes

A lenient verifier rewards wrong behaviour (side effects, duplicate writes, unrequested fields), and GRPO will find
the hole. The plan's mutation testing is the right answer; it must include unrequested changes, and the runtime
must check "nothing else changed" against the declared effects, not only the requested postcondition. Report the
mutation kill rate per family.

### 4.3 Goodhart on the dev set

The allocator reads dev metrics every round. With few dev tasks per slice, it chases noise; with many rounds, it
overfits dev. Report dev and locked-test curves side by side; cap rounds in advance; and use the Wilson-interval
statuses (already in `needs.plan`) so a slice is not called weak on three cases.

### 4.4 The score aggregates incomparable things

`S` weights deficits across slices and functions with arbitrary `w` and targets `M*`. Different weights can
reverse a comparison. **Required:** the primary outcome is end-to-end success with hard constraints, not `S`; `S`
is the allocator's internal signal; report a sensitivity analysis over weights and targets.

### 4.5 Missing cheap baselines

A trained model must beat what costs nothing:

* the base with a few-shot prompt built from the same verified examples (Syntropy's own few-shot packs do this);
* constrained decoding to the admissible label set for decisions, and to the tool schema for actions: part of the
  smoke run's decision gain may be the output *format*, not the policy;
* the rule itself, where the family has one (in the toy families, every decision is a rule);
* a larger untrained model at the same inference cost.

### 4.6 One model family

Every run so far uses Qwen. Reinforcement learning with verifiable rewards has produced large gains from *random*
rewards on one Qwen variant and none on other families (Spurious Rewards, arXiv 2506.10947). Any GRPO result needs
a second family before it is claimed.

### 4.7 Credit assignment

`needs.from_journal` charges a whole run's verdict to reflex by default. With two models and a runtime, a failed run
can be the plan's, a decision's, an action's or the runtime's fault. The plan's oracle substitutions are needed
before any per-model allocation is trusted on real runs.

### 4.8 Folding decisions into reflex

The owner chose two models. It is a reasonable default — Neuronium already routes by an ordinary step's answer — but
it is a hypothesis: one adapter trained on actions and decisions may interfere. The smoke run trained them as two
separate adapters, so it says nothing about this. H2 tests it.

### 4.9 The 20% anchor share has no evidence behind it

Syntropy keeps people's and reference data at 20% or more. Gerstgrasser et al. show that *accumulating* real data
alongside synthetic data avoids collapse; they do not give a minimum share. The share is a guard, and H5 should
vary it.

### 4.10 The bilevel objective is not optimized

The draft writes a bilevel problem and then uses a heuristic allocator. That is honest, but the paper must not
suggest the heuristic solves the bilevel problem; it is a greedy, noisy approximation with no guarantee.

### 4.11 The robot

Reachy Mini has no arms: a head on a six-axis platform, a body yaw, two antennas, a camera. Its tasks are look,
identify, report. Perception, not planning, will dominate success, and the enterprise and robot domains share
little beyond the graph syntax. A result there demonstrates that the representation and the runtime carry over; it
is unlikely to show weight transfer, and the draft must not imply manipulation. Simulation only; sim-to-real is out
of scope.

### 4.12 The judge

The owner describes the loop as "a judge evaluates what lands". The family's rule 5 forbids training on a model's
judgement. The two are compatible only if "judge" means code verifiers and people, or if the owner writes an
exception (a removal-only, calibrated, logged judge in the research branch). Until then H4 cannot be run as
stated. The literature cuts both ways: judges show position, verbosity and self-preference biases and can be fooled
by a constant answer or a single token; yet the leading tool-data pipelines (APIGen, APIGen-MT, ToolACE) all keep a
model-based checker in their filters. A judge-free pipeline is a genuine point of difference only if the ablation
shows it matters.

### 4.13 Prior art on contracts and guarded graphs is recent and close

Typed state with Hoare-style tool contracts (ToolGate), formally verified guarded transition plans enforced at run
time on τ-airline and τ-retail (Soteria, NeurIPS 2026), pre/postcondition workflow graphs in Lean (Lean4Agent),
policies compiled to workflow graphs on τ²-bench (PolicyGuide), and an RL-trained graph-editing policy (FlowSteer)
all appeared in 2026. Training a planner and an executor as separate models has precedents (Plan-and-Act,
α-UMi, Agent Lumos; MoRSE with role LoRA experts on a shared base), and one 2026 study finds separate per-role
policies help only in some workflows. The operation-contract formalism and role specialisation are therefore *not*
contributions; they are infrastructure. The contribution must come from where the data budget goes.

## 5. On the evidence that exists

The smoke run (Qwen3.5-0.8B, CPU, one seed) shows the loop runs on real weights and found eight real bugs, now fixed.
Its numbers (decision 32/60 → 47/60; tool call 1/30 → 27/30) are on rule-labelled tasks from the same families,
with no baseline but the base, and the decision gain may be partly format (§4.5). They support no hypothesis, and
the record says so.

## 6. Requested before submission

1. The lean experiment of plan §10 with the cheap baselines of §4.5 added; three seeds; the locked test sealed.
2. A second model family for any reinforcement-learning claim.
3. A locked test written independently of the generator; and, for any business claim, people's held-out data.
4. Mutation kill rates for every verifier, unrequested changes included.
5. The owner's decision on the judge, written into the family's rules before H4 runs.
6. A related-work section that positions against Autodata, the 2026 contract and guarded-graph work, Plan-and-Act,
   and the tool-data pipelines, with the comparison matrix filled from the papers, not from their abstracts alone.

## 7. Verdict

Not yet a paper. A well-instrumented proposal with a working pipeline and a sensible measurement discipline
(held-out people's data, verifiers over judges, Wilson intervals, sign tests). Its strongest candidate contribution
is narrow and testable — where to spend a synthetic-data budget across functional policies, at equal compute — and
the lean experiment can decide within days whether it is worth pursuing.
