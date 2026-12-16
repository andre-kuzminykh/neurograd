# Syntropic Learning: Evaluation-Guided Data Synthesis for Compositional Graph Policies

*A research proposal for the Neuronium family of frameworks: Neuronium, the runtime that builds and runs Work
Graphs, and Syntropy, the loop that trains the Work Models those graphs run on.*

**Draft 0.1, 2026-12-16. Authors: to be confirmed by the project owner. Status: a proposal and preprint draft. No
experiment of this paper has run; every results table is empty and marked pending. Nothing here is a measured
finding.**

> **On the title.** The brief proposed *"Neuronium: Metric-Driven Synthetic Data Generation for Hierarchical
> Graph-Based Agents in Business and Robotics"*. In the repository, Neuronium is the operating layer (the runtime,
> the plan IR, the data graph, the gate) and Syntropy is the learning framework; the method belongs to Syntropy
> and runs on Neuronium. This draft keeps both names and leaves the final title to the owner. The method is named
> by what it does in the body (*evaluation-guided data synthesis*); "Syntropic Learning" is the project's name, not
> a claim about entropy (§5.8).

## Abstract

Post-training usually starts from a dataset and then measures the model. We propose to start from the measurement:
a vector of target metrics over the functions an agent performs is the *input* of a closed loop that diagnoses
where the agent falls short, synthesizes tasks there whose correct result is computed by code from an executed
environment, mixes them with people's and reference data, trains specialized policies, and measures them again on
data the loop never saw. We formalize the setting with three graphs kept distinct — a knowledge/state graph, a
typed executable operation graph and an event graph of what actually ran — and three policy *functions*: building
and repairing the operation graph, deciding at a node of the graph, and acting through a typed operation. Following
the system's design, two models serve the three functions: **cortex** builds and repairs graphs; **reflex** acts
and makes the in-graph decisions, which are steps without an action. We propose (i) an allocation rule that spends
a synthetic-data budget across functions and task slices by measured marginal gain per unit of compute, against
the gap-proportional rule the system implements today; (ii) a judge-free labelling discipline in which every label
comes from code, a person or reference data, and every measurement from people's held-out examples, tested by
ablation against judge filtering; (iii) a typed-operation sandbox whose operations declare preconditions,
postconditions and side effects and whose verifiers are mutation-tested, with an enterprise domain and a
simulated head-only robot. We pre-register five falsifiable hypotheses and the analyses that would decide them.
**No results are reported.**

## 1. Introduction

Business agents fail in small, specific ways: a refund issued one day past the policy's window, a fee applied to
a damaged item, a branch taken on an ambiguous request instead of a question to the customer, a plan that writes
before it reads. Each failure is a gap in one competency, and each competency is exercised by one kind of step.
A fixed training set spends its examples where they happened to be collected; a model trained on it improves
where data was plentiful, not where the work fails.

We study the reverse order. The operator states what *good* means as a vector of metrics with targets — per task
family, per kind of step, with hard constraints that no quality can buy back — and the system decides **what to
train on** and **which policy to improve**. It measures the current policies, finds the slices below target,
generates tasks there whose right result is computed by code, verifies every candidate answer by executing it,
trains, and measures again on held-out data the generator never saw. The question is not whether such a loop can
be built — the parts exist and are reviewed in §3 — but whether allocating data by measured gaps or by measured
marginal gains beats simpler allocations at equal budget, and under which conditions.

**Setting.** Neuronium is an agentic operating layer, not an operating-system kernel. It turns a task into an
executable plan — a graph of typed operations (model calls, tool calls, deterministic code, sub-skills,
sub-agents, people) with data, conditional, error and fallback edges — runs it under a permission policy, records
the realized graph, and learns textual skills behind a statistical gate. Syntropy trains the models the graphs run
on. On 2026-12-16 the owner fixed two **Work Models**: cortex reasons (plans, re-plans, repairs) and reflex
executes, where "a decision is also execution, without an action (a tool call)". Checking work stays with
Neuronium's critic, which no Work Model serves.

**Research questions.**

* **RQ1 (allocation).** At equal training examples and compute, does allocating synthetic data by measured
  capability gaps, re-measured each round, raise independent end-to-end task success over uniform and random
  allocation? Does allocation by marginal gain per cost beat allocation by gap?
* **RQ2 (decomposition).** Does serving the decision function with the executor (two models) cost anything against
  a dedicated decision model (three), and do both beat one model for every function? Where a rule exists, does any
  learned policy beat it?
* **RQ3 (representation).** Does the typed operation graph carry over to unseen compositions of known operations,
  to held-back task families and to a second domain — and which of the three (representation, learned weights,
  zero-shot behaviour) carries over?
* **RQ4 (feedback).** Does filtering by verifiers that execute the result beat filtering by an LLM judge?
* **RQ5 (mixture).** Does keeping anchored data in the mix preserve capability and rare-failure coverage better
  than replacing it with synthetic data round after round?

**Proposed contributions.** (1) A formal model that keeps the state, plan and event graphs apart and factors an
agent's behaviour into graph, decision and action functions served by two models (§4). (2) An evaluation-guided
synthesis loop with an implemented gap-proportional allocator and a proposed marginal-gain allocator with explicit
compute accounting (§5). (3) A judge-free labelling and measurement discipline, stated as a design choice and to be
tested by ablation (§5.2, §7). (4) A typed-operation sandbox with declared side effects and mutation-tested
verifiers, and a head-only robot adapter in simulation (§6). (5) A pre-registered protocol with power analysis
(§7). Contributions (2)–(5) are proposals; the loop of (2) without the new allocator is implemented (Table 1).

**What this paper does not claim.** It proposes no law of nature. The score we optimize is a weighted shortfall
from targets, not an entropy (§5.8). A closed loop creates no information: what the policies learn comes from the
environment's executed transitions, the code that computes right results, people's data and reference data. A
policy's confidence or the entropy of its outputs is not evidence of learning; only independent measurement is.

## 2. What exists, what is planned, what is proposed

**Table 1.** The state of each component on 2026-12-16 (repository branch `claude/happy-hopper-8suhbx`).

| Component | State | Where |
|---|---|---|
| Plan IR: ops `llm`, `tool`, `code`, `skill`, `agent`, `human`; edges `data`, `cond`, `error`, `fallback`; per-op `when`, `foreach`, bounded `until`; validation rejects cycles; repair and re-planning | implemented | `neuronium/docs/ARCHITECTURE.md` |
| Realized graph of a run (op status, output, error, attempts, repairs) and an event log | implemented | Neuronium |
| Bi-temporal data graph and typed records | implemented | Neuronium |
| Purposes routed to roles (planner, worker, critic, learner …); route labels chosen by an ordinary step's answer | implemented | `neuronium/models/router.py`, `skills/expr.py` |
| Two Work Models, cortex and reflex; the critic's and learner's calls belong to neither | implemented | `syntropy/roles.py` |
| Metrics → plan with Wilson intervals and a gap-proportional budget | implemented | `syntropy/needs.py` |
| Task families with code-computed results, a teacher behind any OpenAI-compatible server, deterministic verifiers | implemented | `syntropy/synth.py`, `syntropy/verify.py` |
| People's and reference data ≥ 20%; evaluation on people's held-out examples; held-out prompts never trained on | implemented | `syntropy/build.py` |
| SFT, DPO, KTO, GRPO; LoRA, QLoRA; merge; GGUF and FP8 serving commands | implemented; run on a tiny model and on a 0.8B model on a CPU only | `syntropy/train.py`, `syntropy/recipes.py` |
| A gate that admits a trained model by measurement | planned (manifests stay pending) | Neuronium |
| Operation contracts with pre/postconditions, side effects, cost, failure taxonomy, idempotency, compensation | proposed (§4.2) | — |
| Marginal-gain allocator | proposed (§5.5) | — |
| Typed-operation sandbox; head-only robot adapter | proposed (§6) | — |
| LLM judge for subjective sample quality | proposed by the brief; excluded by the family's rule 5 unless the owner decides otherwise (§9) | — |

Appendix C lists where the brief and the code diverge and how each divergence would be resolved.

## 3. Related work

We group prior work by the part of the proposal it threatens. Every work below was read at least at its abstract on
its primary page on 2026-12-16; where only the abstract was read, a feature it does not mention is marked *not
stated*, never *absent*. Model names used in the cited papers are left out.

### 3.1 Data synthesis aimed at a student's weaknesses

The closed loop itself is not new. **DataEnvGym** [16] casts data generation as sequential decision-making: a
teacher agent generates data, the environment trains the student with LoRA and returns per-skill results, and a
Skill-Tree policy rebalances a data budget across skills and subskills over several iterations, in four domains
including tool use; in the sections read, generated data is not verified and the baseline allocation is uniform.
**Agent-World** [21] runs the loop for tool-using agents at scale: synthesized stateful environments, tasks verified
mostly by sandboxed scripts (some by LLM-judge rubrics), an auto-diagnosis agent that ranks weak environments from
failure statistics by environment and category and writes targeted tasks each round, then SFT and GRPO, with
transfer reported on many benchmarks; its ranking rule is not specified, it uses no measured gains or costs, and it
trains one policy. **SwS** [19] splits a synthesis budget across categories in proportion to each category's
failure rate — the rule Syntropy implements today, eq. (13) — with answers checked by agreement between solver
samples, mixed with the original problems and trained by GRPO, in one pass, on mathematics. **LLM2LLM** [17] has a
teacher write one new example per seed example the student gets wrong, for ten iterations, augmenting only real
seed examples. **Learning from reasoning failures** [3] (AAAI 2026) generates multimodal examples aimed at each
failure of a weaker model and filters them with an LLM judge, in one pass. **Montessori-Instruct** [18] measures
each synthetic example's local influence on the student and trains the teacher toward influential data.
**Active synthetic data generation** [20] closes the loop under a fixed example or teacher-query budget and finds
that plain student-uncertainty selection is the best of the selection rules tried. **Autodata** [4] (preprint)
drives a challenger, a weak solver, a strong solver and a verifier or judge, keeps examples the strong solver passes
and the weak one fails, and meta-optimizes the data agent itself; the full text read describes judge- or
rubric-based verification and adaptation per example, with dataset-level adaptation left as future work.
Self-play proposers with code verifiers — **Absolute Zero** [22], **Self-Challenging** agents [24] (code-verified
tool tasks, evaluated on τ-bench) — and with self-consistency labels — **R-Zero** [23], which degrades after several
iterations — generate the curriculum from the model itself. **STaR** [1] is the original generate–filter–fine-tune
loop, with a label check as its filter; **Self-Rewarding Language Models** [2] trains on the model's own judge
scores, the signal our labelling discipline excludes.

### 3.2 Allocation by measured gain

Choosing *which* data by measured learning progress is old in curriculum learning: **Teacher-Student Curriculum
Learning** [30] samples subtasks by the slope of the learning curve; **SEC** [25] treats problem categories as
bandit arms rewarded by a learning-gain proxy; **Skill-It** [26] updates skill-mixture weights by per-skill
validation loss through a skills graph; **DoReMi** [27] and **ADO** [29] set domain weights by excess loss and by
per-domain scaling laws. These select or reweight *existing* data. **Aioli** [28] finds that existing mixing methods
do not reliably beat stratified sampling — the sobering baseline for any allocator. We found no work that allocates
a *synthesis* budget by measured marginal gain per unit of compute across functional policies; that is the narrow
place where a contribution could sit (§5.5).

### 3.3 Verified data for tool use and agents

**APIGen** [31] keeps function-calling samples that pass format checks, real execution and a semantic check by
another model; **APIGen-MT** [32] validates task blueprints with ground-truth actions by an LLM review committee
before simulating multi-turn trajectories; **ToolACE** [33] combines rule-based and model-based verification;
**AgenticQwen** [34] expands linear workflows into behaviour trees and turns each branch into a task kept only if a
strong model solves it along the intended branch. The leading pipelines therefore all keep a model-based checker in
the filter; a pipeline whose labels come only from code, people and reference data is a point of difference only if
an ablation shows it matters (RQ4). On collapse, **Shumailov et al.** [35] show that indiscriminate recursive
training loses the tails of the distribution and that keeping a share of original data limits the damage;
**Gerstgrasser et al.** [13] that accumulating real data alongside synthetic data avoids collapse; **Feng et al.**
[36] that verification, even imperfect, prevents it. We take these as design constraints, not as contributions.

### 3.4 Graph and workflow agents; contracts and runtime enforcement

**ReAct** [37] interleaves reasoning and actions in one loop; **ReWOO** [38] plans all tool calls with placeholders
before observing; **LLMCompiler** [6] emits a task DAG that a Task Fetching Unit dispatches to an executor in
parallel; **StateFlow** [39] models task solving as a state machine whose transitions are chosen by rules or by a
model — close to our guarded decision nodes. **DSPy** [44] compiles declarative LM pipelines against a metric;
**GPTSwarm** [40], **ADAS** [41], **AFlow** [7] (Monte Carlo tree search over code-represented workflows from
execution feedback) and **MaAS** [42] search over workflows; **FlowSteer** [43] trains a policy by RL to edit an
executable workflow graph — the nearest prior art for a *trained* graph policy. Typed state with Hoare-style tool
contracts is in **ToolGate** [45]; formally verified guarded transition plans, enforced at run time on τ-airline and
τ-retail, in **Soteria** [46]; pre/postcondition workflow graphs in Lean in **Lean4Agent** [47]; domain policies
compiled to workflow graphs on τ²-bench in **PolicyGuide** [48]; runtime rule enforcement in **AgentSpec** [49];
capability and least-privilege control in **CaMeL** [50] and **Progent** [51]. The operation contracts of §4.2 are
therefore infrastructure, not a contribution. A 2026 audit [52] found that AppWorld's tests pass duplicate writes
and WorkArena's form verifier passes unrequested fields: verifiers that check the requested change but not that
nothing else changed. That is the case for the frame condition in (3) and for mutation-testing every verifier.
Benchmarks with executable end states — **τ-bench** [53], **τ²-bench** [54] (whose criteria also include
natural-language assertions), **AppWorld** [55], **BFCL** [56] — are the external tests for the enterprise domain.

### 3.5 Hierarchy and role-specialised training

Operations as options with initiation sets and terminations [8], task hierarchies with termination predicates
(**MAXQ** [64]) and named-subtask sketches [65] are the formal ancestors of §4. Training the planner and the
executor as separate models from one base is done by **Plan-and-Act** [57] (with one failure-targeted augmentation
pass and a learned judge as filter), **α-UMi** [58] (planner, caller, summarizer) and **Agent Lumos** [59];
**MoRSE** [60] puts role and subtask LoRA experts on a shared base over a dependency DAG with two-layer credit
assignment; **HiPER** [62] assigns credit on two timescales; **ADaPT** [63] decomposes only when the executor fails.
**When does multi-agent RL improve LLM workflows?** [61] finds that separate per-role policies beat a single policy
only in some workflows — there, the evaluator learns when to request a retry — a direct caution for RQ2. Role
specialisation as such is not new; whether the decision function belongs to the executor is the open question.

### 3.6 Robots under language-model planners

**SayCan** [66] has a language model choose among pretrained skills scored by learned affordances; **Inner
Monologue** [67] feeds success detection back to the planner; **Code as Policies** [68] lets the model write policy
code that can set controller parameters — the design we avoid; **LLM+P** [69] translates to PDDL for a classical
planner; **KnowNo** [70] decides when to ask for help with conformal guarantees, relevant to the escalation label.
Safety layers outside the model — **shielding** [71], **RoboGuard** [72] — motivate keeping limits in the adapter and
the controller. For a head-only robot we found no published LLM-planned work of the look–identify–report kind;
the nearest are **LaMI** [73] (a language model selecting a robot's head and neck actions), **SCORE** [74] (planned
head rotation of a virtual agent) and active perception (**Explore until Confident** [75]). The search was not
exhaustive.

### 3.7 Judges and verifiable rewards

Judges agree with people on open-ended chat at about the level people agree with each other [14], but show position bias
[76] and self-preference [77], are only slightly better than random on pairs labelled by objective correctness [78], and
can be fooled by a constant answer [79] or a single token [80]; optimizing a learned reward too hard lowers the true
reward [81]. AI feedback can match human feedback on some tasks [82]. Rewards computed by rules — reinforcement learning
with verifiable rewards [83], GRPO [84] — avoid the learned judge; but on one model family random rewards gave large
gains [85], so a GRPO result needs a second family before it is believed.

### 3.8 Novelty matrix

**Table 3.** Features as described in what was read ("n.s." = not stated in what was read; "abs" = abstract only).

| Work | Synthesizes data | Filters samples by | Adapts data from measured model gaps or gains | Executable operation graphs | Role-specific policies trained | Feedback from the environment, not a judge | Cross-domain transfer evaluated | Evidence |
|---|---|---|---|---|---|---|---|---|
| STaR [1] | yes | label check | iterative | n.s. | n.s. | label | n.s. | NeurIPS 2022 |
| Self-Rewarding [2] | yes | own judge | iterative | n.s. | n.s. | no (judge) | n.s. | ICML 2024 |
| DataEnvGym [16] | yes | n.s. | yes: per-skill feedback, budget across skills | no | no | partly (student accuracy) | n.s. | ICLR 2025 |
| SwS [19] | yes | model ratings, self-consistency, difficulty band | yes: budget ∝ failure rate, one pass | no | no | partly (answer agreement) | n.s. | NeurIPS 2025 |
| Agent-World [21] | yes | scripts, some LLM rubrics | yes: ranks weak environments, unspecified rule | n.s. | no | partly | yes | preprint |
| Autodata [4] | yes | judges; weak/strong solver gap | per example | no | no | no | partly | preprint |
| APIGen [31] | yes | format, execution, LLM semantic check | no | no | no | partly | n.s. | NeurIPS 2024 D&B |
| SEC [25] | no (selects) | n/a | yes: bandit on a gain proxy | no | no | n.s. | yes | preprint (abs) |
| Plan-and-Act [57] | yes | learned judge | one targeted pass | partly (structured plans) | yes (planner, executor) | no | partly | ICML 2025 |
| MoRSE [60] | no | rules, unit tests | no | yes (subtask DAG) | yes (LoRA experts) | yes | yes | preprint |
| FlowSteer [43] | n.s. | n/a | no | yes | graph policy only | yes (execution) | n.s. | NeurIPS 2026 |
| Soteria [46] | no | n/a | no | yes (guarded, verified) | n.s. | yes | n.s. | NeurIPS 2026 |
| **This proposal** | yes | code verifiers on executed state; people; reference | proposed: gap (implemented) and marginal gain per cost, per function | yes (typed, contracts) | yes: cortex; reflex for decisions and actions | yes | to be tested (RQ3) | **none yet** |

**Where a contribution could still be.** Every component has prior art, and the closed loop exists in several
forms [16, 19, 21]. What we did not find is (a) a synthesis budget split across *functional policies* — graph,
decision, action — by gaps measured per function, which requires attributing failures to the right function
(§6.4); (b) allocation of a *synthesis* budget by measured marginal gain per unit of compute, re-estimated each
round; (c) the same loop run on an enterprise domain and a simulated robot. These are narrow, integration-level
claims that stand or fall on the ablations of §7, and Aioli's result [28] predicts that (b) will be hard to show.

## 4. A formal model of operation graphs, runtime state and policies

### 4.1 Three graphs

We keep three graphs apart, because conflating them is how agents come to believe their own claims.

* The **knowledge/state graph** $K_t = (V^K_t, E^K_t, \lambda_t)$: entities, resources, observations, artifacts,
  provenance and permissions, with typed attributes $\lambda_t$. It is a partial, time-indexed view of an
  environment whose true state $\sigma_t$ the agent does not see in full. In Neuronium it is the data graph and the
  typed records.
* The **operation graph** $P_t = (V^P_t, E^P_t)$: the typed executable plan. Vertices are operation instances with
  parameter bindings; edges are data dependencies, conditional edges labelled by a branch, error edges and fallback
  edges. A *static workflow* is a fixed $P$; an *adaptive agent* is a policy that constructs $P_0$ and edits it into
  $P_{t+1}$ during execution. In Neuronium, $P_t$ is acyclic; repetition is bounded at the operation (`until` with
  `max_iter`) or by re-planning within budgets, so we do not call a graph with cycles a DAG and we do not need one.
* The **event graph** $E_t$: what actually ran — operations, inputs, verified outputs, state transitions, failures,
  timestamps and versions. A completed run is a finite, time-unrolled execution of $P$ and its edits. Success is
  read from $E_T$ and the final state, never from a model's statement that it succeeded.

### 4.2 Operation contracts

An operation $o$ is a tuple

$$
o = \big(\mathrm{id}, v, \mathcal{I}_o, \mathcal{O}_o, \mathrm{pre}_o, \mathrm{post}_o, \Pi_o, \mathrm{eff}_o,
\kappa_o, \Phi_o, \rho_o, \bar{o}\big), \tag{1}
$$

with identifier and version, typed inputs and outputs, a precondition $\mathrm{pre}_o(K, x)$ on the state and the
bound inputs, a postcondition $\mathrm{post}_o(K, K', x, y)$ relating the states before and after, required
permissions $\Pi_o$, declared effects $\mathrm{eff}_o(K, x) \subseteq \mathrm{keys}(K)$ (what it may write),
resource costs $\kappa_o$, a failure taxonomy $\Phi_o$, a retry and idempotency rule $\rho_o$, and an optional
compensating operation $\bar{o}$.

The runtime **admits** a call of $o$ with inputs $x$ by agent $u$ in state $K$ iff

$$
\mathrm{adm}(o, x, K, u) \;=\; [\,x \in \mathcal{I}_o\,] \wedge \mathrm{pre}_o(K, x) \wedge \Pi_o \subseteq
\Pi(u), \tag{2}
$$

and **accepts** the result $(K', y)$ iff the postcondition holds and nothing outside the declared effects changed:

$$
\mathrm{acc}(o, x, K, K', y) \;=\; [\,y \in \mathcal{O}_o\,] \wedge \mathrm{post}_o(K, K', x, y) \wedge
\forall k \notin \mathrm{eff}_o(K, x):\; K'[k] = K[k]. \tag{3}
$$

The last conjunct, a frame condition, is the check public benchmark verifiers have been found to miss
(duplicate writes and unrequested fields pass; §3.4). An operation is an *option* in the sense of Sutton, Precup and
Singh [8]: its precondition plays the role of the initiation set and its postcondition, or a failure class in
$\Phi_o$, the role of termination.

Neuronium's operations today carry identifiers, typed skill inputs and outputs, the permission policy for tools,
retries, and error and fallback edges; pre/postconditions, declared effects, costs, the failure taxonomy,
idempotency and compensation are proposed (Appendix C, item 3).

### 4.3 Decision nodes

A decision node $n$ has a closed admissible set $\mathcal{A}(n)$ of labels (branches, one option of several, allow
or hold, retry, escalate, ask, re-plan) and guards: label $c$ is available in state $K$ only if its guard
$\gamma_{n,c}(K)$ holds. A decision policy may choose only among available labels; the runtime rejects any other
answer, as Neuronium's runtime fails a run when no branch matches. A decision never creates a newly permitted action.
Where a guard set is a complete rule — exactly one label available in every state — the node is deterministic and
no model is consulted; the learned policy is reserved for nodes where the rule is incomplete, the evidence is
partial or the choice trades off cost and risk.

### 4.4 Policies and the factorization of a run

Let $g$ be the goal, $h_t$ the history (observations of $K$, the current $P_t$, the event graph so far), $n_t$
the node executed at step $t$ and $\tau(n_t) \in \{\text{graph}, \text{decision}, \text{action}, \text{code},
\text{human}\}$ its kind. Three policy functions act:

* the **graph function** $\pi_C(P_0 \mid g, K_0, \mathcal{C})$ and its repairs $\pi_C(\Delta P \mid h_t,
  f_t)$ after a failure $f_t$, over an operation catalog $\mathcal{C}$;
* the **decision function** $\pi_D(c_t \mid h_t, n_t, \mathcal{A}(n_t))$;
* the **action function** $\pi_A(x_t \mid h_t, n_t, P_t)$, the typed inputs of the operation at $n_t$, or a
  verifiable artifact, or a refusal.

**Two models serve the three functions.** Cortex, with parameters $\theta_C$, serves $\pi_C$. Reflex, with
parameters $\theta_R$, serves both $\pi_D$ and $\pi_A$, told apart by the step's prompt (a closed label set for a
decision, a tool schema for an action). The brief's "Instinct" decision policy is $\pi_D$ here; a dedicated decision
model $\theta_D$ is an ablation (§7), not part of the design.

```mermaid
flowchart LR
    goal([goal g]) --> cortex
    subgraph models [Work Models]
        cortex["cortex θ_C<br/>graph: plan, repair"]
        reflex["reflex θ_R<br/>decision: a label from A(n)<br/>action: typed inputs x"]
    end
    subgraph runtime [Runtime: trusted, deterministic]
        sched[scheduler over P_t]
        adm["admit: types, pre, permissions (2)"]
        exec[run the operation]
        acc["accept: post, frame (3)"]
    end
    cortex -->|P_0, ΔP| sched
    sched -->|decision node| reflex
    sched -->|action node| reflex
    sched -->|code node| exec
    reflex -->|c_t| sched
    reflex -->|x_t| adm --> exec --> acc
    acc -->|failure f_t| cortex
    acc --> E[(event graph E_t)]
    exec <--> env[(environment σ_t)]
    acc --> K[(state graph K_t)]
    K --> cortex & reflex
    critic["critic (Neuronium): verify, guard, checklist<br/>not a Work Model"] -.measures.-> E
```

*Figure 1. Two Work Models serve three functions over one runtime. The runtime, not a model, admits calls, runs
them, accepts results and writes the event graph; the critic measures and is never trained by this loop.*

Under the assumptions that (a) a step's output depends on the past only through $h_t$, (b) deterministic operations
and complete rules contribute a point mass, and (c) the environment's transition does not depend on the policies'
parameters, the probability of a run $\omega$ factors as

$$
p_\theta(\omega \mid g, K_0) \;=\; \prod_{t=0}^{T} \phi_t(\theta) \;\cdot\; \prod_{t=0}^{T}
\mathcal{T}(\sigma_{t+1} \mid \sigma_t, o_t, x_t, \xi_t) \;\cdot\; \prod_{t=0}^{T} \mathrm{adm}(o_t, x_t, K_t, u),
\tag{4}
$$

$$
\phi_t(\theta) =
\begin{cases}
\pi_C(P_0 \mid g, K_0, \mathcal{C};\, \theta_C) & t = 0,\\
\pi_C(\Delta P_t \mid h_t, f_t;\, \theta_C) & \tau(n_t) = \text{graph (repair)},\\
\pi_D(c_t \mid h_t, n_t, \mathcal{A}(n_t);\, \theta_R) & \tau(n_t) = \text{decision, learned},\\
\pi_A(x_t \mid h_t, n_t, P_t;\, \theta_R) & \tau(n_t) = \text{action, learned},\\
1 & \text{deterministic or human},
\end{cases}
\tag{5}
$$

where $\xi_t$ is exogenous noise (timeouts, conflicts, other actors) and the admissibility indicator of (2) zeroes
any run that attempted an inadmissible call. Routing enters through $\pi_D$ at decision nodes; termination enters
through the plan's output node, the runtime's budgets and the "plan not finished" failure; the choice of which node
runs next is the runtime's scheduler, which is deterministic given $P_t$ and $E_t$. The factorization is
descriptive — it says which parameters each factor depends on, so that credit for a failure can be assigned to a
function — and it is not used as a training objective for the whole run.

**Success.** A run succeeds iff the goal holds in the final true state and no hard constraint was violated at any
step:

$$
\mathrm{Succ}(\omega) = \mathrm{goal}_g(\sigma_T) \wedge \bigwedge_{t} \neg\, \mathrm{viol}_H(\sigma_t,
o_t, x_t). \tag{6}
$$

**Table 2.** Notation.

| Symbol | Meaning |
|---|---|
| $K_t, P_t, E_t$ | state graph (observed), operation graph, event graph |
| $\sigma_t$ | true environment state (hidden in part) |
| $o, \mathcal{C}$ | an operation contract (1); the operation catalog |
| $\pi_C, \pi_D, \pi_A$ | graph, decision and action functions |
| $\theta_C, \theta_R$ | cortex's and reflex's parameters (adapters on a shared or separate base) |
| $\mathcal{A}(n), \gamma_{n,c}$ | admissible labels at decision node $n$; their guards |
| $r \in \{C, R\}$; $i$ | Work Model; slice (task family × function) |
| $M_{r,i}, M^*_{r,i}, d_{r,i}, w_{r,i}$ | measured metric, target, deficit, weight |
| $q_\phi$ | the task generator |
| $V$ | verifier: a program from (task, answer, executed state) to accept/reject and a reason |
| $D_k$ | the training mixture at round $k$ |

## 5. Evaluation-guided data synthesis

### 5.1 Metrics, deficits and hard constraints

For Work Model $r$ and slice $i$, the metric $M_{r,i}(\theta; \mathcal{V}_{r,i}) \in [0,1]$ is measured on a
development set $\mathcal{V}_{r,i}$, oriented so that larger is better. A rate (success, admissibility,
postconditions met) is used as is; a cost or a latency $z$ with a budget $z^{\max}$ is transformed as
$1 - \min(1, z / z^{\max})$ and reported in its own units too. The one-sided deficit is

$$
d_{r,i} = \max\big(0,\; M^*_{r,i} - M_{r,i}\big), \tag{7}
$$

so exceeding a target is not penalized and buys nothing elsewhere. The illustrative score is

$$
S(\theta) = 1 - \frac{\sum_{r,i} w_{r,i}\, d_{r,i}}{\sum_{r,i} w_{r,i}}, \qquad w_{r,i} > 0. \tag{8}
$$

$S = 1$ exactly when every target is met. Hard constraints $H$ (no write without permission, no unrequested side
effect, no action outside a robot's limits) are not part of $S$; they are a lexicographic precondition:

$$
\theta \text{ is eligible} \iff \widehat{\Pr}\big[\exists t: \mathrm{viol}_H\big] \le \varepsilon_H, \tag{9}
$$

with $\varepsilon_H = 0$ for safety-critical constraints, and only eligible checkpoints are compared on $S$ or on
success. $S$ depends on the weights and targets; it summarizes the operator's priorities and says nothing about
general intelligence. Measurement noise matters: with $n_{r,i}$ cases and $k_{r,i}$ passes, we carry the Wilson
interval $[L_{r,i}, U_{r,i}]$ of the rate, and a slice with too few cases is *unclear*, not weak.

### 5.2 The generator, sample verification and model-level measurement

At round $k$ a generator $q_\phi(d \mid r, i, \text{difficulty}, \text{motif}, \text{failure mode},
\text{domain})$ produces a task **and** its right result $d = (\text{prompt}, \text{context}, \text{reference},
V)$: a family samples a state and a goal, a reference solver computes a plan, decisions and action inputs, and the
task is kept only if the reference solver's result is accepted by the task's verifier in the sandbox. A task may be
hard for the current policy; it must be solvable and verified. Candidate answers from a teacher model are executed
and kept only when the verifier accepts them; rejected ones become the losing side of preference pairs.

We keep two levels apart. **Sample-level acceptance** $a(d) \in \{0, 1\}$ is a conjunction of filters — schema,
solvability, leakage against held-out data, near-duplicates, policy, and the verifier's verdict on the executed
answer. **Model-level improvement** is $\Delta M_{r,i}$ measured on held-out data after training. A sample that
passes every filter may still not help the model; only the second level decides allocation.

**The labelling discipline.** Every label used for training comes from code (a verifier or a reference solver),
from a person, or from reference data a person vouches for; never from a model's opinion of an answer. This
excludes training on an LLM judge's scores (Self-Rewarding Language Models [2] is the contrast case) and on a
simulated user's verdicts. The brief asks for rubric-based LLM judges for subjective qualities; in the system as it
stands they may *measure* but not *train*. Whether a calibrated judge may act as a removal-only filter in a research
branch is an open decision for the owner (§9, plan §5.3); RQ4 tests whether it matters.

### 5.3 The training mixture

$$
D_k = \alpha_k\, D^{\text{anchor}} \;\cup\; \beta_k\, D^{\text{syn}}_k \;\cup\; \gamma_k\, D^{\text{replay}}_{<k},
\qquad \alpha_k + \beta_k + \gamma_k = 1, \quad \alpha_k \ge \alpha_{\min}, \tag{10}
$$

where $D^{\text{anchor}}$ is people's and reference data, $D^{\text{syn}}_k$ the verified synthetic data of round $k$
and $D^{\text{replay}}_{<k}$ verified data of earlier rounds; the weights are proportions of examples. Syntropy
enforces $\alpha_{\min} = 0.2$ today. That number is a guard, not a finding: the evidence that keeping real data
prevents collapse [13] is about accumulating it, not about a minimum share, so RQ5 varies the mixture.

### 5.4 The bilevel objective

Write $\theta^*(\phi)$ for the parameters obtained by training on the data the generator $\phi$ produces. The data
generation problem is

$$
\theta^*(\phi) = \arg\min_\theta\; \mathcal{L}_{\text{train}}\big(\theta;\, D(\phi)\big), \tag{11}
$$

$$
\phi^* = \arg\min_\phi\; \sum_{r,i} w_{r,i}\, \max\!\big(0,\; M^*_{r,i} - M_{r,i}(\theta^*(\phi); \mathcal{V})\big)^2
\;+\; \lambda\, C_{\text{gen+train}}(\phi) \;+\; \rho\, R_{\text{reg}}(\phi), \tag{12}
$$

subject to the hard constraints (9), quality filters, privacy and a resource budget. The square weights large gaps
more than small ones; $C$ is the compute spent generating, verifying and training; $R_{\text{reg}}$ is regression on
slices that were met before. We do not solve (11)–(12). The inner problem is a full fine-tuning run and $M$ is
measured by noisy evaluation, so we never differentiate through training. The allocators below are greedy,
noisy approximations with no optimality guarantee; the experiments test whether they are useful, not whether they
are optimal.

### 5.5 Allocators

Let $B$ be the round's example budget and $I$ the slices. Every allocator returns integer counts $n_i$ with
$\sum_i n_i = B$, rounded by the largest remainder so that the same inputs give the same plan.

**Gap-proportional (implemented in `syntropy.needs.plan`).** With target $M^*_i$, observed rate $\hat{M}_i$, Wilson
lower bound $L_i$, case count $N_i$, minimum cases $N_{\min}$ and an exploring share $\epsilon$:

$$
u_i =
\begin{cases}
0 & L_i \ge M^*_i \quad (\textit{met}),\\
\epsilon\,(M^*_i - L_i) & \hat{M}_i \ge M^*_i > L_i \quad (\textit{near}),\\
M^*_i - \hat{M}_i & \hat{M}_i < M^*_i,\; N_i \ge N_{\min} \quad (\textit{weak}),\\
\epsilon\, \max\!\big(M^*_i - \hat{M}_i,\; M^*_i / 2\big) & N_i < N_{\min} \quad (\textit{unclear}),
\end{cases}
\qquad n_i = \mathrm{LR}\Big(B\, \frac{u_i}{\sum_j u_j}\Big). \tag{13}
$$

Its assumption — more examples where the gap is largest — is a hypothesis: the weakest slice may be the one where
examples help least (it may need a different base, a rule or a tool).

**Marginal gain per cost (proposed).** For each candidate slice, estimate the gain of $b$ more examples by a probe:
copy the current adapter, train on $b$ examples of slice $i$ only, measure the change of $S$ on the development set
across *all* slices (so transfer and interference count), and divide by the probe's cost:

$$
\hat{g}_i = \frac{\widehat{\Delta S}_i(b)}{\hat{c}_i(b)}, \qquad
\mathrm{UCB}_i = \hat{g}_i + \beta\, \hat{s}_i \sqrt{\frac{\ln k}{m_i}}, \tag{14}
$$

with $\hat{s}_i$ the standard error of the gain estimate (from paired evaluation on the same development tasks),
$m_i$ the number of probes of slice $i$ so far and $k$ the round. The round's budget is spent in batches of $b$ on
the slice with the highest UCB, re-estimating after each batch so diminishing returns show; slices whose gain
interval lies below zero are frozen for the round. The compute-normalized improvement of round $j$ is

$$
U_j = \frac{\Delta S_j}{\mathrm{cost}_j}, \tag{15}
$$

and every comparison between allocators is made at equal total compute, probes charged to the allocator that ran
them. A cheaper estimate of $\hat{g}_i$ — the alignment of a slice's training gradient with the development loss's
gradient — is a variant to try only if probes prove their worth.

### 5.6 The loop

```
Algorithm 1  Evaluation-guided data synthesis (one Work Model shown; the loop runs per Work Model)
input  : base θ0; targets M*, weights w; families F (generators with reference solvers and verifiers);
         anchor data A (people's, reference); dev set V (disjoint from training and test);
         locked test T (sealed hash, never read inside the loop); budgets B per round, R rounds; allocator ALLOC
output : checkpoints θ1..θR with their dev measurements; one final measurement on T per pre-registered comparison

 1  θ ← θ0;  replay ← ∅
 2  for k = 1..R:
 3      m ← MEASURE(θ, V)                                   # per slice: passes, cases, Wilson interval
 4      if every slice is met: break
 5      n ← ALLOC(m, M*, w, B)                              # (13) or (14); integer counts per slice
 6      S_k ← ∅
 7      for each slice i with n_i > 0:
 8          while |S_k ∩ i| < n_i and draws < cap_i:
 9              d ← DRAW(F_i, seed)                         # task + reference result, solvable by construction
10              if not ACCEPT_FILTERS(d, V, T): continue    # schema, leakage, near-duplicates, policy
11              ys ← [REFERENCE(d)] + TEACHER(d, samples)   # optional teacher candidates
12              for y in ys: run y in the sandbox; label by VERIFY(d, y, executed state)
13              S_k ← S_k ∪ {verified examples, preference pairs from accepted vs rejected}
14      D ← MIX(A, S_k, replay, α_min)                       # (10)
15      θ ← TRAIN(θ, D)                                      # SFT; then DPO/KTO/GRPO with the verifier as reward
16      replay ← replay ∪ S_k
17      log(k, m, n, |S_k|, filters' counts, cost)
18  return θ and the logs; the locked test T is run once, outside this loop
```

```mermaid
flowchart TB
    targets["targets M*, weights w, hard constraints H"] --> measure
    dev[(dev set V)] --> measure["measure θ on V (per slice, Wilson interval)"]
    measure --> alloc["allocate budget B: gap (13) or gain per cost (14)"]
    alloc --> gen["draw tasks per slice; reference solver"]
    gen --> filt["sample filters: schema, leakage vs V and T, near-duplicates, policy"]
    filt --> exec["execute candidates in the sandbox"]
    exec --> ver{"verifier on executed state"}
    ver -->|accepted| syn[(verified synthetic data)]
    ver -->|rejected| pairs[(losing sides of pairs)]
    anchors[(people's and reference data, ≥ α_min)] --> mix
    syn --> mix["mixture D_k (10)"]
    pairs --> mix
    replay[(replay)] --> mix
    mix --> train["train: SFT, then DPO / KTO / GRPO"]
    train --> measure
    train -.once per pre-registered comparison.-> test[(locked test T: sealed hash)]
```

*Figure 2. The outer loop. Sample-level verification (the verifier) and model-level measurement (the dev set) are
separate; the locked test is outside the loop and opened only for the pre-registered comparisons.*

### 5.7 Cost

A round costs

$$
C_k = \underbrace{|\mathcal{V}|\, c_{\text{inf}}}_{\text{measure}} + \sum_i n_i\,\big(c_{\text{gen}} +
s\,c_{\text{teach}} + (s{+}1)\,c_{\text{ver}}\big) + c_{\text{train}}(|D_k|) +
\underbrace{|I_{\text{probe}}|\,\big(c_{\text{train}}(b) + |\mathcal{V}|\,c_{\text{inf}}\big)}_{\text{gain allocator
only}}, \tag{16}
$$

with $s$ teacher samples per task. Measuring is linear in the development set; generation and verification are
linear in the budget; the gain allocator multiplies training and measurement by the number of probed slices, which
is why it must win at equal compute to be worth having.

### 5.8 What "syntropic" means here

We use *Syntropic Learning* as the project's name and define it operationally: a round is *syntropic* if it raises
$S$ on the development set, keeps every hard constraint, and causes no regression on the anchors and on slices
already met, and the locked test later confirms the gain. Nothing more is meant. $S$ is not negentropy, not a free
energy, not an information gain and not a description length; a policy whose output entropy falls has not thereby
learned anything, and a closed loop without external anchors cannot add information about the environment. The
information-theoretic ideas below are related and could be measured separately — information gain about the
environment's dynamics [9], compression progress [12], the description length of reusable operation subgraphs
[11], relevance under a bottleneck [10] — but they are not part of $S$, and the brief's optional extensions using
them would be kept only if they improve a measured result. The word "syntropy" has a history outside mainstream
physics (Fantappiè, Szent-Györgyi, Fuller); we borrow nothing from it. The cognitome hypothesis of Anokhin [15],
which views the brain as a hypernetwork of cognitive groups, is an inspiration for keeping several graphs and
their relations explicit; we do not equate a digital graph with cognition and claim nothing about consciousness.

## 6. Environment adapters and per-function data recipes

### 6.1 An enterprise sandbox

A shop with customers, orders, items, payments, tickets, addresses and policies, held as typed records; an operation
catalog with contracts (1); a transition function that is deterministic given the action and a seeded noise draw
(timeouts, conflicts, partial writes needing compensation); and a minimal executor of Neuronium's plan IR that
admits by (2), accepts by (3) and records the event graph. Five task families — refunds, cancel-or-modify,
address-change with verification, ticket triage, invoice dispute — each with a goal template, a state sampler, a
procedural reference solver that yields one or several valid plans with their decisions and action inputs, a
verifier on the final state, and hard counterexamples at decision boundaries (day 30 and day 31; a fee at a cent's
rounding), with invalid arguments, missing records, missing permissions, ambiguous requests, timeouts mid-plan and
partial writes. The full specification, including the splits and the acceptance tests for the sandbox itself, is in
the implementation plan ([plan.md](plan.md), §3 and §8).

### 6.2 A head-only robot in simulation

Reachy Mini [86] has no arms. Its nine actuated joints are a head on a Stewart platform with six degrees of freedom,
a body rotation and two antennas; it has a wide camera, four microphones and a speaker. Its SDK talks to a daemon
that can run a MuJoCo simulation. The adapter exposes typed operations — `observe`, `detect(label)`,
`orient(yaw, pitch)` within the datasheet's software limits (head pitch and roll ±40°, head yaw ±180°, body yaw
±160°, at most 65° between head and body yaw), `antenna(signal)`, `say(text)`, `report(answer)` — and nothing that
manipulates or moves the base. Tasks: locate a known object and report its side; look at the object matching a
description; scan until found within a time budget, else ask for help. The verifier reads object poses from the
simulator's ground truth, which the student never sees, and checks the report, the final gaze within a tolerance,
that no command left the limits and that the task ended in time. The adapter refuses out-of-limit requests before
they reach the daemon, whose controller keeps its own limits; generative models never command joints directly. No
trial on hardware is part of this paper.

```mermaid
flowchart LR
    subgraph schema [One operation schema]
        op["operation: id, version, typed I/O,<br/>pre, post, permissions, effects,<br/>cost, failures, retry, compensation"]
    end
    subgraph ent [Enterprise adapter]
        e1["refund.issue(order, amount, reason)"]
        e2["pre: delivered, ≤ 30 days<br/>effects: payments, orders"]
        e3["verifier: final DB state;<br/>nothing else changed"]
    end
    subgraph rob [Head-only robot adapter, simulation]
        r1["orient(yaw, pitch)"]
        r2["pre: within limits<br/>effects: head pose only"]
        r3["verifier: gaze on target;<br/>no out-of-limit command; in time"]
    end
    op --> e1 --> e2 --> e3
    op --> r1 --> r2 --> r3
    cortex["cortex: builds P"] --> op
    reflex["reflex: decides at nodes, fills x"] --> op
```

*Figure 3. The same typed operation schema in two domains. What carries over is the representation and the
runtime; whether learned weights carry over is RQ3, and is expected to be weak.*

**Table 4.** The three functions in the two domains (two Work Models).

| Layer | Enterprise | Head-only robot (simulation) |
|---|---|---|
| Goal | resolve a customer's refund request | locate a known object and report where it is |
| Graph function (cortex) | read order → check policy → decide → act → reply | observe → detect → orient → observe again → report |
| Decision function (reflex) | allow or hold; full or less the fee; ask or escalate | which viewpoint next; retry detection; ask for help |
| Action function (reflex) | a valid refund call with the right amount | a bounded `orient` request; a sensor read |
| Runtime | scoped APIs; admit (2), accept (3) | the vendor's SDK to the simulated daemon; limits enforced by the adapter and the controller |
| Verifier | final state, no unrequested writes, policy | ground-truth pose, limits, time |

### 6.3 Data recipes per function

**Graph (cortex).** Input: goal, observable state, operation catalog. Output: a plan in Neuronium's plan format, or
an edit of the current plan after a failure. Right result: any plan the sandbox executes to an accepted final state
within budget; reference plans come from the solver, several per task where several are valid. Checks: validation
(types, dependencies, catalog), executability, terminal success, cost, robustness to injected failures; edge overlap
with a reference plan is reported only as a secondary measure, since different valid graphs reach the same goal.
Training: SFT on accepted plans (with a teacher's reasoning kept only when its plan executed successfully — the
trace itself is not verified, only its outcome), then GRPO with the verifier's outcome as reward and a cost penalty.
Cortex may be constrained to the plan grammar at decoding time.

**Decision (reflex).** Input: the local state, the admissible labels $\mathcal{A}(n)$, the trace so far. Output: one
label, then one line why. Right result: the set $C^*(n)$ of labels the solver accepts; several may be right.
Because the sandbox replays exactly from a seed, every label can be rolled out, so the **regret** of a choice is
measurable: the downstream success of the best label minus that of the chosen one. Checks: admissibility, accuracy
against $C^*$, regret, false and missed escalations, and calibration when label probabilities are read. Training:
SFT, then KTO from good and bad decisions. Baselines that need no language model: the rule where one exists, a small
classifier on extracted features, and constrained decoding to $\mathcal{A}(n)$.

**Action (reflex).** Input: the operation's contract, the observable state and the bound inputs. Output: the call's
typed inputs, a verifiable artifact, or a refusal when the precondition cannot hold. Checks: schema, admissibility
(2), acceptance (3) including the frame condition, idempotency (a repeated call changes nothing more), latency.
Training: SFT, DPO with counterexamples as the losing side, and GRPO with the verifier as reward.

### 6.4 Credit assignment

A failed run can be the plan's, a decision's, an action's or the runtime's fault, and allocating data per function
needs the right one. In the sandbox, a failed run is replayed from its seed with each function in turn replaced by
the reference solver — the plan, each decision, each action — and the failure is attributed to the smallest set of
replacements that turns it into a success; decisions also carry their regret. On real runs, where no replay exists,
the attribution of a sample of failures is compared with people's labels before any per-function allocation is
trusted. Syntropy today charges a whole run's verdict to reflex by default (`needs.from_journal`); that is the
crude baseline the attribution must beat.

## 7. Experimental protocol

The protocol is pre-registered in the implementation plan ([plan.md](plan.md), §1, §6, §9, §10); we summarize it.

**Hypotheses.** H1–H5 answer RQ1–RQ5 (§1). Each names one primary comparison; everything else is exploratory and
labelled so.

**Arms.** *Allocation (H1):* none; uniform; random; gap-proportional once from the base (`gap-static`, which is
SwS's rule [19] applied per slice); gap-proportional every round (`gap`, implemented); marginal gain per cost
(`gain`, proposed); a learning-gain bandit over slices in the manner of SEC [25]; student-uncertainty selection [20];
rejection sampling from a teacher on uniformly drawn tasks (STaR-style [1]). *Decomposition (H2):* one model; two
(cortex, reflex); three (a separate decision adapter); decisions by rules where they exist; decisions by a small
classifier; and oracle substitutions of each function. *Feedback (H4):* no filter; verifier filter; judge filter;
both — the judge arms only if the owner permits them (§9). *Mixture (H5):* anchor-only; synthetic-only; fixed 20%
anchor; accumulate; replace. *System baselines:* ReAct-style single model [37]; a static workflow; planner and
executor in the manner of LLMCompiler [6] or Neuronium's plan mode; workflow search in the manner of AFlow [7]
where its code fits the operations. *Cheap baselines every trained arm must beat:* a few-shot prompt built from
the same verified examples; constrained decoding to the labels and the tool schema (so a gain in output format is
not counted as a gain in policy); the rule itself; a larger untrained model at equal inference cost.

**Equalization.** Same base, same tools and information, same total adapter parameters where the architecture
allows, same number of training examples and the same total training compute per comparison (probes charged to the
allocator that runs them), same inference budget at test time. Differences are written in each run's
configuration.

**Metrics.** *Primary:* end-to-end success on the locked test as defined by (6) — the verifier accepts the final
state and no hard constraint was violated — and compute-normalized improvement (15). *Graph:* valid and executable
plans, terminal success, plan length and cost, re-planning success, generalization to unseen compositions.
*Decision:* admissibility, accuracy, regret, escalation errors, calibration. *Action:* schema validity,
postconditions and frame met, correctness, latency p50 and p95, side effects. *End to end:* failed and recovered
runs, operations, tokens, latency, cost, robustness to injected tool errors; business and robot outcomes reported
separately. *Data:* diversity, duplication, acceptance yield per filter, gain per batch, regression on a
general-capability set scored by code.

**Splits.** By task family, graph motif, environment seed, tool schema and provenance. Train families; a
development set of fresh seeds for the loop's feedback; a locked test — unseen motif combinations, two held-back
families, the robot tasks — generated once, hashed, the hash committed before the first training run, and never
shown to the generator, any judge prompt or the hyperparameter search. Part of the locked test is written by a
person from the policy text alone, without the generator, so that the test does not share its author with the
training data. Exact and near-duplicate prompts across splits fail a run.

**Statistics.** At least three training seeds per arm. Every arm answers the same test tasks, so comparisons are
paired: McNemar's exact test per seed and a paired bootstrap over tasks clustered by family, with 95% intervals,
reported per seed and pooled. With 20% discordant pairs, a 10-point difference needs about 155 paired tasks and a
5-point difference about 626 at α = 0.05 and power 0.8 (plan §9), so the locked test holds about 250 tasks per part
and a smaller effect is reported as inconclusive, not absent. Every pre-registered outcome is reported, negative
ones included. Any GRPO result is repeated on a second model family before it is claimed [85].

**Reproducibility.** Each run is one configuration file whose hash is the run's id; the data, library versions,
seeds and git commit are recorded; datasets are byte-identical for the same configuration; Syntropy's recipes and
training reports (`syntropy.recipe/1`, `train.json`) record the rest.

## 8. Results

**Pending. No experiment of this paper has run.** The tables below are templates; they will be filled only from
the logs of the runs they name. The one run that exists, a pipeline check, is described in Appendix B and supports
none of the hypotheses.

**Table 5.** H1, allocation, at equal examples and compute (locked test; mean over seeds, 95% interval).

| Arm | Examples | Compute (GPU-h) | Success | Δ vs uniform | Seeds agreeing | p (McNemar, pooled) |
|---|---|---|---|---|---|---|
| none | — | — | pending | pending | — | — |
| few-shot | — | — | pending | pending | — | pending |
| constrained decoding | — | — | pending | pending | — | pending |
| uniform | pending | pending | pending | 0 | — | — |
| random | pending | pending | pending | pending | pending | pending |
| gap-static | pending | pending | pending | pending | pending | pending |
| gap | pending | pending | pending | pending | pending | pending |
| gain | pending | pending | pending | pending | pending | pending |
| bandit (SEC-style) | pending | pending | pending | pending | pending | pending |
| uncertainty | pending | pending | pending | pending | pending | pending |
| teacher rejection sampling | pending | pending | pending | pending | pending | pending |

**Table 6.** H2, decomposition (decision slices and end to end).

| Architecture | Decision accuracy | Regret | Escalation errors | Action correctness | End-to-end success | Latency p95 | Cost |
|---|---|---|---|---|---|---|---|
| one model | pending | pending | pending | pending | pending | pending | pending |
| two (cortex, reflex) | pending | pending | pending | pending | pending | pending | pending |
| three (separate decision adapter) | pending | pending | pending | pending | pending | pending | pending |
| rules where they exist | pending | pending | pending | pending | pending | pending | pending |
| classifier for decisions | pending | pending | pending | pending | pending | pending | pending |

**Table 7.** H3, transfer.

| Test part | Representation only (untrained) | Trained weights | Δ |
|---|---|---|---|
| unseen motif combinations | pending | pending | pending |
| held-back families | pending | pending | pending |
| robot tasks (zero-shot) | pending | pending | pending |

**Table 8.** H4, feedback (runs only if the owner permits a judge arm).

| Filter | Yield | Locked-test success | Robustness to injected errors | Side-effect violations |
|---|---|---|---|---|
| none | pending | pending | pending | pending |
| verifier | pending | pending | pending | pending |
| judge | pending | pending | pending | pending |
| verifier then judge | pending | pending | pending | pending |

**Table 9.** H5, mixtures, over rounds.

| Mixture | Locked-test success | General-capability set | Rare failure classes covered | Round of peak |
|---|---|---|---|---|
| anchor-only | pending | pending | pending | pending |
| synthetic-only | pending | pending | pending | pending |
| fixed 20% anchor | pending | pending | pending | pending |
| accumulate | pending | pending | pending | pending |
| replace | pending | pending | pending | pending |

**Figure 4 (planned).** For each allocator, the development score $S$ against cumulative training compute, one line
per seed with the mean and its interval, and the locked-test success of the final checkpoint as a separate marker
per arm. The figure will be drawn only from run logs; no simulated curve will be shown.

## 9. Discussion

**Judges and verifiers can both be gamed.** Judges show position, length and self-preference biases and can be
fooled by a constant or a single token [76–80]; optimizing a learned reward too hard lowers the true one [81].
Verifiers are specifications and have holes: public benchmark verifiers accepted duplicate writes and unrequested
fields [52], and GRPO finds such holes faster than people do. Hence the frame condition (3), mutation testing of every
verifier, and measurement on people's data. The owner describes the loop as "a judge evaluates what lands"; under
the family's rule 5 the judge is code and people, and a model judge may measure but not train. Whether a calibrated
judge may *remove* samples in a research branch is the owner's decision; until then RQ4 compares verifier filtering
with no filtering only.

**Correlated errors.** The generator, the reference solver and the verifier of a family are usually written by the
same person from the same reading of the policy; a misreading appears in all three and no measurement inside the
loop can see it. The independently written part of the test and people's data are the only defence. Teacher and
student from one model family share blind spots too.

**The test can be in-distribution by construction.** The pipeline check found held-out tasks that had also been drawn
for training (Appendix B); the fix removes exact prompt matches, not the shared generator. Claims about business
work need people's held-out examples.

**Diversity and collapse.** Rounds of synthetic data narrow the distribution [35]; verification [36] and
accumulated anchors [13] counter it, and some loops still degrade over rounds [23]. We report diversity and
duplication per round and keep the best checkpoint by development score, confirmed once on the locked test.

**Simulation to reality.** The robot domain is simulation only, perception will dominate its errors, and the
domains share little beyond the graph syntax. A positive result there shows that the representation and the runtime
carry over; it would not show that weights do, and nothing here licenses a hardware trial.

**Security and privacy.** People's data enter only with written permission, sanitized, with consent, retention and
deletion recorded per record; secrets and customers' production data never enter training. The decision journal is
an attack surface (a poisoned verdict trains the model), which is why Neuronium's gate recomputes the origins of
the entries a manifest names and why the critic's calls never become training data. Synthetic tasks can carry
injected instructions; the sandbox's tools are mocks.

**Cost.** Probes for the gain allocator multiply training and measurement (16); a teacher multiplies generation. On
a pre-Ampere GPU, training runs in fp16 and serving in GGUF; FP8 serving and bf16 training need newer hardware.

**Ethics and oversight.** Business decisions learned by reflex stay under the runtime's guards and Neuronium's
gate; nothing trained here is deployed without a person's word; exploration happens only in the sandbox.

## 10. Conclusion

We proposed to make target metrics the input of post-training: measure where two Work Models fall short, synthesize
verified tasks there, train, and measure again on data the loop never saw. Every component has prior art, and the
loop itself exists in several forms; what may be new is narrow — allocating a synthesis budget across graph,
decision and action functions by measured gain per unit of compute, with labels only from code, people and
reference data — and it may well not beat simpler allocation. The protocol is written so that it can fail clearly.
The first step is the lean experiment of the plan (§10 there): two families, a small base, three seeds, and the
stop rule that drops the allocation claim if gap-proportional allocation does not beat uniform allocation on the
locked test.

**Limitations.** No results. The formal model describes the system; it is not used as a training objective. The
bilevel problem is not solved. The sandbox's families are toys written by the authors, and its policies are rules,
which favours rule baselines. One model family so far. No people's data yet. Robot simulation only.

**Artifact availability.** The loop's implemented parts are in the repository (`syntropy/`, `neuronium/`); the
pipeline check's inputs, outputs, logs and scripts are in `research/syntropic-learning/smoke-2026-12-16/`; the
sandbox, the allocators and the analysis scripts of §7 do not exist yet.

## References

Every entry was checked on its primary page (arXiv abstract or API record, proceedings page, DOI record, or the
vendor's documentation) on 2026-12-16, except where marked: "S2" = venue from the Semantic Scholar record only;
"partly" = some fields from a secondary listing; † = taken from the repository's earlier documentation, not
re-checked in this pass.

1. E. Zelikman, Y. Wu, J. Mu, N. D. Goodman. *STaR: Bootstrapping Reasoning With Reasoning.* NeurIPS 2022. arXiv:2203.14465.
2. W. Yuan, R. Y. Pang, K. Cho, X. Li, S. Sukhbaatar, J. Xu, J. Weston. *Self-Rewarding Language Models.* ICML 2024, PMLR 235:57905–57923. arXiv:2401.10020.
3. G. Ben Melech Stan, E. Aflalo, A. Madasu, V. Lal, P. Howard. *Learning from Reasoning Failures via Synthetic Data Generation.* AAAI 2026, 40(30):25608–25616. doi:10.1609/aaai.v40i30.39757. arXiv:2504.14523. (Multimodal models.)
4. I. Kulikov, C. Whitehouse, T. Wu, et al. *Autodata: An agentic data scientist to create high quality synthetic data.* arXiv:2606.25996, 2026 (preprint).
5. T. Wang, J.-Y. Zhu, A. Torralba, A. A. Efros. *Dataset Distillation.* arXiv:1811.10959, 2018 (preprint).
6. S. Kim, S. Moon, R. Tabrizi, N. Lee, M. W. Mahoney, K. Keutzer, A. Gholami. *An LLM Compiler for Parallel Function Calling.* ICML 2024, PMLR 235:24370–24391. arXiv:2312.04511.
7. J. Zhang, J. Xiang, Z. Yu, et al. *AFlow: Automating Agentic Workflow Generation.* ICLR 2025 (oral). arXiv:2410.10762.
8. R. S. Sutton, D. Precup, S. Singh. *Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning.* Artificial Intelligence 112(1–2):181–211, 1999. doi:10.1016/S0004-3702(99)00052-1.
9. R. Houthooft, X. Chen, Y. Duan, J. Schulman, F. De Turck, P. Abbeel. *VIME: Variational Information Maximizing Exploration.* NIPS 2016. arXiv:1605.09674.
10. N. Tishby, F. C. Pereira, W. Bialek. *The information bottleneck method.* arXiv:physics/0004057, 2000; Proc. 37th Allerton Conference, 1999, pp. 368–377 (venue and pages: partly).
11. P. Grünwald. *A tutorial introduction to the minimum description length principle.* arXiv:math/0406077, 2004; chapters 1–2 of *Advances in Minimum Description Length*, MIT Press, 2005.
12. J. Schmidhuber. *Driven by Compression Progress: A Simple Principle Explains Essential Aspects of Subjective Beauty, Novelty, Surprise, Interestingness, Attention, Curiosity, Creativity, Art, Science, Music, Jokes.* Dagstuhl Seminar Proceedings 09291, 2009. doi:10.4230/DagSemProc.09291.14.
13. M. Gerstgrasser, R. Schaeffer, A. Dey, et al. *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data.* COLM 2024. arXiv:2404.01413.
14. L. Zheng, W.-L. Chiang, Y. Sheng, et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.05685.
15. K. V. Anokhin. *The Cognitome: Seeking the Fundamental Neuroscience of a Theory of Consciousness.* Neuroscience and Behavioral Physiology 51(7):915–937, 2021. doi:10.1007/s11055-021-01149-4. Russian original: Журнал высшей нервной деятельности им. И. П. Павлова 71(1):39–71, 2021, doi:10.31857/S0044467721010032.
16. Z. Khan, E. Stengel-Eskin, J. Cho, M. Bansal. *DataEnvGym: Data Generation Agents in Teacher Environments with Student Feedback.* ICLR 2025. arXiv:2410.06215.
17. N. Lee, T. Wattanawong, S. Kim, et al. *LLM2LLM: Boosting LLMs with Novel Iterative Data Enhancement.* ACL 2024. arXiv:2403.15042.
18. X. Li, Z. Yu, C. Xiong. *Montessori-Instruct: Generate Influential Training Data Tailored for Student Learning.* ICLR 2025. arXiv:2410.14208.
19. X. Liang, Z.-Z. Li, Y. Gong, et al. *SwS: Self-aware Weakness-driven Problem Synthesis in Reinforcement Learning for LLM Reasoning.* NeurIPS 2025. arXiv:2506.08989.
20. S. Kessler, M. Xia, D. Madrigal Diaz, et al. *Towards Active Synthetic Data Generation for Finetuning Language Models.* arXiv:2512.00884 (preprint).
21. G. Dong, J. Lu, J. Huang, et al. *Agent-World: Scaling Real-World Environment Synthesis for Evolving General Agent Intelligence.* arXiv:2604.18292, 2026 (preprint, work in progress).
22. A. Zhao, Y. Wu, Y. Yue, et al. *Absolute Zero: Reinforced Self-play Reasoning with Zero Data.* arXiv:2505.03335 (preprint).
23. C. Huang, W. Yu, X. Wang, et al. *R-Zero: Self-Evolving Reasoning LLM from Zero Data.* arXiv:2508.05004 (preprint).
24. Y. Zhou, S. Levine, J. Weston, X. Li, S. Sukhbaatar. *Self-Challenging Language Model Agents.* arXiv:2506.01716 (preprint).
25. X. Chen, J. Lu, M. Kim, et al. *Self-Evolving Curriculum for LLM Reasoning.* arXiv:2505.14970 (preprint; abstract read).
26. M. F. Chen, N. Roberts, K. Bhatia, et al. *Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models.* NeurIPS 2023. arXiv:2307.14430.
27. S. M. Xie, H. Pham, X. Dong, et al. *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining.* NeurIPS 2023. arXiv:2305.10429.
28. M. F. Chen, M. Y. Hu, N. Lourie, K. Cho, C. Ré. *Aioli: A Unified Optimization Framework for Language Model Data Mixing.* ICLR 2025. arXiv:2411.05735.
29. Y. Jiang, A. Zhou, Z. Feng, S. Malladi, J. Z. Kolter. *Adaptive Data Optimization: Dynamic Sample Selection with Scaling Laws.* arXiv:2410.11820 (preprint).
30. T. Matiisen, A. Oliver, T. Cohen, J. Schulman. *Teacher-Student Curriculum Learning.* IEEE Transactions on Neural Networks and Learning Systems 31(9):3732–3740, 2020. arXiv:1707.00183.
31. Z. Liu, T. Hoang, J. Zhang, et al. *APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets.* NeurIPS 2024 Datasets and Benchmarks. arXiv:2406.18518.
32. A. Prabhakar, Z. Liu, M. Zhu, et al. *APIGen-MT: Agentic Pipeline for Multi-Turn Data Generation via Simulated Agent-Human Interplay.* NeurIPS 2025 Datasets and Benchmarks. arXiv:2504.03601.
33. W. Liu, X. Huang, X. Zeng, et al. *ToolACE: Winning the Points of LLM Function Calling.* ICLR 2025. arXiv:2409.00920.
34. Y. Lyu, C. Wang, H. Zheng, et al. *AgenticQwen: Training Small Agentic Language Models with Dual Data Flywheels for Industrial-Scale Tool Use.* ACL 2026 Industry Track, pp. 535–551. arXiv:2604.21590.
35. I. Shumailov, Z. Shumaylov, Y. Zhao, N. Papernot, R. Anderson, Y. Gal. *AI models collapse when trained on recursively generated data.* Nature 631:755–759, 2024. doi:10.1038/s41586-024-07566-y.
36. Y. Feng, E. Dohmatob, P. Yang, F. Charton, J. Kempe. *Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification.* arXiv:2406.07515 (abstract read).
37. S. Yao, J. Zhao, D. Yu, et al. *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023. arXiv:2210.03629.
38. B. Xu, Z. Peng, B. Lei, et al. *ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models.* arXiv:2305.18323 (preprint).
39. Y. Wu, T. Yue, S. Zhang, et al. *StateFlow: Enhancing LLM Task-Solving through State-Driven Workflows.* COLM 2024. arXiv:2403.11322.
40. M. Zhuge, W. Wang, L. Kirsch, et al. *Language Agents as Optimizable Graphs.* ICML 2024. arXiv:2402.16823.
41. S. Hu, C. Lu, J. Clune. *Automated Design of Agentic Systems.* ICLR 2025. arXiv:2408.08435.
42. G. Zhang, L. Niu, J. Fang, et al. *Multi-agent Architecture Search via Agentic Supernet.* ICML 2025. arXiv:2502.04180.
43. M. Zhang, W. Liu, T. Shen, et al. *FlowSteer: Towards Agents Designing Agentic Workflows via Reinforced Progressive Canvas Editing.* NeurIPS 2026. arXiv:2602.01664.
44. O. Khattab, A. Singhvi, P. Maheshwari, et al. *DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines.* ICLR 2024. arXiv:2310.03714.
45. Y. Liu, X. Peng, J. Cao, et al. *ToolGate: Contract-Grounded and Verified Tool Execution for LLMs.* arXiv:2601.04688, 2026 (ACL 2026 per S2).
46. M. He, A. Desai, S. Malik, A. Gupta. *Soteria: Formally Verified Planning with Runtime Enforcement for Safe LLM Agents.* NeurIPS 2026 (oral). arXiv:2611.17880.
47. R. Wang, J. Huang, P. Wang, et al. *Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory.* NeurIPS 2026. arXiv:2606.06523.
48. S. Kang, T. Yu, S. J. Hwang. *PolicyGuide: From Guarding One Action to Guiding the Whole Workflow for Policy-Compliant LLM Agents.* NeurIPS 2026 Workshop. arXiv:2608.19861.
49. H. Wang, C. M. Poskitt, J. Sun. *AgentSpec: Customizable Runtime Enforcement for Safe and Reliable LLM Agents.* ICSE 2026, pp. 2938–2950. arXiv:2503.18666.
50. E. Debenedetti, I. Shumailov, T. Fan, et al. *Defeating Prompt Injections by Design.* arXiv:2503.18813 (SaTML 2026 per S2).
51. T. Shi, J. He, Z. Wang, et al. *Progent: Securing AI Agents with Privilege Control.* arXiv:2504.11703 (preprint).
52. R. Abrich. *Finding Side-Effect Loopholes in AppWorld and WorkArena Verifiers.* NeurIPS 2026 Workshop. OpenReview uR6EWsGE48.
53. S. Yao, N. Shinn, P. Razavi, K. Narasimhan. *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains.* ICLR 2025. arXiv:2406.12045.
54. V. Barres, H. Dong, S. Ray, X. Si, K. Narasimhan. *τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment.* ICML 2026. arXiv:2506.07982.
55. H. Trivedi, T. Khot, M. Hartmann, et al. *AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents.* ACL 2024. arXiv:2407.18901.
56. S. G. Patil, H. Mao, F. Yan, et al. *The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models.* ICML 2025. OpenReview 2GmDdhBdDk.
57. L. E. Erdogan, N. Lee, S. Kim, et al. *Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks.* ICML 2025. arXiv:2503.09572.
58. W. Shen, C. Li, H. Chen, et al. *Small LLMs Are Weak Tool Learners: A Multi-LLM Agent.* arXiv:2401.07324.
59. D. Yin, F. Brahman, A. Ravichander, et al. *Agent Lumos: Unified and Modular Training for Open-Source Language Agents.* ACL 2024. arXiv:2311.05657.
60. P. Li, S. Zhang, Y. Zhang, S. He, D. van Dijk, R. Ying. *MoRSE: Task-Oriented Multi-Agent System with Mixture of Role-Subtask Experts.* arXiv:2608.09251, 2026 (preprint).
61. Y. Zeng, Y. Wu, Y. Zhang, et al. *When Does Multi-Agent RL Improve LLM Workflows? Workflow, Scale, and Policy-Sharing Tradeoffs.* arXiv:2605.24202, 2026 (preprint; abstract read).
62. J. Peng, Y. Liu, R. Zhou, et al. *HiPER: Hierarchical Reinforcement Learning with Explicit Credit Assignment for Large Language Model Agents.* ICML 2026. arXiv:2602.16165.
63. A. Prasad, A. Koller, M. Hartmann, et al. *ADaPT: As-Needed Decomposition and Planning with Language Models.* NAACL 2024 (Findings). arXiv:2311.05772.
64. T. G. Dietterich. *Hierarchical Reinforcement Learning with the MAXQ Value Function Decomposition.* arXiv:cs/9905014, 1999 (journal version not checked).
65. J. Andreas, D. Klein, S. Levine. *Modular Multitask Reinforcement Learning with Policy Sketches.* ICML 2017. arXiv:1611.01796.
66. M. Ahn, A. Brohan, N. Brown, et al. *Do As I Can, Not As I Say: Grounding Language in Robotic Affordances.* Proc. 6th Conference on Robot Learning, PMLR 205:287–318. arXiv:2204.01691.
67. W. Huang, F. Xia, T. Xiao, et al. *Inner Monologue: Embodied Reasoning through Planning with Language Models.* Proc. 6th Conference on Robot Learning, PMLR 205:1769–1782. arXiv:2207.05608.
68. J. Liang, W. Huang, F. Xia, et al. *Code as Policies: Language Model Programs for Embodied Control.* ICRA 2023 (venue per S2). arXiv:2209.07753.
69. B. Liu, Y. Jiang, X. Zhang, et al. *LLM+P: Empowering Large Language Models with Optimal Planning Proficiency.* arXiv:2304.11477.
70. A. Z. Ren, A. Dixit, A. Bodrova, et al. *Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners.* CoRL 2023. arXiv:2307.01928.
71. M. Alshiekh, R. Bloem, R. Ehlers, et al. *Safe Reinforcement Learning via Shielding.* AAAI 2018 (venue per S2). arXiv:1708.08611.
72. Z. Ravichandran, A. Robey, V. Kumar, G. J. Pappas, H. Hassani. *Safety Guardrails for LLM-Enabled Robots.* IEEE Robotics and Automation Letters (per S2). arXiv:2503.07885.
73. C. Wang, S. Hasler, D. Tanneberg, et al. *LaMI: Large Language Models for Multi-Modal Human-Robot Interaction.* CHI 2024 Extended Abstracts (per S2). arXiv:2401.15174.
74. J. Hwang, S.-E. Hong, J. Seon, H. Kang. *How Does a Virtual Agent Decide Where to Look? Symbolic Cognitive Reasoning for Embodied Head Rotation.* SIGGRAPH Asia 2025. arXiv:2508.08930.
75. A. Z. Ren, J. Clark, A. Dixit, et al. *Explore until Confident: Efficient Exploration for Embodied Question Answering.* RSS 2024. arXiv:2403.15941.
76. P. Wang, L. Li, L. Chen, et al. *Large Language Models are not Fair Evaluators.* ACL 2024. arXiv:2305.17926.
77. A. Panickssery, S. R. Bowman, S. Feng. *LLM Evaluators Recognize and Favor Their Own Generations.* NeurIPS 2024. arXiv:2404.13076.
78. S. Tan, S. Zhuang, K. Montgomery, et al. *JudgeBench: A Benchmark for Evaluating LLM-based Judges.* ICLR 2025. arXiv:2410.12784.
79. X. Zheng, T. Pang, C. Du, et al. *Cheating Automatic LLM Benchmarks: Null Models Achieve High Win Rates.* ICLR 2025. arXiv:2410.07137.
80. Y. Zhao, H. Liu, D. Yu, et al. *One Token to Fool LLM-as-a-Judge.* arXiv:2507.08794 (preprint).
81. L. Gao, J. Schulman, J. Hilton. *Scaling Laws for Reward Model Overoptimization.* ICML 2023. arXiv:2210.10760.
82. H. Lee, S. Phatale, H. Mansoor, et al. *RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback.* ICML 2024, PMLR 235:26874–26901. arXiv:2309.00267.
83. N. Lambert, J. Morrison, V. Pyatkin, et al. *Tülu 3: Pushing Frontiers in Open Language Model Post-Training.* COLM 2025. arXiv:2411.15124.
84. Z. Shao, P. Wang, Q. Zhu, et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300, 2024.
85. R. Shao, S. S. Li, R. Xin, et al. *Spurious Rewards: Rethinking Training Signals in RLVR.* arXiv:2506.10947 (preprint).
86. Pollen Robotics and Hugging Face. *Reachy Mini documentation: hardware datasheet and simulation guide* (SDK `reachy-mini` 1.16.0). https://huggingface.co/docs/reachy_mini, read 2026-12-16.
87. E. J. Hu, Y. Shen, P. Wallis, et al. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685 (†).
88. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314 (†).
89. R. Rafailov, A. Sharma, E. Mitchell, et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* arXiv:2305.18290 (†).
90. K. Ethayarajh, W. Xu, N. Muennighoff, D. Jurafsky, D. Kiela. *KTO: Model Alignment as Prospect Theoretic Optimization.* arXiv:2402.01306 (†).

## Appendix A. The example schema

Every record — synthetic, reference or people's — carries: version, example id, domain, task family, difficulty
and motifs, Work Model and function (graph, decision or action), operation catalog version, a reference to the
initial state (hidden from the student), the observable context and goal, the candidate graph or the selected node
with its admissible choices and chosen label(s) or the action's inputs, expected and observed outcomes, a reference
to the run's event graph, the verifier's id, version, verdict and reason, per-record metrics, preference links,
the failure class for counterexamples, provenance (origin, generator version, teacher, seed), the split group,
consent for real traces, and the model version that produced a candidate. Hidden simulator truth lives only in the
verifier. The field-by-field table is in [plan.md](plan.md) §5.1. Syntropy's training files are exported from these
records, so its trainer is unchanged.

## Appendix B. The pipeline check (not a result)

On 2026-12-16 Syntropy's loop ran once end to end on Qwen3.5-0.8B on a CPU (four cores, no GPU), with the three toy
example families on one refund policy: the base measured, a plan made from the measurement, tasks drawn and
verified, data built, LoRA adapters trained, served (one merged and quantized to GGUF Q4_K_M and served by
llama.cpp), and measured again. The held-out tasks came from the same families with another seed and were decided
by the rule — synthetic, same generator, one seed, no baseline but the untrained base, no people's data. The record
with every input, output and log is `research/syntropic-learning/smoke-2026-12-16/`.

| Step | Base | After SFT (LoRA r16) |
|---|---|---|
| reflex decision (allow or hold), run under the role's former name *instinct* | 32 of 60 | 47 of 60 (19 wins, 4 losses, sign test p = 0.0026) |
| the same, merged, GGUF Q4_K_M | — | 50 of 60 (not paired with a base run) |
| reflex tool call | 1 of 30 | 27 of 30 |

The run's value was the eight faults it found and that were fixed: tool calls in the format the model actually
writes went unread by the verifier (GRPO's reward would have been zero), held-out tasks had been drawn for training,
a misspelt hyperparameter was ignored, the evaluation kept no per-example verdicts, the trainer was silent about
reasoning models trained without reasoning and about GRPO groups without signal, and the example rounded money as
floats do. The decision gain may be partly output format (§7, cheap baselines). It supports no hypothesis of this
paper.

## Appendix C. Where the brief and the code diverge, and how to resolve it

| # | The brief | The code today | Resolution |
|---|---|---|---|
| 1 | Three policies, Cortex, Instinct, Reflex, possibly three models | Two Work Models since the owner's decision of 2026-12-16: cortex; reflex for actions and decisions; checks stay with Neuronium's critic | Done in Syntropy. The paper keeps three *functions* and two *models*; a separate decision model is an ablation (H2) |
| 2 | A sample judge, including rubric-based LLM judges for subjective quality | Family rule 5: synthetic judgements never train; no judge verifier | Owner's decision: (a) verifiers only, (b) a removal-only, calibrated, logged judge in the research branch, or (c) not proposed: judge labels. Until then, H4 without a judge arm |
| 3 | Operation contracts with pre/postconditions, permissions, effects, costs, failure taxonomy, idempotency, compensation | Ops have ids, typed skill I/O, the tool permission policy, retries, error and fallback edges | In the sandbox first; later an optional `contract` on Neuronium's tool ops and skills, as an engine change with tests and docs |
| 4 | Allocation compared across proportional-to-gap, uniform, random, marginal gain | Proportional-to-gap only (`needs.plan`) | Allocators in the experiment branch; one moves into `syntropy.needs` only after it wins |
| 5 | "Harness" = the trusted runtime | In Neuronium, "harness" means a run's settings (and the self-harness tunes them); the runtime is the engine, the skills runtime and the permission policy | The paper says "runtime"; no rename in the code |
| 6 | Everything under the name Neuronium | Two frameworks: Neuronium (runtime) and Syntropy (learning) | The paper keeps both; the owner chooses the title |
| 7 | Robotics adapter for Reachy Mini | None | Proposed, simulation only, head only (§6.2) |
| 8 | Per-role metrics | Metrics per Work Model and slice; decisions and actions both under reflex | Slices carry the function (`refunds.decide`, `refunds.execute`), as the example families already do |
| 9 | Credit assignment by oracle substitution | Whole-run verdicts charged to reflex by default | Oracle replay in the sandbox (§6.4); checked against people's labels on real runs |
| 10 | A master brief and an "AI Core" architecture document | Not in the repository | The owner provides them, or the paper relies on the repository's documentation only, as now |
| 11 | No GPU path assumed | Recipe defaults assume bf16 training and FP8 serving | On pre-Ampere GPUs: fp16 (`"bf16": false`) and GGUF serving; documented in Syntropy's README |
| 12 | Permissioned real traces mixed in | None exist; the τ² test split is protected | Written permission, a sanitizer and a retention rule first |
