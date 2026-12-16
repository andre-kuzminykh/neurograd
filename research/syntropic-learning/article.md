# Syntropic Learning: Evaluation-Guided Synthesis of Verified Data for Models that Run Operation Graphs

*Preprint, version 1.1 (revised), 16 December 2026. Authors: to be given by the project owner. Type: a method paper with a
pre-registered experimental protocol. A Russian version of the same text: [article.ru.md](article.ru.md).*

> **Status of results.** None of the hypotheses of this paper has been tested. The only run so far is a check that
> the pipeline works, on a 0.8B-parameter model on a CPU (Section 7); it is evidence neither for nor against the
> hypotheses. Whatever this paper calls *proposed* is not implemented; whatever it calls *implemented* is in open
> code, and the paper says where.

## Abstract

Post-training of language models usually starts from a dataset and measures the model afterwards. We study the
reverse order: a vector of target metrics over the functions an agent performs is the *input* of a closed loop.
The loop measures where the agent falls short, synthesizes tasks in those slices — with the correct result computed
by code from the executed state of an environment — mixes them with people's and reference data, trains
specialised policies and measures them again on data the loop never saw. We formalise the setting with three
distinct graphs (a state graph, a typed executable operation graph, an event graph) and three policy functions —
build and repair the graph, decide at a node, act through a typed operation — served by two models: *cortex*
builds and repairs graphs, *reflex* acts and makes the decisions inside a graph. We show that the common rule of
allocating a synthesis budget in proportion to the gap is optimal if and only if all slices share one
learning-curve shape stretched in proportion to the gap, slices do not affect one another and examples cost the
same, and we propose allocation by measured marginal gain per unit of compute — a noisy estimate of the greedy
marginal rule, which is optimal for separable concave returns at equal batch cost. Every label comes from
code, from people or from reference data; a judge model may measure but not train. Five falsifiable hypotheses are
pre-registered with a power analysis. The steps of the loop without the new allocator are implemented in the open
Syntropy framework as separate commands; a pipeline check on real weights found seven defects, including held-out
tasks that coincided with synthesized training tasks and would have entered training without a new check. **The paper reports no experimental results.**

**Keywords:** synthetic data; post-training; language-model agents; operation graphs; verifiable rewards; data
allocation; curriculum; pre-registration.

## 1. Introduction

Business agents fail in small, specific ways: a refund issued one day past the window the policy allows; a fee
withheld on a damaged item; a branch taken on an ambiguous request where the customer should have been asked; a
plan that writes before it reads. Each such failure is a gap in one competency, and each competency is exercised by
one kind of step. A fixed training set spends its examples where they happened to be collected; a model trained on
it improves where data was plentiful, not where the work fails.

We study the reverse order. The operator states what *good* means as a vector of metrics with targets — per task
family and per kind of step, with hard constraints that no quality can buy back — and the system decides **what to
train on** and **which policy to improve**. It measures the current policies, finds the slices below target,
generates tasks there whose correct result is computed by code, verifies every candidate answer by executing it,
trains, and measures again on held-out data the generator never saw. The question is not whether such a loop can
be built — its parts exist (Section 2) — but whether allocating data by measured gaps, or by measured marginal
gain, beats simpler allocations at an equal budget, and under which conditions.

**Setting.** The work is done in Neurograd, a family of open frameworks. Neuronium is an agentic operating layer
(not an operating-system kernel): it turns a task into an executable plan — a graph of typed operations (model and
tool calls, deterministic code, sub-skills and sub-agents, people) with data, conditional, error and fallback edges
— runs it under a permission policy, records the realized graph, and improves textual skills behind a statistical
gate. Syntropy trains the models the graphs run on. There are two **Work Models**: **cortex** reasons (plans,
re-plans, repairs) and **reflex** executes, where a decision inside a graph counts as execution without an action,
that is, without a tool call. Checking the work is the job of Neuronium's critic, which no Work Model serves: a
model trained to do the work must not also grade it.

**Research questions.**

* **RQ1 (allocation).** At equal training examples and compute, does allocating synthetic data by measured gaps,
  re-measured each round, raise independent end-to-end task success over uniform and random allocation? Does
  allocation by marginal gain per unit of cost beat allocation by gap?
* **RQ2 (decomposition).** Does serving the decision function with the executor (two models) cost anything
  against a dedicated decision model (three), and do both beat one model for every function? Where a rule exists,
  does any learned policy beat it?
* **RQ3 (representation).** Does the typed operation graph carry over to unseen compositions of known operations,
  to held-back task families and to a second domain — and what carries over: the representation, the learned
  weights, or behaviour without training?
* **RQ4 (feedback).** Does filtering by verifiers that execute the result improve models over training on
  unverified teacher answers, and does an LLM judge that removes samples after the verifier add anything?
* **RQ5 (mixture).** Does keeping anchored data in the mix preserve capability and rare-failure coverage better
  than replacing it with synthetic data round after round?

**Contributions.**

1. A formal model that keeps the state graph, the plan graph and the event graph apart and factors an agent's
   behaviour into graph, decision and action functions served by two models; the factorization is what makes it
   possible to attribute a failure to a function (Section 3).
2. An analysis of rules for allocating a synthesis budget. Statement 2 gives a necessary and sufficient
   condition for the gap-proportional rule to be optimal; Statement 3 justifies the form of a rule by marginal gain per unit of compute;
   the two rules are compared at equal compute, with the cost of probes charged (Section 4.5).
3. A labelling discipline without a judge model: every training label comes from code, a person or reference data,
   and a model is admitted to work only on people's held-out examples; the discipline is stated as a design choice and tested by ablation
   (Section 4.2, hypothesis H4).
4. A typed-operation sandbox with declared side effects and mutation-tested verifiers, for an enterprise domain and
   for a simulated robot without manipulators (Section 5).
5. A pre-registered protocol with falsification criteria, cheap baselines and a power analysis (Section 6).
6. An open implementation of the loop's steps with gap-proportional allocation, and the record of a pipeline check
   on real weights (Sections 5.1 and 7).

Items 4 and 5, the gain allocator of item 2 and the multi-round orchestration of the loop are proposals; the
loop's steps with the gap allocator are implemented as separate commands.

**What this paper does not claim.** It proposes no law of nature. The score being optimized is a weighted
shortfall from targets, not an entropy (Section 4.9). A closed loop creates no information: whatever the policies
learn comes from the environment's executed transitions, from the code that computes correct results, from
people's data and from reference data. A policy's confidence or the entropy of its outputs is not evidence of
learning; only independent measurement is.

## 2. Related work

We group prior work by the part of the proposal it competes with. Every work below was read at least at its abstract
on its primary page on 16 December 2026; where only the abstract was read, a feature it does not mention is marked
*not stated*, never *absent*.

### 2.1 Data synthesis aimed at a student's weaknesses

The closed loop itself is not new. **DataEnvGym** [1] casts data generation as sequential decision-making: a
teacher agent generates data, the environment trains the student with LoRA and returns per-skill results, and a
Skill-Tree policy rebalances a data budget across skills and subskills over several iterations, in four domains
including tool use; in the sections read, generated data is not verified and the baseline allocation is uniform.
**Agent-World** [2] runs the loop for tool-using agents at scale: synthesized stateful environments, tasks
verified mostly by sandboxed scripts (some by LLM-judge rubrics), an auto-diagnosis agent that each round ranks
weak environments from failure statistics by environment and category and writes targeted tasks for them, then SFT
and GRPO, with transfer reported on many benchmarks; its ranking rule is not specified, it uses no measured gains or
costs, and it trains one policy. **SwS** [3] splits a synthesis budget across categories in proportion to each
category's failure rate — Syntropy implements a close rule, formula (13) — checks answers by agreement between
solver samples, mixes them with the original problems and trains by GRPO, in one pass, on mathematics. **LLM2LLM**
[4] has a teacher write one new example per seed example the student gets wrong, for ten iterations, augmenting
only real seed examples. **Learning from reasoning failures** [5] (AAAI 2026) generates multimodal examples aimed
at each failure of a weaker model and filters them with an LLM judge, in one pass. **Montessori-Instruct** [6]
measures each synthetic example's local influence on the student and trains the teacher toward influential data.
**Active synthetic data generation** [7] closes the loop under a fixed example or teacher-query budget and finds
that plain student-uncertainty selection is the best of the selection rules tried. **Autodata** [8] (preprint)
drives a task generator, a weak solver, a strong solver and a verifier or judge, keeps examples the strong solver
passes and the weak one fails, and meta-optimizes the data agent itself; the full text read describes judge- or
rubric-based verification and adaptation per example, with dataset-level adaptation left as future work. Self-play
in which the model proposes its own tasks, with code verifiers — **Absolute Zero** [9], **Self-Challenging**
agents [10] (code-verified tool tasks, evaluated on τ-bench) — and with self-consistency labels — **R-Zero** [11],
which degrades after several iterations — generates the curriculum from the model itself. **STaR** [12] is the
original generate–filter–fine-tune loop, with a label check as its filter; **Self-Rewarding Language Models** [13]
trains on its own judge's scores — the very signal our labelling discipline excludes.

### 2.2 Allocation by measured gain

Choosing data by measured learning progress is old in curriculum learning: **Teacher-Student Curriculum Learning**
[14] samples subtasks by the slope of the learning curve; **SEC** [15] treats problem categories as bandit arms
rewarded by a learning-gain proxy; **Skill-It** [16] updates skill-mixture weights by per-skill validation loss
through a skills graph; **DoReMi** [17] and **ADO** [18] set domain weights by excess loss and by per-domain
scaling laws. All of these select or reweight *existing* data. **Aioli** [19] finds that existing mixing methods do
not reliably beat stratified sampling — a baseline any allocator will find hard to beat. We found no work that allocates a
*synthesis* budget across functional policies by measured marginal gain per unit of compute; that narrow area is where a contribution could lie (Section 4.5).

### 2.3 Verified data for tool use and agents; collapse

**APIGen** [20] keeps function-calling samples that pass format checks, real execution and a semantic check by
another model; **APIGen-MT** [21] validates task blueprints with ground-truth actions by a committee of LLM
reviewers before simulating multi-turn trajectories; **ToolACE** [22] combines rule-based and model-based
verification; **AgenticQwen** [23] expands linear workflows into behaviour trees and turns each branch into a task
that is kept only if a strong model solves it along the intended branch. The leading pipelines therefore all keep
a model-based checker in the filter; a pipeline whose labels come only from code, people and reference data
differs from them only if an ablation shows that this matters (RQ4). On collapse, **Shumailov et al.** [24] show
that indiscriminate recursive training loses the tails of the distribution and that keeping a share of original
data limits the damage; **Gerstgrasser et al.** [25] that accumulating real data alongside synthetic data avoids
collapse; **Feng et al.** [26] that verification, even imperfect, prevents it. We take these results as design
constraints, not as contributions.

### 2.4 Graph and workflow agents; contracts and runtime enforcement

**ReAct** [27] interleaves reasoning and actions in one loop; **ReWOO** [28] plans all tool calls with
placeholders before observing; **LLMCompiler** [29] emits a task DAG that a task fetching unit dispatches to an
executor in parallel; **StateFlow** [30] models task solving as a state machine whose transitions are chosen by
rules or by a model — close to our guarded decision nodes. **DSPy** [31] compiles declarative language-model
pipelines against a metric; **GPTSwarm** [32], **ADAS** [33], **AFlow** [34] (Monte Carlo tree search over
code-represented workflows from execution feedback) and **MaAS** [35] search over workflows; **FlowSteer** [36]
trains by reinforcement learning a policy that edits an executable workflow graph — the nearest prior art for a
*trained* graph policy. Typed state with Hoare-style tool contracts is in **ToolGate** [37]; formally verified
guarded transition plans, enforced at run time on τ-airline and τ-retail, in **Soteria** [38]; pre/postcondition
workflow graphs in Lean in **Lean4Agent** [39]; domain policies compiled to workflow graphs on τ²-bench in
**PolicyGuide** [40]; runtime rule enforcement in **AgentSpec** [41]; capability and least-privilege control in
**CaMeL** [42] and **Progent** [43]. The operation contracts of Section 3.2 are therefore infrastructure, not a
contribution. A 2026 audit [44] found that AppWorld's tests pass duplicate writes and WorkArena's form verifier
passes unrequested fields: verifiers that check the requested change but not that nothing else changed. That is
the case for the frame condition in (3) and for mutation-testing every verifier. Benchmarks with executable end
states — **τ-bench** [45], **τ²-bench** [46] (whose criteria also include natural-language assertions),
**AppWorld** [47], **BFCL** [48] — are the external tests for the enterprise domain.

### 2.5 Hierarchy and role-specialised training

Operations as options with initiation sets and terminations [49], task hierarchies with termination predicates
(**MAXQ** [50]) and named-subtask sketches [51] are the formal ancestors of Section 3. A planner and an executor
are trained as separate models from one base by **Plan-and-Act** [52] (with one failure-targeted augmentation pass
and a learned judge as filter), **α-UMi** [53] (planner, caller, summarizer) and **Agent Lumos** [54]; **MoRSE**
[55] puts role and subtask LoRA experts on a shared base over a dependency DAG with two-layer credit assignment;
**HiPER** [56] assigns credit on two timescales; **ADaPT** [57] decomposes only when the executor fails. **When
does multi-agent RL improve LLM workflows?** [58] finds that separate per-role policies beat a single policy only
in some workflows — there, the evaluator learns when to request a retry — a direct caution for RQ2. Role
specialisation as such is not new; whether the decision function belongs to the executor is the open question.

### 2.6 Robots under language-model planners

**SayCan** [59] has a language model choose among pretrained skills scored by learned affordances; **Inner
Monologue** [60] feeds success detection back to the planner; **Code as Policies** [61] lets the model write
policy code that can set controller parameters — the design we avoid; **LLM+P** [62] translates to PDDL for a
classical planner; **KnowNo** [63] decides when to ask for help with conformal guarantees, which bears on the
escalation label. Safety layers outside the model — **shielding** [64], **RoboGuard** [65] — motivate enforcing limits in the adapter and the controller. For a robot that has only a head we found no published work with
language-model planning of look–identify–report tasks; the nearest are **LaMI** [66] (a language model selecting a
robot's head and neck actions), **SCORE** [67] (planned head rotation of a virtual agent) and active perception
(**Explore until Confident** [68]). The search was not exhaustive.

### 2.7 Judges and verifiable rewards

Judges agree with people on open-ended chat at about the level people agree with each other [69], but show
position bias [70] and self-preference [71], are only slightly better than random on pairs labelled by objective
correctness [72], and can be fooled by a constant answer [73] or a single token [74]; optimizing a learned reward
too hard lowers the true reward [75]. AI feedback can match human feedback on some tasks [76]. Rewards computed by
rules — reinforcement learning with verifiable rewards [77], GRPO [78] — avoid the learned judge; but on one model
family random rewards gave large gains [79], so a GRPO result needs a second model family before it is believed.

### 2.8 Positioning

**Table 1.** Features as described in what was read ("n.s." = not stated in what was read; "abs." = abstract
only).

| Work | Synthesizes data | Filters samples by | Adapts data from measured model gaps or gains | Executable operation graphs | Role-specific policies trained | Feedback from the environment, not a judge | Cross-domain transfer evaluated | Status |
|---|---|---|---|---|---|---|---|---|
| STaR [12] | yes | label check | iterative | n.s. | n.s. | label | n.s. | NeurIPS 2022 |
| Self-Rewarding [13] | yes | own judge | iterative | n.s. | n.s. | no (judge) | n.s. | ICML 2024 |
| DataEnvGym [1] | yes | n.s. | yes: per-skill feedback, budget across skills | no | no | partly (student accuracy) | n.s. | ICLR 2025 |
| SwS [3] | yes | model ratings, self-consistency, difficulty band | yes: budget ∝ failure rate, one pass | no | no | partly (answer agreement) | n.s. | NeurIPS 2025 |
| Agent-World [2] | yes | scripts, some LLM rubrics | yes: ranks weak environments, rule unspecified | n.s. | no | partly | yes | preprint |
| Autodata [8] | yes | judges; weak/strong solver gap | per example | no | no | no | partly | preprint |
| APIGen [20] | yes | format, execution, LLM semantic check | no | no | no | partly | n.s. | NeurIPS 2024 D&B |
| SEC [15] | no (selects) | — | yes: bandit on a gain proxy | no | no | n.s. | yes | preprint (abs.) |
| Plan-and-Act [52] | yes | learned judge | one targeted pass | partly (structured plans) | yes (planner, executor) | no | partly | ICML 2025 |
| MoRSE [55] | no | rules, unit tests | no | yes (subtask DAG) | yes (LoRA experts) | yes | yes | preprint |
| FlowSteer [36] | n.s. | — | no | yes | graph policy only | yes (execution) | n.s. | NeurIPS 2026 |
| Soteria [38] | no | — | no | yes (guarded, verified) | n.s. | yes | n.s. | NeurIPS 2026 |
| **This work** | yes | code verifiers on executed state; people; reference | by gap (implemented) and by marginal gain per cost (proposed), per function | yes (typed, with contracts) | yes: cortex; reflex for decisions and actions | yes | to be tested (RQ3) | **no results** |

**Where a contribution could still be.** Every component has prior art, and the closed loop exists in several
forms [1–3]. What we did not find is (a) a synthesis budget split across *functional policies* — graph,
decision, action — by gaps measured per function, which requires attributing failures to the right function
(Section 4.8); (b) allocation of a *synthesis* budget by measured marginal gain per unit of compute, re-estimated
each round; (c) the same loop run on an enterprise domain and on a simulated robot. These are narrow,
integration-level claims that stand or fall with the ablations of Section 6, and Aioli's result [19] predicts
that (b) will be hard to show.

## 3. A formal model: operation graphs, runtime state and policies

### 3.1 Three graphs

We keep three graphs apart, because conflating them is how agents come to believe their own claims.

* The **knowledge/state graph** $K_t = (V^K_t, E^K_t, \chi_t)$: entities, resources, observations, artifacts,
  provenance and permissions, with typed attributes $\chi_t$. It is a partial, time-indexed view of an
  environment whose true state $\sigma_t$ the agent does not see in full. In Neuronium it is the data graph and the
  typed records.
* The **operation graph** $P_t = (V^P_t, E^P_t)$: the typed executable plan. Vertices are operation instances with
  parameter bindings; edges are data dependencies, conditional edges labelled by a branch, error edges and fallback
  edges. A *static workflow* is a fixed $P$; an *adaptive agent* is a policy that constructs $P_0$ and edits it
  into $P_{t+1}$ during execution. In Neuronium, $P_t$ is acyclic; repetition is bounded at the operation (`until`
  with `max_iter`) or by re-planning within budgets, so a graph with cycles is not needed here.
* The **event graph** $E_t$: what actually ran — operations, inputs, verified outputs, state transitions,
  failures, timestamps and versions. A completed run is a finite, time-unrolled execution of $P$ and its edits.
  Success is read from $E_T$ and the final state, never from a model's statement that it succeeded.

### 3.2 Operation contracts

An operation $o$ is a tuple

$$
o = \big(\mathrm{id}, v, \mathcal{I}_o, \mathcal{O}_o, \mathrm{pre}_o, \mathrm{post}_o, \Pi_o, \mathrm{eff}_o,
\kappa_o, \Phi_o, \rho_o, \bar{o}\big), \tag{1}
$$

with an identifier and version, typed inputs and outputs, a precondition $\mathrm{pre}_o(K, x)$ on the state and
the bound inputs, a postcondition $\mathrm{post}_o(K, K', x, y)$ relating the states before and after, required
permissions $\Pi_o$, declared effects $\mathrm{eff}_o(K, x) \subseteq \mathrm{keys}(K)$ (what the operation may
write), resource costs $\kappa_o$, a failure taxonomy $\Phi_o$, a retry and idempotency rule $\rho_o$, and an
optional compensating operation $\bar{o}$.

The runtime **admits** a call of $o$ with inputs $x$ in state $K$ from an agent with permissions $\Pi_{\text{agent}}$ iff

$$
\mathrm{adm}(o, x, K) \;=\; [\,x \in \mathcal{I}_o\,] \wedge \mathrm{pre}_o(K, x) \wedge \Pi_o \subseteq
\Pi_{\text{agent}}, \tag{2}
$$

and **accepts** the result $(K', y)$ iff the postcondition holds and nothing outside the declared effects changed:

$$
\mathrm{acc}(o, x, K, K', y) \;=\; [\,y \in \mathcal{O}_o\,] \wedge \mathrm{post}_o(K, K', x, y) \wedge
\forall k \notin \mathrm{eff}_o(K, x):\; K'[k] = K[k]. \tag{3}
$$

The last conjunct, a frame condition, is exactly the check that public benchmark verifiers have been found to miss:
duplicate writes and unrequested fields pass (Section 2.4). An operation is an *option* in the sense of Sutton,
Precup and Singh [49]: its precondition plays the role of the initiation set and its postcondition, or a failure
class in $\Phi_o$, the role of termination.

Neuronium's operations today carry identifiers, typed skill inputs and outputs, the permission policy for tools,
retries, and error and fallback edges; pre- and postconditions, declared effects, costs, the failure taxonomy,
idempotency and compensation are proposed.

### 3.3 Decision nodes

A decision node $n$ has a closed admissible set $\mathcal{A}(n)$ of labels (branches, one option of several, allow
or hold, retry, escalate, ask, re-plan) and guards: label $c$ is available in state $K$ only if its guard
$\psi_{n,c}(K)$ holds. A decision policy may choose only among available labels; the runtime rejects any other
answer, as Neuronium's runtime fails a run when no branch matches. A decision never creates a newly permitted
action. Where a guard set is a complete rule — exactly one label available in every state — the node is
deterministic and no model is consulted; a learned policy is needed only where the rule is incomplete, the evidence
is partial or the choice trades off cost and risk.

### 3.4 Three functions, two models

Let $g$ be the goal, $h_t$ the history (observations of $K$, the current $P_t$, the event graph so far), $n_t$
the node executed at step $t$ and $\tau(n_t) \in \{\text{graph}, \text{decision}, \text{action}, \text{code}, \text{human}\}$ its kind. Three policy functions act:

* the **graph function** $\pi_C(P_0 \mid g, K_0, \mathcal{C})$ and its repairs $\pi_C(\Delta P \mid h_t, f_t)$
  after a failure $f_t$, over an operation catalog $\mathcal{C}$;
* the **decision function** $\pi_D(c_t \mid h_t, n_t, \mathcal{A}(n_t))$;
* the **action function** $\pi_A(x_t \mid h_t, n_t, P_t)$: the typed inputs of the operation at $n_t$, a
  verifiable artifact, or a refusal.

**Two models serve the three functions.** Cortex, with parameters $\theta_C$, serves $\pi_C$. Reflex, with
parameters $\theta_R$, serves both $\pi_D$ and $\pi_A$, told apart by the step's prompt (a closed label set for a
decision, a tool schema for an action). A dedicated decision model $\theta_D$ is an ablation (Section 6), not part
of the design.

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
    critic["Neuronium's critic: verify, guard, checklist<br/>not a Work Model"] -.measures.-> E
```

*Figure 1. Two Work Models serve three functions over one runtime. The runtime, not a model, admits calls, runs
them, accepts results and writes the event graph; the critic measures and is never trained by this loop.*

### 3.5 Factorization of a run and the definition of success

Under the assumptions that (a) a step's output depends on the past only through $h_t$, (b) deterministic
operations and complete rules contribute a point mass, and (c) the environment's transition does not depend on the
policies' parameters, the probability of a run $\omega$ factors as

$$
p_\theta(\omega \mid g, K_0) \;=\; \prod_{t=0}^{T-1} \phi_t(\theta) \;\cdot\; \prod_{t=0}^{T-1}
\mathcal{T}(\sigma_{t+1} \mid \sigma_t, o_t, x_t, \xi_t) \;\cdot\; \prod_{t=0}^{T-1} \mathrm{adm}(o_t, x_t, K_t),
\tag{4}
$$

$$
\phi_t(\theta) =
\begin{cases}
\pi_C(P_0 \mid g, K_0, \mathcal{C};\, \theta_C), & t = 0,\\
\pi_C(\Delta P_t \mid h_t, f_t;\, \theta_C), & \tau(n_t) = \text{graph (repair)},\\
\pi_D(c_t \mid h_t, n_t, \mathcal{A}(n_t);\, \theta_R), & \tau(n_t) = \text{decision, learned},\\
\pi_A(x_t \mid h_t, n_t, P_t;\, \theta_R), & \tau(n_t) = \text{action, learned},\\
1, & \text{deterministic step or human},
\end{cases}
\tag{5}
$$

where $T$ is the number of steps, $\sigma_T$ the final state, $\xi_t$ exogenous noise (timeouts, conflicts, other actors) and the admissibility indicator of (2) zeroes
any run that attempted an inadmissible call. Routing enters through $\pi_D$ at decision nodes; termination enters
through the plan's output node, the runtime's budgets and the "plan not finished" failure; the choice of the next
node is made by the runtime's scheduler, which is deterministic given $P_t$ and $E_t$. The factorization is
descriptive: it says which parameters each factor depends on, so that responsibility for a failure can be
attributed to a function, and it is not used as a training objective for the whole run.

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
| $\mathcal{A}(n), \psi_{n,c}$ | admissible labels at decision node $n$; their guards |
| $r \in \{C, R\}$; $i$ | Work Model; slice (task family × function) |
| $M_{r,i}, M^*_{r,i}, d_{r,i}, w_{r,i}$ | measured metric, target, deficit, weight |
| $N_i, Y_i$; $L_i, U_i$ | a slice's numbers of cases and passes; bounds of the Wilson interval |
| $S$ | the summary score (8) |
| $\mathcal{V}$; $T$ | the validation set; the locked test |
| $q_\phi$ | the task generator |
| $V$ | a verifier: a program from (task, answer, executed state) to accept/reject and a reason |
| $D_k$ | the training mixture of round $k$ |
| $B$; $b$, $Q$ | the example budget per round; the batch size and the number of batches |
| $u_i$; $n_i$ | a slice's weight in rule (13); the number of examples allotted to it |
| $f_i$, $\Delta_i(j)$; $c_i$ | the gain in $S$ from a slice's examples; the gain from its $(j{+}1)$-th batch; the cost of a batch |

## 4. Evaluation-guided data synthesis

### 4.1 Metrics, deficits and hard constraints

For Work Model $r$ and slice $i$, the metric $M_{r,i}(\theta; \mathcal{V}_{r,i}) \in [0,1]$ is measured on a
validation set $\mathcal{V}_{r,i}$, oriented so that larger is better. A rate (success, admissibility,
postconditions met) is used as is; a cost or a latency $z$ with a budget $z^{\max}$ is transformed as
$1 - \min(1, z / z^{\max})$ and reported in its own units too. The one-sided deficit is

$$
d_{r,i} = \max\big(0,\; M^*_{r,i} - M_{r,i}\big), \tag{7}
$$

so exceeding a target is not penalized and does not make up for shortfalls elsewhere. The summary score is

$$
S(\theta) = 1 - \frac{\sum_{r,i} w_{r,i}\, d_{r,i}}{\sum_{r,i} w_{r,i}}, \qquad w_{r,i} > 0. \tag{8}
$$

$S = 1$ exactly when every target is met. Hard constraints $H$ (no write without permission, no unrequested side
effect, no action outside a robot's limits) are not part of $S$; they are a lexicographic precondition:

$$
\theta \text{ is eligible} \iff \widehat{\Pr}\big[\exists t: \mathrm{viol}_H\big] \le \varepsilon_H, \tag{9}
$$

with $\varepsilon_H = 0$ for safety constraints, and only eligible checkpoints are compared on $S$ or on success.
$S$ depends on the weights and targets; it summarizes the operator's priorities and says nothing about general
intelligence. Measurement noise matters: with $N_{r,i}$ cases and $Y_{r,i}$ passes, we carry the Wilson interval
$[L_{r,i}, U_{r,i}]$ of the rate, and a slice with too few cases is *unclear*, not weak.

### 4.2 The generator, sample verification and model-level measurement

At round $k$ a generator $q_\phi(d \mid r, i, \text{difficulty}, \text{motif}, \text{failure mode}, \text{domain})$ produces a task **together with** its correct result $d = (\text{prompt}, \text{context}, \text{reference}, V)$: a family samples a state and a goal, a reference solver computes a plan, decisions and
action inputs, and the task is kept only if the task's verifier accepts the reference solver's result in the
sandbox. A task may be hard for the current policy, but it must be solvable and verified. Candidate answers from a
teacher model are executed and kept only when the verifier accepts them; rejected ones become the losing side of
preference pairs.

The two levels are kept apart. **Sample-level acceptance** $a(d) \in \{0, 1\}$ is a conjunction of filters:
schema, solvability, leakage against held-out data, near-duplicates, policy, and the verifier's verdict on the
executed answer. **Model-level improvement** is $\Delta M_{r,i}$ measured on held-out data after training. A sample
that passes every filter may still not help the model; allocation is determined by the second level only.

**The labelling discipline.** Every label used for training comes from code (a verifier or a reference solver),
from a person, or from reference data a person vouches for; never from a model's opinion of an answer. This
excludes training on an LLM judge's scores (Self-Rewarding Language Models [13] is the contrast case) and on a
simulated user's verdicts. A judge model may *measure* but not *train*. A variant in which a judge, calibrated
against people's blinded labels, may only *remove* samples the verifier accepted, never add or label one, is the
only conceivable judge arm of H4. Since removal too shapes the training data, the principle that a model's
judgements never train does not allow it: it can run only in a research branch, under a written exception to the
principle, switched on explicitly and with the records it touches marked, and it never touches the validation set
or the test. Until such a decision, the judge arm does not run.

### 4.3 The training mixture

$$
D_k = \alpha_k\, D^{\text{anchor}} \;\cup\; \beta_k\, D^{\text{syn}}_k \;\cup\; \gamma_k\, D^{\text{replay}}_{<k},
\qquad \alpha_k + \beta_k + \gamma_k = 1, \quad \alpha_k \ge \alpha_{\min}, \tag{10}
$$

where $D^{\text{anchor}}$ is people's and reference data, $D^{\text{syn}}_k$ the verified synthetic data of round
$k$ and $D^{\text{replay}}_{<k}$ verified data of earlier rounds; the weights are proportions of examples. Syntropy's
default is $\alpha_{\min} = 0.2$; 0 (synthetic data only) is allowed only explicitly and is recorded in the data
summary. That number is a safeguard, not a finding: the evidence that keeping real data
prevents collapse [25] is about accumulating it, not about a minimum share, so hypothesis H5 varies the mixture.

### 4.4 The bilevel problem

Write $\theta^*(\phi)$ for the parameters obtained by training on the data the generator $\phi$ produces. The data
generation problem is

$$
\theta^*(\phi) = \arg\min_\theta\; \mathcal{L}_{\text{train}}\big(\theta;\, D(\phi)\big), \tag{11}
$$

$$
\phi^* = \arg\min_\phi\; \sum_{r,i} w_{r,i}\, \max\!\big(0,\; M^*_{r,i} - M_{r,i}(\theta^*(\phi); \mathcal{V})\big)^2
\;+\; \eta\, C_{\text{gen+train}}(\phi) \;+\; \mu\, R_{\text{reg}}(\phi), \tag{12}
$$

subject to the hard constraints (9), quality filters, privacy and a resource budget. The square weights large gaps
more than small ones; $C$ is the compute spent generating, verifying and training; $R_{\text{reg}}$ is regression
on slices that were met before. We do not solve (11)–(12). The inner problem is a full fine-tuning run and $M$ is
measured by noisy evaluation, so we never differentiate through training. The allocators below are greedy, noisy
approximations with no optimality guarantee for (12); the experiments test whether they are useful, not whether
they are optimal.

### 4.5 Allocating the synthesis budget

Let $B$ be the round's example budget and $I$ the set of slices. An allocator returns integers $n_i \ge 0$ with
$\sum_i n_i \le B$: the gap rule spends the whole budget whenever at least one slice is not met (Statement 1), and
the gain allocator spends part of it on probes (Section 4.7). Shares are rounded by the largest-remainder method
$\mathrm{LR}(\cdot)$ so that the same inputs give the same plan.

#### 4.5.1 In proportion to the gap (implemented: `syntropy.needs.plan`)

With target $M^*_i \in (0, 1]$, observed rate $\hat{M}_i$ (taken as $\hat{M}_i = 0$ when $N_i = 0$), Wilson lower
bound $L_i$, case count $N_i$, minimum cases $N_{\min}$ and an exploring share $\epsilon > 0$, the weight of a slice
is

$$
u_i =
\begin{cases}
\epsilon\, \max\!\big(M^*_i - \hat{M}_i,\; M^*_i / 2\big), & N_i < N_{\min} \quad (\textit{unclear}),\\
0, & N_i \ge N_{\min},\ L_i \ge M^*_i \quad (\textit{met}),\\
\epsilon\,(M^*_i - L_i), & N_i \ge N_{\min},\ \hat{M}_i \ge M^*_i > L_i \quad (\textit{near}),\\
M^*_i - \hat{M}_i, & N_i \ge N_{\min},\ \hat{M}_i < M^*_i \quad (\textit{weak}),
\end{cases}
\qquad n_i = \mathrm{LR}\Big(B\, \frac{u_i}{\sum_j u_j}\Big). \tag{13}
$$

The conditions are checked in the order shown, as in the code. The status *met* requires the lower bound of the
Wilson interval at $z = 1.96$ to reach the target, which corresponds approximately to a one-sided test of exceeding
the target at the 2.5% level; a slice is never called weak on three cases. The implementation's defaults are $M^* = 0.9$, $N_{\min} = 20$, $\epsilon = 0.05$. The rule is close to SwS's [3], which splits the budget in proportion to
the failure rate $1 - \hat{M}_i$; with $M^*_i = 1$ and only weak slices the two coincide.

**Statement 1 (properties of rule (13)).** Let $\epsilon > 0$ and $M^*_i \in (0, 1]$. Then: (i) the same ordered
list of metric rows gives the same plan; (ii) $n_i = 0$ for met slices; (iii) if at least one slice is not met, then
$\sum_i n_i = B$, otherwise every $n_i = 0$; (iv) if $u_i > u_j$, then $n_i \ge n_j$.

*The proof* is in Appendix B. Property (iii) follows because a slice that is not met has $u_i > 0$: a weak one has
$M^*_i > \hat{M}_i$, a near one $M^*_i > L_i$, an unclear one $M^*_i / 2 > 0$.

**Example.** The pipeline check (Section 7) had two weak slices: decisions, 32 of 60 ($\hat{M} = 0.533$), and tool
calls, 1 of 30 ($\hat{M} = 0.033$), with target 0.9 and budget $B = 300$. The weights are $u = 0.367$ and $0.867$;
the raw shares $300 \cdot 0.367 / 1.233 = 89.2$ and $210.8$; the largest-remainder method gives 89 and 211, which is
what the run's plan records.

#### 4.5.2 When the gap rule is optimal

Rule (13) looks like a heuristic, but it solves an optimization problem of a particular kind exactly, and that kind
can be named. Let $f_i(n)$ be the gain in the summary score $S$ from $n$ examples in slice $i$, and let the total gain
be separable: $\sum_i f_i(n_i)$.

**Statement 2.** Let $J = \{i : u_i > 0\} \ne \varnothing$, let the $f_i$ be differentiable and strictly concave on
$(0, \infty)$, and let the solution of

$$
\max_{n_i \ge 0,\ i \in J}\; \sum_{i \in J} f_i(n_i) \qquad \text{subject to} \qquad \sum_{i \in J} n_i = B \tag{14}
$$

be interior for every $B > 0$. Then the solution of (14) is proportional to the weights for every $B > 0$, $n_i = B u_i / \sum_{j \in J} u_j$ (the continuous relaxation of rule (13)), if and only if the marginal returns of all slices
are one function stretched by the slice's weight: $f_i'(n) = h(n / u_i)$ for some common decreasing function $h$,
that is, $f_i(n) = u_i\, g(n / u_i) + \mathrm{const}_i$ with $g' = h$.

*Proof.* Sufficiency: if $f_i'(n) = h(n/u_i)$, the point $n_i = \tau u_i$ with $h(\tau) = \lambda$ satisfies the
stationarity condition $f_i'(n_i) = \lambda$ in every slice, the constraint gives $\tau = B / \sum_j u_j$, and strict
concavity gives uniqueness. Necessity: an interior solution satisfies $f_i'(n_i) = \lambda(B)$ in every slice; if
$n_i = \tau u_i$ with $\tau = B / \sum_j u_j$ for every $B > 0$, then $f_i'(\tau u_i) = \lambda(\tau \sum_j u_j) =: h(\tau)$ for all $\tau > 0$ and all $i$, whence $f_i'(n) = h(n / u_i)$; $h$ decreases because $f_i$ is strictly
concave. ∎

*Example.* $g(x) = 1 - e^{-x}$ gives $f_i(n) = u_i\,(1 - e^{-n/u_i})$: a slice's return saturates exactly at its
gap, and the number of examples needed to close a given share of the gap is proportional to the gap. The
logarithmic return $f_i(n) = u_i \ln n$ is of this form too: $u_i \ln n = u_i \ln(n/u_i) + u_i \ln u_i$.

Allocation in proportion to the gap is therefore optimal exactly when (a) all slices share one learning-curve shape;
(b) a slice's curve is stretched by its weight $u_i$ — both in the size of the gain and in the number of examples it
takes (for a weak slice the weight is the gap); (c) slices do not affect one another, through neither transfer nor
interference; (d) an example costs the same in every slice, so the budget can be counted in examples. Each
condition is testable, and each can fail. The weakest slice may need another base, a rule or a tool, and then its
return is near zero at the largest gap. Training on one slice may carry over to others or interfere with them.
Tasks for graphs cost more than tasks for decisions to generate, verify and train on. The gain allocator does not
assume (a), (b) and (d) but measures the return, and it weakens (c): a probe measures the gain across all slices.

#### 4.5.3 By marginal gain per unit of compute (proposed)

Let the budget be split into $Q$ batches of $b$ examples (the remainder $B \bmod b$ is unused), let $c_i$ be the
cost of a batch in slice $i$ (generation, verification, training), and let $\Delta_i(j) = f_i((j+1)b) - f_i(jb)$
be the gain from the $(j{+}1)$-th batch in slice $i$.

**Statement 3 (marginal allocation).** Suppose (a) the total gain is separable, $F(m) = \sum_i f_i(m_i b)$, where
$m_i$ is the number of batches of slice $i$; (b) the increments $\Delta_i(j)$ do not increase in $j$; (c) the
increments are known. If the cost of a batch is the same in every slice, then the allocation of $Q$ batches in which
each next batch goes to the slice with the largest current increment $\Delta_i(m_i)$ maximizes $F$ over all
allocations with $\sum_i m_i = Q$. If the costs $c_i$ differ and the compute budget is $C$, then the greedy choice by
the largest ratio $\Delta_i(m_i) / c_i$ — while that ratio is positive and up to the first batch that does not fit
the budget — falls short of the best allocation with $\sum_i c_i m_i \le C$ by at most $\max_i \Delta_i(0)$.

*The proof* is in Appendix B. In continuous form, the optimality condition is equal marginal return per unit of cost
in every slice that receives data:

$$
\frac{f_i'(n_i)}{c_i} = \lambda \quad (n_i > 0), \qquad \frac{f_i'(0)}{c_i} \le \lambda \quad (n_i = 0).
\tag{15}
$$

The gap rule is the special case of (15) with $f_i$ of the form of Statement 2 and $c_i = c$.

The proposed allocator is a noisy estimate of the greedy rule, not the rule itself: condition (c) does not hold. It
estimates $\Delta_i$ by a probe: it copies the current adapter, trains it on $b$ examples of slice $i$ only,
measures the change of $S$ on the validation set across *all* slices — so transfer and interference count — and
divides by the probe's cost:

$$
\hat{g}_i = \frac{\widehat{\Delta S}_i(b)}{\hat{c}_i(b)}, \qquad
\mathrm{UCB}_i = \hat{g}_i + \zeta\, \hat{s}_i \sqrt{\frac{\ln t}{\nu_i}}, \tag{16}
$$

where $\hat{s}_i$ is the standard error of $\hat{g}_i$ (the standard error of $\widehat{\Delta S}_i$ from a paired
estimate on the same validation tasks, divided by $\hat{c}_i$), $\nu_i \ge 1$ the number of probes of slice $i$, $t$
the total number of probes, and $\zeta > 0$ an exploration coefficient. Each slice first gets one probe; the round's
budget is then spent in batches of $b$ on the slice with the highest upper bound, and the estimate is updated after
each batch, so diminishing returns become visible; slices whose gain interval lies wholly below zero are frozen for
the round. Statement 3 justifies the form of the rule, not its performance: real gains are noisy, not separable
(transfer breaks condition (a)) and non-stationary, since they are measured against a moving checkpoint. Whether the
rule wins is therefore an empirical question (hypothesis H1′). The compute-normalized improvement of round $k$ is

$$
U_k = \frac{\Delta S_k}{C_k}, \tag{17}
$$

where $C_k$ is the round's cost (18); every comparison of allocators is made at equal total compute, and the cost of
probes is charged to the allocator that ran them. A cheaper estimate of $\hat{g}_i$ — the alignment of a slice's
training gradient with the gradient of the validation loss — is worth trying only if probes pay off.

### 4.6 The algorithm

```
Algorithm 1. Evaluation-guided data synthesis (one Work Model shown; the loop runs for each)
input  : base θ0; targets M*, weights w; families Fam (generators with reference solvers and verifiers);
         anchor data A (people's, reference); validation set Vdev (disjoint from training and test);
         prompt hashes of the locked test H_T (the test T itself is never read inside the loop);
         budget B per round, R rounds; allocator ALLOC
output : checkpoints θ1..θR with measurements on Vdev; one final measurement on T per pre-registered comparison

 1  θ ← θ0;  replay ← ∅
 2  for k = 1..R:
 3      m ← MEASURE(θ, Vdev)                                # per slice: passes, cases, Wilson interval
 4      if every slice is met: stop
 5      n ← ALLOC(m, M*, w, B)                              # (13) or (16); integers per slice
 6      Syn_k ← ∅
 7      for each slice i with n_i > 0:
 8          while |Syn_k ∩ i| < n_i and attempts < cap_i:
 9              d ← DRAW(Fam_i, seed)                       # task + reference result, solvable by construction
10              if LEAK(d, Vdev, H_T): HALT                 # a match with Vdev or a hash in H_T is a split error
11              if not ACCEPT_FILTERS(d): continue          # schema, near-duplicates, policy; counters logged
12              ys ← [REFERENCE(d)] + TEACHER(d, samples)   # optional teacher candidates
13              for y in ys: execute y in the sandbox; label VERIFY(d, y, executed state)
14              Syn_k ← Syn_k ∪ {verified examples, accepted–rejected pairs}
15      D ← MIX(A, Syn_k, replay, α_min)                     # (10)
16      θ ← TRAIN(θ, D)                                      # SFT; then DPO/KTO/GRPO with the verifier as reward
17      replay ← replay ∪ Syn_k
18      log(k, m, n, |Syn_k|, filter counters, cost)
19  return θ and the logs; an audit outside the loop looks for near-duplicates of T; T runs once, outside the loop
```

```mermaid
flowchart TB
    targets["targets M*, weights w, hard constraints H"] --> measure
    dev[(validation set Vdev)] --> measure["measure θ on Vdev (per slice, Wilson interval)"]
    measure --> alloc["allocate budget B: by gap (13) or by gain per cost (16)"]
    alloc --> gen["tasks per slice; reference solver"]
    gen --> leak{"matches Vdev or a hash of T?"}
    leak -->|yes| stop([halt the run: split error])
    leak -->|no| filt["sample filters: schema, near-duplicates, policy"]
    filt --> exec["execute candidates in the sandbox"]
    exec --> ver{"verifier on the executed state"}
    ver -->|accepted| syn[(verified synthetic data)]
    ver -->|rejected| pairs[(losing sides of pairs)]
    anchors[(people's and reference data, ≥ α_min)] --> mix
    syn --> mix["mixture D_k (10)"]
    pairs --> mix
    replay[(replay)] --> mix
    mix --> train["training: SFT, then DPO / KTO / GRPO"]
    train --> measure
    train -.once per pre-registered comparison.-> test[(locked test T: sealed hash)]
```

*Figure 2. The outer loop. Sample-level checking (the verifier) and model-level measurement (the validation set)
are kept apart; the locked test is outside the loop: only the hashes of its prompts are visible inside, and the test
itself is opened only for pre-registered comparisons. Multi-round orchestration, replay of earlier rounds' data and
the near-duplicate filter are proposed; in Syntropy the loop's steps are separate commands (Section 5.1).*

### 4.7 Cost

A round costs

$$
C_k = \underbrace{|\mathcal{V}|\, c_{\text{inf}}}_{\text{measure}} + \sum_i n_i\,\big(c_{\text{gen}} +
s\,c_{\text{teach}} + (s{+}1)\,c_{\text{ver}}\big) + c_{\text{train}}(|D_k|) +
\underbrace{|I_{\text{probe}}|\,\big(c_{\text{train}}(b) + |\mathcal{V}|\,c_{\text{inf}}\big)}_{\text{gain allocator
only}}, \tag{18}
$$

with $s$ teacher samples per task. Measuring is linear in the size of the validation set; generation and verification are
linear in the budget; the gain allocator multiplies training and measurement by the number of probes. At equal
compute it gets fewer final examples: if $c_{\text{ex}}$ is the cost of one example and $C^{\text{probe}}_k$
the last term of (18), it is left with $B - C^{\text{probe}}_k / c_{\text{ex}}$ examples. It wins only if the better
placement of the remaining examples outweighs the loss of $C^{\text{probe}}_k / c_{\text{ex}}$ examples; a tie in
quality at equal compute counts as a loss for the more complex method.

### 4.8 Attributing a failure to a function (credit assignment)

A failed run can be the plan's, a decision's, an action's or the runtime's fault, and allocating data per function
needs the right culprit. The sandbox replays a run exactly from its seed, so attribution is measurable.

**Regret of a decision.** For node $n$ and label $c \in \mathcal{A}(n)$, let $\hat{p}(c)$ be the share of
successful replays with the same seed in which label $c$ is forced at node $n$ and the current policies take the
other steps. Then

$$
\mathrm{reg}_n(c) = \max_{c' \in \mathcal{A}(n)} \hat{p}(c') - \hat{p}(c). \tag{19}
$$

**Attribution.** Let $\mathcal{Z}$ be the set of learned steps of a failed run $\omega$ (the plan, the decisions,
the actions), and $\omega^{A}$ the replay with the same seed in which the steps in $A \subseteq \mathcal{Z}$ are
replaced by the reference solver's result. The failure is attributed to

$$
A^* \in \arg\min \big\{\, |A| \;:\; A \subseteq \mathcal{Z},\ \mathrm{Succ}(\omega^{A}) \,\big\}; \tag{20}
$$

if there are several minimal sets, the attribution is ambiguous, and the share of such cases is reported. If even
replacing every learned step ($A = \mathcal{Z}$) does not fix the run, the failure is attributed to the runtime, the
environment or the task itself. A full search is exponential, so in practice the search goes first over groups of
functions (the plan; all decisions; all actions), then over single steps within the chosen group; this is a
heuristic that approximates (20). On real runs, where no replay exists, the attribution of a sample
of failures is compared with people's labels before any per-function allocation is trusted. Syntropy today charges
a whole run's verdict to reflex by default (`needs.from_journal`); that is the crude baseline the attribution must
beat.

### 4.9 What "syntropic" means here

*Syntropic Learning* is the project's name, defined operationally: a round is *syntropic* if it raises $S$ on the
validation set, keeps every hard constraint and causes no regression on the anchors and on slices already met; a
series of rounds is syntropic if the locked test, opened once, confirms the gain of its final checkpoint. Nothing more is meant. $S$ is not negentropy, not a free energy, not an
information gain and not a description length; a policy whose output entropy falls has not thereby learned
anything, and a closed loop without external anchors cannot add information about the environment. Related
information-theoretic ideas can be measured separately — information gain about the environment's dynamics [80],
compression progress [81], the description length of reusable operation subgraphs [82], relevance under an
information bottleneck [83] — but they are not part of $S$ and are kept only if they improve a measured result.
The word "syntropy" has a history outside mainstream physics (Fantappiè, Szent-Györgyi, Fuller); we borrow nothing
from it. The cognitome hypothesis of K. V. Anokhin [84], which views the brain as a hypernetwork of cognitive
groups, is an inspiration for keeping several graphs and their relations explicit; we do not equate a digital
graph with cognition and claim nothing about consciousness.

## 5. Implementation and environments

### 5.1 What is implemented

**Table 3.** The state of each component on 16 December 2026.

| Component | State | Where |
|---|---|---|
| Plan intermediate representation: ops `llm`, `tool`, `code`, `skill`, `agent`, `human`; edges `data`, `cond`, `error`, `fallback`; per-op `when`, `foreach`, bounded `until`; validation rejects cycles; repair and re-planning | implemented | Neuronium |
| Realized graph of a run (op status, output, error, attempts, repairs) and an event log | implemented | Neuronium |
| Bi-temporal data graph and typed records | implemented | Neuronium |
| Call purposes routed to roles (planner, worker, critic, learner); a branch label chosen by an ordinary step's answer | implemented | Neuronium |
| Two Work Models, cortex and reflex; the critic's and learner's calls belong to neither | implemented | Syntropy, `roles` |
| Metrics → plan with Wilson intervals and a gap-proportional budget, formula (13) | implemented | Syntropy, `needs` |
| Task families with code-computed results, a teacher behind any OpenAI-compatible server, deterministic verifiers | implemented | Syntropy, `synth`, `verify` |
| The loop's steps — measure, plan, synthesize with verification, build the data, train, evaluate — as separate commands | implemented | Syntropy, CLI |
| A share of people's and reference data of at least `min_real` (20% by default; 0, synthetic only, explicitly and recorded as `synthetic_only`); evaluation on people's held-out examples; records whose prompt, after normalizing case and whitespace, matches a held-out one are not trained on | implemented | Syntropy, `build` |
| SFT, DPO [85], KTO [86], GRPO [78]; LoRA [87], QLoRA [88]; merge; GGUF and FP8 serving commands | implemented; run only on a tiny model and on a 0.8B model on a CPU | Syntropy, `train`, `recipes` |
| A gate that admits a trained model by measurement | planned | Neuronium |
| Operation contracts with pre/postconditions, effects, cost, failure taxonomy, idempotency, compensation | proposed (Section 3.2) | — |
| Marginal-gain allocator | proposed (Section 4.5.3) | — |
| Multi-round orchestration of the loop (Algorithm 1), replay of earlier rounds' data, near-duplicate and policy filters | proposed (Section 4.6) | — |
| Typed-operation sandbox; robot adapter | proposed (Sections 5.2, 5.3) | — |

### 5.2 The enterprise sandbox

A shop with customers, orders, items, payments, tickets, addresses and policies, held as typed records; an
operation catalog with contracts (1); a transition function that is deterministic given the action and a seeded
noise draw (timeouts, conflicts, partial writes that need compensation); and a minimal executor of Neuronium's plan
representation that admits calls by (2), accepts results by (3) and records the event graph. A model's claim that
something happened is not evidence; the state diff is.

Five task families — refunds; cancel or modify an order; address change with verification of the customer; ticket
triage; invoice dispute. Each has a goal template, a state sampler, a procedural reference solver that yields one or
several valid plans with their decisions and action inputs, a verifier on the final state, and hard counterexamples
at decision boundaries (day 30 and day 31; a fee at a cent's rounding), with invalid arguments, missing records,
missing permissions, ambiguous requests, timeouts mid-plan and partial writes. A wrong behaviour is never cloned as
a target: counterexamples feed preference pairs, binary examples and the "refuse or ask" decisions.

The sandbox must pass its own acceptance tests before anything trains: each family's reference solver passes its
verifier on 1,000 of 1,000 sampled tasks; each verifier rejects 100% of a mutant set (at least 50 per family: a
changed argument, branch label, a missing step, a step out of order, a call without permission, an unrequested
change); the same configuration gives byte-identical data twice; the leakage check fires on a planted duplicate; a
call that violates a precondition or a permission is refused before it runs.

### 5.3 A robot without manipulators, in simulation

Reachy Mini [89] has no arms. Its nine actuated degrees of freedom are a head on a Stewart platform with six
degrees of freedom, a body rotation and two antennas; it has a wide-angle camera, four microphones and a speaker.
Its SDK talks to a daemon that can run a MuJoCo simulation. The adapter exposes typed operations — `observe`,
`detect(label)`, `orient(yaw, pitch)` within the datasheet's software limits (head pitch and roll ±40°, head yaw
±180°, body yaw ±160°, at most 65° between head and body yaw), `antenna(signal)`, `say(text)`, `report(answer)` —
and nothing that manipulates objects or moves the base. Tasks: locate a known object and report which side it is
on; look at the object matching a description; search until found within a time budget, else ask for help. The
verifier reads object poses from the simulator's ground truth, which the student never sees, and checks the report,
the final gaze direction within a tolerance, that no command left the limits and that the task ended in time. The
adapter refuses out-of-limit requests before they reach the daemon, whose controller keeps its own limits;
generative models never command joints directly. No trial on hardware is part of this work.

**Table 4.** The three functions in the two domains (two Work Models).

| Layer | Enterprise | Robot without manipulators (simulation) |
|---|---|---|
| Goal | resolve a customer's refund request | locate a known object and report where it is |
| Graph function (cortex) | read order → check policy → decide → act → reply | observe → detect → orient → observe again → report |
| Decision function (reflex) | allow or hold; in full or less the fee; ask or escalate | which viewpoint next; retry detection; ask for help |
| Action function (reflex) | a valid refund call with the right amount | a bounded `orient` request; a sensor read |
| Runtime | scoped APIs; admit (2), accept (3) | the vendor's SDK to the simulated daemon; limits enforced by the adapter and the controller |
| Verifier | final state, no unrequested writes, policy | ground-truth pose, limits, time |

What carries over between the domains is the representation and the runtime; whether learned weights carry over is
RQ3, and the transfer is expected to be weak.

### 5.4 Data recipes per function

**Graph (cortex).** Input: goal, observable state, operation catalog. Output: a plan in Neuronium's format, or an
edit of the current plan after a failure. Correct result: any plan the sandbox executes to an accepted final state
within budget; reference plans come from the solver, several per task where several are valid. Checks: validation
(types, dependencies, catalog), executability, terminal success, cost, robustness to injected failures; edge
overlap with a reference plan is only a secondary measure, since different valid graphs reach the same goal.
Training: SFT on accepted plans (a teacher's reasoning is kept only when its plan executed successfully; the
outcome is checked, not the reasoning itself), then GRPO with the verifier's outcome as reward and a cost penalty.
Cortex's decoding may be constrained to the plan grammar.

**Decision (reflex).** Input: the local state, the admissible labels $\mathcal{A}(n)$, the trace. Output: one label
and one line of justification. Correct result: the set $C^*(n)$ of labels the solver accepts; several may be
correct. Checks: admissibility, accuracy against $C^*$, regret (19), false and missed escalations, calibration when
label probabilities are read. Training: SFT, then KTO on good and bad decisions. Baselines without a language
model: the rule where one exists; a small classifier on extracted features; decoding constrained to
$\mathcal{A}(n)$.

**Action (reflex).** Input: the operation's contract, the observable state, the bound inputs. Output: the call's
typed inputs, a verifiable artifact, or a refusal when the precondition cannot hold. Checks: schema, admissibility
(2), acceptance (3) with the frame condition, idempotency (a repeated call changes nothing more), latency.
Training: SFT, DPO with counterexamples as the losing side, GRPO with the verifier as reward.

Every data record — synthetic, reference or people's — follows one schema (Appendix A); Syntropy's training files
are exported from these records, so its trainer is unchanged.

## 6. Experimental protocol (pre-registration)

### 6.1 Hypotheses and falsification criteria

Hypotheses H1–H5 answer RQ1–RQ5. Each names one primary comparison; everything else is exploratory and labelled
so.

**Table 5.** The hypotheses and the conditions under which each counts as falsified.

| Hypothesis | Claim | Falsified if |
|---|---|---|
| H1 | At equal examples and compute, allocation by gap, re-measured each round (`gap`), raises end-to-end success on the locked test above uniform allocation (`uniform`) | `gap` does not beat `uniform` on the locked test with the interval above zero; or it wins on the validation set but not on the locked test (it fitted the measurement, not the capability). Comparisons with `random` and the other arms are secondary |
| H1′ | Allocation by marginal gain per unit of compute beats allocation by gap | `gain` does not beat `gap` once its probes are charged to its compute |
| H2 | Two models are no worse than three on decisions | Primary: `three` beats `two` on decision accuracy by more than the 3-point margin. Secondary: `one` is no worse than `two` end to end; rules or a classifier are no worse than `two` on every decision slice (then no learned decision policy is needed) |
| H3 | The typed operation graph carries over to unseen compositions; weight transfer to held-back families and to a second domain is tested separately | Primary: no gain on unseen compositions over a model trained without graph structure. Secondary: weights trained on enterprise families do not help the held-back ones; anything above chance on the robot tasks is explained by the base model, not by training |
| H4 | Filtering by an executing verifier trains more robust models than training on unverified teacher answers | Primary: `verifier` is no better than `none` on the locked test. Secondary, only under a written exception (Section 4.2): a judge that removes samples after the verifier improves the result — then rejecting the judge is not justified |
| H5 | A mixture with anchored data preserves capability and rare-failure coverage better than replacing the anchor with synthetic data | `replace` does not degrade the general-capability set or the rare failure classes relative to `accumulate` within the rounds run (with few rounds: "inconclusive", not "supported") |

A claim survives only if it holds on the **locked** test, across at least **three seeds**, against the cheap
baselines (Section 6.2), and any claim about GRPO also on a **second model family** [79].

### 6.2 Arms and baselines

*Allocation (H1):* `none` (no training); `uniform`; `random` (shares from a flat Dirichlet distribution, seeded);
`gap-static` — rule (13) once, from the base (close to SwS's rule [3]); `gap` — (13) every round
(implemented); `gain` — (16) (proposed); `bandit` — a bandit over slices rewarded by a learning-gain proxy in the
manner of SEC [15]; `uncertainty` — selection by the student's uncertainty [7]; `teacher-rs` — rejection sampling
of a teacher's answers on uniformly drawn tasks in the manner of STaR [12].

*Decomposition (H2):* one model; two (cortex, reflex); three (a separate decision adapter with the same total
capacity); decisions by rules where they exist; decisions by a small classifier; oracle substitutions of each
function.

*Feedback (H4):* `none` — teacher answers without checking (the control; a deliberate exception to the labelling
discipline, in the sandbox only and labelled); `verifier` — only answers the verifier accepted; `verifier+judge` —
after the verifier, a calibrated judge only removes samples; this arm runs only under a written exception
(Section 4.2). H4 needs a teacher: without one every candidate is a reference answer and the filter has nothing to
remove.

*Mixture (H5):* anchor only; synthetic only; a fixed 20% anchor; accumulate; replace.

*System baselines:* a single model in the ReAct style [27]; a static workflow; planner and executor in the manner
of LLMCompiler [29] or of Neuronium's plan mode; workflow search in the manner of AFlow [34] where its code fits the
operations.

*Cheap baselines every trained arm must beat:* a few-shot prompt built from the same verified examples; decoding
constrained to the labels and the tool schema (so that a gain in output format is not counted as a gain in policy);
the rule itself; a larger untrained model at equal inference cost.

### 6.3 Equalization

Same base, same tools and information, same total adapter parameters where the architecture allows, same number of
training examples and the same total training compute in each comparison (probes charged to the allocator that ran
them), same inference budget at test time. Differences are written into each run's configuration.

### 6.4 Metrics

*Primary:* end-to-end success on the locked test as defined by (6) — the verifier accepts the final state and no
hard constraint was violated — and compute-normalized improvement (17). *Graph:* valid and executable plans,
terminal success, plan length and cost, re-planning success, generalization to unseen compositions. *Decision:*
admissibility, accuracy, regret, escalation errors, calibration. *Action:* schema validity, postconditions and the
frame condition met, correctness, latency p50 and p95, side effects. *End to end:* failed and recovered runs,
operations, tokens, latency, cost, robustness to injected tool errors; outcomes in the enterprise domain and on the robot
reported separately. *Data:* diversity, duplication, yield per filter, gain per batch, regression on a general-capability set
scored by code. $S$ is the allocator's internal signal, not the primary outcome; a sensitivity analysis over its
weights and targets is reported.

### 6.5 Splits and sealing the test

Splits are by task family, graph motif, environment seed, tool schema and provenance. Training families: refunds,
cancel or modify, address change; validation set: fresh seeds of the training families; locked test: (a) unseen
motif combinations of the training families (e.g. a retry inside a branch), (b) the two held-back families (ticket
triage, invoice dispute), (c) the robot tasks. The locked test is generated once from a recorded seed, hashed
(SHA-256 of the canonical JSON lines), and the hash is committed to the repository before the first training run;
the generator, the teacher, any judge prompt and the hyperparameter search never see it. Part of the locked test is
written by a person from the policy text alone, without seeing the generator, so that the test and the training
data do not share an author. Exact and near-duplicate prompts across splits (character 5-gram Jaccard ≥ 0.8) stop
the run; they are not silently dropped. The part of the test written by a person is reported separately. The
sandbox's locked test answers the research questions and does not replace another measurement: admitting a trained
model to real work (Neuronium's gate) is decided on people's held-out examples only, and no conclusion about
business processes is drawn without such examples.

### 6.6 Statistics and power

At least three training seeds per arm. All arms answer the same test tasks, so comparisons are paired. Within each
seed, McNemar's exact test. The pooled analysis does not treat tasks of different seeds as independent: each task's
outcome is averaged over seeds, and the 95% interval of the difference comes from a paired bootstrap over tasks
clustered by split group (family × motif); clustering by family alone is impossible, since the lean experiment has
only two. The number of task pairs needed to detect a difference of rates $\delta$ with a share of discordant pairs
$p_d$, a two-sided type I error rate $\alpha$ and power $1 - \beta$ (here $\alpha$ and $\beta$ are the type I and
type II error rates; the normal approximation for McNemar's test) is

$$
n = \frac{\big(z_{1-\alpha/2}\sqrt{p_d} + z_{1-\beta}\sqrt{p_d - \delta^2}\big)^2}{\delta^2}. \tag{21}
$$

**Table 6.** Paired tasks needed at $\alpha = 0.05$ and power 0.8.

| Discordant share $p_d$ | Detectable difference $\delta$ | Tasks |
|---|---|---|
| 10% | 10 points | 77 |
| 20% | 10 points | 155 |
| 20% | 5 points | 626 |
| 30% | 10 points | 234 |

The locked test therefore holds about 250 tasks per part, and a smaller effect is reported as inconclusive, not
absent.

### 6.7 Decision rules

Written before the runs. H1 is supported if `gap` beats `uniform` on the primary outcome with the 95% interval of
the pooled bootstrap above zero and the same sign in every seed; H1′ likewise for `gain` against `gap` at equal
compute. H2 is supported if the lower bound of the 95% interval of the difference in decision accuracy `two` −
`three` is above −3 points. H3, H4 and H5 are decided on their primary comparisons as H1. Every pre-registered
outcome is reported, negative ones included. No results table is filled without a run's logs.

### 6.8 Reporting and reproducibility

For H1, a table of arms with examples, compute (GPU-hours), success, the difference against `uniform` with its
interval, the number of agreeing seeds and McNemar's $p$ per seed; for H2, decision accuracy, regret, escalation
errors, action correctness, end-to-end success, p95 latency and cost per architecture; for H3, success per test
part for the untrained representation and for the trained weights; for H4, yield, success, robustness and
side-effect violations per filter; for H5, success, the general-capability set, rare-failure coverage and the
round of peak per mixture. A figure: $S$ on the validation set against cumulative compute for each allocator, one
line per seed, with the mean and its interval, and a separate marker for the locked-test success of the final
checkpoint. Figures are drawn only from run logs; no simulated curve is shown.

Each run is one configuration file whose hash is the run's id; the data, library versions, seeds and git commit
are recorded; the same configuration gives byte-identical datasets; Syntropy's recipes and training reports
(`syntropy.recipe/1`, `train.json`) record the rest.

### 6.9 The lean first experiment

It tests the cheapest claim first and fits in a day on one 48 GB GPU of the Turing generation (training in fp16,
serving in GGUF), or in several days on a CPU. Sandbox: the refunds and cancel-or-modify families; a validation set
of 200 tasks; a locked test of 250 tasks (unseen motif combinations of the same two families). Base: the open
Qwen3.5-0.8B model, LoRA rank 16, SFT only. Arms: `none`, `fewshot`, `constrained`, `uniform`, `gap-static`, `gap`
(3 rounds of 200 examples); architecture `two`, plus `three` for the decision slices only. Three seeds: 3 trained
allocation arms × 3 seeds + 3 runs of `three` = 12 trainings of 100–200 steps; the untrained arms only answer the
test. **Stop rule:** if `gap` does not beat `uniform` with the interval above zero, the allocation claim is dropped
or narrowed before anything larger runs.

## 7. The pipeline check (not a result)

### 7.1 Setting

On 16 December 2026 the steps of Syntropy's loop ran once, one after another, on real weights: the open Qwen3.5-0.8B model, loaded
text-only, in fp32; 4 CPU cores, 15 GB of memory, no GPU; torch 2.15.0, transformers 5.27.1, TRL 1.20.0, PEFT
0.22.0; llama.cpp from its main branch of the same day. Two toy task families on one refund policy: a decision,
allow or hold (`refund_decision`), and a refund tool call with the right amount (`refund_call`). Steps: measure the
base → plan from the measurement (the example in Section 4.5.1) → synthesize and verify tasks → build the data →
train LoRA adapters → serve (one adapter merged into the base, quantized to GGUF Q4_K_M, 535 MB, and served by
llama.cpp) → measure again. The held-out tasks come from the same families with another seed, and a rule gives
their correct answer. In the run's record the decision role is called `instinct` — its former name; the data and
prompts are the same, and a separate decision adapter was trained. There were no people's or reference data, so the
data were built with `--min-real 0`: training on verified synthetic data only, as the data summaries record
(`synthetic_only`). The synthesized tasks were not kept: they are reproduced deterministically from the plan and the
seed.

### 7.2 What was measured

**Table 7.** The numbers as recorded (intervals: Wilson, 95%; $p$: two-sided sign test over task pairs, which
coincides with McNemar's exact test).

| Run | Examples | Steps | Time | Loss or reward | Held-out tasks: base → trained |
|---|---|---|---|---|---|
| decisions, SFT (LoRA r16, 2 epochs, batch 4) | 83 | 42 | 648 s | loss 3.88 → 0.59 | 32/60 [0.41, 0.65] → 47/60 [0.66, 0.87]; 19 wins, 4 losses, $p = 0.0026$ |
| the same decisions, merged model in GGUF Q4_K_M | — | — | — | — | 50/60 [0.72, 0.91] (no paired base run) |
| tool call, SFT (LoRA r16, batch 4) | 207 (100 seen) | 25 | 1425 s | loss 0.48 → 0.0007 | 1/30 [0.01, 0.17] → 27/30 [0.74, 0.97]; 26 wins, 0 losses, $p \approx 3 \cdot 10^{-8}$ |
| tool call, GRPO from the SFT adapter (4 generations) | 207 | 6 | 485 s | reward 1.0 in every group: no gradient | not measured |
| decisions, GRPO from the base (4 generations) | 83 | 10 | 187 s | reward 0.25 → 1.0; 70% of groups without signal | not measured |

Of the 89 decision tasks and 211 tool-call tasks the plan allotted, 6 and 4 had the same prompt as a held-out task
and were left out when the data were built (defect 2 below).

### 7.3 Defects found

The run's value was the defects it found, all fixed with regression tests:

1. The verifier read only JSON tool calls, but the model writes them as XML. Without the fix, every GRPO reward for
   reflex would have been zero.
2. 6 of the 60 held-out decision tasks and 4 of the 30 tool-call tasks had the same prompt as synthesized
   training tasks. Building the data now leaves out any record whose prompt matches a held-out example, and counts
   them; in the reported run they did not enter training.
3. A misspelt hyperparameter was silently ignored; a recipe now refuses unknown keys.
4. The evaluation kept no per-example verdicts: the paired test was computed, but it cannot be re-checked from the run's record.
5. The trainer said nothing when a reasoning model was trained on answers without reasoning.
6. The trainer said nothing when every sample in every GRPO group got the same reward (no signal).
7. The task family from Syntropy's examples rounded money the way floating-point numbers round, not the way people do (1130.85 less
   10% was expected as 1017.76 instead of 1017.77).

### 7.4 What the run shows and what it does not

It shows that the loop's steps run on real weights and that the checks (intervals, paired verdicts, counting
what was left out, the trainer's warnings) catches errors that would otherwise have distorted an experiment:
defects 1, 2 and 6 would each, on its own, have made a result worthless. It shows nothing about hypotheses H1–H5.
The test tasks come from the same families as the training tasks; there is one seed; there is no baseline but the
untrained base; there are no people's data (the anchor share is zero); a rule decides every decision task, so `rules` is perfect here by
construction. The decision gain may be partly a gain in output format (Section 6.2, constrained decoding). GRPO gave
almost no signal on these families: after SFT the tool-call task was already solved in every group, and on decisions
70% of the groups were uniform — a sign that the toy tasks are too easy for reinforcement learning.

## 8. Discussion and threats to validity

**Internal validity.** *Fitting the validation set.* The allocator reads validation metrics every round: with
few tasks per slice it chases noise, with many rounds it overfits the set. Hence validation and locked-test curves
are reported side by side, the number of rounds is fixed in advance, and the Wilson-interval statuses keep a slice
from being called weak on three cases. *Correlated errors.* A family's generator, reference solver and verifier are
usually written by one person from one reading of the policy; a misreading enters all three, and no measurement
inside the loop can see it. The only defence is an independently written part of the test and people's data.
Teacher and student from one model family share blind spots too. *Holes in verifiers.* Verifiers are
specifications, and specifications have holes; public benchmark verifiers accepted duplicate writes and unrequested
fields [44], and GRPO finds such holes faster than people do. Hence the frame condition (3), mutation testing of
every verifier, and the mutant kill rate reported per family.

**Construct validity.** $S$ aggregates deficits across slices and functions with arbitrary weights and targets;
different weights can reverse a comparison. The primary outcome is therefore end-to-end success with hard
constraints, not $S$. A gain in output format is separated from a gain in policy by constrained decoding.

**External validity.** A test generated by the same generator with another seed measures interpolation inside the
generator's distribution; the pipeline check showed exactly this (Section 7.3, defect 2). The fix removes exact
prompt matches, not the shared author. Claims about business work need people's held-out examples. The sandbox's
families are toys written by the authors, and their policies are rules, which favours rule baselines. One model
family so far. The robot is simulation only; perception will dominate its errors, and the domains share little
beyond the graph syntax. A positive result on the robot would show that the representation and the runtime carry
over, not that weights do, and it gives no ground for a trial on hardware.

**Statistical conclusion validity.** Power is computed in advance (Table 6); each hypothesis has one primary
comparison; at least three seeds. Reinforcement learning with verifiable rewards has produced large gains from
*random* rewards on one model family [79], so any GRPO result is repeated on a second family.

**Judges and verifiers.** Both can be gamed. Judges show position, length and self-preference biases and can be
fooled by a constant or a single token [70–74]; optimizing a learned reward too hard lowers the
true one [75]. Yet the leading tool-data pipelines [20–22] keep a model-based checker in their filters. A
rejecting the judge is justified only if the judge arm of H4 (under a written exception) shows that a judge adds nothing after the verifier; without that arm the question stays open.

**Diversity and collapse.** Rounds of synthetic data narrow the distribution [24]; verification [26] and
accumulated anchors [25] counter it, yet some loops still degrade over rounds [11]. We report diversity and
duplication per round and keep the best checkpoint by validation score, confirmed once on the locked test.

**Security and privacy.** People's data enter only with written permission, sanitized, with consent, retention and
deletion recorded per record; secrets and customers' production data never enter training. The decision journal is
an attack surface (a poisoned verdict trains the model), which is why Neuronium's gate recomputes the origins of the
entries a manifest names and why the critic's calls never become training data. Synthetic tasks can carry injected
instructions; the sandbox's tools are mocks.

**Cost.** Probes for the gain allocator multiply training and measurement (18); a teacher multiplies generation. On
GPUs older than Ampere, training runs in fp16 and serving in GGUF; FP8 serving and bf16 training need newer
hardware.

**Ethics and oversight.** Business decisions learned by reflex stay under the runtime's guards and Neuronium's gate;
nothing trained here is deployed without a person's word; exploration happens only in the sandbox.

## 9. Limitations

No results. The formal model describes the system and is not used as a training objective. The bilevel problem
(11)–(12) is not solved. Statements 2 and 3 concern idealized problems and justify the form of the rules, not their
empirical superiority. The sandbox's families are toys written by the authors, and their policies are rules. One
model family. No people's data yet. The loop's steps are implemented as separate commands; there is no multi-round orchestration yet. The robot is simulation only. The pipeline check used one seed, a CPU and tests
from the same generator.

## 10. Conclusion

We proposed to make target metrics the input of post-training: measure where two Work Models fall short, synthesize
verified tasks there, train, and measure again on data the loop never saw. Every component has prior art, and the
loop itself exists in several forms; what may be new is narrow — allocating a synthesis budget across graph,
decision and action functions by measured gain per unit of compute, with labels only from code, people and
reference data — and it may well not beat simple allocation. The analysis shows that the common gap-proportional
rule is optimal exactly when all slices share one learning-curve shape stretched by the gap, slices do not affect
one another and an example costs the same, and names the measurement that replaces these assumptions. The protocol
is written so that a negative result is unambiguous. The
first step is the lean experiment (Section 6.9): two families, a small base, three seeds, and a stop rule that drops
the allocation claim if allocation by gap does not beat uniform allocation on the locked test.

## Availability

The loop's implemented parts are in the open repository (`syntropy/`, `neuronium/`); the inputs, outputs, logs and
scripts of the pipeline check are in `research/syntropic-learning/smoke-2026-12-16/`; the experiment plan, with the
full data schema and the sandbox's acceptance criteria, is in `research/syntropic-learning/plan.md`. The sandbox,
the allocators other than the gap allocator, and the analysis scripts of Section 6 do not exist yet.

## Appendix A. The data record schema

Every record — synthetic, reference or people's — carries: the format version and an identifier (a hash of the
canonical record); the domain, task family, difficulty (the solver's plan length and branching) and motifs; the
Work Model and the function (graph, decision or action); the operation catalog version; a reference to the initial
state (hidden from the student); the observable context and goal; for a graph, the plan or the edit, for a
decision, the node, the admissible labels and the chosen label(s) (several where several are correct), for an
action, the call(s); the expected and observed outcomes; a reference to the run's event graph; the verifier's id,
version, verdict and reason; per-record metrics (cost, latency, plan length); preference links (chosen and
rejected, and why); the failure class for counterexamples (precondition, permission, timeout, conflict, partial
write, ambiguity); provenance (`human`, `reference`, `synthetic-verified`, `replay`; `judge-filtered` only with the
judge filter switched on), the generator version, the teacher and the seed; the split group (family × motif ×
seed); consent for real traces (`null` for synthetic ones); the version of the model that produced a candidate.
The simulator's truth lives only in the verifier. The student's prompt is built from the observable fields only.

## Appendix B. Proofs

**Statement 1.** Let $\epsilon > 0$ and $M^*_i \in (0, 1]$. (i) The weights $u_i$ are deterministic functions of the
counts, and the largest-remainder method breaks ties between remainders by the order in which the pair (Work Model,
slice) first appears in the input rows; so the same ordered list of rows gives the same plan. (ii) A met slice has
$u_i = 0$, so its raw share $x_i = B u_i / \sum_j u_j = 0$, and its integer part and remainder are zero. The number
of increments handed out by the largest-remainder method, $R = B - \sum_j \lfloor x_j \rfloor$, equals the sum of
the remainders. Each remainder is below 1, so $R$ is smaller than the number of slices with a positive remainder,
if there are any; increments go out in decreasing order of remainder, and a slice with a zero remainder gets none.
If no remainder is positive, $R = 0$. (iii) If at least one slice is not met, it has $u_i > 0$ (Section 4.5.1), so
$\sum_j u_j > 0$, the raw shares sum to $B$, and the largest-remainder method preserves the sum. If every slice is
met, $\sum_j u_j = 0$ and the implementation returns zeros. (iv) Let $u_i > u_j$; then the raw shares satisfy $x_i > x_j$. If $\lfloor x_i \rfloor > \lfloor x_j \rfloor$, then $n_i \ge \lfloor x_i \rfloor \ge \lfloor x_j \rfloor + 1 \ge n_j$. If the integer parts are equal, the remainder of $x_i$ is strictly larger than that of $x_j$, slice $i$
comes before $j$ in the order of increments, and if $j$ gets an increment, so does $i$. ∎

**Statement 2** is proved in Section 4.5.2.

**Statement 3.** *Equal costs.* The value of any allocation $m$ with $\sum_i m_i = Q$ is $F(0) + \sum_i \sum_{j < m_i} \Delta_i(j)$ — a sum of $Q$ increments in which, for each slice, a prefix of the sequence $\Delta_i(0), \Delta_i(1), \ldots$ is taken. Hence $F(m) - F(0)$ is at most the sum of the $Q$ largest elements of the multiset of
all increments $\{\Delta_i(j)\}$. By (b) each slice's increments do not increase, so the $Q$ largest elements (with
ties chosen suitably) form a prefix in each slice, that is, they are realized by some allocation, and the bound is
attained. At each step the greedy algorithm takes the largest of the available increments — the head of one of the
prefixes — and, since the sequences do not increase, that is the next largest element of the multiset; so it
collects the $Q$ largest.

*Different costs.* Allocations with $\sum_i c_i m_i \le C$ are compared. Treat each increment $\Delta_i(j)$ as a
knapsack item of value $\Delta_i(j)$ and weight $c_i$; any integer allocation is a set of items, and its value is at
most the optimum of the fractional knapsack over all items of positive value, $\mathrm{OPT}_{\text{frac}} \ge \mathrm{OPT}_{\text{int}}$. Since $c_i$ is constant within a slice, the ratios $\Delta_i(j)/c_i$ do not increase
within a slice, so the fractional optimum (the greedy choice by ratio while the ratio is positive) takes each
slice's items in order. The greedy algorithm for whole batches takes the same items in the same order and stops
either at the first non-positive ratio — then its value equals $\mathrm{OPT}_{\text{frac}}$ — or at the first item
that does not fit the budget; in the second case the value taken plus the fraction of that item equals
$\mathrm{OPT}_{\text{frac}}$, so the value taken is at least $\mathrm{OPT}_{\text{frac}} - \max_{i,j} \Delta_i(j) \ge \mathrm{OPT}_{\text{int}} - \max_i \Delta_i(0)$, where $\max_{i,j} \Delta_i(j) = \max_i \Delta_i(0)$ by (b). ∎

## Appendix C. Checking the numbers

Sign test for decisions: 19 wins and 4 losses, $p = 2 \sum_{k=0}^{4} \binom{23}{k} 2^{-23} = 0.0026$. For the tool
call: 26 wins and 0 losses, $p = 2 \cdot 2^{-26} \approx 3.0 \cdot 10^{-8}$. Table 6 follows formula (21) with
$z_{0.975} = 1.960$ and $z_{0.8} = 0.842$; for example, with $p_d = 0.2$ and $\delta = 0.1$: $n = (1.960 \cdot 0.447 + 0.842 \cdot 0.436)^2 / 0.01 = 154.6$, rounded up to 155. The plan of Section 4.5.1 follows formula (13) with the
default parameters; it matches the one recorded in `smoke-2026-12-16/plan.json`.

## References

Every entry was checked on its primary page (arXiv abstract or API record, proceedings page, DOI record, or the vendor's documentation) on 16 December 2026, except where marked: "S2" = venue from the Semantic Scholar record only; "partly" = some fields from a secondary listing.

1. Z. Khan, E. Stengel-Eskin, J. Cho, M. Bansal. *DataEnvGym: Data Generation Agents in Teacher Environments with Student Feedback.* ICLR 2025. arXiv:2410.06215.
2. G. Dong, J. Lu, J. Huang, et al. *Agent-World: Scaling Real-World Environment Synthesis for Evolving General Agent Intelligence.* arXiv:2604.18292, 2026 (preprint, work in progress).
3. X. Liang, Z.-Z. Li, Y. Gong, et al. *SwS: Self-aware Weakness-driven Problem Synthesis in Reinforcement Learning for LLM Reasoning.* NeurIPS 2025. arXiv:2506.08989.
4. N. Lee, T. Wattanawong, S. Kim, et al. *LLM2LLM: Boosting LLMs with Novel Iterative Data Enhancement.* ACL 2024. arXiv:2403.15042.
5. G. Ben Melech Stan, E. Aflalo, A. Madasu, V. Lal, P. Howard. *Learning from Reasoning Failures via Synthetic Data Generation.* AAAI 2026, 40(30):25608–25616. doi:10.1609/aaai.v40i30.39757. arXiv:2504.14523. (Multimodal models.)
6. X. Li, Z. Yu, C. Xiong. *Montessori-Instruct: Generate Influential Training Data Tailored for Student Learning.* ICLR 2025. arXiv:2410.14208.
7. S. Kessler, M. Xia, D. Madrigal Diaz, et al. *Towards Active Synthetic Data Generation for Finetuning Language Models.* arXiv:2512.00884 (preprint).
8. I. Kulikov, C. Whitehouse, T. Wu, et al. *Autodata: An agentic data scientist to create high quality synthetic data.* arXiv:2606.25996, 2026 (preprint).
9. A. Zhao, Y. Wu, Y. Yue, et al. *Absolute Zero: Reinforced Self-play Reasoning with Zero Data.* arXiv:2505.03335 (preprint).
10. Y. Zhou, S. Levine, J. Weston, X. Li, S. Sukhbaatar. *Self-Challenging Language Model Agents.* arXiv:2506.01716 (preprint).
11. C. Huang, W. Yu, X. Wang, et al. *R-Zero: Self-Evolving Reasoning LLM from Zero Data.* arXiv:2508.05004 (preprint).
12. E. Zelikman, Y. Wu, J. Mu, N. D. Goodman. *STaR: Bootstrapping Reasoning With Reasoning.* NeurIPS 2022. arXiv:2203.14465.
13. W. Yuan, R. Y. Pang, K. Cho, X. Li, S. Sukhbaatar, J. Xu, J. Weston. *Self-Rewarding Language Models.* ICML 2024, PMLR 235:57905–57923. arXiv:2401.10020.
14. T. Matiisen, A. Oliver, T. Cohen, J. Schulman. *Teacher-Student Curriculum Learning.* IEEE Transactions on Neural Networks and Learning Systems 31(9):3732–3740, 2020. arXiv:1707.00183.
15. X. Chen, J. Lu, M. Kim, et al. *Self-Evolving Curriculum for LLM Reasoning.* arXiv:2505.14970 (preprint; abstract read).
16. M. F. Chen, N. Roberts, K. Bhatia, et al. *Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models.* NeurIPS 2023. arXiv:2307.14430.
17. S. M. Xie, H. Pham, X. Dong, et al. *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining.* NeurIPS 2023. arXiv:2305.10429.
18. Y. Jiang, A. Zhou, Z. Feng, S. Malladi, J. Z. Kolter. *Adaptive Data Optimization: Dynamic Sample Selection with Scaling Laws.* arXiv:2410.11820 (preprint).
19. M. F. Chen, M. Y. Hu, N. Lourie, K. Cho, C. Ré. *Aioli: A Unified Optimization Framework for Language Model Data Mixing.* ICLR 2025. arXiv:2411.05735.
20. Z. Liu, T. Hoang, J. Zhang, et al. *APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets.* NeurIPS 2024 Datasets and Benchmarks. arXiv:2406.18518.
21. A. Prabhakar, Z. Liu, M. Zhu, et al. *APIGen-MT: Agentic Pipeline for Multi-Turn Data Generation via Simulated Agent-Human Interplay.* NeurIPS 2025 Datasets and Benchmarks. arXiv:2504.03601.
22. W. Liu, X. Huang, X. Zeng, et al. *ToolACE: Winning the Points of LLM Function Calling.* ICLR 2025. arXiv:2409.00920.
23. Y. Lyu, C. Wang, H. Zheng, et al. *AgenticQwen: Training Small Agentic Language Models with Dual Data Flywheels for Industrial-Scale Tool Use.* ACL 2026 Industry Track, pp. 535–551. arXiv:2604.21590.
24. I. Shumailov, Z. Shumaylov, Y. Zhao, N. Papernot, R. Anderson, Y. Gal. *AI models collapse when trained on recursively generated data.* Nature 631:755–759, 2024. doi:10.1038/s41586-024-07566-y.
25. M. Gerstgrasser, R. Schaeffer, A. Dey, et al. *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data.* COLM 2024. arXiv:2404.01413.
26. Y. Feng, E. Dohmatob, P. Yang, F. Charton, J. Kempe. *Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification.* arXiv:2406.07515 (abstract read).
27. S. Yao, J. Zhao, D. Yu, et al. *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023. arXiv:2210.03629.
28. B. Xu, Z. Peng, B. Lei, et al. *ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models.* arXiv:2305.18323 (preprint).
29. S. Kim, S. Moon, R. Tabrizi, N. Lee, M. W. Mahoney, K. Keutzer, A. Gholami. *An LLM Compiler for Parallel Function Calling.* ICML 2024, PMLR 235:24370–24391. arXiv:2312.04511.
30. Y. Wu, T. Yue, S. Zhang, et al. *StateFlow: Enhancing LLM Task-Solving through State-Driven Workflows.* COLM 2024. arXiv:2403.11322.
31. O. Khattab, A. Singhvi, P. Maheshwari, et al. *DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines.* ICLR 2024. arXiv:2310.03714.
32. M. Zhuge, W. Wang, L. Kirsch, et al. *Language Agents as Optimizable Graphs.* ICML 2024. arXiv:2402.16823.
33. S. Hu, C. Lu, J. Clune. *Automated Design of Agentic Systems.* ICLR 2025. arXiv:2408.08435.
34. J. Zhang, J. Xiang, Z. Yu, et al. *AFlow: Automating Agentic Workflow Generation.* ICLR 2025 (oral). arXiv:2410.10762.
35. G. Zhang, L. Niu, J. Fang, et al. *Multi-agent Architecture Search via Agentic Supernet.* ICML 2025. arXiv:2502.04180.
36. M. Zhang, W. Liu, T. Shen, et al. *FlowSteer: Towards Agents Designing Agentic Workflows via Reinforced Progressive Canvas Editing.* NeurIPS 2026. arXiv:2602.01664.
37. Y. Liu, X. Peng, J. Cao, et al. *ToolGate: Contract-Grounded and Verified Tool Execution for LLMs.* arXiv:2601.04688, 2026 (ACL 2026 per S2).
38. M. He, A. Desai, S. Malik, A. Gupta. *Soteria: Formally Verified Planning with Runtime Enforcement for Safe LLM Agents.* NeurIPS 2026 (oral). arXiv:2611.17880.
39. R. Wang, J. Huang, P. Wang, et al. *Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory.* NeurIPS 2026. arXiv:2606.06523.
40. S. Kang, T. Yu, S. J. Hwang. *PolicyGuide: From Guarding One Action to Guiding the Whole Workflow for Policy-Compliant LLM Agents.* NeurIPS 2026 Workshop. arXiv:2608.19861.
41. H. Wang, C. M. Poskitt, J. Sun. *AgentSpec: Customizable Runtime Enforcement for Safe and Reliable LLM Agents.* ICSE 2026, pp. 2938–2950. arXiv:2503.18666.
42. E. Debenedetti, I. Shumailov, T. Fan, et al. *Defeating Prompt Injections by Design.* arXiv:2503.18813 (SaTML 2026 per S2).
43. T. Shi, J. He, Z. Wang, et al. *Progent: Securing AI Agents with Privilege Control.* arXiv:2504.11703 (preprint).
44. R. Abrich. *Finding Side-Effect Loopholes in AppWorld and WorkArena Verifiers.* NeurIPS 2026 Workshop. OpenReview uR6EWsGE48.
45. S. Yao, N. Shinn, P. Razavi, K. Narasimhan. *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains.* ICLR 2025. arXiv:2406.12045.
46. V. Barres, H. Dong, S. Ray, X. Si, K. Narasimhan. *τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment.* ICML 2026. arXiv:2506.07982.
47. H. Trivedi, T. Khot, M. Hartmann, et al. *AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents.* ACL 2024. arXiv:2407.18901.
48. S. G. Patil, H. Mao, F. Yan, et al. *The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models.* ICML 2025. OpenReview 2GmDdhBdDk.
49. R. S. Sutton, D. Precup, S. Singh. *Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning.* Artificial Intelligence 112(1–2):181–211, 1999. doi:10.1016/S0004-3702(99)00052-1.
50. T. G. Dietterich. *Hierarchical Reinforcement Learning with the MAXQ Value Function Decomposition.* arXiv:cs/9905014, 1999 (journal version not checked).
51. J. Andreas, D. Klein, S. Levine. *Modular Multitask Reinforcement Learning with Policy Sketches.* ICML 2017. arXiv:1611.01796.
52. L. E. Erdogan, N. Lee, S. Kim, et al. *Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks.* ICML 2025. arXiv:2503.09572.
53. W. Shen, C. Li, H. Chen, et al. *Small LLMs Are Weak Tool Learners: A Multi-LLM Agent.* arXiv:2401.07324.
54. D. Yin, F. Brahman, A. Ravichander, et al. *Agent Lumos: Unified and Modular Training for Open-Source Language Agents.* ACL 2024. arXiv:2311.05657.
55. P. Li, S. Zhang, Y. Zhang, S. He, D. van Dijk, R. Ying. *MoRSE: Task-Oriented Multi-Agent System with Mixture of Role-Subtask Experts.* arXiv:2608.09251, 2026 (preprint).
56. J. Peng, Y. Liu, R. Zhou, et al. *HiPER: Hierarchical Reinforcement Learning with Explicit Credit Assignment for Large Language Model Agents.* ICML 2026. arXiv:2602.16165.
57. A. Prasad, A. Koller, M. Hartmann, et al. *ADaPT: As-Needed Decomposition and Planning with Language Models.* NAACL 2024 (Findings). arXiv:2311.05772.
58. Y. Zeng, Y. Wu, Y. Zhang, et al. *When Does Multi-Agent RL Improve LLM Workflows? Workflow, Scale, and Policy-Sharing Tradeoffs.* arXiv:2605.24202, 2026 (preprint; abstract read).
59. M. Ahn, A. Brohan, N. Brown, et al. *Do As I Can, Not As I Say: Grounding Language in Robotic Affordances.* Proc. 6th Conference on Robot Learning, PMLR 205:287–318. arXiv:2204.01691.
60. W. Huang, F. Xia, T. Xiao, et al. *Inner Monologue: Embodied Reasoning through Planning with Language Models.* Proc. 6th Conference on Robot Learning, PMLR 205:1769–1782. arXiv:2207.05608.
61. J. Liang, W. Huang, F. Xia, et al. *Code as Policies: Language Model Programs for Embodied Control.* ICRA 2023 (venue per S2). arXiv:2209.07753.
62. B. Liu, Y. Jiang, X. Zhang, et al. *LLM+P: Empowering Large Language Models with Optimal Planning Proficiency.* arXiv:2304.11477.
63. A. Z. Ren, A. Dixit, A. Bodrova, et al. *Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners.* CoRL 2023. arXiv:2307.01928.
64. M. Alshiekh, R. Bloem, R. Ehlers, et al. *Safe Reinforcement Learning via Shielding.* AAAI 2018 (venue per S2). arXiv:1708.08611.
65. Z. Ravichandran, A. Robey, V. Kumar, G. J. Pappas, H. Hassani. *Safety Guardrails for LLM-Enabled Robots.* IEEE Robotics and Automation Letters (per S2). arXiv:2503.07885.
66. C. Wang, S. Hasler, D. Tanneberg, et al. *LaMI: Large Language Models for Multi-Modal Human-Robot Interaction.* CHI 2024 Extended Abstracts (per S2). arXiv:2401.15174.
67. J. Hwang, S.-E. Hong, J. Seon, H. Kang. *How Does a Virtual Agent Decide Where to Look? Symbolic Cognitive Reasoning for Embodied Head Rotation.* SIGGRAPH Asia 2025. arXiv:2508.08930.
68. A. Z. Ren, J. Clark, A. Dixit, et al. *Explore until Confident: Efficient Exploration for Embodied Question Answering.* RSS 2024. arXiv:2403.15941.
69. L. Zheng, W.-L. Chiang, Y. Sheng, et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.05685.
70. P. Wang, L. Li, L. Chen, et al. *Large Language Models are not Fair Evaluators.* ACL 2024. arXiv:2305.17926.
71. A. Panickssery, S. R. Bowman, S. Feng. *LLM Evaluators Recognize and Favor Their Own Generations.* NeurIPS 2024. arXiv:2404.13076.
72. S. Tan, S. Zhuang, K. Montgomery, et al. *JudgeBench: A Benchmark for Evaluating LLM-based Judges.* ICLR 2025. arXiv:2410.12784.
73. X. Zheng, T. Pang, C. Du, et al. *Cheating Automatic LLM Benchmarks: Null Models Achieve High Win Rates.* ICLR 2025. arXiv:2410.07137.
74. Y. Zhao, H. Liu, D. Yu, et al. *One Token to Fool LLM-as-a-Judge.* arXiv:2507.08794 (preprint).
75. L. Gao, J. Schulman, J. Hilton. *Scaling Laws for Reward Model Overoptimization.* ICML 2023. arXiv:2210.10760.
76. H. Lee, S. Phatale, H. Mansoor, et al. *RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback.* ICML 2024, PMLR 235:26874–26901. arXiv:2309.00267.
77. N. Lambert, J. Morrison, V. Pyatkin, et al. *Tülu 3: Pushing Frontiers in Open Language Model Post-Training.* COLM 2025. arXiv:2411.15124.
78. Z. Shao, P. Wang, Q. Zhu, et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300, 2024.
79. R. Shao, S. S. Li, R. Xin, et al. *Spurious Rewards: Rethinking Training Signals in RLVR.* arXiv:2506.10947 (preprint).
80. R. Houthooft, X. Chen, Y. Duan, J. Schulman, F. De Turck, P. Abbeel. *VIME: Variational Information Maximizing Exploration.* NIPS 2016. arXiv:1605.09674.
81. J. Schmidhuber. *Driven by Compression Progress: A Simple Principle Explains Essential Aspects of Subjective Beauty, Novelty, Surprise, Interestingness, Attention, Curiosity, Creativity, Art, Science, Music, Jokes.* Dagstuhl Seminar Proceedings 09291, 2009. doi:10.4230/DagSemProc.09291.14.
82. P. Grünwald. *A tutorial introduction to the minimum description length principle.* arXiv:math/0406077, 2004; chapters 1–2 of *Advances in Minimum Description Length*, MIT Press, 2005.
83. N. Tishby, F. C. Pereira, W. Bialek. *The information bottleneck method.* arXiv:physics/0004057, 2000; Proc. 37th Allerton Conference, 1999, pp. 368–377 (venue and pages: partly).
84. K. V. Anokhin. *The Cognitome: Seeking the Fundamental Neuroscience of a Theory of Consciousness.* Neuroscience and Behavioral Physiology 51(7):915–937, 2021. doi:10.1007/s11055-021-01149-4. Russian original: Журнал высшей нервной деятельности им. И. П. Павлова 71(1):39–71, 2021, doi:10.31857/S0044467721010032.
85. R. Rafailov, A. Sharma, E. Mitchell, et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* arXiv:2305.18290.
86. K. Ethayarajh, W. Xu, N. Muennighoff, D. Jurafsky, D. Kiela. *KTO: Model Alignment as Prospect Theoretic Optimization.* arXiv:2402.01306.
87. E. J. Hu, Y. Shen, P. Wallis, et al. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
88. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314.
89. Pollen Robotics and Hugging Face. *Reachy Mini documentation: hardware datasheet and simulation guide* (SDK `reachy-mini` 1.16.0). https://huggingface.co/docs/reachy_mini, read 2026-12-16.
