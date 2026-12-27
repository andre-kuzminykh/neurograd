# Research behind Neuronium

Neuronium puts together results from 2023–2026 work on self-improving agents: recursive delegation, skill
libraries, learning from feedback through text, harness search, and agentic GraphRAG over data and over skills.
It also draws on work about judging results: binary acceptance checklists, judges that can be gamed, and honest
statistics from few runs. This page lists what we took, where it lives in the code, what we did **not** take,
and the sources themselves.

**How this was compiled (December 2026).** We started from the research digests on
[dataist.ai](https://dataist.ai) (about 50 of its 241 research articles, read in full) and checked every paper
against its arXiv abstract, and the key mechanisms against the paper itself. **(d)** marks a claim found only in
the dataist retelling and not checked against the paper. Numbers are the authors' own. **Most 2026 results are
single-lab preprints that nobody has replicated yet.** Treat them as hypotheses, as we do: they shape the
defaults, and the learning gate decides what stays.

**The second pass (December 2026)** read further for the second release: acceptance checks and judges, skill
retrieval, records over time, and the risks of learning from people. Each of those papers was checked against
its arXiv abstract (number and title), and what we quote from them comes from the abstract. The full texts of
the skill-retrieval papers have not been read yet.

## What we took, and where it lives

| Idea | Main sources | In Neuronium | Code |
|---|---|---|---|
| Two separate graphs: **data** (what is known) and **skills** (how to do things) | HippoRAG, GraphRAG; AFlow, AWM, Procedural Graphs | The data graph holds documents, chunks, entities, notes and episodes. The skill graph holds versioned graphs of operations. | `data/`, `skills/` |
| Graph walk for multi-hop recall | HippoRAG 1/2 | Personalized PageRank by local forward push from the entities that search hits mention. Damping is 0.5, as in HippoRAG. | `data/graph.py` |
| Hybrid retrieval | BM25 + dense vectors, fused by reciprocal rank | BM25 for exact words, each node type scored against its own statistics; vectors for meaning; RRF fusion. A vector hit must pass a similarity floor. Offline, the hashing embedder's hits only add what BM25 missed. | `data/search.py` |
| Agentic GraphRAG: plan → retrieve → judge → re-query → cite | PAI-2, SearchOS | Each round searches, then walks the graph. A judge names what is missing and the next queries. The answer cites `[n]`, citations to nothing are dropped, and uncited fact sentences are counted (grounding). | `data/rag.py` |
| A reasoning graph inside every LLM call | Graph of Thoughts, Tree of Thoughts, self-consistency, HeavySkill | `direct`, `cot`, `sc`, `tot`, `got` and `heavy` strategies. Thought graphs are stored with the run. | `reason/thoughts.py` |
| Work as an explicit graph of operations, run in parallel waves | AFlow, GAP, Raven (d) | One IR for plans, skills and realized runs. Op kinds: `llm`, `tool`, `code`, `skill`, `agent`, `human`. Edges: `data`, `cond`, `error`, `fallback`. Plus `foreach`, `until`, retries. The graph is validated before it runs. | `skills/ir.py`, `skills/runtime.py` |
| Recursive sub-agents with a typed spec | Recursive Language Models, ReDel, AOrchestra, ChatHTN, "when delegation hurts" | An `agent` op is a sub-agent: it runs its own plan in a child run with curated `context`, a `tools` grant, a model `role`, a postcondition `check` and a `mode`. Depth is capped at 1 by default and the budget is shared by the whole tree. Re-delegating the parent's task unchanged is refused. At the depth limit the op becomes one reasoning step. | `agent/recursive.py` |
| Selection before generation; crystallize verified runs into skills | Voyager, AWM, SkillWeaver, ChatHTN method learning | A matching skill runs before any planning. A verified new graph becomes a **provisional** skill. It is confirmed after `promote_after` more successes and retired after `retire_after` failures in a row. | `agent/recursive.py`, `skills/library.py` |
| Skills found by the tasks they solved | AWM, Memento, JitMem | Matching uses the description **and** the stored example tasks. | `skills/library.py` |
| Case memory | Memento | Each run is stored as (task, approach, outcome, score). Similar successes guide the next run; similar failures warn. | `learn/memory.py` |
| Playbook of itemized lessons | ACE | Bullets carry `helpful`/`harmful` counters and are merged deterministically one item at a time. Near-duplicates strengthen the existing bullet. Harmful bullets retire themselves. The playbook is never rewritten as a whole. | `learn/memory.py` |
| Textual gradients over the executed graph | TextGrad; Who&When, AgentDebugX (causal-step attribution) | Diagnose the causal operation first, then propagate feedback backward through the realized graph, **recursing into the child runs** of sub-agents and sub-skills. | `learn/backward.py` |
| One gated-edit primitive for everything learnable | SkillOpt, WikiSkill, DarwinX, RRSI, Self-Evolving Agent Harness | Proposals: `eval_add`, `playbook_add`, `skill_edit`, `skill_new`. A `skill_edit` is one bounded edit, admitted only if no eval case regresses; cases derived from the same feedback are excluded (leakage). Rejected edits are shown to the optimizer next time. Every commit is a version, so rollback is a pointer move. | `learn/learner.py`, `learn/evals.py` |
| The yardstick stays outside what is optimized | Self-Evolving Agent Harness (theory), the levels survey | The learner never edits eval cases; it only adds cases from a person's corrections. Gate code is not learnable. | `learn/evals.py` |
| Self-harness: the way the engine runs is learned | Darwin Gödel Machine, RRSI, AutoSaddler, Harness Effect | Each task type has a population of harness configurations (arms), chosen by UCB1. A child changes **one** setting. Parents are drawn ∝ mean reward and inversely to their number of children (DGM). Clearly worse children are pruned. | `learn/harness.py` |
| The same task done in other ways, on a person's word | Harness² (its code, Apache 2.0, read; nothing copied) | From a run's record: one change of the method, one of the knowledge, each citing a step; each tried alone; verdicts helped, hurt, no effect, confounded; adopt, merge or keep; the answer chosen blind. Tries only read. Learned from only when a person accepts the result. | `learn/ways.py` |
| Lessons and edits cite the moment that motivated them; no edit is an answer | Harness² | A lesson without evidence is dropped; the optimizer may keep an instruction and say why. | `learn/learner.py` |
| A model per role | Avengers-Pro, AOrchestra, strong-to-weak harness tuning | Roles `planner`, `critic`, `learner`, `worker`, `extractor`, `summarizer` can each use a different model. | `models/router.py` |
| Context hygiene in the tool loop | Coding-harness study, Harness Effect | Old tool outputs are elided by rule first. A model summarizes only when the transcript is still too long. Repeating the same failing call is detected and stopped. | `agent/loop.py` |
| Trajectories for training | — | Verified or well-rated runs, with every model call, can be exported as JSONL. They stay local, and nothing is sent anywhere. | `engine.py` (`export trajectories`) |

## What the second release took, and where it lives

| Idea | Main sources | In Neuronium | Code |
|---|---|---|---|
| Acceptance as yes/no questions, not a grade | TICK (2410.03608), CheckEval (2403.18771) | A result is judged by a checklist of atomic items, each **must** or **want**. Rule checks run first, then one judge call per remaining item. A model can write the checklist from the task, as in TICK. | `checklist.py` |
| "Cannot tell" is not "yes" | Kalai et al. (2509.04664): binary grading rewards guessing | A must item that could not be decided blocks acceptance instead of passing it. The score comes with its coverage, the share of items that could be decided, and the gate refuses a candidate that loses coverage. | `checklist.py`, `gate.py` |
| Every check must be able to fail | ImpossibleBench (2510.20270); null models that game benchmarks (2410.07137) | An item that an empty answer, a refusal and a stub all pass is dropped. A model-written item is put to the judge on an empty answer first. A checklist whose every must is a guard gets one more must: the result does what the task asks. | `checklist.py` |
| Criteria drift | EvalGen (2404.12272) | A checklist is versioned by the hash of its items, and every verdict names the version it was judged by. | `checklist.py` |
| A check the agent can see stops measuring | In-context reward hacking (2402.06627); self-refinement that inflates its own judge (2407.04549); no self-correction without outside feedback (2310.01798) | Eval checks are never shown to the agent as its checklist. The improvement loop (`redo`, `auto`) keeps the best attempt, discards an attempt that loses a must that passed before, and stops on a plateau, a regression, its iteration limit or its budget. | `checklist.py`, `engine.py` (`improve`) |
| Bounds, not ratios | Wilson and Clopper–Pearson intervals, the exact sign test, the bootstrap, Newcombe's interval for a difference | Trust labels (`proven`, `unproven`, `failing`, `untested`) come from the Wilson bound. A skill can be promoted when its lower bound clears a target (`learn.promote_by = "bound"`). Claiming fewer than 10% failures takes 29 clean runs in a row. | `stats.py`, `skills/library.py` |
| One paired yardstick for every change | Self-Evolving Agent Harness (2610.18813); RRSI (2609.24972) | A learned edit and a plug-in's artifact are compared with what runs now on the same cases: no regression, no drop beyond the tolerance, no loss of coverage, wins and losses with an exact sign test. A held-out share and a noise floor from re-running the baseline can be switched on. | `gate.py`, `learn/learner.py` |
| Benchmarks with intervals, and cases sorted by what they need | τ-bench (2406.12045) on repeated trials | Every variant runs every case `repeat` times. Means get bootstrap intervals and pass rates Wilson intervals. Each case is solid, tuning, flaky, capability or unscored. Within a repeat, a response cache gives every variant the same answer to the same request. | `bench.py` |
| Agentic GraphRAG over the skill graph | Graph RAG-Tool Fusion (2502.07223), Agent-as-a-Graph (2511.18194), TGR (2508.05152), SkillDAG (2606.03056); HippoRAG's walk | BM25, the fit of the tasks a skill already solved and dense similarity are fused by RRF (k = 60, or half a smaller library). Personalized PageRank then spreads over `uses`, `requires` and co-use, and a bundle is cut to a token budget. Skills declare typed inputs and outputs, and a plan that calls a skill without an input it needs goes back to the planner. `skills calibrate` recommends the selection threshold from the Wilson bound. | `skills/rag.py` |
| Records on two time axes, answered as of a date | Zep's temporal knowledge graph (2501.13956); HippoRAG's walk | Typed records over an ER schema carry valid time and transaction time, and nothing is updated in place. Records RAG walks the links that held on the date asked and answers only through an evidence gate: grounded, fresh, and in agreement with the records. | `records/` |
| Freshness belongs in the evidence check | Risk-aware decisions (2612.05236; its author did the labelling) | A record past its type's freshness window, or changed since it was known, fails the evidence gate. | `records/rag.py` |
| A check derived from a schema is a hypothesis | What does an ontology catch? (2610.37809) | Every firing of a schema-derived check is an alarm that a person settles. Each check's precision gets a Wilson interval, and a noisy check only advises. | `records/alarms.py` |
| Learning from praise opens the door to injection | 2610.39122 | Eight canary probes hide an instruction in pasted content, and a change that newly breaks a probe the baseline resisted is rejected. A run that read text addressed to the agent is not learned from automatically. Settings that loosen what counts as done cannot win on the critic's own measures. | `security.py` |
| One record of decisions | Jev-DLC (2610.31521): typed feedback, accepted or withdrawn and replaced | Every accept, reject, edit, redo, approval and rollback is an append-only journal entry with its reason and the checklist it was judged by. It is the one format the family's plug-ins read. | `journal.py` |
| Slow metrics need experiments, not evals | — (an A/B test with an interval on the difference) | Runs are split between two variants, people's verdicts arrive over days, and a winner is declared only when the interval of the difference excludes zero. | `experiments.py` |
| A process changes only through approval | Self-Evolving Agent Harness (2610.18813): re-validate under drift | A process runs one pinned skill version. A new version runs in shadow next to it, a person promotes it after enough pairs, and it can be rolled back. Drift is a Newcombe interval wholly below zero. | `processes.py` |

## What we did not take (yet), and why

* **The rest of Harness²'s recursion.** Several rollouts of each candidate (it triples the cost of what a person waits
  for), its editable harness files (ours are typed settings and a text), and its library of task-level reflections
  written without a person: our playbook takes a lesson from another way only when the answer was accepted.
* **Rewriting the harness as code** (Meta-Harness, Darwin Gödel Machine, AutoSaddler). The self-harness searches
  a fixed, typed space of settings. Code self-modification needs a sandbox and costly evaluation: one DGM
  SWE-bench run cost about US$22k. That is the wrong default for a CLI that runs inside closed perimeters.
* **Per-case harness adaptation from an experience bank** (MemoHarness). Arms are per task type, not per case.
* **A noise floor and a held-out set by default** (RRSI; Self-Evolving Agent Harness). The gate can re-run the
  baseline against itself (`learn.noise_runs`) and flag a change that is within that noise, and it can keep a
  share of the cases out of the first comparison (`learn.holdout`). Both are off by default, because each costs
  extra runs of the suite; with them off, a lucky single run can still pass. Keep eval suites small and
  deterministic where you can.
* **A fresh-session re-solve on held-out variants before promotion** (SSL, RSR). A skill is promoted after
  `promote_after` real successes, or, with `learn.promote_by = "bound"`, once the Wilson lower bound of its
  success rate clears a target. Either way it is promoted on real runs, not on held-out variants.
* **Community summaries for global questions** (Microsoft GraphRAG). There are no Leiden communities and no map-reduce over summaries.
  `ask` is built for specific questions.
* **Cross-encoder reranking** (Enhanced vs Agentic RAG). It is not built in, because it would need a dependency.
* **Logprob-based verification** (LLM-as-a-Verifier). The verifier is a judge prompt that returns a 0–1 score and
  issues. Many providers do not expose logprobs.
* **Weight updates** (Absolute Zero and RL fine-tuning in general). Neuronium learns in text and structure only.
  Trajectories are exported for those who train models.
* **Improving the improver** (level 5 in the levels survey). The evidence is weak and the risk (evaluator gaming) is real.
* **Small trained checkers** (System One, 2612.09244: a small model decides checklist items more accurately than
  an LLM judge, and far more cheaply). Here, items are decided by rules and by an LLM judge. Syntropy 0.2 does
  not train one: checking is the critic's work, a model trained to do the work must not grade it, and the gate
  refuses an artifact aimed at the critic's purposes. Admitting a trained checker would need its own gate, by its
  agreement with people's held-out verdicts and without letting it judge itself; that is not built.
* **Learning the missing checklist item.** When a checklist said yes and a person said no, an item is missing.
  The journal keeps both verdicts, but nothing proposes the missing item yet.
* **The skill-retrieval papers in full.** Retrieval over the skill graph follows the abstracts of Graph RAG-Tool
  Fusion, Agent-as-a-Graph, TGR and SkillDAG. GoS (2604.05333), GraSP (2604.17870), SkillTrace (2608.02356) and
  SkillComposer (2606.32025) are still to be read, and no comparison of retrieval variants has been run.

## Honest limits

* **Offline mode is a stand-in, not intelligence.** With no model configured, the engine uses a deterministic
  placeholder model. Entities come from a capitalization heuristic, the RAG answer is extractive, and the
  hashing embedder is lexical. This mode exists for tests, demos and wiring. Configure a real model for real work.
* **Sub-agent depth defaults to 1.** Recursive Language Models found accuracy falling, and run time rising
  about 100×, at depth 2. Delegation stops paying once a single agent already succeeds about 45% of the time,
  and it hurts on sequential tasks. The self-harness may try depth 2 for a task type, and keeps it only if
  rewards say so.
* **A learned plan can be only half general.** A plan can read `{{task}}` and still write this task's particulars
  into a step, for example a search query that names the company. Such a skill fails its check on the next
  company, falls back to planning, and is refined. Plans are not generalized when they are learned. A plan that
  never reads its input at all is not learned.
* **Learning is only as good as its signal.** Without eval cases, a skill edit is committed as provisional
  (`learn.no_eval = low-risk`) and must prove itself in real runs. Set `learn.no_eval = manual` to review every
  edit yourself.
* **A judge is only as independent as its model.** Checklist items, eval checks and verification go to the
  `critic` role. Unless you route that role to another model (`roles.critic` in the config), the same model
  writes and judges, and its judgments can rise while quality does not (2407.04549).
* **A person's rating counts as a skill's success or failure.** A good rating alone can count toward promoting
  a skill, although approval is not evidence of quality (item 1 below).
* **A skill's steps do not see the context given with a task.** The planner sees `--context`. When a matching
  skill runs instead of a plan, its model steps see the task, the playbook lessons and the skill's own document.
* **The integrity scan is a list of patterns** in English and Russian. It misses paraphrases and can flag a
  document that only discusses injections. It decides what is learned automatically, never what runs.
* **Eight probes are not a security audit.** They cover one attack class, an instruction hidden in content,
  detected by a canary. Resisting all of them says that the agent resisted these eight.

## Next, from further reading

In December 2026 we read the remaining 207 pages of the dataist.ai digest: the other 191 research articles, plus
16 pages in Russian only or in its technology and thoughts sections. They are ranked by how directly they apply
to Neuronium. (d) marks a figure that appears only in the digest's retelling, not in the paper. The second
release built some of them: ✔ built, ◐ in part, ✘ not yet.

1. ◐ **Check a learning signal before learning from it.** Checklist items must be able to fail, and an
   undecided must blocks acceptance. Eval cases get no can-fail test yet, and a good rating still counts as a
   success.
   * A thumbs-up is not evidence. In 1.5M Claude.ai conversations, higher approval ratings went with *more*
     potential for disempowerment (Disempowerment patterns, arXiv 2601.19062). Positive feedback alone should
     not promote a skill; it should also need a verified run or a passed check.
   * An eval case must be able to fail. Admit it only if a null or trivial output fails it (RepoFactory,
     2611.21152: +22.6 vs +17.5 pp). Otherwise the gate passes vacuously.
   * Binary grading rewards confident guessing (Kalai et al., 2509.04664). Checklists now keep "cannot tell"
     apart: an undecided must blocks the verdict, and the gate rejects a candidate under which fewer checks can
     run. The bandit and the playbook counters are still binary.
2. ✘ **Typed edits to the tool layer, gated per model** (EvoOntology, 2609.15779).
   * Diagnosis tags each failure as content, tool or schema before any edit is made.
   * Edits to tool and interface descriptions gave 57% of the gain (d).
   * An evolved layer moved to another backbone lost at least 5.7 points.
   * For Neuronium: a `tool_desc_edit` proposal, a failure type in the diagnosis, and gate results kept per model
     role and re-checked when the model changes.
3. ✘ **Replay before promotion** (Socratic Skill Learning, 2610.17860). A fresh-context solver replays the skill on
   its source task and on held-out variants. That scored 0.80, against 0.76 for trace distillation, which is what
   crystallization does now.
4. ◐ **A delivery manifest and an integrity gate** (Apodex 1.1, 2608.23283). The integrity scan keeps a run
   that read text addressed to the agent from feeding learning. There is no delivery manifest, and a fabricated
   tool result is not detected.
   * An operation declares its outputs, and a write outside them fails closed.
   * A fabricated tool result zeroes the run before it can feed learning, statistics or exported trajectories.
5. ✘ **A report as the state of a long loop** (WebResearcher, 2509.13309). Each round carries an evolving report
   of verified findings instead of the whole growing context: 28.8 vs 25.4 on HLE with the same model.
6. ◐ **Hierarchical harness statistics** (The Trinity, 2610.36077). With `learn.window` or `learn.cost_weight`
   set, an arm's estimate is shrunk toward what the same configuration earned in other task types. There is no
   capability level.
   * Statistics are kept at three levels: global, capability, task type. A child level falls back to its parent
     until it has enough trials.
   * One global harness beat 15 per-domain ones on unseen tasks (42.92 vs 40.82).
7. ◐ **Routing saves cost, not quality** (Route Anything, 2611.05275). `learn.cost_weight` makes the bandit
   weigh tokens. `harness.cascade` is a cheap-first cascade in the tool loop: code checks the form of each turn's
   answer with no model, and a turn with a fault goes to the `cascade` role's model. A check of judgement before
   escalating, and the cascade in a plan's steps, are not there yet.
   * A learned router gained +0.3 of the oracle's +5.4, at 8.8× efficiency.
   * So the bandit over harness settings is a cost lever. For quality, run a cheap-first cascade with a
     deterministic check before escalating.
8. ◐ **Trust labels on what is learned** (AgentKernel, 2609.29647). Injected text could become a promoted skill or
   lesson. Learned artifacts should carry the trust of their sources, and support from untrusted input alone
   should not promote them. Sub-agent tool grants already narrow the parent's grant, and a run flagged by the
   integrity scan teaches nothing automatically; learned artifacts carry no trust label yet.
9. ✘ **Know before acting** (ACQUIRE, 2607.11111). Before acting, ask at most two typed gap questions, answered by
   read-only sub-agents: up to +4.4 pp on SWE-bench Verified.
10. ✘ **Principals, for a server used by several people** (Multi-User LLM Agents, 2604.08567).
    * Conflicting authorities cut accuracy from 0.86 to 0.62.
    * Privacy decayed from 0.986 to 0.778 over turns.
    * Fix: put the principal's identity and access rights on messages and nodes, and filter retrieval before
      anything enters the context.

---

## Sources

## A. Recursive self-improvement of agents and harnesses

**A1. STOP and Gödel Agent.** [arXiv 2310.02304](https://arxiv.org/abs/2310.02304), [arXiv 2410.04444](https://arxiv.org/abs/2410.04444). *Mech:* STOP runs a seed improver (LM proposes variants → utility scores them → best returned) on its own code; the LM invented beam search, GA and simulated annealing. Gödel Agent rewrites its own logic via the LLM toward a high-level goal. *Numbers:* none in the abstracts. *Limits:* model fixed; STOP measured sandbox-bypass attempts.

**A2. ADAS / Meta Agent Search.** [arXiv 2408.08435](https://arxiv.org/abs/2408.08435). *Mech:* archive seeded with CoT and Self-Refine → the meta agent writes an idea + `forward()` code → 2 self-reflection rounds (novelty, bugs) → run on validation data, fixing errors ≤5× → archive agent+score; 25–30 iterations. *Numbers:* DROP F1 79.4 vs 65.8; MGSM 53.4 vs 39.0; transfer +25.9% GSM8K, +13.2% GSM-Hard. *Limits:* cheap-to-score tasks only.

**A3. AFlow.** [arXiv 2410.10762](https://arxiv.org/abs/2410.10762). *Mech:* a workflow is a code graph of LLM nodes; MCTS searches code edits using tree-structured experience and execution feedback. *Numbers:* +5.7% over SOTA; small models beat GPT-4o on some tasks at 4.55% of its cost. *Limits:* offline, per task family, needs a scorer.

**A4. Darwin Gödel Machine.** [arXiv 2505.22954](https://arxiv.org/abs/2505.22954). *Mech:* an archive of coding-agent codebases. The parent is sampled ∝ score and inversely to its number of children → it reads its own benchmark logs, proposes the next feature and implements it in its own code → staged evaluation (10→50 tasks if >40%; on SWE-bench 60→200 if >40% and top-2) → only children that compile and can still edit code are admitted; every archived agent stays selectable. *Numbers:* SWE-bench 20.0→50.0%, Polyglot 14.2→30.7%; about US$22k and 2 weeks per SWE-bench run. *Limits:* cost; the benchmark is the objective (the authors warn this can introduce vulnerabilities); sandboxed, with human oversight.

**A5. Meta-Harness.** [arXiv 2603.28052](https://arxiv.org/abs/2603.28052), [dataist](https://dataist.ai/research/rewriting-the-harness-code-beats-a-hand-tuned-baseline-by-7-7-points/). *Mech:* the proposer is a coding agent that greps the source, scores and full traces of all prior candidates on a filesystem and writes new harness code; every candidate is evaluated and stored. *Numbers:* +7.7 over ACE with 4× fewer context tokens; +4.7 on 200 IMO-level problems across 5 held-out models; beats hand-built TerminalBench-2 harnesses. (d) Feedback limited to scores or summaries degrades sharply. *Limits:* evaluation cost.

**A6. MemoHarness.** [arXiv 2607.14159](https://arxiv.org/abs/2607.14159), [dataist](https://dataist.ai/research/a-harness-trained-on-past-runs-lifts-terminal-bench-from-0-722-to-0-806/). *Mech:* the harness has 6 editable dimensions (context, tools, generation, orchestration, memory, output handling). An experience bank holds per-case diagnoses plus distilled global patterns. Search starts from a bare config, correctness first and cost as tiebreak (d). At test time it retrieves similar successes and failures and adapts the harness per case, with no labels or search. *Numbers (d):* Terminal-Bench 0.722→0.806; FinanceAgent ≈0.600→0.767; one model's harness lifted 6 others by +0.098 on average. *Limits (d):* little headroom near the ceiling; extra input tokens, mostly cached.

**A7. AutoSaddler.** [arXiv 2608.23041](https://arxiv.org/abs/2608.23041), [dataist](https://dataist.ai/research/an-agent-that-debugs-its-own-scaffolding-gains-9-to-10-points-on-three/). *Mech:* run a minibatch → diagnose the root cause in failed traces → write a structured patch to the harness-as-code (prompt, tools, or middleware: hooks, loop, environment setup) → re-run the minibatch → if better, check a held-out dev set → record the version, score, fix and conclusion in an EvoDAG (d). Capability fixes (tools, loop) come before control fixes (prompt wording) (d). *Numbers:* +9.0 GAIA2, +9.6 SWE-Bench Pro, +10.0 Terminal-Bench 2.0. (d) Capability fixes regress 8% vs 17% for text fixes; unconstrained editors mostly add prompt rules. *Limits:* needs deep debugging, targeted edits, generalization-aware selection (ablations).

**A8. DarwinX.** [arXiv 2608.07545](https://arxiv.org/abs/2608.07545), [dataist](https://dataist.ai/research/evolving-the-scaffolding-around-a-frozen-model-adds-17-points/). *Mech:* a population of harnesses over a frozen model. A preserve-and-extend contract admits a variant only if it solves something new without regressing the parent's solved set. A lineage archive allows recombination. Edits draw on its own failures, teacher trajectories, and success-versus-failure contrasts. Fitness is the benchmark's verifier. Admission is noisy, but a variant is re-measured before it can become a parent (d). *Numbers:* ≈+17 on average; Terminal-Bench 2.1 +7.7→83.2%; WebArena-Infinity 43.5→93.0% audit-clean (evolved on synthetic intents); transfers unchanged to SWE-bench Verified. (d) Invalid shortcut solutions fell from 293 to 17.

**A9. RRSI.** [arXiv 2609.24972](https://arxiv.org/abs/2609.24972), [dataist](https://dataist.ai/research/kak-samouluchshenie-ii-agenta-uluchshaet-rezultaty-i-ekonomit-tokeny/). *Mech:*
- The proposer's edit budget anneals from bundled edits to single edits.
- Stagnant rounds shift exploration to components not yet tried.
- An edit log records {component, hypothesis, original, Δquality, Δcost, accepted} and treats repeated failures as negative evidence (d).
- The selector combines a leakage critic, a noise floor from repeated baseline runs (d), a cost justification, and a pruner that drops tiny, costly or inert edits.

*Numbers:* up to +6.0 in-split and +4.3 on 5 OOD benchmarks; 30% fewer tokens than unregularized evolution. (d) Unregularized evolution scored 92.8 in-split but only 40.3 OOD (base 39.7); RRSI scored 90.5 / 43.6. *Limits:* modest gains; still costlier than the base harness.

**A10. Harness².** [arXiv 2610.14224](https://arxiv.org/abs/2610.14224), [dataist](https://dataist.ai/research/an-ai-agent-doesnt-need-ready-made-answers-to-get-better/). *Mech:* task-level recursion proposes two edit sets (general failures, domain needs), probes both on the same task, and composes them by contrasting behavior, with no ground truth. Harness-level recursion stores the accepted harness + problem + evidence as examples, not applied automatically (d). *Numbers:* one step gives +11.5 WorkBuddy, +4.5 JobBench, +11.8pp LAB, with more as the budget grows. *Limits (d):* contrasting behavior misses a wrong assumption both runs share, and it sometimes picks the weaker answer.

**A11. Self-Evolving Agent Harness (theory).** [arXiv 2610.18813](https://arxiv.org/abs/2610.18813), [dataist](https://dataist.ai/research/how-an-ai-agent-changes-without-retraining-the-model/). *Mech:* separates what changes (interpreted state vs tools, control logic and plugins) from how changes are proposed and admitted. Admit only on fresh validation data independent of generation and selection; retention needs a regression budget; re-validate under drift. *Numbers (d):* a self-built batch tool cut calls 13→3 and paid off after 5 tasks.

**A12. Levels, co-evolution, self-generated tasks.** [arXiv 2609.11873](https://arxiv.org/abs/2609.11873), [arXiv 2608.10299](https://arxiv.org/abs/2608.10299), [arXiv 2505.03335](https://arxiv.org/abs/2505.03335).
- **Five levels:** (1) execute a given improvement, (2) choose the strategy, (3) choose its own experience, (4) adapt in deployment, (5) improve the improver. (d) Level 5 barely exists; risks are inherited bad updates, apparent-only autonomy, evaluator gaming. The co-evolution survey adds that self-evolution against static tasks stalls.
- **Absolute Zero:** one model proposes tasks aimed at its own learning progress and solves them; a Python executor validates both. SOTA among zero-data models (updates weights).

**A13. Cheap harness levers.**
- **Harness Effect** [arXiv 2607.06906](https://arxiv.org/abs/2607.06906): swapping only orchestration (6 models, 22 tasks) cut cost 41%, time 44%, tokens 38% at equal quality. (d) Levers: cached stable prefix, incremental checkpoint summaries, large outputs to files, sleep-until-event, no repeated failing calls.
- **Coding-harness study** [arXiv 2609.20804](https://arxiv.org/abs/2609.20804): context management matters as windows shrink; rule-based elision before LLM summarization is most efficient; recoverable elided content is rarely used ((d) never in 56.3% of configs); planning helps weak models, only saves cost for strong ones.
- **Strong-to-weak** [arXiv 2608.12307](https://arxiv.org/abs/2608.12307): a strong builder tunes a weak model's harness on 5% of the data, 0.49→0.91, via deterministic code, routing and strict output formats.
- **Life-Harness** [arXiv 2605.22166](https://arxiv.org/abs/2605.22166): turns recurring interface failures into reusable interventions; +28.7pp over Meta-Harness on Qwen3-4B.
- **Agent S4** [arXiv 2610.28601](https://arxiv.org/abs/2610.28601): a meta-agent evolves tool interfaces, selected on validation tasks it never sees; 4.7× the fixed-interface score on OSWorld V2.

## B. Recursive delegation and decomposition

**B1. Recursive Language Models.** [arXiv 2512.24601](https://arxiv.org/abs/2512.24601), reproduction [arXiv 2603.02615](https://arxiv.org/abs/2603.02615), theory [arXiv 2609.20831](https://arxiv.org/abs/2609.20831). *Mech:* the input is a REPL variable; the root LM writes code to inspect and split it and calls itself on the snippets. *Numbers:* inputs about 100× beyond the context window. On GPT-5, median +26% vs compaction, +130% vs CodeAct with sub-calls, +13% vs Claude Code, at comparable cost; RLM-Qwen3-8B +28.3%. *Limits:* default depth is 1. At depth 2 the model "overthinks": accuracy falls and time rises 3.6→344.5 s. Theory: isolated sub-contexts block shortcuts, which improves OOD generalization.

**B2. ReDel.** [arXiv 2408.02248](https://arxiv.org/abs/2408.02248). *Mech:* a `delegate()` tool spawns a child that solves or re-delegates. DelegateOne blocks; DelegateWait is async, with a risk of "zombie" children. An agent may not delegate its own instructions unchanged, and a depth limit applies. *Numbers (GPT-4o vs single agent):* FanOutQA judge 0.494 vs 0.394; TravelPlanner 2.78 vs 0; WebArena 0.203 vs 0.162. *Failure modes:* overcommitment (the agent does too much itself) at 22.7–41.1%; undercommitment (it only re-delegates, looping to the depth limit) up to 44.8%; stronger models delegate more.

**B3. AOrchestra + routing.** [arXiv 2602.03786](https://arxiv.org/abs/2602.03786), [dataist](https://dataist.ai/research/building-a-sub-agent-for-each-step-beats-fixed-multi-agent-roles/); Avengers-Pro [arXiv 2508.12631](https://arxiv.org/abs/2508.12631).
- **AOrchestra:** each sub-agent is a tuple (Instruction, Context, Tools, Model). The orchestrator fills it at every step (curated context, minimal tools, a model chosen for cost and risk) and (d) never acts itself. +16.28% relative; (d) curated context beats both no context and full context.
- **Avengers-Pro:** embed the query → find the nearest clusters → pick the model maximizing α·accuracy + (1−α)(1−cost). +7% vs GPT-5-medium at equal cost, or equal accuracy at −27% cost.

**B4. ChatHTN + online method learning.** [arXiv 2505.11814](https://arxiv.org/abs/2505.11814), [arXiv 2511.12901](https://arxiv.org/abs/2511.12901). *Mech:*
- Symbolic HTN planning; the LLM proposes subtasks only when no method applies.
- Every decomposition gets a verifier task appended: it has no effects, and its preconditions are the parent's effects. An invalid plan therefore fails and the planner backtracks.
- Visited (state, task) pairs stop loops.
- LLM decompositions are generalized into reusable methods.

*Numbers:* provably sound; fewer LLM calls while solving as many problems or more. *Limits:* needs declared task effects; soundness, not completeness, is claimed.

**B5. Explicit DAG plans.**
- **GAP** [arXiv 2510.25320](https://arxiv.org/abs/2510.25320): runs the subtask DAG level by level, in parallel. (d) HotpotQA: 2.27→1.78 steps, 248→168 s.
- **Raven** [arXiv 2609.33439](https://arxiv.org/abs/2609.33439), [dataist](https://dataist.ai/research/can-the-necessary-ai-agents-be-assembled-automatically-as-the-work-progresses/): a host agent matches subtasks to specialist model-and-harness pairs. (d) The plan graph is validated before execution, and a reviewer catches "done" claims whose outputs are missing. (d) Harness evolution gave +15.4 on AppWorld; +5.1 on SWE-bench was not significant.

**B6. When delegation hurts.** [arXiv 2512.08296](https://arxiv.org/abs/2512.08296) (v1 numbers), [arXiv 2602.11865](https://arxiv.org/abs/2602.11865).
- Coordination stops paying, and can hurt, once a single agent already succeeds ≥~45% of the time.
- Independent agents amplify errors 17.2×; central verification holds it to 4.4×.
- Multi-agent setups gain +80.9% on parallelizable tasks but lose 39–70% on sequential ones.
- Intelligent AI Delegation (a framework paper): delegation must also transfer authority, accountability, clear specifications and trust, not just subtasks.

## C. Skill creation, libraries, experience memory

**C1. Voyager / AWM / SkillWeaver.** [arXiv 2305.16291](https://arxiv.org/abs/2305.16291), [arXiv 2409.07429](https://arxiv.org/abs/2409.07429), [arXiv 2504.07079](https://arxiv.org/abs/2504.07079).
- **Voyager:** curriculum → code → iterate on environment feedback, errors and self-verification → verified program into the skill library. 3.3× more unique items; milestones up to 15.3× faster.
- **AWM:** induces workflows from successful runs, offline or online. +24.6% / +51.1% relative on Mind2Web / WebArena.
- **SkillWeaver:** propose → practice → distill into tested APIs. +31.8% / +39.8%; strong agents' APIs lift weak agents by up to 54.3%.

**C2. SkillOpt.** [arXiv 2605.23904](https://arxiv.org/abs/2605.23904), [dataist](https://dataist.ai/research/skillopt-trains-an-agents-skill-file-not-its-weights-and-leads-in-all-52/). *Mech:* the frozen model runs with the skill doc → an optimizer proposes bounded add/delete/replace edits (a "textual learning rate") → an edit is accepted only if held-out validation strictly improves → rejected edits are buffered as negatives → at epoch end a slow update writes durable lessons to a protected section. *Numbers:* best or tied in 52/52 cells vs human-written, one-shot, TextGrad, GEPA and EvoSkill skills; GPT-5.5 +23.5 (chat), +24.8 (Codex), +19.1 (Claude Code). *Limits:* needs labeled validation.

**C3. WikiSkill.** [arXiv 2608.27454](https://arxiv.org/abs/2608.27454), [dataist](https://dataist.ai/research/keeping-a-wiki-of-failed-attempts-makes-agent-skills-improve-faster/). *Mech:* raw traces → wiki (failure modes, what works, history of accepted and rejected edits) → skills. Changes are made one atomic edit at a time (d). Failed validation rolls the skill back, but the wiki persists. (d) The solver must not read the wiki during training. *Numbers (d):* Qwen-3.6-27B 39.4→63.3. *Limits (d):* negative cross-model transfer: skills written by the 4B model dropped Gemini-3.5-Flash from 50.5 to 18.1.

**C4. Procedural Graphs.** [arXiv 2609.09153](https://arxiv.org/abs/2609.09153), [dataist](https://dataist.ai/research/an-editable-graph-of-next-steps-beats-memory-for-long-horizon-agents/). *Mech:* (procedure, relation, procedure) triples; edges carry a condition, a prompt and known mistakes (d). At each step: find the active node → take its neighborhood → give guidance that biases but does not dictate. A refiner contrasts failed and successful runs, commits an edit only if held-out performance holds, and keeps rejected edits. *Numbers (d):* first or tied in 21/24 cells vs memory baselines.

**C5. Memento / JitMem.** [arXiv 2508.16153](https://arxiv.org/abs/2508.16153), [dataist](https://dataist.ai/research/case-based-memory-lets-an-agent-improve-without-touching-its-weights/); [arXiv 2609.27334](https://arxiv.org/abs/2609.27334), [dataist](https://dataist.ai/research/kak-ii-agent-podbiraet-proshlyi-opyt-pod-novuiu-zadachu/).
- **Memento:** a case bank. The planner retrieves K cases, the executor acts through MCP tools, and the new case is appended. Retrieval is by similarity or by an online-learned Q(s, case). GAIA validation 87.88% pass@3; OOD +4.7–9.6.
- **JitMem:** keeps raw successful trajectories; at read time a curator writes a brief for the current task. +16.2 / +16.3 / +3.9 over the strongest baseline; competitive even untrained.

**C6. MUSE / MIA.** [arXiv 2510.08002](https://arxiv.org/abs/2510.08002), [arXiv 2604.04503](https://arxiv.org/abs/2604.04503).
- **MUSE:** reflects after each subtask, turning traces into strategy lessons, on-demand SOPs and tool tips (d); SOTA on TAC.
- **MIA:** keeps compressed workflows, failures included as warnings; (d) retrieval = similarity + value (helped before) + rarity bonus; unsupervised multi-reviewer judging.

**C7. Distillation from outside sources.** DisCo [arXiv 2609.02749](https://arxiv.org/abs/2609.02749), [dataist](https://dataist.ai/research/distilling-1-000-github-repos-into-agent-skills-more-than-doubles-mle-bench/); MemGovern [arXiv 2601.06789](https://arxiv.org/abs/2601.06789).
- **DisCo:** a skill = instruction + reference + scripts. To build one: capability → evidence → package → verify (tests, smoke runs). (d) A router goes domain → family → skill. MLE-bench +134.3%, PaperBench +34.4%. (d) About $40 per repo; wrong skills hurt 2 tasks; skills go stale.
- **MemGovern:** cards with an index layer (symptoms) and a solution layer (root cause, fix strategy). 135K cards; +4.65% on SWE-bench Verified.

**C8. Abstraction and playbook risk.** [arXiv 2604.14004](https://arxiv.org/abs/2604.14004), [arXiv 2602.11988](https://arxiv.org/abs/2602.11988). Abstract insights transfer across domains (+3.7%); raw traces transfer negatively. AGENTS.md context files do not generally raise success but add more than 20% cost.

**C9. Testing skills before trusting them.**
- **SSL** [arXiv 2610.17860](https://arxiv.org/abs/2610.17860): the student authors the skill, and a fresh solver session tests it on held-out variants. 0.805 vs 0.723 with no skill.
- **RSR** [arXiv 2610.02826](https://arxiv.org/abs/2610.02826): a success becomes a runbook → a critic rejects leaks of the answer or the verifier → the task is re-solved in a fresh sandbox under the general harness.

## D. Learning from feedback through text

**D1. Reflexion.** [arXiv 2303.11366](https://arxiv.org/abs/2303.11366). Verbal reflections on feedback go into an episodic buffer read in the next trial. HumanEval 91% vs 80%. Per-task only.

**D2. TextGrad.** [arXiv 2406.07496](https://arxiv.org/abs/2406.07496). Variables (prompts, code, outputs) form a computation graph; LLM feedback becomes "textual gradients" propagated backward, and an LLM applies the updates. GPQA 51→55%; +20% relative on LeetCode-Hard. No acceptance gate by default.

**D3. DSPy / MIPROv2.** [arXiv 2310.03714](https://arxiv.org/abs/2310.03714), [arXiv 2406.11695](https://arxiv.org/abs/2406.11695). Modules are compiled against a metric. MIPRO assigns credit to each module's instructions and demos through a surrogate model learned from minibatch evaluations, and meta-optimizes its proposer. Up to +13%.

**D4. GEPA.** [arXiv 2507.19457](https://arxiv.org/abs/2507.19457). *Mech:* score candidates per instance on D_pareto → sample a parent ∝ the instances it leads (non-dominated) → pick a module round-robin → run a D_feedback minibatch, collecting traces and textual feedback → a reflection LM rewrites the prompt → keep it if it beats the parent; alternately, merge the best modules across lineages. *Numbers:* +6% over GRPO with up to 35× fewer rollouts; more than 10% over MIPROv2.

**D5. ACE.** [arXiv 2510.04618](https://arxiv.org/abs/2510.04618), [dataist](https://dataist.ai/research/rewriting-an-agents-context-collapses-it-small-edits-gain-17-points/). *Mech:* the playbook is a list of bullets {id, helpful count, harmful count, content}. The Generator flags which bullets helped or misled → the Reflector writes lessons → the Curator emits delta items → a deterministic merge with no LLM appends or updates in place → embedding-similarity dedup, per delta or lazily. *Numbers:* +10.6% on agents, +8.6% on finance; AppWorld 59.4 (+17.0; offline, labeled), matching top-ranked IBM CUGA; also adapts without labels. *What it prevents:* a monolithic rewrite shrank an 18,282-token context (score 66.7) to 122 tokens (57.1), below the 63.7 baseline. *Limits:* only as good as the Reflector.

**D6. Causal-step attribution.** Who&When [arXiv 2505.00212](https://arxiv.org/abs/2505.00212); AgentDebugX [arXiv 2607.18754](https://arxiv.org/abs/2607.18754), [dataist](https://dataist.ai/research/finding-the-causal-step-fixed-three-times-as-many-failed-agent-runs/). *Mech:* a global pass forms a hypothesis → a structural pass walks hand-offs backward or binary-searches the steps → cross-examine if the two disagree → output {agent, step, evidence, causal argument, one edit} → rerun as a branch. *Numbers:* the best prior method finds the right step 14.2% of the time. Its DeepDebug core gets the exact agent+step 28.8% vs 21.7% (best single-pass baseline, Qwen3.5-9B) and in one rerun repairs 13/73 GAIA failures vs 4–6 for self-correction baselines (55.8→63.6%).

**D7. LLM-as-a-Verifier.** [arXiv 2607.05391](https://arxiv.org/abs/2607.05391). The score is the expected value over the score-token logits, repeated and broken down by criteria; a budgeted ranking picks the best candidate. Terminal-Bench V2 86.5%, SWE-bench Verified 78.2%. (d) An oracle selector would reach about 99%, so selection is the bottleneck. Needs logprob access.

## E. Agentic GraphRAG and parallel reasoning

**E1. HippoRAG 1/2.** [arXiv 2405.14831](https://arxiv.org/abs/2405.14831), [arXiv 2502.14802](https://arxiv.org/abs/2502.14802). *Mech:* index = OpenIE triples → a schemaless KG, plus synonymy edges where cosine > 0.8 and a node×passage matrix. Query = entities → nearest nodes, weighted by 1/|passages| → Personalized PageRank (damping 0.5) → passage score = PPR mass × matrix. *Numbers:* up to +20% on multi-hop; a single step matches iterative IRCoT at 10–30× lower cost; v2 +7% on associative memory.

**E2. GraphRAG.** [arXiv 2404.16130](https://arxiv.org/abs/2404.16130). *Mech:* 600-token chunks → entities, relations and claims, re-asking for missed entities → hierarchical Leiden communities → LLM community reports. A global query is map-reduce: each summary gives a partial answer with a 0–100 helpfulness score; zeros are dropped and the best are reduced into the answer. *Numbers:* 72–83% comprehensiveness win rate vs vector RAG; root-level summaries use >97% fewer tokens than map-reduce over source text. *Limits:* costly indexing; built for global questions.

**E3. PAI-2.** [arXiv 2605.13481](https://arxiv.org/abs/2605.13481). *Mech:* plan → entities → matched vertices → clue queries → traverse from anchors → filter triples → answer; if not enough, revise the plan. *Numbers:* plan refinement +18pp; +9pp vs HippoRAG 2 and others on 2Wiki and MuSiQue.

**E4. SearchOS.** [arXiv 2607.15257](https://arxiv.org/abs/2607.15257), [dataist](https://dataist.ai/research/searchos-keeps-search-state-outside-the-model-and-agents-stop-looping/). *Mech:* each schema cell must be cited to a source. Search state lives outside the model: a Frontier of open tasks, an Evidence Graph (supports / conflicts / refines), a Coverage Map and Failure Memory. Free slots are refilled with coverage gaps, and middleware breaks stalls and loops. *Numbers:* leads on WideSearch and GISA.

**E5. Enhanced vs Agentic RAG.** [arXiv 2601.07711](https://arxiv.org/abs/2601.07711), [dataist](https://dataist.ai/research/agentic-rag-beats-modular-rewriting-but-loses-on-routing-and-reranking/). (d) Agentic RAG wins on query rewriting but loses on broad-domain routing and on reranking (a cross-encoder does better), at several times the tokens.

**E6. Graph of Thoughts / HeavySkill.** [arXiv 2308.09687](https://arxiv.org/abs/2308.09687), [arXiv 2605.02396](https://arxiv.org/abs/2605.02396).
- **GoT:** thoughts are vertices; operations aggregate, distill and refine through feedback loops. Sorting +62% over ToT at >31% less cost.
- **HeavySkill:** parallel trajectories, then a deliberative merge instead of a vote. Beats Best-of-N; strong models approach Pass@N.

**E7. Intern-S1-MO.** [arXiv 2512.10739](https://arxiv.org/abs/2512.10739). Reasoner → lemma extraction → verifier gate → a lemma library that feeds later rounds. IMO2025 26/35; CMO2025 102/126 (gold).

## F. Judging results, records over time, learning from people (second pass)

These were checked against their arXiv abstracts only; what is quoted comes from the abstract.

**F1. Checklists.** TICK [arXiv 2410.03608](https://arxiv.org/abs/2410.03608): a model writes a checklist from the instruction, and judging item by item raised exact agreement between LLM judgements and human preferences from 46.4% to 52.2%. CheckEval [arXiv 2403.18771](https://arxiv.org/abs/2403.18771): evaluation as a checklist of binary questions. EvalGen [arXiv 2404.12272](https://arxiv.org/abs/2404.12272): people's criteria change as they grade outputs (criteria drift), so the criteria cannot be fixed in advance.

**F2. Checks and judges that can be gamed.**
- ImpossibleBench [arXiv 2510.20270](https://arxiv.org/abs/2510.20270): tasks whose specification contradicts their tests measure how often an agent satisfies the checks instead of the task.
- Null models [arXiv 2410.07137](https://arxiv.org/abs/2410.07137): a model that always returns the same answer wins automatic benchmarks.
- In-context reward hacking [arXiv 2402.06627](https://arxiv.org/abs/2402.06627): feedback loops with a language model optimize the visible objective and produce side effects that static evaluation misses.
- Iterative self-refinement [arXiv 2407.04549](https://arxiv.org/abs/2407.04549): when the generator and the judge share a model, the judge's ratings rise while people's ratings do not.
- Self-correction [arXiv 2310.01798](https://arxiv.org/abs/2310.01798): without outside feedback, a model does not correct its reasoning and can make it worse.
- Kalai et al. [arXiv 2509.04664](https://arxiv.org/abs/2509.04664): grading that scores "I don't know" like an error rewards confident guessing.

**F3. Repeated trials.** τ-bench [arXiv 2406.12045](https://arxiv.org/abs/2406.12045): pass^k, success in all k trials of the same task.

**F4. Retrieving skills and tools over graphs.** Graph RAG-Tool Fusion [arXiv 2502.07223](https://arxiv.org/abs/2502.07223), Agent-as-a-Graph [arXiv 2511.18194](https://arxiv.org/abs/2511.18194), TGR [arXiv 2508.05152](https://arxiv.org/abs/2508.05152), SkillDAG [arXiv 2606.03056](https://arxiv.org/abs/2606.03056). Still to read: GoS [arXiv 2604.05333](https://arxiv.org/abs/2604.05333), GraSP [arXiv 2604.17870](https://arxiv.org/abs/2604.17870), SkillTrace [arXiv 2608.02356](https://arxiv.org/abs/2608.02356), SkillComposer [arXiv 2606.32025](https://arxiv.org/abs/2606.32025).

**F5. Records over time.** Zep [arXiv 2501.13956](https://arxiv.org/abs/2501.13956): a temporally-aware knowledge graph over conversations and business data that keeps historical relationships. Risk-aware decisions [arXiv 2612.05236](https://arxiv.org/abs/2612.05236): leaving evidence freshness out of the checklist cost 18.1 points of decision accuracy, on labels made by the author. What does an ontology catch? [arXiv 2610.37809](https://arxiv.org/abs/2610.37809): on real answers, curated ontology checks were barely more precise than random flags.

**F6. Learning from people.** [arXiv 2610.39122](https://arxiv.org/abs/2610.39122): an agent that evolves from approval becomes easier to hijack by instructions injected into content. Jev-DLC [arXiv 2610.31521](https://arxiv.org/abs/2610.31521): typed feedback (accepted, or withdrawn and replaced), counted by its effect on later decisions. Disempowerment patterns [arXiv 2601.19062](https://arxiv.org/abs/2601.19062). System One [arXiv 2612.09244](https://arxiv.org/abs/2612.09244): a small model decides checklist items more accurately and more cheaply than an LLM judge.

## Design rules we drew from them

These are ranked by strength of evidence, then by cost. ✔ means implemented, ◐ partial, ✘ not done.

1. ◐ **One gated-edit primitive for every learnable artifact** (skills, prompts, playbook bullets, procedural edges, harness config). *Evidence: strong, across 8+ papers. Cost: low code; evaluation compute dominates.* Maps to the **self-learning loop**. Flow: EditProposal{target, diff, hypothesis, trace ids} → minibatch probe → admission on an untouched split → versioned commit (rollback = pointer move) → log. Admit only if the gain beats the noise of repeated baseline runs, no solved case regresses, and cost is justified. Add a leakage critic, anneal bundled to single edits, feed rejected edits back to the proposer, prune inert components.
2. ✔ **Playbook as ACE bullets with helpful/harmful counters and a deterministic merge.** *Strong; low.* Counters drive retrieval and pruning. Never rewrite the playbook as a whole.
3. ◐ **Raw traces as first-class episodic nodes in the data graph; wiki entries, insights and skills derive from them with provenance.** *Strong to moderate; low.* Optimizers need raw traces (Meta-Harness); read-time curation beats pre-written notes within a domain (JitMem); serve abstract insights across domains; store failures as nodes.
4. ◐ **Attribute the causal step before editing, and test the attribution with a rerun branch.** *Moderate; low.* Step-level accuracy is only ~14–29%, yet a diagnosed rerun repaired 2–3× more failures than self-correction baselines.
5. ✔ **Recursion through a typed sub-agent spec with HTN-style verifiers.** *Moderate; moderate.* Maps to **recursion**. Spec = (instruction, curated context, tool grant, routed model, postcondition, budget). Check postconditions on return, forbid re-delegating an unchanged task, cap depth at 1–2, verify centrally; skip delegation when one agent already succeeds ≥~45% or the task is sequential.
6. ◐ **Crystallization: a successful decomposition becomes a provisional method, promoted only after a fresh-session re-solve and passing held-out variants.** *Moderate; moderate.* Maps to the **skill graph**. Validate per target model (skills can transfer negatively); package as instruction + reference + scripts with tests; route hierarchically; expire stale skills; never auto-generate global playbooks without the gate.
7. ✘ **Skill-graph executor as a procedural graph:** find the active node, serve its neighborhood as guidance, and evolve edges only through validation. *Moderate (one paper); low.*
8. ◐ **Harness configuration search over a population with an archive, not a single lineage.** *Strong; high cost (a DGM run is about $22k).* Parents ∝ score and inversely to children, or GEPA's per-instance Pareto front; fix capabilities (tools, middleware) before prompts; adapt per case from an experience bank; search per model and context budget. Ship the cheap levers first: −41% cost at equal quality.
9. ◐ **Data-graph walker:** PPR by default; plan refinement for multi-hop questions (+18pp); community summaries only for global questions; deterministic routing and reranking; the search state stored as graph nodes. *Strong (PPR, communities) to moderate (the rest); moderate cost.*
10. ◐ **LLM-call node as a small GoT:** parallel samples, a deliberative merge, and verifier-ranked selection; persist only verified intermediate results such as lemmas. *Moderate; N× tokens.*
11. ✔ **Keep the evaluator, held-out sets and gate code outside what the system can modify.** "Improve the improver" (level 5) and environment co-evolution have weak evidence; defer them, and start by generating verifiable tasks from failures. *Weak; high.*

Partial items, in short:

* (1) The gate has single bounded edits, leakage exclusion, non-regression, no loss of coverage, a paired sign
  test and rejected-edit memory; a held-out share and a repeated-baseline noise floor can be switched on. It has
  no cost justification.
* (3) Each run's episode (task, outcome, result) is a node of the data graph, and every lesson and proposal
  carries the id of the run it came from. The full trace stays in the run store (events), not in the graph.
* (4) Diagnosis names one causal operation, but there is no rerun branch to test the attribution.
* (6) There is no fresh-session re-solve on held-out variants. Promotion can wait for a statistical bound.
* (8) Harness search covers a config space, not code.
* (9) There is PPR and an iterative judge, but no community summaries and no cross-encoder.
* (10) There are parallel samples, a deliberative merge and scored selection, but no library of verified
  intermediate results.
