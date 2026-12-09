# Changelog

All notable changes to Neuronium are listed here. The project follows [semantic versioning](https://semver.org/);
until 1.0, minor versions may change the HTTP API and the storage schema, and every such change is listed here.

## Unreleased

### Fixed

Found by the new end-to-end journeys and by live runs with a real model answering.

* **Learned skills are reused.**
  * Selection was gated on the rank (relevance × status × reliability). A fresh provisional skill needed a
    near-verbatim repeat of its task, so it could never earn its promotion.
  * The threshold is now on relevance, and the rank only orders the skills that qualify. Deduplication uses
    relevance too.
* **Tasks that carry their input inline are matched on their instruction.** `Summarize these notes: <notes>` was
  matched on the notes, so a learned skill scored 0.18 against the next set of notes.
* **One-step methods are learned.** A plan of one model call whose instruction says more than the task becomes a
  skill, so feedback can edit it through the gate. Real models often plan a summary as one step.
* **Plans that do not read their input are not learned.** A plan that wrote the task's particulars into its steps
  ("Who founded Acme Corp?") became a skill that gave every later task the same answer.
* **A plan that succeeds where a skill failed becomes that skill's next version** (`skill.refined`), not a second
  skill.
* **An edited skill version documents its edit, and the gate judges it as it will run.**
  * The documentation shown with a skill still described the old method after a feedback edit. It now records
    the change, and the step's own instruction is marked as the newer one.
  * The gate ran the baseline with its documentation but the candidate without, unlike production. Both now run
    as they would in production.
  * A refined version documents its own graph instead of the failed method's.
* **A new skill version keeps the skill's example tasks.** Before, an edit could leave the skill unmatched, and the
  next similar task created a duplicate.
* **Narrower sub-tasks get a sub-agent.** Comparing stemmed word sets treated "the founding year of X" as the same
  task as "the founder and the founding year of X". The comparison now uses word sequences.
* **Relation names keep every word.** `founded_by` was stored as `foundedby`, and "Founded By" as `founded`, which
  inverted the edge's meaning.
* **Graph nodes keep their names as written.** "industrial robots" was stored as its matching key,
  "indust robot".
* **Skill names proposed by the model keep their words** (`count-file-lines-and-calc`).
* **`doctor` calls the model and the embedder.** It sends one tiny request to each distinct role model and to the
  embedder, instead of reporting a configuration it never tried. `--no-call` checks only the configuration.

### Added

* `tests/e2e/`: user journeys through the CLI, the HTTP API and the MCP server, run as subprocesses against a
  scripted OpenAI- and Anthropic-compatible model server. MCP servers and HTTP APIs run as real processes and
  endpoints.
* `tests/e2e/relay_llm.py`: live runs, in which a person or a coding agent answers each model request.
* `docs/RESEARCH.md`: what reading the rest of the dataist.ai digest suggests next. None of it is implemented yet.

## 0.1.0 — 2026-12-08

The first open-source release of the engine, rewritten from scratch as a standard-library Python package with a
command line, an HTTP API and an MCP server.

### Engine

* **Data graph.**
  * Ingests text, Markdown, HTML, DOCX, PDF (optional extra) and code into documents, chunks and entities.
  * Entities come from a model, or from a stated offline heuristic with names normalized across inflections
    (Russian included).
  * Hybrid BM25 + vector search fused by reciprocal rank, with a similarity floor for vector hits.
  * Personalized PageRank by forward push.
  * Agentic GraphRAG with `[n]` citations and a grounding report.
* **Skill graph.**
  * One IR for plans, skills and realized runs. Op kinds: `llm`, `tool`, `code`, `skill`, `agent`, `human`.
    Edge kinds: `data`, `cond`, `error`, `fallback`. Plus `foreach`, `until`, `when` and retries.
  * A wave-parallel runtime with live repair: retry, replace, re-plan.
  * A versioned library (provisional → confirmed → retired, rollback) with SKILL.md import and export.
* **Reasoning graphs** inside every `llm` op: `direct`, `cot`, `sc`, `tot`, `got`, `heavy`, stored with the run.
* **Recursive agent.**
  * Selects a skill before generating a plan; otherwise plans, or works in a tool loop.
  * Verifies the result and refines it once.
  * Sub-agents get curated context, a tool grant, a model role and a postcondition, under a shared budget and a
    depth cap.
  * Whole run trees can be cancelled.
* **Self-learning.**
  * Feedback replaces self-check statistics instead of adding to them.
  * A backward pass (causal diagnosis, then textual gradients that recurse into child runs) produces proposals:
    `eval_add`, `playbook_add`, `skill_edit`, `skill_new`.
  * Skill edits pass an eval gate with leakage exclusion and non-regression.
  * ACE-style playbook, case memory, eval suites with nine check types.
* **Self-harness.** A UCB1 bandit over harness configurations per task type, with single-knob mutation,
  DGM-style parent sampling and pruning.
* **Models.** Offline deterministic model by default; any OpenAI-compatible endpoint (OpenAI, vLLM, Ollama,
  LM Studio, llama.cpp); Anthropic; a model per role.
* **Tools.**
  * Built-ins: files, search, calculator, HTTP, shell, Python, memory.
  * Any MCP server (stdio client) and declarative HTTP APIs.
  * Permission modes, allow/deny rules and approvals.

### Surfaces

* **CLI** `neuronium` / `nrn`: `init`, `run`, `chat`, `think`, `ingest`, `ask`, `remember`, `graph`,
  `skills`, `flow`, `feedback`, `good`, `bad`, `learn`, `playbook`, `eval`, `runs`, `trace`, `serve`, `mcp`,
  `export`, `config`, `doctor`, `tools`, `harness`, `info`.
* **HTTP JSON API** (`/v1`, 41 routes): runs with Server-Sent Events, an approval queue, both graphs, feedback,
  proposals, playbook, harness, evals and trajectories. It binds to loopback by default, with bearer-token auth
  and opt-in CORS.
* **MCP server** over stdio with seven tools.
