# Changelog

All notable changes to Neurograd are listed here. The project follows [semantic versioning](https://semver.org/);
until 1.0, minor versions may change the HTTP API and the storage schema, and every such change is listed here.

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

* **CLI** `neurograd` / `ngd`: `init`, `run`, `chat`, `think`, `ingest`, `ask`, `remember`, `graph`,
  `skills`, `flow`, `feedback`, `good`, `bad`, `learn`, `playbook`, `eval`, `runs`, `trace`, `serve`, `mcp`,
  `export`, `config`, `doctor`, `tools`, `harness`, `info`.
* **HTTP JSON API** (`/v1`, 41 routes): runs with Server-Sent Events, an approval queue, both graphs, feedback,
  proposals, playbook, harness, evals and trajectories. It binds to loopback by default, with bearer-token auth
  and opt-in CORS.
* **MCP server** over stdio with seven tools.
