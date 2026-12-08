# Neurograd

**An open-source, self-improving agent engine you run from the command line.**
Recursive agents work over two graphs: a **data graph** of what you know and a **skill graph** of how things
get done. Every LLM call is a small graph of thoughts. The engine learns from your feedback: it writes lessons,
turns verified work into reusable skills, and tunes its own harness. Every change passes a gate you control.

*[Русская версия](README.ru.md)*

* **Two graphs, kept separate.**
  * The *data graph* holds documents, chunks, entities, notes and past episodes. You can walk it with hybrid
    search and Personalized PageRank (agentic GraphRAG, answers with citations).
  * The *skill graph* holds versioned workflows of operations: `llm`, `tool` (MCP servers, HTTP APIs, built-ins),
    `code`, `skill`, `agent` and `human`.
* **Reasoning graphs inside every LLM operation.** Pick direct, chain of thought, self-consistency, tree of
  thoughts, graph of thoughts or heavy parallel deliberation. Thought graphs are saved with the run.
* **Recursive sub-agents.** An `agent` operation spawns a child agent with curated context, a tool grant, a model
  role and a postcondition. It plans and runs its own graph, one level deeper. The budget is shared by the whole tree.
* **Dynamic and static workflows.** The engine plans a graph for a new task and repairs, replaces or re-plans
  steps that fail while it runs. Or it works in a tool loop. You can also run a fixed workflow file exactly as written.
* **Self-learning.** Feedback flows backward through the executed graph as textual gradients, recursing into
  sub-agents. It becomes proposals: a regression case, a playbook lesson, a skill edit or a new skill. Edits pass
  an eval gate and are versioned, so rollback is one command.
* **Self-harness.** How the engine runs (plan or loop, reasoning strategy, depth, verification and more) is
  learned per task type by a bandit over harness variants.
* **Open core.** It is pure Python ≥ 3.10 with no dependencies, offline and deterministic by default, and keeps
  everything in one SQLite file. It serves an HTTP JSON API (with SSE and an approval queue) for user interfaces,
  and runs as an MCP server for other agents. Licensed Apache-2.0.

```mermaid
flowchart LR
    you([you / a UI / another agent]) -->|CLI · HTTP API · MCP| engine
    subgraph engine[Neurograd engine]
        agent[recursive agent<br/>select skill → plan → run → verify] --> runtime[graph runtime<br/>waves · repair · replan]
        runtime --> ops{{llm · tool · code · skill · agent · human}}
        ops -->|agent op| agent
        ops -->|llm op| thoughts[reasoning graph<br/>cot · sc · tot · got · heavy]
        ops -->|tool op| tools[built-ins · MCP servers · HTTP APIs]
        agent <--> data[(data graph<br/>docs · chunks · entities · episodes)]
        agent <--> skills[(skill graph<br/>versioned workflows)]
        feedback[feedback] --> learner[learner<br/>backward pass → proposals → gate]
        learner --> skills
        learner --> playbook[(playbook · cases · evals)]
        learner --> harness[(harness arms)]
    end
```

## Install

```bash
git clone <this repository> neurograd && cd neurograd
pip install .            # or: pip install -e '.[dev]' to run the tests
neurograd --version      # also available as `ngd`
```

Optional: `pip install '.[pdf]'` adds PDF ingestion.

## Five minutes, offline

With no model configured, Neurograd runs on a deterministic placeholder model. Use this mode to see the
machinery, not to judge the answers.

```bash
neurograd init                       # creates .neurograd/ here (like git, the nearest one wins)
neurograd run "List three uses of graphs in retrieval"
neurograd bad -m "too vague" --fix "1. multi-hop QA 2. entity linking 3. query expansion"
neurograd learn --list               # what the learner proposed, and what the gate decided
neurograd ingest docs/               # files and folders into the data graph
neurograd ask "What does the data graph store?"     # answers with [n] citations
neurograd trace --mermaid            # the run tree and its realized graphs
```

The answer goes to stdout and the trace to stderr, so `neurograd run -q "…" > answer.md` works in scripts.

## Connect a model

Keys stay in environment variables. The config only names the variable.

```bash
# any OpenAI-compatible endpoint: OpenAI, vLLM, Ollama, LM Studio, llama.cpp …
neurograd config set model.provider openai
neurograd config set model.name <model>
export OPENAI_API_KEY=...

# a local model, no key
neurograd config set model.provider ollama
neurograd config set model.name <model>       # base_url defaults to http://localhost:11434/v1

# Anthropic
neurograd config set model.provider anthropic
neurograd config set model.name <model>
export ANTHROPIC_API_KEY=...

neurograd doctor                              # calls the model and embedder once; checks keys, MCP servers
```

Different roles can use different models (`planner`, `critic`, `learner`, `worker`, `extractor`,
`summarizer`). For example, a strong model can plan and judge while a cheap local model does the leaves.
For semantic recall, set `embeddings.provider` to `openai` or `ollama` with an embedding model; the default
hashing embedder is lexical. See [`examples/config.json`](examples/config.json).

## Tools: built-ins, MCP and any HTTP API

```jsonc
// .neurograd/config.json
"mcp_servers": {"files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "./docs"]}},
"apis": {"crm_clients": {"method": "GET", "url": "https://crm.example.internal/api/clients?q={query}",
                          "headers": {"Authorization": "Bearer ${CRM_TOKEN}"}, "params": {"query": "name or tax id"}}}
```

Every tool declares a risk: `read`, `internal`, `write`, `network` or `exec`. The default permission mode `ask`
runs reads and asks a person before anything else; you can answer "always". Other modes are `auto` and
`read-only`, and allow/deny rules are globs such as `fs_write:docs/*` or `mcp__github__*`. With nobody to ask,
the answer is no. `neurograd tools` lists every tool with its risk and permission.

## Skills and workflows

```bash
neurograd skills list                         # learned and imported skills, with status and success rate
neurograd flow run examples/flows/digest.json --input notes=@notes.txt   # a static workflow, run as written
neurograd skills add examples/flows/digest.json --name digest --description "summarise notes into a digest"
neurograd run --skill digest --input notes=@notes.txt "weekly digest"
neurograd skills rollback digest              # make the previous version current again
```

A workflow file is a list of steps. Each step is an `llm` prompt, a `tool` call, a `code` operation, another
`skill`, a sub-`agent` or a `human` question. Steps can carry `after`, `route`, `foreach`, `until`/`max_iter`,
`retries`, `on_error` and `fallback_for`. See [`examples/flows/`](examples/flows/) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#the-skill-graph).

## How it learns

1. **Every run is recorded.** The trace, its realized graph, the case (task, approach, outcome, score) and the
   harness arm's reward are all kept.
2. **You rate it.** `neurograd good`, `neurograd bad -m "why" --fix "the right answer"`, or
   `POST /v1/runs/{id}/feedback`. Your verdict *replaces* the self-check's verdict in every statistic; it is
   never counted twice.
3. **Backward pass.** A diagnosis names the operation that *caused* the problem. Feedback then flows back
   through the graph as textual gradients, and into the child runs of sub-agents and sub-skills.
4. **Proposals.** These are `eval_add` (your correction becomes a regression case), `playbook_add` (a lesson),
   `skill_edit` (one bounded edit, which makes a new version) and `skill_new`.
5. **The gate.** Low-risk, additive changes are applied. A skill edit is A/B-tested on the skill's eval cases
   and kept only if nothing regresses; cases derived from the same feedback are excluded. Without cases, the
   edit is committed as a provisional version. With `learn.no_eval = manual`, every proposal waits for you.
   Review with `neurograd learn --list`, `--accept ID`, `--reject ID`.

The research behind each step, and what we left out, is in [docs/RESEARCH.md](docs/RESEARCH.md).

## Serve it: HTTP API and MCP

```bash
export NEUROGRAD_API_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
neurograd serve --port 8765 --cors http://localhost:5173

curl -s localhost:8765/v1/runs -H "Authorization: Bearer $NEUROGRAD_API_TOKEN" \
     -d '{"task": "Summarise the onboarding docs", "wait": false}'
# → {"run_id": "run_…", "stream": "/v1/runs/run_…/stream"}   (Server-Sent Events of the whole run tree)
```

The server binds to 127.0.0.1 by default. A non-loopback address needs `--allow-remote` *and* a token. Tool calls that need approval wait
in a queue (`GET /v1/approvals`, `POST /v1/approvals/{id}`). Every route is documented in [docs/API.md](docs/API.md).

To use Neurograd from another agent or an IDE, run it as an MCP server over stdio:

```json
{"mcpServers": {"neurograd": {"command": "neurograd", "args": ["mcp", "serve"]}}}
```

It exposes `neurograd_run`, `neurograd_ask`, `neurograd_remember`, `neurograd_ingest_text`,
`neurograd_feedback`, `neurograd_skills` and `neurograd_think`.

## Open core

The engine is everything in this repository: the CLI, the HTTP API, the MCP server, the learning loop and
both graphs. It is Apache-2.0, it is complete, and it runs anywhere Python runs, including closed networks
with a local model.

**Neuronium**, the visual workspace built on this engine, is a separate commercial product. It talks to the same
HTTP API documented in [docs/API.md](docs/API.md): chat, run trees, both graphs, approvals, feedback and
learning review. Nothing in the engine depends on it, and you are welcome to build your own interface.

## Commands

| | |
|---|---|
| `init` · `info` · `doctor` · `config` | workspace, model and setup |
| `run` · `chat` · `think` | solve a task · an interactive session with `/good` `/bad` `/fix` · one reasoning graph |
| `ingest` · `ask` · `remember` · `graph` | the data graph: add, ask with citations, store a fact, inspect |
| `skills` · `flow` | the skill graph: list, show, run, add, import/export (SKILL.md), promote, retire, rollback |
| `feedback` · `good` · `bad` · `learn` · `playbook` · `eval` | feedback, learning review, lessons, eval suites |
| `runs` · `trace` · `harness` · `tools` · `export` | history, traces, harness arms, tools, trajectories (JSONL) |
| `serve` · `mcp serve` · `mcp list` | the HTTP API · neurograd as an MCP server · configured MCP clients |

`-w PATH` picks a workspace, `-v`/`-vv` shows more of the trace, `-q` prints only the answer, and `--json`
gives machine-readable output.

## Honest limits

* **Offline mode is a stand-in.** It uses a placeholder model, heuristic entities, extractive answers and
  lexical embeddings. Real work needs a real model.
* **Sub-agent depth defaults to 1.** The evidence says deeper recursion often hurts. The self-harness may try
  depth 2 per task type, and keeps it only if rewards agree.
* **Learning is bounded by its signal.** A skill edit without eval cases is only provisional. Add cases with
  `neurograd eval add`, or every `--fix` you give becomes one.
* Most results this design draws on are recent single-lab preprints; see [docs/RESEARCH.md](docs/RESEARCH.md).

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modules, the run lifecycle, both graphs, the runtime, learning
  and security
* [docs/API.md](docs/API.md): the HTTP API, Server-Sent Events, approvals and the MCP server
* [docs/RESEARCH.md](docs/RESEARCH.md): the research, mapped to code, with what we did not do
* [AGENTS.md](AGENTS.md): how to contribute · [CHANGELOG.md](CHANGELOG.md)

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
