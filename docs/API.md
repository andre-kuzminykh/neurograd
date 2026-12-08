# HTTP API and MCP server

`neurograd serve` exposes the engine as an HTTP JSON API. User interfaces use it, including Neuronium, the
commercial workspace, and yours. `neurograd mcp serve` exposes the engine to other agents as an MCP server.
Both run the same engine as the CLI, over the same workspace.

* [Conventions](#conventions)
* [Runs](#runs) · [Streaming (SSE)](#streaming-server-sent-events) · [Approvals](#approvals)
* [Memory and the data graph](#memory-and-the-data-graph) · [Skills](#skills)
* [Feedback and learning](#feedback-and-learning) · [Everything else](#everything-else)
* [MCP server](#mcp-server)

## Conventions

```bash
export NEUROGRAD_API_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
neurograd serve                                   # http://127.0.0.1:8765
neurograd serve --port 9000 --cors http://localhost:5173,https://ui.example.internal
neurograd serve --host 0.0.0.0 --allow-remote     # only with a token; put TLS in front (a reverse proxy)
```

* **Base path** `/v1`. `GET /v1` lists every route with a one-line description.
* **Bodies.** Request and response bodies are JSON. POST bodies must be JSON objects, up to 20 MB.
* **Auth.** If the variable named by `server.token_env` (default `NEUROGRAD_API_TOKEN`) is set, every route
  except `GET /v1/health` requires `Authorization: Bearer <token>`. The server refuses to bind a non-loopback
  address without a token and `--allow-remote`.
* **CORS.** It is off unless origins are listed with `--cors` (or `server.cors`). Allowed origins receive the
  usual headers, and `OPTIONS` is answered with 204.
* **Errors.** An error is `{"error": "message"}` with a status code. A stack trace never reaches the client;
  it is logged on the server's stderr.

  | Status | Meaning |
  |---|---|
  | 400 | invalid input |
  | 401 | missing or wrong token |
  | 403 | a path outside the project |
  | 404 | unknown route, run, skill, node or proposal |
  | 405 | wrong method |
  | 409 | conflict, for example an approval that was already answered or a run that is not running |
  | 410 | an approval nobody waits for any more |
  | 413 | the body is too large |
  | 500 | an internal error (logged) |

* **Run references.** Wherever a route takes a run id, `last` means the most recent root agent run.

## Runs

### `POST /v1/runs` — solve a task

| Field | Type | |
|---|---|---|
| `task` | string, required | the task |
| `skill` | string | run this skill instead of choosing |
| `inputs` | object | named inputs (`{{name}}` in templates) |
| `context` | string | background the agent should use |
| `mode` | `plan` \| `loop` | force a mode |
| `harness` | object | knob overrides for this run, e.g. `{"strategy": "got", "max_depth": 2}` |
| `graph` | object | a static workflow to run as written, either `{"steps": …}` or the IR form; it is validated first (400 if invalid) |
| `wait` | bool, default `true` | `false` returns `202` at once and you follow the stream |

`wait: true` returns 200 with the result:

```json
{"run_id": "run_27ac16c9c59e", "status": "ok", "output": "…", "score": 0.9, "task_type": "general",
 "skill": null, "mode": "plan", "error": "", "issues": [], "created_skill": "describe-list"}
```

* `status` is `ok`, `failed` or `cancelled`.
* `score` is the verifier's score in [0, 1]; it is `null` offline or when verification is off.
* `created_skill` names a provisional skill crystallized from this run.

`wait: false` returns 202 with `{"run_id": "run_…", "status": "running", "stream": "/v1/runs/run_…/stream"}`.
The run row exists before the id is returned, so the stream can be opened immediately.

### Reading runs

| Route | Returns |
|---|---|
| `GET /v1/runs?limit=20&all=false&kind=agent` | `{runs: [...]}` — root runs by default (`all=true` includes sub-runs). `kind` is one of `agent`, `ask`, `ingest`, `learn`, `think`, `skill`, `eval` … |
| `GET /v1/runs/{id}` | `{run, graph, children, feedback, running, approvals}` — the run with its realized graph, its direct sub-runs, its feedback, whether it is live, and its pending approvals |
| `GET /v1/runs/{id}/events?after=0&limit=2000` | `{events: [...], last}` — the events of the whole run tree after an event id |
| `GET /v1/runs/{id}/stream?after=0` | Server-Sent Events of the run tree (below) |
| `GET /v1/runs/{id}/graph` | `{graph, states, mermaid}` — the realized graph: ops, edges, per-op status, output, error and attempts |
| `GET /v1/runs/{id}/thoughts` | `{thoughts: [{run_id, node, graph}]}` — the reasoning graphs of the `llm` ops in the tree |
| `POST /v1/runs/{id}/cancel` | `{run_id, cancelling: true}`. Stops the whole tree at its next model call or operation, and the run ends `cancelled`. Returns 409 if the run is not running. Optional body: `{"reason": "…"}` |

An event looks like this:

```json
{"id": 1, "run_id": "run_27ac16c9c59e", "ts": "2026-12-08T21:05:22+00:00", "type": "run.start", "node": null,
 "data": {"kind": "agent", "task": "…", "depth": 0, "parent": null, "skill": null}}
```

`node` is the operation id for op-level events. The event types are listed in
[ARCHITECTURE.md](ARCHITECTURE.md#events). For a UI, the most useful are `run.start` and `run.end` (with
`data.parent` for sub-agents), `plan`, `op.start`, `op.end`, `tool.call`, `tool.result`, `verify`,
`approval.request` and `learn.proposal`.

## Streaming (Server-Sent Events)

`GET /v1/runs/{id}/stream` first replays the tree's events after `?after=` (default 0). It then streams new
events, including those of sub-agents created while it runs, until the root run ends.

```
id: 42
event: op.end
data: {"id": 42, "run_id": "run_…", "ts": "…", "type": "op.end", "node": "s2", "data": {"status": "done", …}}

: keep-alive

event: end
data: {}
```

* A `: keep-alive` comment arrives every 15 s of silence.
* `event: end` closes the stream.
* To resume after a disconnect, reconnect with `?after=<last id>`.
* A browser's `EventSource` cannot send an `Authorization` header. With a token, read the stream with
  `fetch()` and a reader, or proxy it through your backend.

```js
const res = await fetch(`${base}/v1/runs/${id}/stream`, {headers: {Authorization: `Bearer ${token}`}});
const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
// split on blank lines; each frame has "event:" and "data:" lines
```

## Approvals

While the server runs, the engine's approver is a queue. A tool call that needs a person (in `ask` mode,
anything but reads and internal memory) and every `human` op wait in it.

1. The run emits `approval.request` with `data: {id, kind: "tool" | "question", prompt, tool, risk}`, and a
   `pending` row appears in `GET /v1/approvals`.
2. Someone answers with `POST /v1/approvals/{id}`:

   | Body | Effect |
   |---|---|
   | `{"answer": "allow"}` | run this call (`yes` and `true` work too) |
   | `{"answer": "always"}` | run it, and allow this tool until the server restarts |
   | `{"answer": "deny"}` | refuse; the agent sees a refusal and adapts |
   | `{"answer": "<text>"}` | the answer to a `human` question |

3. If nobody answers within `server.approval_timeout` seconds (300), the request expires and counts as a
   denial (`approval.expired`).

| Route | |
|---|---|
| `GET /v1/approvals?status=pending` | `{approvals: [{id, run_id, node, kind, prompt, status, answer, created}]}`; `status` is `pending`, `allowed`, `denied`, `answered`, `expired` or `all` |
| `POST /v1/approvals/{id}` | the updated row. 404 if unknown, 409 if already answered, 410 if the run that asked is gone (a restart) |

## Memory and the data graph

| Route | Body / query | Returns |
|---|---|---|
| `POST /v1/ask` | `{question, k?: 8, rounds?}` | an answer from agentic GraphRAG (below) |
| `POST /v1/ingest` | `{text, source?, title?}` or `{path}` | `{files, chunks, entities, unchanged, skipped, …}`. A `path` must be inside the project folder, else 403 |
| `POST /v1/remember` | `{text, source?, title?}` | `{id}` of the new note |
| `POST /v1/think` | `{problem, strategy?: "got", k?: 3}` | `{answer, strategy, graph, run_id}`: one reasoning graph (its thoughts in `graph`), no tools |
| `GET /v1/graph/stats` | | node and edge counts by type |
| `GET /v1/graph/search?q=&k=8&types=chunk,note` | | `{hits: [{id, type, name, text, source, score, via}]}` — hybrid search (`via`: `bm25`, `vector` or both) |
| `GET /v1/graph/find?name=&type=&limit=10` | | `{nodes: [...]}` — entities by name (inflections normalized) |
| `GET /v1/graph/nodes/{id}?limit=50` | | `{node, neighbors: [{edge, dir: "out" \| "in", weight, node}]}` |
| `GET /v1/graph/export?format=json\|mermaid&limit=500&types=` | | the graph as JSON, or `{mermaid}` |

`POST /v1/ask` returns:

```json
{"answer": "The data graph stores documents, chunks and entities. [1]",
 "found": true, "sufficient": true, "missing": "", "mode": "model",
 "queries": ["What does the data graph store?"],
 "evidence": [{"n": 1, "id": "n_80f9…", "type": "chunk", "name": "notes.md #1", "source": "notes.md",
               "via": "bm25+vector", "text": "The data graph stores documents, chunks and entities. …"}],
 "grounded": 1.0, "uncited": [], "invalid_citations": [], "run_id": "run_…"}
```

* `grounded` is the share of fact sentences that carry a citation. `uncited` lists the sentences without one.
* Citations to evidence that does not exist are removed and listed in `invalid_citations`.
* `mode` is `model`, or `extractive` offline.
* When nothing relevant is found, `found` is `false` and the answer says so in the question's language.

## Skills

| Route | |
|---|---|
| `GET /v1/skills?status=&all=false` | `{skills: [...]}`: the current versions (`all=true` returns every version). Each skill has `name`, `version`, `description`, `status`, `graph`, `doc`, `stats` (runs, ok, fail, streak, avg_score, per-model counts, examples), `source` and `current` |
| `POST /v1/skills` | `{name, graph, description?, doc?, status?: "confirmed" \| "provisional"}` adds a workflow as a skill (a new version if the name exists). The graph is validated first. Returns 201 |
| `GET /v1/skills/graph` | `{edges: [{src, dst, type}], mermaid}`; link types are `uses`, `derived_from` and `refines` |
| `GET /v1/skills/{name}?version=` | the skill with `versions: [{version, status, current}]` and a `mermaid` drawing of its graph |
| `POST /v1/skills/{name}/status` | `{status: "confirmed" \| "provisional" \| "retired", version?}` |
| `POST /v1/skills/{name}/rollback` | makes the previous version current. Returns 409 if there is none |

## Feedback and learning

### `POST /v1/runs/{id}/feedback`

| Field | |
|---|---|
| `rating` | `+`/`-`, `good`/`bad`, a number in -1…1, or stars 1…5 (normalized to a reward in [0, 1]) |
| `comment` | what was wrong, or right |
| `correction` | the right answer. It becomes an eval case, so the lesson is also a regression test |
| `node` | the operation the feedback is about, if you know it |
| `learn` | `true`/`false` overrides `learn.on_feedback` for this call |
| `source` | a label for where the feedback came from (default `api`) |

The response is the stored feedback plus, when learning ran, its report:

```json
{"feedback": {"id": "fb_25e6…", "run_id": "run_27ac…", "rating": 0.0, "comment": "too vague",
              "correction": "multi-hop QA; entity linking; query expansion", "source": "api", "…": "…"},
 "learn": {"feedback": 1,
           "updates": ["case memory updated", "harness arm arm_general_75cf4aa3 rewarded 0.00"],
           "proposals": [{"id": "prop_9fe4…", "kind": "eval_add", "target": "feedback", "status": "applied",
                          "reason": "low-risk change (additive, counted, reversible)", "change": ""},
                         {"id": "prop_1170…", "kind": "playbook_add", "target": "pitfall", "status": "applied",
                          "reason": "low-risk change (additive, counted, reversible)", "change": "too vague"}],
           "run_id": "run_e936…"}}
```

A person's rating *replaces* what the self-check counted for that run: the case outcome, the skill version's
statistics and the harness arm's reward. Rating the same run again changes the verdict and never double-counts.

| Route | |
|---|---|
| `POST /v1/learn` | `{run?}` learns from all pending feedback, or from one run's. Returns the learn report |
| `GET /v1/proposals?status=&limit=50` | `{proposals: [...]}`. Each has `kind` (`eval_add` \| `playbook_add` \| `skill_edit` \| `skill_new`), `target`, `payload`, `before`, `status` (`applied` \| `pending` \| `rejected`), `reason`, `gate` (cases, baseline, candidate, regressed), `run_id` and the times |
| `GET /v1/proposals/{id}` | one proposal |
| `POST /v1/proposals/{id}` | `{decision: "accept" \| "reject", reason?}` — a person's decision on a pending (or rejected) proposal |
| `GET /v1/playbook?all=false` | `{items: [{id, section, text, helpful, harmful, status, source}]}` |
| `POST /v1/playbook` | `{section: strategy \| pitfall \| tool \| format, text}` → `{id, created}` (201 if new, 200 if merged into a similar lesson) |
| `POST /v1/playbook/{id}` | `{status: "active" \| "retired"}` |

## Everything else

| Route | |
|---|---|
| `GET /v1/health` | `{ok: true, version}`, with no token needed |
| `GET /v1/info` | the workspace, the project folder, the model and roles, the permission mode, graph sizes and counts |
| `GET /v1/tools` | `{mode, tools: [{name, risk, source, description, parameters, permission}]}`; `permission` is `allow`, `ask` or `deny` under the current policy |
| `GET /v1/harness?type=&all=false` | `{arms: [{id, task_type, config, pulls, reward, status, parent}]}` |
| `GET /v1/evals` | `{suites: [{name, cases}]}` |
| `POST /v1/evals/{suite}/run` | the suite's results: per-case checks and scores, and a mean score |
| `GET /v1/trajectories?min_score=0.8&limit=100` | verified or well-rated root runs with every model call they made. This is training data, and it stays on the server |

## MCP server

`neurograd mcp serve` speaks MCP over stdio: newline-delimited JSON-RPC 2.0, protocol versions `2025-06-18`,
`2025-03-26` and `2024-11-05`. Register it with any MCP client:

```json
{"mcpServers": {"neurograd": {"command": "neurograd", "args": ["mcp", "serve"],
                              "env": {"NEUROGRAD_HOME": "/path/to/project/.neurograd"}}}}
```

| Tool | Input | Notes |
|---|---|---|
| `neurograd_run` | `{task, skill?, context?}` | solves a task. The result text ends with the `run_id` to rate |
| `neurograd_ask` | `{question}` | read-only. Agentic GraphRAG with numbered sources |
| `neurograd_remember` | `{text, title?}` | stores a fact |
| `neurograd_ingest_text` | `{text, source, title?}` | adds a document's text to the data graph |
| `neurograd_feedback` | `{run_id, rating, comment?, correction?}` | the engine learns from it |
| `neurograd_skills` | `{}` | read-only. Lists skills with status and reliability |
| `neurograd_think` | `{problem, strategy?}` | read-only. One reasoning graph |

* Tool calls run concurrently (up to 4).
* A `notifications/cancelled` for a running `neurograd_run` cancels that run.
* An unknown method returns `-32601`; an unknown tool or bad arguments return `-32602`.
* stdout carries only the protocol, and logs go to stderr.
* **Nobody can be asked to approve** a risky tool call inside an MCP server. Such calls follow the workspace
  permissions (`auto` mode or allow rules) and are otherwise denied.

Neurograd is also an MCP **client**. Every server under `mcp_servers` in the config becomes a set of tools
named `mcp__<server>__<tool>`. Their risk comes from the server's annotations; without annotations a tool
counts as a write. `neurograd mcp list` and `neurograd doctor --mcp` show what was found.
