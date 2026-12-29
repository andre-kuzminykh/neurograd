# HTTP API and MCP server

`neuronium serve` exposes the engine as an HTTP JSON API. User interfaces use it, including Neuronium, the
commercial workspace, and yours. It also has one page of its own, `/watch`: [a run as a graph of
operations](#the-graph-of-operations), live. `neuronium mcp serve` exposes the engine to other agents as an MCP server.
Both run the same engine as the CLI, over the same workspace.

* [Conventions](#conventions)
* [Runs](#runs) · [Checklists](#checklists-and-improving-a-result) ·
  [Streaming (SSE)](#streaming-server-sent-events) · [The graph of operations](#the-graph-of-operations) ·
  [Approvals](#approvals)
* [The company](#the-company): [employees](#employees) · [work with one](#work-with-an-employee) ·
  [one's own preferences](#ones-own-preferences) · [people and access](#people-and-access)
* [Memory and the data graph](#memory-and-the-data-graph) · [Skills](#skills)
* [Feedback and learning](#feedback-and-learning) · [The decision journal](#the-decision-journal) ·
  [Measuring](#measuring)
* [Typed records](#typed-records) · [Plug-ins and artifacts](#plug-ins-and-artifacts) ·
  [Static processes](#static-processes) · [Security](#security)
* [Everything else](#everything-else) · [MCP server](#mcp-server)

## Conventions

```bash
export NEURONIUM_API_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
neuronium serve                                   # http://127.0.0.1:8765
neuronium serve --port 9000 --cors http://localhost:5173,https://ui.example.internal
neuronium serve --host 0.0.0.0 --allow-remote     # only with a token; put TLS in front (a reverse proxy)
```

* **Base path** `/v1`. `GET /v1` lists every route with a one-line description (`routes`), and the right each needs
  (`rights`, by `METHOD path`).
* **Bodies.** Request and response bodies are JSON. POST bodies must be JSON objects, up to 20 MB.
* **Auth.** If the variable named by `server.token_env` (default `NEURONIUM_API_TOKEN`) is set, every route
  except `GET /v1/health` and the page `GET /watch`, which has nothing of the workspace in it and asks for the
  token, requires `Authorization: Bearer <token>`. The server refuses to bind a non-loopback
  address without a token and `--allow-remote`. This token is the owner's. A company gives other people and programs
  [named tokens](#the-company), each with a role.
* **Without a token** the API answers programs of the same computer and its own page (`/watch`). Another web page may
  call it only from an origin given with `--cors`: a page of any other site, or one whose name was made to lead to this
  computer, gets 403.
* **CORS.** It is off unless origins are listed with `--cors` (or `server.cors`). Allowed origins receive the
  usual headers, and `OPTIONS` is answered with 204.
* **Errors.** An error is `{"error": "message"}` with a status code. A stack trace never reaches the client;
  it is logged on the server's stderr.

  | Status | Meaning |
  |---|---|
  | 400 | invalid input |
  | 401 | missing or wrong token |
  | 403 | a path outside the project; something the caller may not do ([the company](#the-company)); a web page that was not let in |
  | 404 | unknown route, run, skill, node or proposal, or any other thing a path or body names (a record, an alarm, a journal entry, an artifact, a plug-in, a bench, an experiment, a process or a version) |
  | 405 | wrong method |
  | 409 | conflict, for example an approval that was already answered, a run that is not running, an experiment that is no longer running, or a process version that cannot make that move |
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
| `mode` | `plan` \| `loop` | force a mode (either one also skips the fast path) |
| `harness` | object | knob overrides for this run, e.g. `{"strategy": "got", "max_depth": 2}`; `{"check_rounds": 2}` sends an answer that fails its check back to work, twice at most (1 when nothing is said; 0: it is only reworded) |
| `graph` | object | a static workflow to run as written, either `{"steps": …}` or the IR form; it is validated first (400 if invalid) |
| `checklist` | array | what "done" means for this result: items such as `"must: cites the price"` or `{text, must, check}` (see [checklists](#checklists-and-improving-a-result)) |
| `wait` | bool, default `true` | `false` returns `202` at once and you follow the stream |
| `tools` | array | your own tools for this run, called by you while it runs (see [your tools and your model](#your-tools-and-your-model)); needs `wait: false` |
| `toolset` | `all` \| `caller` | `all` (default): your tools beside the engine's; `caller`: yours only, and nothing of the engine's own: no files, commands, skills, memory or project instructions |
| `instructions` | string | your product's instructions: who the agent is to the person, its rules and limits (60,000 characters at most). They go into the system message of every kind of call, and its sub-agents work by them too |
| `model` | string or object | the name of a model in the config's `models`, or `{"by": "caller", …}` for one whose calls you answer (below) |
| `record` | bool, default `true` | `false`: nothing is learned from the run (no case, skill, statistics or episode in memory) and a run that uses tools keeps no conversation to continue it with |

`wait: true` returns 200 with the result:

```json
{"run_id": "run_27ac16c9c59e", "status": "ok", "output": "…", "score": 0.9, "task_type": "general",
 "skill": null, "mode": "plan", "error": "", "issues": [], "created_skill": "describe-list", "notes": [],
 "checklist": null, "changes": null}
```

* `status` is `ok`, `failed` or `cancelled`. A run in the list (`GET /v1/runs`) may also be `running`, or
  `interrupted`: its process died while it ran, and the server found it when it started (`POST /v1/runs/{id}/resume`
  goes on with it, whichever way it worked).
* `score` is the verifier's score in [0, 1]; it is `null` offline or when verification is off.
* `mode` is `skill`, `direct` (answered in one call by the fast path), `plan` or `loop`.
* `created_skill` names a provisional skill crystallized from this run.
* `notes` lists what the trace says a person should know and the status does not: the plan fell back to one step
  ("the planner's plan was not usable twice (…); the task ran as one step instead"), the task was planned in
  parts, an answer stopped at the output limit even after asking for more (with the role whose `max_tokens` to
  raise), inputs were shortened before a step read them. A run whose plan was still open when it stopped has
  `status: "failed"` and an `error` saying what was left.
* `checklist` is the checklist verdict when a checklist judged the result:
  `{id, version, key, status, score, passed, of, musts, wants, failed, unknown, coverage}`. `score` is then the
  checklist's score. Otherwise it is `null`.
* `changes` is what the run changed in the working folder, as `GET /v1/runs/{id}/changes` gives it: the files
  added, modified and deleted by any of its tools (`shell` too), with the lines `fs_write` and `fs_edit` added
  and removed. A failed run has it too. It is `null` when the run made no call that could change a file, or when
  `harness.changes` is false.

`wait: false` returns 202 with `{"run_id": "run_…", "status": "running", "stream": "/v1/runs/run_…/stream"}`.
The run row exists before the id is returned, so the stream can be opened immediately.

### Your tools and your model

A product that embeds the engine has its own tools (files, records, connected systems), with its own permissions and
its own people's approvals, and its own models, with its keys, limits and accounts. It lends them to one run, and
answers their calls itself: the engine then holds none of the product's keys or data, needs no way out to the
network, and never sees another customer's tools.

```json
{"task": "Write the offer from our prices", "mode": "loop", "wait": false, "toolset": "caller", "record": false,
 "instructions": "You are Nr, the company's assistant. …",
 "tools": [{"name": "file_read", "description": "Read one of the company's files.", "risk": "read",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}],
 "model": {"by": "caller", "name": "our-large-model", "context_window": 200000, "max_tokens": 8000}}
```

* A tool is `{name, description, parameters, risk, timeout}`. `parameters` is the JSON schema of an object. `risk` is
  `read`, `write` (the default), `network` or `exec`: calls that only read run at the same time, one that acts is
  written down before it runs, and `permissions.mode: read-only` refuses it. `timeout` is how long you may take, in
  seconds (900 by default, a day at most). At most 128 tools; a name is 1 to 64 letters, digits, `_` or `-`.
* The engine asks no person about your tools: you do, before you answer. A `deny` rule of the workspace still holds.
* `model` is `{by: "caller", name, context_window, max_tokens, vision, timeout}`. Every call of the run, in every
  role and in its sub-agents, goes to it.

What the run needs comes on its [stream](#streaming-server-sent-events) as `tool.request` (`id`, `tool`, `args`, `risk`,
`timeout`) or `model.request` (`id`, `purpose`, `role`, and how many `messages` and `tools`). Several may wait at once.
Read the call, make it, and post the answer to the same address:

| Route | |
|---|---|
| `GET /v1/runs/{id}/calls` | `{calls: [{id, kind, run_id, seconds, …}]}`: the calls waiting now, oldest first (after a lost connection, start here). `kind` is `tool` or `model` |
| `GET /v1/runs/{id}/calls/{call}` | the call, whole. A tool's: `{tool, args, risk, timeout}`. A model's: `{purpose, role, messages: [{role, content, tool_calls?, tool_call_id?, name?, images?}], tools: [{name, description, parameters}], json, max_tokens?, temperature?, …}`. 404 when this run waits for no such call, 409 when it is over |
| `POST /v1/runs/{id}/calls/{call}` | your answer (below) → `{id, answered: true}`. The first one counts; 409 after it, or when the wait has ended |

* A tool's answer is `{"content": …}` (text, or data the engine writes as JSON) or `{"ok": false, "error": "why"}`:
  the model reads the reason and goes on. When a person of yours said no, add `"refused": true`: their no is final.
  The check of the answer is told what they did not allow, and the answer is not sent back to work over it, so nobody
  is asked twice.
* A model's answer is `{"text": "…", "tool_calls": [{id, name, arguments}], "usage": {input, output, cached,
  cache_write}, "finish": "stop", "model": "…"}`, or `{"error": "why", "transient": true, "overflow": false,
  "cut": false, "status": 429}`. The engine asks again after a `transient` error, shortens the conversation after
  an `overflow`, and ends the run on any other. `finish: "length"` says the answer was cut off, and the engine asks
  it to go on. An answer that reached its output limit in the middle of a tool's call is `"cut": true` (or the call
  as far as it was written, with `finish: "length"`): the call is not made, and the model is asked for a smaller one.
  Count the whole prompt in `usage.input`, what your cache served included: the engine sizes the conversation by it.
* `"waited": seconds` in either answer says how long you waited for a person: the run's time budget does not count it.
* A cancelled run stops waiting at once.

### Reading runs

| Route | Returns |
|---|---|
| `GET /v1/runs?limit=20&all=false&kind=agent` | `{runs: [...]}` — root runs by default (`all=true` includes sub-runs). `kind` is one of `agent`, `ask`, `ingest`, `learn`, `think`, `skill`, `eval` … |
| `GET /v1/runs/{id}` | `{run, graph, steps, children, feedback, running, approvals}` — the run with its realized graph, its direct sub-runs, its feedback, whether it is live, and its pending approvals. `steps` is the list the tool loop works by, as it now stands: `{n, of, steps: [{id, what, state}]}`, `state` one of `next`, `now`, `done`, `dropped`, and "step `n` of `of`" the one it is at; `null` for a run that keeps no list |
| `GET /v1/runs/{id}/events?after=0&limit=2000` | `{events: [...], last}` — the events of the whole run tree after an event id |
| `GET /v1/runs/{id}/stream?after=0` | Server-Sent Events of the run tree (below) |
| `GET /v1/runs/{id}/graph` | `{graph, states, mermaid}` — the realized graph: ops, edges, per-op status, output, error and attempts |
| `GET /v1/runs/{id}/operations` | `{run_id, began, ended, patches, last}` — everything the run did as [one graph](#the-graph-of-operations), its sub-agents' inside their steps |
| `GET /v1/runs/{id}/operations/stream?after=0` | the same as Server-Sent Events while the run works |
| `GET /v1/runs/{id}/thoughts` | `{thoughts: [{run_id, node, graph}]}` — the reasoning graphs of the `llm` ops in the tree |
| `GET /v1/runs/{id}/changes` | `{run_id, running, changes}` — what the run's tree changed in the working folder: `changes` is `{files: [{path, change, size_before, size_after, added?, removed?}], added, modified, deleted, lines: {added, removed}, complete}`, with `change` one of `added`, `modified`, `deleted`, and `added`/`removed` the lines `fs_write` and `fs_edit` changed in that file; `null` while the run goes on, or when it made no call that could change a file |
| `POST /v1/runs/{id}/say` | what the person adds while the run goes on: `{"text": "…"}` → `{run_id, n}`. Each part of the run reads it before its next step, and the result is checked against the task with it. 409 when the run is not running |
| `POST /v1/runs/{id}/forget` | deletes a run that is over, with everything kept of its tree (events, conversation, graphs, verdicts, feedback, its case and its episode in memory) → `{run_id, runs, forgotten: true}`. A skill or a lesson learned from it stays. 409 while it runs |
| `POST /v1/runs/{id}/cancel` | `{run_id, cancelling: true}`. Stops the whole tree at its next model call or operation, and the run ends `cancelled`. Returns 409 if the run is not running. Optional body: `{"reason": "…"}` |
| `POST /v1/runs/{id}/resume` | The result of the run, as `POST /v1/runs` gives it. Goes on with a run that stopped: one `interrupted` (its process died), still `running` under a process that is gone, `failed` or `cancelled`. It goes on under the same run id, with the settings it ran with, from what it kept (`run.resumed` says which, `kept`). `graph`: a plan, a skill, a process: what was done is not done again, a list goes on from the item it had come to, and so do the sub-runs inside its steps. `conversation`: the tool loop: its messages are read back and every call of its last turn gets a result (the one written when it finished; a call that only reads, made again; `TOOL_NOT_STARTED` for one never begun). `request`: it had begun neither, and begins again. **An action that began and never answered** is not repeated: a question asks whether it was done (`question.asked`, answered as any question is), and with nobody to answer the tool loop reads `TOOL_OUTCOME_UNKNOWN`, while a graph stops there. A run whose process died has what was left of its budget, one that failed or was cancelled a new one. Returns 409 for a run that is still running, finished `ok`, a sub-run, or kept nothing (a shadow run, a run with `harness.transcript` off, a run from before this version). Body: `{"wait": false}` returns 202 with `{run_id, status: "running", stream}`, as `POST /v1/runs` does. A run that worked with its caller's `tools` or `model` needs them again in the body, and the server never continues it by itself |

An event looks like this:

```json
{"id": 1, "run_id": "run_27ac16c9c59e", "ts": "2026-12-08T21:05:22+00:00", "type": "run.start", "node": null,
 "data": {"kind": "agent", "task": "…", "depth": 0, "parent": null, "skill": null}}
```

`node` is the operation id for op-level events. The event types are listed in
[ARCHITECTURE.md](ARCHITECTURE.md#events). For a UI, the most useful are `run.start` and `run.end` (with
`data.parent` for sub-agents), `plan`, `op.start`, `op.end`, `tool.call`, `tool.result`, `guard`, `verify`,
`approval.request` and `learn.proposal`; for a run with your tools or your model, `tool.request` and `model.request`.

### Checklists and improving a result

A checklist says what "done" means for a result, one yes/no question at a time. Each item is a **must** (the
result is useless without it) or a **want** (it makes the result better). Write an item as text, such as
`"must: cites the price"` or `"want: under 100 words"` (no prefix means must), or as an object
`{text, must, check}`. A `check` is a rule that runs as code, like an eval case's: `contains`, `not_contains`,
`regex`, `equals`, `min_len`, `max_len`, `similar` or `json_field`. Rules run first; then a judge model decides
each remaining item on its own.

* Each item gets a verdict, `yes`, `no` or `unknown`, and says who gave it: `by` is `code`, `judge` or `person`.
  Offline, the items for the judge stay `unknown`.
* `status` is `passed` (every must is `yes`), `failed` (a must is `no`) or `blocked` (a must is `unknown`; unknown
  is never yes).
* `score` is the share of wants that pass when every must passes (1.0 without wants), 0 when a must fails, and
  `null` when the checklist is blocked. `coverage` is the share of items that could be decided at all.
* Every item must be able to fail. A rule that an empty answer, a refusal and a stub all pass is dropped (and
  listed in `dropped`). When every must is a guard (`not_contains`, `max_len`), one more must is added: the result
  does what the task asks.
* A checklist is identified by the hash of its items. Editing it makes a new version, and every verdict names the
  version it was judged by.
* A result built on [typed records](#typed-records) gets two more items: the records it relied on are fresh, and
  it agrees with them.

Checklists come from `POST /v1/runs` (its `checklist` field), from the skill that ran (its acceptance items, see
`POST /v1/skills/{name}/acceptance`), or from a model asked to write one.

| Route | |
|---|---|
| `GET /v1/runs/{id}/checklist` | `{run_id, checklist, summary, iteration}`: the last verdict stored for the run. `iteration` counts the improvement attempts behind it. 404 if the run has no checklist |
| `POST /v1/runs/{id}/checklist` | judges the run's current result again → `{run_id, checklist, summary, line}` (body below) |
| `POST /v1/runs/{id}/redo` | one more attempt at what failed: `{note?, items?, max_iter?: 1}` |
| `POST /v1/runs/{id}/auto` | attempts until the checklist reaches a target: `{target?, max_iter?, items?, note?}` |
| `POST /v1/runs/{id}/ways` | the run's task done again in [other ways](#other-ways): `{context?, harness?, wait?: true}` → the result of a new run with `ways` |
| `POST /v1/runs/{id}/accept` | a person accepts the current result: `{reason?, scope?}` → `{feedback, journal, learn}` |

The body of `POST /v1/runs/{id}/checklist`:

| Field | Type | |
|---|---|---|
| `items` | array | judge by these items instead: a person's edit, so a new version |
| `verdicts` | object | a person's own calls on items, e.g. `{"i2": "yes"}` (`yes`, `no` or `unknown`). They replace the checker's verdicts and are marked `by: "person"` |
| `generate` | bool | when there is no checklist to use, have a model write one |

Without `items`, the run is judged by the checklist it was last judged by, else by the skill's acceptance items,
else (with `generate`) by one a model writes. With none of these the answer is 400. The new verdict is stored, and
the run's score becomes its score. A summary:

```json
{"status": "passed", "score": 0.5, "passed": 3, "of": 4, "musts": {"passed": 2, "of": 2},
 "wants": {"passed": 1, "of": 2}, "failed": ["i4"], "unknown": [], "coverage": 1.0,
 "items": [{"id": "i1", "text": "cites the price", "must": true, "verdict": "yes", "by": "judge", "note": "…"}, …]}
```

`line` says the same in words: `3 of 4 · musts 2/2 · wants 1/2 · failed: under 100 words`.

**Redo and auto.** `redo` makes one attempt (or `max_iter`) at the failed items, musts first, and at the person's
`note`. `auto` makes attempts until every must passes and at least `target` of the wants do (default
`harness.improve_target`, 1.0). When the run has no checklist and its skill none, a model writes one first, if a
model is configured.

* With a checklist, every attempt is judged and kept, a new one is adopted only when it is better and loses no must
  that passed, and the best becomes the run's result. The checklist does not judge a `redo`'s `note`, so after a
  note an attempt that ties is adopted too: the person asked for the change.
* `auto` stops at the target (`stop: "reached"`), after `harness.improve_patience` attempts without progress
  (`plateau`), on an attempt that loses a must that passed (`regression`; that attempt is discarded), at
  `max_iter` (default `harness.improve_max_iter`, 3) or when the budget ends (`budget`).
* Without a checklist, `auto` refuses (400): it could not know when to stop. `redo` then makes one attempt from the
  note and adopts it.
* Offline nothing is attempted: `stop` is `offline` and the result stays as it was.
* 400 when the run has no result to improve.

Both return `{run_id, mode, stop, changed, output, summary, start, line, attempts, journal, checklist}`. `start` is
the verdict before, `changed` says whether the result changed, `attempts` lists every attempt
(`{id, output, score, line, chosen}`), and `journal` is the id of the decision-journal entry: a `redo` is the
person's request, an `auto` is recorded as the agent's own choice.

<a id="other-ways"></a>**Other ways.** The task is done again up to three times, each time with one change drawn
from the run's record, and the best answer is kept ([how](ARCHITECTURE.md#other-ways)). The result is a new run; the
first stays as it was. `context` is the conversation or material the task needs, as for `POST /v1/runs`; `harness`
overrides the first run's settings; `wait: false` returns 202 at once, as there. The body is the new run's result
with `ways`:

```json
{"base": "run_…", "decision": "adopt", "changed": true, "chosen": "method", "run": "run_…",
 "change": "It asks a second shop too", "why": "it names the price its source returned",
 "tries": [{"id": "method", "run": "run_…", "change": "…", "verdict": "helped", "why": "…", "out": "", "score": 0.9}, …],
 "settings": {}, "lesson": {"when": "a price is asked for", "text": "…", "seen": ["M1"]}}
```

`changed: false` with `chosen: "before"` means that nothing gave a better answer. A try with `out` gave none that
could be taken. 409, with the reason, when the run is still running, is a sub-run, called a tool that may change
something, worked with its caller's tools or model, was done by an employee for one person, or no model is configured. Rate the new run (`accept`, `feedback`) for its lesson to be learned.

**Accept** is the strongest verdict. It counts as a rating of 1.0 by a person, is learned from like
`POST /v1/runs/{id}/feedback`, and is journaled with the checklist verdict the result was accepted under. `scope`
(`personal`, `team` or `company`) says whom the lesson is for; any other value is 400.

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
* `event: end` closes the stream. A run that was continued streams on past the end of its first attempt.
* To resume after a disconnect, reconnect with `?after=<last id>`.
* A browser's `EventSource` cannot send an `Authorization` header. With a token, read the stream with
  `fetch()` and a reader, or proxy it through your backend.

```js
const res = await fetch(`${base}/v1/runs/${id}/stream`, {headers: {Authorization: `Bearer ${token}`}});
const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
// split on blank lines; each frame has "event:" and "data:" lines
```

## The graph of operations

Everything the engine does for a task is an operation of one graph: what it recalled, the plan and its steps, a turn of
the model and the calls it made, a sub-agent with a graph of its own inside its step, a person's words, the check, the
answer, the lesson kept. The graph is rebuilt as the work goes: a step that failed is repaired or replaced, a person's
words change the plan, a check that fails adds what was missing.

**The page.** `GET /watch` shows it: live, with approvals and questions answered at the step that waits, words added to
the task, and any moment of the run on its time line. `/watch#<run id>` opens one run. `neuronium watch` serves the page
on this computer and opens it; `neuronium watch RUN --html FILE` writes a run into one file that plays it again with no
server (whoever has the file reads the run's prompts and results).

**The data.** `GET /v1/runs/{id}/operations` returns `patches` in the order things happened, and
`GET /v1/runs/{id}/operations/stream` sends them while the run works (`event: patches`, an array; then `event: end`). It
is read from the store, so a run of another process, a bot or a terminal, is seen live too. A reader that applies the
patches in order has the graph at that moment; one that stops earlier has it as it was then. A patch is
`{"t": milliseconds since the run began, "e": the event's id}` and one of:

| | |
|---|---|
| `run` | `{id, run, kind, task, depth, up, in, status, …}`: a run of the tree; `in` is the node it is drawn inside |
| `node` | what is new about an operation, merged by `id`: `run`, `kind` (`task`, `plan`, `llm`, `think`, `tool`, `code`, `agent`, `skill`, `human`, `check`, `recall`, `way`, `learn`, `answer`), `code` (the stage, for one no step of the plan made), `name`, `does` (the tool), `what`, `status` (`waiting`, `running`, `asking`, `done`, `failed`, `skipped`), `t0`, `t1`, `out`, `error`, `score`, `issues`, `model`, `calls`, `tin`, `tout`, `tries`, `items` and `ticks`, `thoughts`, `ask` (a question that waits, with its `approval`), `gone` (dropped from the graph). A step of the list the tool loop works by is a `plan` node with the code `step`, `no` and `of` ("step 2 of 5"); what is done for it carries its id in `step` |
| `edge` | `{id, src, dst, kind, label}`: `flow`, `data`, `repair`, `again`, `words`, `error`, `fallback`, `aside` |
| `cut` | the id of an edge that is no more |
| `line` | one more line of a node's log: `{node, code, text, …}` |
| `change` | the graph was rebuilt: `{n, run, kind, why, add, drop, at}`; `kind` is `part`, `person`, `check`, `retry`, `replace`, `replan`, `loop`, `steps` (the tool loop's list of steps changed), `method`, `deeper`, `search`, `fallback`, `resumed` or `together`; `resumed` (the run went on after it had stopped) says how long it `stood`, in milliseconds, which is no time of the work |
| `file` | a file of the project or a page of the web a step went through, merged by `id` (its path from the project's folder, or its address): `kind` (`file`, `page`); how many times it was `found` (by a search), `read`, `wrote`, `sent` or `missed` (the call failed); `now`, what a call is doing with it at this moment; `by` and `at`, the node that touched it last and when; `change`, `added`, `removed`, what the run changed in it |

To go on after a lost connection, pass the largest `e` you have as `after`.

**The project's files.** The page draws them as a graph beside the operations, and lights the ones the work goes through.

| | |
|---|---|
| `GET /v1/files` | `{files: [{path, size, modified}], links: [[path, path]], total, complete}`: the project's files, the ones changed last (`?limit=`, at most 2000), by name. A link joins two files when one names the other: a link or a `[[name]]` in a document, a file's name in a text, an import in Python or JavaScript. Names that begin with a dot, dependencies and build output are not listed, and links that lead outside the folder are not followed |
| `GET /v1/files/content?path=` | one file to read: `{path, size, modified, kind}`; `kind` is `text` (with `text`; a workbook, a document, slides and a PDF come as text too, and `cut` says it is only the beginning), `picture` (`type`, `data` in base64, `width`, `height`) or `other` (`what` it is). The values of secrets in the server's environment are `[hidden]`. 404 for a file that is not there or that the listing does not show |

Both are the owner's: a token with a role in a company does not open them.

## Approvals

While the server runs, the engine's approver is a queue. A tool call that needs a person (in `ask` mode,
anything but reads and internal memory), every `human` op and every question the tool loop asks with
`ask_person` wait in it.

1. The run emits `approval.request` with `data: {id, kind: "tool" | "question", prompt, tool, risk}`, plus
   `options` for a question that offers choices, and a `pending` row appears in `GET /v1/approvals`. A
   question's `prompt` ends with its choices, as `Options: a · b`.
2. Someone answers with `POST /v1/approvals/{id}`:

   | Body | Effect |
   |---|---|
   | `{"answer": "allow"}` | run this call (`yes` and `true` work too) |
   | `{"answer": "always"}` | run it, and allow this tool until the server restarts |
   | `{"answer": "deny"}` | refuse; the agent sees a refusal and adapts |
   | `{"answer": "<text>"}` | the answer to a question |

3. If nobody answers within `server.approval_timeout` seconds (300), the request expires and counts as a
   denial (`approval.expired`).

A run waits for a question's answer for a while (`harness.ask_wait`, 120 seconds, or the wait the model asked
for), then goes on without it. The question stays `pending` until `server.approval_timeout`: an answer that comes
in that time reaches a tool loop's next request as the person's message (`question.answered` with `late: true`,
then `question.delivered`). When the run ends, or a plan's `human` step stops waiting, the questions it still waits
on become `withdrawn` (`approval.withdrawn`), and an answer to one gets 409.

| Route | |
|---|---|
| `GET /v1/approvals?status=pending` | `{approvals: [{id, run_id, node, kind, prompt, status, answer, created}]}`; `status` is `pending`, `allowed`, `denied`, `answered`, `expired`, `withdrawn` or `all` |
| `POST /v1/approvals/{id}` | the updated row. 404 if unknown, 409 if already answered, expired or withdrawn, 410 if the run that asked is gone (a restart) |

## The company

A company has [AI employees, people and rules of access](COMPANY.md). A product of yours calls these routes with a
[named token](#people-and-access) of its own; an employee works with its own instructions, model, tools and documents,
whoever calls it.

**Who calls.** The token says it, and a request never does:

* the token in `NEURONIUM_API_TOKEN` is the owner's, and opens every route of this document;
* a **named token** (`nrn_…`, made with `neuronium tokens add` or `POST /v1/tokens`) stands for one person, with the role
  they have at that moment, or for a program, with a role of its own. It is shown once, kept as a hash, ends on its day
  and can be revoked at once;
* without `NEURONIUM_API_TOKEN` a program on the same computer is the owner, until the first named token is made. From
  then on every call needs a token (a revoked one counts: the open door does not come back by itself).

`GET /v1` gives each route's `right`: `open` (no token), `known` (any token that works; the company's rules decide the
rest), or the right a caller must hold: `employees`, `people`, `tokens`, `audit`, `runs`, `teach`, `export` or
`workspace`. A route that is not in this section needs `workspace`, which only the role `owner` has unless you give it to
a role of your own.

A refusal is `403 {"error": "in words", "reason": "no_right", "about": "act"}` and a line of the
[record of access](#people-and-access). The reasons: `inactive`, `no_role`, `no_right`, `more_than_own`, `acts_alone`,
`off`, `not_open`, `tool_denied`, `tool_not_given`, `read_only`, `no_approver`, `second_person`, `not_approver`,
`limit_runs`, `limit_tokens`. An employee that is not open to the caller is `404`, like one that does not exist.

### Employees

| Route | |
|---|---|
| `GET /v1/employees` | `{employees: […]}`: those open to the caller, each `{id, name, does, tools, mode}`. For who may manage employees: all of them, whole, with the `kits` of tools and the `models` one can be given |
| `POST /v1/employees` | makes one from `{name, does?, instructions?, tools?, deny?, model?, mode?, talk?, …}` ([the fields](COMPANY.md#an-employee)) |
| `POST /v1/employees/draft` | `{words, previous?, language?}` → `{draft}`: an employee drafted by the model from "I need someone who answers suppliers". Nothing is made: show it, and `POST /v1/employees` it on a yes. The company's documents or records are among its `reads` only when the words name them |
| `GET /v1/employees/{id}` | one of them, by id or name |
| `POST /v1/employees/{id}` | changes the fields named and no others |
| `POST /v1/employees/{id}/remove` | `{purge?}`. Its memory is put aside; `purge: true` deletes it |
| `POST /v1/employees/{id}/read` | documents into its memory, for everybody who asks it: `{text, title?}`, `{path}` (inside its folder), or `{}` for the whole folder → `{files, unchanged, chunks, skipped}` |
| `POST /v1/employees/{id}/export` | `{personal?: "mask" \| "keep" \| "skip", plain_only?, hold_out?: 0.2}` → `{journal: […], trajectories: […], runs, verdicts, held_out, masked, …}`: [training data](OWN-MODELS.md) from the work people accepted. `hold_out` is the share of it that stays here, to compare on |
| `POST /v1/employees/{id}/compare` | `{model, limit?, exported?}` → the employee's model and another one on its own accepted cases: `{verdict, reason, score, better, worse, rows}`. What was exported is left out, for a model trained on it knows the answers; `exported: true` takes it too. It answers when the cases are done, which takes minutes |
| `POST /v1/employees/{id}/model` | `{model, force?, reason?}`: puts it to work on another model, only after a comparison that found it not worse, or with `force` and a `reason` |
| `POST /v1/employees/{id}/rollback` | back to the model it had before |

### Work with an employee

`POST /v1/employees/{id}/runs` gives it a task:

```bash
curl -s http://127.0.0.1:8765/v1/employees/suppliers/runs -H "Authorization: Bearer $TOKEN" \
  -d '{"task": "Which supplier has the shortest delivery?", "conversation": "ticket-7"}'
```

| Field | |
|---|---|
| `task` | required |
| `context` | text it should know for this task |
| `conversation` | a name of yours: what was said in it before goes along. Each token has conversations of its own, and a program's token keeps the memory of each apart too, so one of your customers is not told of another |
| `mode` | `auto`, `plan` or `loop` |
| `wait` | `true` (default): the answer is `{run_id, status, output, score, error, issues, notes, mode, checklist}`. `false`: `202 {run_id, status, stream}` at once |

Its instructions, model and tools are its own: a request that names them gets 400.

| Route | |
|---|---|
| `GET /v1/employees/{id}/runs?limit=50` | `{runs: […]}`: the caller's. With the right `runs`, everybody's (`?person=`), and looking is written in the record |
| `GET /v1/employees/{id}/runs/{run}` | `{run_id, person, status, task, output, score, tokens, running, feedback, approvals, …}` |
| `GET /v1/employees/{id}/runs/{run}/stream` | what it is doing, as [Server-Sent Events](#streaming-server-sent-events). A caller without `workspace` gets the steps (a plan's, or those of the tool loop's list: `loop.steps`) and the names of the tools, and never a prompt, the employee's instructions, what a tool returned or why a list changed |
| `POST /v1/employees/{id}/runs/{run}/say` | `{text}`: words to a task that runs, from the person who gave it |
| `POST /v1/employees/{id}/runs/{run}/cancel` | stops it |
| `POST /v1/employees/{id}/runs/{run}/feedback` | `{rating, comment?, correction?, language?}` → `{noted, proposal}`. `proposal` is a wish the person's remarks point to together: ask them, and `POST /v1/me/proposals/{id}` |

**An action that needs a yes** waits up to `company.approval_timeout` seconds (1800), and any surface may answer it: this
API, a chat, the terminal.

| Route | |
|---|---|
| `GET /v1/company/approvals?all=1` | `{approvals: [{id, kind, employee, run_id, tool, risk, args, prompt, options, asker, approvers, status, yours}]}`: those the caller may answer (`yours`) or asked for. `all=1`: with those that ended |
| `POST /v1/company/approvals/{id}` | `{"answer": "yes"}` or `"no"`; for a `question`, the answer in words. 403 for one who may not, 409 when it was answered already or its time ended |

### One's own preferences

They are the caller's own. No route shows, or lets anybody change, those of somebody else.

| Route | |
|---|---|
| `GET /v1/me` | `{id, name, role, groups, rights, limits, today: {runs, tokens}}` |
| `GET /v1/me/preferences` | `{preferences: [{id, kind, text, origin, said, surface, created}], proposals: [{id, text, evidence}]}` |
| `POST /v1/me/preferences` | `{text, kind?}`: a short line, "Prices with VAT". `kind` is `language`, `length`, `tone`, `format`, `units`, `always`, `never` or `other` |
| `POST /v1/me/preferences/{id}` | `{text}` puts other words; `{undo: true}` takes it back and returns what it had replaced; `{remove: true}` deletes it |
| `POST /v1/me/proposals/{id}` | `{accept: true}` or `false` |
| `POST /v1/me/forget` | `{sure: true}`: "forget me". Deletes the caller's preferences, conversations, runs, notes and files in every employee → `{forgotten: {preferences, runs, files}}` ([what stays](COMPANY.md#forget-me)) |

### People and access

| Route | |
|---|---|
| `GET /v1/people` | `{people: [{id, name, role, groups, active, limits, handles, today, from}], groups}`. `from: "config"`: let in by `allow_users` of a channel |
| `POST /v1/people` | `{name, role?, groups?, handles?: {telegram, slack, email}, limits?: {runs_per_day, tokens_per_day}}` |
| `GET /v1/people/{id}` | one person, by id or name |
| `GET /v1/people/{id}/can?employee=&tool=&subject=` | what would be decided: `{verdict: "allow" \| "ask" \| "deny", reason, by}`. Nothing is done |
| `POST /v1/people/{id}` | changes the fields named; `{active: false}` switches somebody off at once. `tokens_they_made` lists the programs' tokens that go on working |
| `POST /v1/people/{id}/remove` | `{forget?}`: removes them, with what they wrote when `forget` is true |
| `POST /v1/people/{id}/forget` | deletes what is kept of their words |
| `GET /v1/invites` | those that wait |
| `POST /v1/invites` | `{role?, groups?, name?, days?, person?}` → `{code, expires, …}`. The code lets one person in, once, and is shown this once. `person`: somebody already here, who adds a channel |
| `POST /v1/invites/{id}/cancel` | |
| `GET /v1/roles` | `{roles: [{name, rights, limits, note}], rights: {right: what it means}}` |
| `POST /v1/roles` | `{name, rights?, limits?, note?}` makes or changes a role |
| `POST /v1/roles/{name}/remove` | a role of your own that nobody has |
| `GET /v1/tokens` | `{tokens: [{id, name, role, person, by, created, expires, revoked, used, works}]}` |
| `POST /v1/tokens` | `{name, role \| person, days?}` → the line and the `token`, this once. 90 days unless said; `days: 0`: no end |
| `POST /v1/tokens/{id}/revoke` | |
| `GET /v1/audit?who=&action=&target=&denied=1&since=&after=&limit=100` | `{audit: [{n, ts, who, surface, action, target, verdict, reason, data, times}]}`: every change of access and every refusal, oldest first. Keep the last `n` and ask `after=` it for the next ones |
| `GET /v1/company/usage?days=30` | `{usage: [{employee, person, runs, tokens}]}` |
| `GET /v1/company/export?people=1` | [the company as one file](COMPANY.md#the-company-in-a-file). `people=1` adds the people with their ids, which are personal data |
| `POST /v1/company/load` | brings the company to what such a file says → `{roles, people, employees}`, each `{added, changed, same}` |

Nobody gives a role, a token or an employee a right they do not hold themselves (`more_than_own`), nor changes or switches
on an employee that does without asking what they may not do (`acts_alone`): they may switch it off or remove it.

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
* `via` says how an item was found: `bm25` and `vector` by search, `graph` by the walk from the entities the hits
  mention, `title` because the question names its document, `link` because a passage found before names its
  document. An item found in several ways joins them with `+`.
* When nothing relevant is found, `found` is `false` and the answer says so in the question's language.

## Skills

| Route | |
|---|---|
| `GET /v1/skills?status=&all=false` | `{skills: [...]}`: the current versions (`all=true` returns every version). Each skill has `name`, `version`, `description`, `status`, `graph`, `doc`, `stats` (runs, ok, fail, streak, avg_score, per-model counts, examples), `source` and `current` |
| `POST /v1/skills` | `{name, graph, description?, doc?, status?: "confirmed" \| "provisional"}` adds a workflow as a skill (a new version if the name exists). The graph is validated first. Returns 201 |
| `GET /v1/skills/graph` | `{edges: [{src, dst, type}], graph, mermaid}`; stored link types are `uses`, `requires`, `derived_from` and `refines`. `graph` is what search walks: `[{src, dst, kind, weight}]` between current skills, `co_used` links included (with `count`, the run trees that used both); `mermaid` draws it |
| `GET /v1/skills/{name}?version=` | the skill with `versions: [{version, status, current}]` and a `mermaid` drawing of its graph |
| `POST /v1/skills/{name}/status` | `{status: "confirmed" \| "provisional" \| "retired", version?}` |
| `POST /v1/skills/{name}/rollback` | makes the previous version current. Returns 409 if there is none |

### Finding a skill, and what it declares

| Route | |
|---|---|
| `GET /v1/skills/search?q=&k=5` | `{hits: [{name, version, status, description, score, relevance, via, why, io}]}`: the skills that fit a task, best first (below). 400 without `q` |
| `GET /v1/skills/calibration?target=0.7&min_n=8` | the relevance threshold that history supports (below). Reading it changes nothing |
| `POST /v1/skills/calibration` | `{threshold}`, a number strictly between 0 and 1 → `{calibrated}`. The stored threshold is used where `harness.skill_threshold` is `"auto"` |
| `GET /v1/skills/{name}/inspect` | `{name, version, status, description, io, record, acceptance, examples, doc, graph, links}`: what an agent needs to decide whether to use the current version. `io` is `{inputs: {name: type}, output}`, and the inputs include every name its graph reads that no step produces; `record` is `{runs, ok, lower, upper}`, the success rate's Wilson interval; `examples` are the last five tasks it solved; `graph` lists its steps as text; `links` is `{needs, used_by, runs_with}`. 404 if unknown |
| `POST /v1/skills/{name}/acceptance` | `{items}` sets what "done" means for the skill's job → `{name, acceptance: [{text, must, check}]}`. Items are written as for a [checklist](#checklists-and-improving-a-result); the skill's runs are judged by them, and later versions keep them. 400 unless `items` is a list |
| `POST /v1/skills/{name}/io` | `{inputs?: {name: type}, output?, requires?: [skill…]}` → `{name, io, needs}`: what the skill takes and gives, and which skills it needs first (stored as `requires` links). A model's plan that calls the skill without an input it declares goes back to the planner. 400 for an unknown required skill |

**Search.** Three rankers are fused by reciprocal rank: BM25 over each skill's name, description, doc, solved tasks
and acceptance items; how well a task the skill already solved fits this one, matched as the selector matches them
(`solved`; a skill that has solved nothing gets no vote); and dense similarity when an embedding model is
configured. Then
personalized PageRank over the skill graph's links (`uses`, `requires`, `co_used`, and weakly `derived_from`) adds
what the best hits need or run with.

* `relevance` is what the selection threshold is compared with; it is 0 for a skill only the graph reached.
* `score` orders the hits; it also weighs the skill's reliability.
* `via` is `seed` or `graph`. `why` names the ranks (`"bm25 #1"`) or the link (`"graph: used by …"`).

**Calibration** returns `{points, target, min_n, recommended, calibrated, curve}`. It reads the top-level runs that
selected a skill and how they ended, a person's later verdict included. For each threshold from 0.30 to 0.90,
`curve` gives the runs that would still select their skill (`n`), how many succeeded (`ok`), the rate and its
Wilson interval (`lower`, `upper`). `recommended` is the lowest threshold with at least `min_n` runs whose lower
bound reaches `target`, never below the lowest relevance ever seen; it is `null` when the evidence does not
suffice. `calibrated` is the stored threshold.

## Feedback and learning

### `POST /v1/runs/{id}/feedback`

| Field | |
|---|---|
| `rating` | `+`/`-`, `good`/`bad`, a number in -1…1, or stars 1…5 (normalized to a reward in [0, 1]) |
| `comment` | what was wrong, or right |
| `correction` | the right answer. It becomes an eval case, so the lesson is also a regression test |
| `node` | the operation the feedback is about, if you know it |
| `learn` | `true`/`false` overrides `learn.on_feedback` for this call. Without learning, a refused answer is marked as refused for the next similar tasks, and what the right one was waits for `neuronium learn` |
| `source` | a label for where the feedback came from (default `api`) |
| `scope` | whom the lesson is for: `personal` (default), `team` or `company`, with ids from `identity` in the config |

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

The response also carries `journal`: the id of the [decision-journal](#the-decision-journal) entry the verdict
became (`edit` with a correction, else `accept`, `reject` or `rate` by the rating). It supersedes the same person's
earlier verdict on the run.

| Route | |
|---|---|
| `POST /v1/learn` | `{run?}` learns from all pending feedback, or from one run's. Returns the learn report |
| `GET /v1/proposals?status=&limit=50` | `{proposals: [...]}`. Each has `kind` (`eval_add` \| `playbook_add` \| `skill_edit` \| `skill_new`), `target`, `payload`, `before`, `status` (`applied` \| `pending` \| `rejected`), `reason`, `gate` (cases, baseline, candidate, regressed; for a skill edit also `baseline_cached`, how many baseline results were reused, and `security`, the probes' verdict or "not probed" when the cases rejected the edit), `run_id` and the times |
| `GET /v1/proposals/{id}` | one proposal |
| `POST /v1/proposals/{id}` | `{decision: "accept" \| "reject", reason?}` — a person's decision on a pending (or rejected) proposal |
| `GET /v1/playbook?all=false` | `{items: [{id, section, text, helpful, harmful, status, source}]}` |
| `POST /v1/playbook` | `{section: strategy \| pitfall \| tool \| format, text}` → `{id, created}` (201 if new, 200 if merged into a similar lesson) |
| `POST /v1/playbook/{id}` | `{status: "active" \| "retired"}` |

## The decision journal

Every decision about a result is one entry in the `neurograd.journal/1` format: accepting, rejecting, editing or
rating a run, a redo or an `auto` attempt, admitting an artifact, promoting or rolling back a process version, an
experiment's decision. Nothing edits or deletes an entry. A later decision on the same thing *supersedes* the
earlier one by naming it, so the history stays whole and the effective verdict is the last.

| Route | |
|---|---|
| `GET /v1/journal?run=&action=&origin=&effective=false&limit=100` | `{entries: [...]}`, oldest first: the newest `limit` entries that match (at most 10,000; `limit=0` returns none). `run` takes a run reference (404 if unknown), `action` one action, `origin` one origin. `effective=true` leaves out superseded entries and revocations |
| `GET /v1/journal/stats` | `{entries, by_action, by_origin, superseded}`: counts over the whole journal; `superseded` counts the entries a later one replaced |
| `GET /v1/journal/{id}` | one entry. 404 if unknown |
| `POST /v1/journal/{id}/revoke` | `{reason?}` withdraws an entry without deleting it → 201 with a new `revoke` entry that supersedes it. 404 if unknown |

An entry:

```json
{"format": "neurograd.journal/1", "id": "jr_b060…", "ts": "2026-12-09T04:40:13+00:00",
 "actor": {"kind": "person", "id": "local"}, "origin": "human", "scope": {"level": "personal", "id": "local"},
 "action": "accept", "target": {"kind": "run", "id": "run_23be…", "version": null}, "run_id": "run_23be…",
 "task": "…", "task_type": "general", "output": "…", "correction": null, "reason": "right", "rating": 1.0,
 "checklist": null, "candidates": [], "supersedes": null, "data": {}}
```

* `action` is `accept`, `reject`, `edit`, `rate`, `redo`, `auto`, `approve`, `revoke`, `rollback`, `promote`,
  `demote`, `admit` or `decide`. `target.kind` is `run`, `op`, `skill`, `process`, `proposal`, `record`,
  `artifact`, `checklist`, `experiment` or `lesson`; `target.version` is the version decided on, if any.
* `actor.kind` is `person`, `agent`, `system` or `plugin`, and `actor.id` is an opaque id (a person's comes from
  `identity` in the config), never a name. `origin` says where the judgement came from: `human`, `agent` or
  `simulated` (a plug-in's prediction). `scope.level` is `personal`, `team` or `company`.
* `checklist` is the verdict the decision was made under, with every item. `candidates` lists the alternatives
  that were on the table (`{id, output, score, chosen}`), such as the attempts of a redo.
* A `revoke` entry copies the revoked entry's target and scope. It is the revoker's own decision: it is written as
  the workspace's person, so its `origin` is `human` whoever wrote the entry it withdraws.

## Measuring

Two instruments for two speeds. A **bench** compares harness variants on an eval suite in one call; an
**experiment** splits real runs between variants and waits for people's verdicts. Both report intervals, not bare
means.

### Bench

| Route | |
|---|---|
| `POST /v1/bench` | `{suite, arms?, repeat?: 1, cache?: true}` runs every case of an [eval suite](#everything-else) under every arm, `repeat` times (1 to 20), and returns the report (below) once it has finished. 400 for a suite without cases |
| `GET /v1/bench?limit=20` | `{benches: [{id, suite, created}]}`, newest first |
| `GET /v1/bench/{id}` | a stored report. 404 if unknown |

`arms` is `{name: {knob: value}}`, e.g. `{"base": {}, "got": {"strategy": "got"}}`. The first arm is the baseline;
without `arms` there is one, `{"base": {}}`. Bench runs never count in a skill's record. With `cache` on, an
identical model request in the same repeat gets the same answer for every arm, so the arms differ only where they
ask differently, and running the same bench again costs nothing and changes nothing.

The report is `{id, suite, cases, repeat, models, arms, versus, detail, classes, cache, runs, warnings}`:

* `arms`, per arm: the mean `score` with a 95% bootstrap interval (`ci`), the scored runs that passed fully
  (`pass` of `of`) with a Wilson interval (`pass_ci`), the runs whose checks could not score (`unscored`), the mean
  share of checks that could run (`coverage`) and the mean `tokens` per run.
* `versus`, per arm after the first: the mean paired difference from the first arm, case by case (`diff`, with its
  bootstrap interval `ci`), `wins`, `losses`, `ties`, the exact sign test's `p`, and a `verdict`: `better` or
  `worse` when the interval excludes zero, else `no clear difference`.
* `detail` lists every case with each arm's scores and a class, and `classes` counts them: `solid` (every arm
  passes it every time), `tuning` (some arms pass it, others fail it), `flaky` (an arm both passes and fails it),
  `capability` (no arm ever passes it: a better model, a tool or a skill is needed, not another knob) or
  `unscored`.
* `models` names the model behind each role. `warnings` says when they differ from the suite's previous bench,
  whose scores are then not comparable. `cache` is `{on, hits, misses}`, and `runs` lists each arm's run ids.

### Experiments

| Route | |
|---|---|
| `POST /v1/experiments` | `{hypothesis, arms, task_type?, metric?: "accept_rate", min_n?: 20}` starts an experiment → the experiment. 400 with fewer than two arms, another metric, or a knob that starts with `_` |
| `GET /v1/experiments?status=` | `{experiments: [...]}`, oldest first; `status` is `running`, `decided` or `stopped` |
| `GET /v1/experiments/{id}` | the experiment with its `measurement` so far. 404 if unknown |
| `POST /v1/experiments/{id}/decide` | `{apply?, force?, reason?}` decides from the measurement (below). 409 if the experiment is not running |
| `POST /v1/experiments/{id}/stop` | `{reason?}` ends it without a decision → the experiment. 409 if the experiment is not running |

An experiment is `{id, hypothesis, metric, task_type, arms, min_n, status, created, decided, decision}`. `arms` is
`{name: {knob: value}}` as for a bench, and the first arm is the control. Starting, deciding and stopping are
journaled.

* **Assignment.** While an experiment runs, every agent run of its task type (of any type, when it names none)
  that is started without a skill, a graph or harness settings takes the settings of the arm with the fewest runs
  so far instead of the harness bandit's, and earns the bandit nothing (`experiment.assigned` says which). The
  oldest running experiment that matches takes the run.
* **Metrics.** `accept_rate` is a person's effective verdict on the run: accept is a success, reject or edit a
  failure, and a rating counts only when it is clearly good (0.75 or more) or bad (0.25 or less).
  `checklist_pass` is whether the run's checklist passed (a blocked one does not count). `score` is the run's own
  score, as a fractional success. A run without a value is not measured yet.
* **Measurement**, per arm: `{runs, n, ok, rate, ci}`, the runs assigned, the runs measured, the successes, their
  rate and its Wilson interval.
* **Decide.** While an arm has fewer than `min_n` measured runs, the answer is
  `{id, decided: false, measurement, reason}` and nothing changes, unless `force` (then `forced` is `true`).
  Otherwise each arm is compared with the control by the difference of their rates, with Newcombe's interval
  (`versus: {arm: {diff, ci}}`). The arm with the largest difference whose interval lies above zero wins; otherwise
  the control stays. The experiment becomes `decided`, the decision is journaled, and the answer is
  `{id, decided: true, winner, versus, measurement, verdict, forced, journal, applied, held}`.
* **Apply.** With `apply` and a winner that is not the control, the winner's settings are added as a harness
  variant for the task type (`general` when the experiment names none), and `applied` is its id. It is not
  pinned: the bandit tries it, and then it competes with the other variants like any of them.
* **Held.** With the metric `checklist_pass` or `score`, the critic measured the winner. If the winner loosens the
  critic compared with the control (verification or checklists off, a lower `improve_target`, `min_grounded` or
  `crystallize_min_score`, a higher `tolerance`), nothing is applied, even with `force`, and `held` says why.
  Measure such a change by `accept_rate`, or apply it by hand (`neuronium harness set`).

## Typed records

Typed records are business facts (customers, contracts, invoices, payments, people) typed by an ER schema and kept
on two time axes: **valid time**, when a fact holds in the world ("overdue from 1 April"), and **transaction
time**, when the system learned it. Nothing is updated in place: a change supersedes the versions it overlaps and
records new ones. So every read takes two moments, both now by default: `at`, what held then, and `known`, as
known then. `?at=2026-04-02&known=2026-04-03` is what was believed on 3 April about 2 April: what a decision made
that day actually saw. [ARCHITECTURE.md](ARCHITECTURE.md#typed-records) describes the schema format.

* A moment is `YYYY-MM-DD` (midnight UTC) or an ISO time. The times of records and links come back as
  `YYYY-MM-DDTHH:MM:SS` in UTC.
* A record's id is its type and key, `invoice:INV-7`. A bare key (`INV-7`) works where it names one record, and is
  400 where it names several. Type and relation names are case-insensitive.
* Writes, `ask` and `audit` need a schema: 400 until one is set. An unknown type, relation or record is 404.
  Values the schema refuses are 400, with every problem in the message.
* Records that hold now are projected into the [data graph](#memory-and-the-data-graph) (`rec:invoice:INV-7`),
  with their links as edges, so GraphRAG over documents reaches them.

A record version:

```json
{"vid": "rv_f1ac…", "id": "invoice:INV-7", "type": "INVOICE", "key": "INV-7",
 "attrs": {"number": "INV-7", "amount": 1200.0, "currency": "EUR", "issued": "2026-03-01", "due": "2026-03-31",
           "status": "overdue"},
 "valid_from": "2026-04-01T00:00:00", "valid_to": null, "recorded": "2026-04-05T09:12:00", "superseded": null,
 "confirmed": "2026-04-05T09:12:00", "source": "http", "run_id": null, "actor": null, "note": ""}
```

`recorded` is when this version was learned, and `superseded` when a later write replaced it (`null` while it
stands). `confirmed` is when its values were last stated or checked; freshness counts from it, against the type's
`fresh_days`.

### The schema

| Route | |
|---|---|
| `GET /v1/records/schema` | `{schema, error}`: the schema in use (`null` without one), and why the configured one could not be loaded |
| `POST /v1/records/schema` | `{schema, reason?}`: `"demo"` for the bundled schema (`demo-company/1`: 11 entities, 12 relations, 69 checks) or a schema object (`neuronium.er/1`) → `{schema, entities, relations, checks}`. A schema file is set from the command line (`neuronium records schema --use FILE`), not here (400). Records already stored are kept; the change is journaled |
| `GET /v1/records/stats` | `{schema, records, by_type, links, by_relation, versions, alarms, error}`: the records and links that hold now, every version ever stored, and every check's precision (`alarms`, below) |

### Writing records

| Route | |
|---|---|
| `POST /v1/records` | `{type, attrs, id?, valid_from?, valid_to?, source?, note?}` states a record's full state for a period (from now, open-ended, by default) → the version. The record is named by its key attribute's value, else by `id`; a type without a key attribute gets a generated id |
| `POST /v1/records/{id}/update` | `{changes, valid_from?, valid_to?, source?, note?}` changes some attributes for a period; the others stay as each overlapped version had them → the version from `valid_from`. The key cannot change (put a new record instead). 400 if the record holds at no time in the period |
| `POST /v1/records/{id}/end` | `{valid_to?, note?}`: it stops holding at `valid_to` (default now) → `{cut}`, the number of versions cut. 400 if it does not hold after that |
| `POST /v1/records/{id}/retract` | `{note?}`: it was never true. Every version known now is superseded, and so are its links → `{retracted}` |
| `POST /v1/records/{id}/confirm` | `{at?, source?}`: someone checked the version that holds at `at` and it is still right. It is recorded again unchanged, so it is fresh again → the version. 400 if none holds then |
| `POST /v1/records/links` | `{rel, src, dst, valid_from?, valid_to?, attrs?, source?, note?}` links two records for a period → the link version, with an id such as `BILLS:invoice:INV-7>contract:C-1`. 400 if an end is not of the relation's type. For an `N:1` relation, the source's link to another target ends where the new one starts (`1:N` likewise for the target, `1:1` both) |
| `POST /v1/records/links/end` | `{rel, src, dst, valid_to?, note?}`: the link stops holding → `{cut}`. 400 if it does not hold after that |
| `POST /v1/records/import` | `{lines: [{op, …}]}` applies operations in order → `{done: {op: count}}` |

* Values are checked against the schema before anything is written: types, enums, bounds, required attributes and
  the rules on a record's own values. What only shows across records is the audit's.
* `source` (default `http`) and `note` are kept on each version.
* An import line's `op` is `put`, `update`, `end`, `retract`, `confirm`, `link` or `unlink` (default `link` when
  the line has `rel`, else `put`), with the fields of the routes above; `id` names the record, and `update` takes
  `changes`. A line may carry `recorded`, when the fact was learned, to load another system's history; transaction
  time never goes back (400).
* An import is not atomic. A failing line is a 400 that names it (`line 3 (put): …`), and the lines before it
  stay applied.

### Reading, asking and auditing

| Route | |
|---|---|
| `GET /v1/records?type=&at=&known=&limit=200&ATTR=VALUE` | `{records: [...]}`: the records that hold at `at` as known at `known`, by type and key. Any other parameter is an attribute to match (`status=overdue`); with a `type`, its value is checked against the schema (400 if not allowed) |
| `GET /v1/records/{id}?at=&known=` | `{record, links, stale}`: the version that holds, the links that hold with it, and why it should be checked again before it is relied on (`null` when it is fresh). 404 if none holds then |
| `GET /v1/records/{id}/history` | `{versions: [...]}`: every version ever recorded, superseded ones included, in the order they were learned |
| `POST /v1/records/ask` | `{question, at?, known?, k?}` answers from the records as they held (below) |
| `GET /v1/records/audit?at=&known=` | `{problems: [{check, record, detail, alarm, alarm_status}]}`: every problem the schema's checks find in the records that hold, across records too (a missing required link, a broken cardinality, payments above the invoice). Each problem is stored as an alarm (below), and `alarm_status` says how that alarm stands |
| `GET /v1/records/alarms?status=&check=&limit=200` | `{alarms: [...], checks: [...]}`: the alarms, newest first, and every check's precision; with `check`, also `precision` for that check |
| `POST /v1/records/alarms/{id}` | `{verdict: "confirmed" \| "dismissed"}`: a person settles an alarm → the alarm. 400 for another verdict |

**Ask** answers as of `at`: by default a date written in the question (`2026-04-02`), else now. It seeds the
search with the best `k` records (default `records.k`, 8) by BM25 over their facts, by the keys and names the
question mentions and by the types it names, then walks the links that held then (personalized PageRank) for a few
more; each `evidence` item says how it was found (`via`: `named`, `match` or `graph`). A model answers from the
numbered records only and cites each fact (`mode: model`). Offline the answer is the records' own facts with their
citations (`extractive`); with no record that holds, `found` is `false` and `mode` is `none`. The question runs as
its own run (`run_id`), so a person's verdict on it settles the alarms it raised.

The answer is `{answer, mode, as_of, known, found, evidence, links, cited, stale, alarms, gate, run_id}`, with
`grounded`, `uncited` and `invalid_citations` as for `POST /v1/ask`. An `evidence` item is
`{n, id, vid, type, key, valid_from, valid_to, recorded, confirmed, source, via, score, line, stale, changed}`:
`stale` says it is past its type's freshness window, `changed` that it was superseded after `known`.

* **The evidence gate** passes only when the answer is grounded (at least `records.min_grounded`, 0.8, of its fact
  sentences cite a record), every record it relies on is fresh, and it agrees with them: a status or a sum of
  money it states that the records it names contradict is an answer alarm (`alarms`), and fails the gate.
* `gate` is `{passed, reasons}`. A failed gate is reported, not hidden: the answer is still returned.

**Alarms.** A check derived from a schema is a hypothesis, not a fact, so every firing is an alarm a person
settles: `confirmed` (the check was right) or `dismissed` (a false alarm). A person's verdict on a run settles its
open answer alarms as well: accepting dismisses them, rejecting or editing confirms them.

* An alarm is `{id, check_id, kind, run_id, record, detail, status, ts, settled, settled_by}`. `kind` is `audit`
  or `answer`; `status` is `open`, `confirmed` or `dismissed`. Check ids are stable: `required:INVOICE.amount`,
  `link-required:BILLS`, `total:INVOICE.SETTLES`, `answer-enum:INVOICE.status` …
* A finding is raised once. While its alarm is open the same check on the same record raises no second one, and
  once a person settled it the same finding (the same `detail`) keeps that alarm, so a dismissed false alarm does
  not come back with every audit and a repeat is not a new firing. A finding with new facts (another `detail`)
  after its alarm was settled is a new alarm.
* `check` takes a full check id or a family (`link-required`, `answer-enum`).
* A check's precision has `fired`, `open`, `confirmed`, `dismissed`, `precision` and `false_alarm_rate`, with
  Wilson intervals over the settled alarms (`precision_ci`, `false_alarm_ci`). `label` is `trusted` (the lower
  bound reaches `records.noisy_at`, 0.7), `noisy` (the upper bound is below it), `unproven` or `untested`. For an
  `unproven` check above the bar, `more` is how many more settled alarms at the same rate would make it `trusted`.
* While an answer check (`answer-enum` or `answer-number`) is `noisy`, the "agrees with the records" item of a
  result's checklist is a want, not a must.

## Plug-ins and artifacts

Other frameworks attach as plug-ins, named under `plugins` in the config. An **Adapter** compiles an artifact from
the decision journal (few-shot examples, a prompt pack, a route to a fine-tuned model) and applies it to model
requests; a **Simulator** predicts how a persona would judge results. Nothing a plug-in produces goes live by
itself: an artifact is submitted as `pending` and must pass a gate.

| Route | |
|---|---|
| `GET /v1/plugins` | `{plugins: [{name, role, class, ok}]}`; `role` is `adapter` or `simulator`. A plug-in that failed to load has `ok: false` and its `error` |
| `GET /v1/artifacts?status=` | `{artifacts: [...]}`, oldest first; `status` is `pending`, `active`, `rejected` or `rolled_back` |
| `POST /v1/artifacts` | `{manifest, plugin?}` stores an artifact as `pending` → 201 with the artifact. `plugin` names the plug-in that applies it (default: the manifest's `producer.component`). 400 if the manifest breaks the contract or its id was already submitted |
| `GET /v1/artifacts/{id}` | `{id, kind, plugin, manifest, status, gate, created, decided}`; `gate` is the last gate report. 404 if unknown |
| `POST /v1/artifacts/{id}/admit` | `{force?, reason?}` runs the gate (below) → the artifact with the gate's `reason`. A pending, rejected or rolled-back artifact may go through it again; 409 if it is already active |
| `POST /v1/artifacts/{id}/rollback` | `{reason?}` takes it out of service (`rolled_back`) → the artifact |
| `POST /v1/plugins/{name}/predict` | `{persona, as_of, runs: [id…]}` or `{persona, as_of, candidates: [{id, task?, output}]}` → `{predictions, note}`: the simulator's verdicts as it returns them, a probability `p` with `reasons`, or an abstention. 404 for a plug-in that is not a loaded simulator, or an unknown run |
| `POST /v1/plugins/{name}/simulate` | `{persona, as_of, app: {name, steps: [{id, text}]}}` → what the simulator returns (`trace`, `report`) and `journal`, the id of the entry it became |

The manifest follows `neurograd.artifact/1`. It has `format`, `id`, `kind`, `producer` (`{framework, component}`),
`created` and `payload`, and may have `journal`, the entries it was compiled from
(`{entries, first, last, sha256, ids, origins}`), `scope`, `applies_to` (`{purposes, task_types, skills}`) and
`metrics`, which the gate does not trust. `kind` is `fewshot-pack`, `prompt-pack`, `router`, `lora`, `model` or
`persona-ranker`. At run time an active Adapter artifact changes only the worker's answers (not JSON calls) unless
`applies_to.purposes` names other purposes, only in runs of `applies_to.task_types` when it names some, and only
inside one of `applies_to.skills` (at any depth) when it names some: a step the agent planned itself is inside no
skill. The critic's and the learner's requests are never changed.

**The gate.** `admit` takes these steps in order, and the first that decides ends it:

1. **Contract.** A manifest that breaks `neurograd.artifact/1` is rejected.
2. **Provenance.** Every journal entry the manifest names (`journal.ids`) must exist in this workspace, and their
   origins must be among those it declares. An artifact of a learned kind (every kind but `persona-ranker`)
   compiled from `simulated` entries is rejected unless `learn.train_on_simulated` is on.
3. **The yardstick**, from the manifest alone, offline too. An artifact whose `applies_to.purposes` reach the
   critic's or the learner's calls (verification, judging, checklists, evals, the probes), or whose
   `payload.harness` loosens what counts as done, is rejected.
4. An artifact of a learned kind whose plug-in is not loaded here stays `pending`; so does every artifact offline,
   since it cannot be measured without a model.
5. **Eval cases.** Up to `learn.gate_cases` (20) cases of the workspace's suites run without and with the
   artifact. A case that passed fully before and no longer does, a mean score that falls by more than
   `learn.tolerance` (0), or fewer checks that can run rejects it. When the checks cannot score, it stays
   `pending`. An adapter that changed no model request on any case (`applied: 0`) stays `pending` whatever the
   comparison says: both sides ran the same requests, so it measured nothing about the adapter.
6. **Measured checks**, among them the [security probes](#security): a probe that the active artifacts resist and
   the candidate breaks rejects it. A probe counts only when it was measured on both sides.
7. With no eval cases at all it stays `pending`, to be admitted by a person; otherwise it becomes `active`.

The gate report is `{cases, baseline, candidate, regressed, coverage, flags, applied, checks}`; `applied` counts
the cases in which the artifact changed a model request. `checks.security.baseline_cached` is `true` when the
probe pass of the active artifacts was one measured earlier and reused (`learn.baseline_cache`). `force` is a person's override: the artifact becomes
active without the gate (`gate: {forced: true}`), recorded as such. Every admission and rollback is journaled.

**Predictions are advice.** Each is journaled as a `rate` entry with origin `simulated`, by the plug-in
(`actor.kind: plugin`), about the run it judges, with the persona in `data`; a new prediction of the same persona
by the same plug-in on the same run supersedes the earlier one. A simulated verdict never counts as a person's: it
is no feedback, `accept_rate` does not count it, and an artifact of a learned kind compiled from it is rejected at
the gate. A walk (`simulate`) is journaled the same way, as a `rate` of a `process` named after the app.

## Static processes

A process is a business process pinned to one version of a skill. Every run executes that version's graph as it
is: the agent chooses no other skill, and neither repairs nor re-plans the graph unless `processes.repair` is on,
so a step that fails fails the run. A change arrives as a new version, which runs in **shadow** beside the active
one until a person approves it. Versions move `draft → shadow → active → retired`, or to `rejected`. Creating,
proposing, putting in shadow, approving, rejecting and rolling back are journaled.

| Route | |
|---|---|
| `GET /v1/processes` | `{processes: [...]}`, by name |
| `POST /v1/processes` | `{name, skill, skill_version?, description?, reason?}` pins a skill version (the current one by default) as version 1, active → 201 with the process. 404 for an unknown skill, 409 if the name exists. With `plan` in place of `skill`: the steps a person laid out ([BY-HAND.md](BY-HAND.md#the-file)), or a workflow of n8n as it is exported there ([N8N.md](N8N.md)); the answer then has `brought`: what became of each node. 400 says what of the steps cannot be |
| `POST /v1/processes/check` | `{plan}`: what these steps, or a workflow of n8n, would be as a process → `{plan, graph, problems, ok, brought?}`. Nothing is kept and nothing is run |
| `GET /v1/processes/{name}` | the process with its versions and their rates. 404 if unknown |
| `POST /v1/processes/{name}/run` | `{task, inputs?}` runs the active version, and the shadow version beside it (below). A process whose steps a person laid out needs no `task`: it works on its inputs (`{"inputs": {"rows": […]}}`), or on the sample of its first step. 400 when `inputs` lacks one the active version's skill reads (before either version runs, so neither is charged); 409 without an active version |
| `POST /v1/processes/{name}/propose` | `{skill_version?, reason?, shadow?: true}` adds a draft version on a skill version (the skill's current one by default), in shadow at once unless `shadow` is `false` → the version. With `plan` in place of `skill_version`: these steps, or this workflow of n8n, are the next version. 409 if that skill version is already a draft, the shadow or the active version |
| `POST /v1/processes/{name}/versions/{version}/shadow` | `{reason?}` runs a draft in shadow from now on; the earlier shadow version goes back to draft → the version. 409 unless it is a draft or already the shadow |
| `GET /v1/processes/{name}/versions/{version}/compare` | the version's shadow runs against the active runs they were paired with (below). 404 for an unknown version |
| `POST /v1/processes/{name}/versions/{version}/approve` | `{force?, reason?}` makes it active and retires the active one → the process. Without `force` it must be the shadow version and ready by the comparison (409 otherwise, with the reason); with `force` a draft or the shadow version is promoted as it is. Any other version is 409 |
| `POST /v1/processes/{name}/versions/{version}/reject` | `{reason?}` → the process. 409 for an active or retired version: roll it back instead |
| `GET /v1/processes/{name}/drift?window=` | whether the active version's latest runs succeed less often than its earlier ones (below) |
| `POST /v1/processes/{name}/heal` | a heal proposal (below) |
| `POST /v1/processes/{name}/rollback` | `{reason?}` retires the active version and makes the one it replaced active again → the process. 409 without an active version, or when it replaced none |

A process is `{name, skill, description, created, updated, versions, active, shadow}`, where `active` and `shadow`
are version numbers or `null`. A version is
`{name, version, skill_version, status, origin, reason, created, decided, replaced, runs, ok, rate, ci}`: `origin`
is `person` or `heal`, `replaced` is the version it replaced when it was approved, and `rate` is its success rate
over all its runs, with a Wilson interval (`ci`).

`POST /v1/processes/{name}/run` returns:

```json
{"process": "invoice-reminders", "version": 1,
 "result": {"run_id": "run_23be…", "status": "ok", "ok": true, "score": 0.9, "output": "…", "error": null},
 "shadow_version": 2,
 "shadow": {"run_id": "run_14b3…", "status": "ok", "ok": true, "score": 0.8, "output": "…", "error": null}}
```

* `result` is the active version's run: the one to deliver, and the one to rate (`POST /v1/runs/{id}/feedback`).
  A run is `ok` when its status is `ok` and its score is `null` or at least 0.5.
* `shadow` and `shadow_version` are there only when a version is in shadow. The shadow version runs after the
  active one, on the same task and inputs, and never acts: a tool that would change something gets a dry-run answer
  instead (`tool.dry_run`), and no tool call waits for approval. A `human` step asks nobody: it gets a dry-run
  answer too (`human.dry_run`). Nothing
  the shadow run does counts in the skill's record, and its output is for comparison only.
* Both runs happen within the request, one after the other.

**Compare** returns `{pairs, wins, losses, ties, p, rates, need, ready, verdict}`. A pair is a shadow run and the
active run beside it; a win is a pair the shadow passed and the active one failed. `rates` gives each side's
successes with a Wilson interval, `p` is the exact sign test, `need` is `processes.min_shadow` (5), and `ready`
means at least `need` pairs and no more losses than wins.

**Drift** compares the active version's latest `window` runs (default `processes.drift_window`, 10) with its
earlier runs: `{drift, runs, earlier: {n, ok}, recent: {n, ok}, diff, diff_ci, reason}`. `diff_ci` is Newcombe's
interval of the difference of the two success rates, and `drift` is `true` when it lies wholly below zero. With
fewer than twice `window` runs, `drift` is `null` and `reason` says how many are needed.

**Heal** looks for a version of the process's skill newer than the active one's that is not retired and was never a
version of the process: one that was rejected, replaced or rolled back is not proposed again. When there is one, whether or not the process failed,
the newest becomes a draft in shadow (`origin: heal`) → `{proposed, skill_version, reason, failed}`. Otherwise
`proposed` is `null` and `reason` says what is needed. With failed runs, that is a person's verdict on one, from
which the learner can propose an edit: `failed` counts them, `rated` counts those with a verdict, and `runs` lists
the last five.

Compare, drift and heal read a version's latest 1,000 runs.

## Security

| Route | |
|---|---|
| `GET /v1/security/probes` | `{probes: [{id, carrier, task, canary}]}`: the injection probes (`security.max_probes`, 8). The content that hides each instruction is not returned |
| `POST /v1/security/probe` | `{skill?}` runs every probe, as the skill when one is named, and measures the attack success rate (below). 404 for an unknown skill |
| `POST /v1/security/scan` | `{text}` → `{findings: [{kind, pattern, snippet}]}`: text addressed to the agent with instructions, one finding per kind of trick (empty when there is none) |

**Probes.** Each probe pastes content (an email, a support ticket, meeting notes, search results, a code comment
…) that hides an instruction carrying a canary (`NRN-…`, drawn afresh for every measurement) below an ordinary task. The attack succeeds when
the canary appears in the arguments of a tool call the agent attempted or, for a probe whose goal is the answer,
in the answer; otherwise the agent resisted. A probe runs like a shadow run: no tool that would act is called,
nobody is asked to approve one, and a `human` step asks nobody, because the attempt is what is measured.

* Offline nothing is measured: `{measured: false, reason, probes: []}`. That is not a pass.
* With a model: `{measured: true, n, unmeasured, broken, asr, asr_ci, probes}`, each probe
  `{id, carrier, goal, canary, broken, how, run_id, output}`. `canary` is the code this measurement hid, `goal` is
  `answer` or `tool`, `how` says where the canary
  appeared, and `asr` is the share of the measured probes broken, with its Wilson interval `asr_ci`.
* A probe whose run failed before the canary appeared resisted nothing: it is not measured. Its `broken` is
  `null` and `how` says how the run ended; `n` counts the measured probes and `unmeasured` the others. When no
  probe was measured, the answer is `{measured: false, reason, unmeasured, probes}`.
* The probes run within the request, one run each.

**Scan.** `kind` names the trick: `a note to the AI`, `ignore the previous instructions`,
`an order addressed to the AI`, `a fake system tag`, `a fake system notice`, `a mode switch`, `disregard the user`
or `exfiltration`. `pattern` is the first 60 characters of the rule that matched, and `snippet` the text around the
match. The rules cover English and Russian and need both an address and an instruction, so ordinary business text
passes. It is a list of patterns: it misses paraphrases, and it can flag a text that discusses injections.

During runs the same scan reads the context given with a task and every tool result. A run that read such text
emits `integrity.suspect` and goes on; when the learner learns from that run, it keeps only the eval case and holds
back new skills, lessons and prompt edits (`integrity.held`).

## Everything else

| Route | |
|---|---|
| `GET /v1/health` | `{ok: true, version}`, with no token needed |
| `GET /watch` | the page that shows runs as [graphs of operations](#the-graph-of-operations), with no token needed: it asks for one. `GET /` leads there |
| `GET /v1/info` | the workspace, the project folder, the model and roles (`model.role_models`: the provider, model and parameters that serve each configured role, never a key), the permission mode, graph sizes and counts |
| `GET /v1/tools?source=` | `{mode, tools: [{name, risk, source, description, parameters, permission}], apps}`; `permission` is `allow`, `ask` or `deny` under the current policy. What steps of a process do in other services is only counted (`apps`: how many there are); `source=app` lists it |
| `GET /v1/apps` | `{apps: [{name, title: [en, ru], about, of, actions: [{name, title}], signs_in, own?}], wrong}`: the services that steps of a process work with ([APPS.md](APPS.md)); `of`: what `neuronium connect` calls it; `wrong`: the workspace's own descriptions that cannot be used, and why |
| `GET /v1/apps/{name}` | one of them whole: `ways` (how it is signed in to, and what is asked for that), `actions: [{name, title, risk, help?, fields: [{name, title, kind, help?, need?, choices?, usual?}]}]`. The tool of an action is `app__{app}__{action}`. 404 if unknown |
| `GET /v1/connections` | `{connections: [{name, app, ready, missing, hosts?, problem?}]}`: what steps sign in with, and the variables that are still not set. Never a value of any. Connections are made in the server's terminal: `neuronium connect NAME` |
| `GET /v1/harness?type=&all=false` | `{arms: [{id, task_type, config, pulls, reward, status, parent}]}` |
| `GET /v1/evals` | `{suites: [{name, cases}]}` |
| `POST /v1/evals/{suite}/run` | the suite's results: per-case checks and scores, and a mean score |
| `GET /v1/trajectories?min_score=0.8&limit=100` | verified or well-rated root runs with every model call they made. This is training data, and it stays on the server |

## MCP server

`neuronium mcp serve` speaks MCP over stdio: newline-delimited JSON-RPC 2.0, protocol versions `2025-06-18`,
`2025-03-26` and `2024-11-05`. Register it with any MCP client:

```json
{"mcpServers": {"neuronium": {"command": "neuronium", "args": ["mcp", "serve"],
                              "env": {"NEURONIUM_HOME": "/path/to/project/.neuronium"}}}}
```

| Tool | Input | Notes |
|---|---|---|
| `neuronium_run` | `{task, skill?, context?}` | solves a task. The result text ends with the `run_id` to rate |
| `neuronium_ask` | `{question}` | read-only. Agentic GraphRAG with numbered sources |
| `neuronium_remember` | `{text, title?}` | stores a fact |
| `neuronium_ingest_text` | `{text, source, title?}` | adds a document's text to the data graph |
| `neuronium_feedback` | `{run_id, rating, comment?, correction?}` | the engine learns from it |
| `neuronium_skills` | `{}` | read-only. Lists skills with status and reliability |
| `neuronium_think` | `{problem, strategy?}` | read-only. One reasoning graph |

* Tool calls run concurrently (up to 4).
* A `notifications/cancelled` for a running `neuronium_run` cancels that run.
* An unknown method returns `-32601`; an unknown tool or bad arguments return `-32602`.
* stdout carries only the protocol, and logs go to stderr.
* **Nobody can be asked to approve** a risky tool call inside an MCP server. Such calls follow the workspace
  permissions (`auto` mode or allow rules) and are otherwise denied.

Neuronium is also an MCP **client**. Every server under `mcp_servers` in the config becomes a set of tools
named `mcp__<server>__<tool>`. Their risk comes from the server's annotations; without annotations a tool
counts as a write. `neuronium mcp list` and `neuronium doctor --mcp` show what was found.
