# Architecture

Neuronium is one Python package with no third-party dependencies. All state lives in a single SQLite file
per workspace. Behind one `Engine` object sit five parts:

* the **data graph** (what is known);
* the **skill graph** (how things are done);
* the **recursive agent**, which runs skill graphs and plans new ones, with a **reasoning graph** inside
  every LLM operation;
* the **learner**, which turns feedback into gated, versioned changes;
* the **self-harness**, which learns how the agent should run.

The CLI, the HTTP API and the MCP server are thin layers over that `Engine`.

Principles:

* **Offline and deterministic by default.**
* **Secrets only in the environment.**
* **Nothing changes silently.** Every learned change is a logged proposal with its evidence and its gate result.
* **Honest failure.** A run that did not work says so; the engine never reports a guess as an answer.

```mermaid
flowchart TB
    subgraph surfaces[Surfaces]
        cli[cli.py<br/>neuronium · nrn]
        http[serve/http.py<br/>HTTP JSON API · SSE · approvals]
        mcps[serve/mcp_server.py<br/>MCP server on stdio]
    end
    engine[engine.py — Engine: run · ask · ingest · think · feedback · learn · cancel]
    surfaces --> engine
    subgraph core[Solving]
        agent[agent/recursive.py<br/>select → plan → run → verify → record → crystallize]
        loop[agent/loop.py<br/>tool loop · delegate]
        runtime[skills/runtime.py<br/>waves · routes · loops · repair]
        thoughts[reason/thoughts.py<br/>direct · cot · sc · tot · got · heavy]
    end
    subgraph knowledge[Two graphs]
        data[data/<br/>graph · ingest · search · rag]
        skills[skills/<br/>ir · library · ops · expr]
    end
    subgraph learning[Learning]
        learner[learn/learner.py · backward.py]
        memory[learn/memory.py<br/>feedback · playbook · cases]
        evals[learn/evals.py]
        harness[learn/harness.py]
    end
    subgraph infra[Infrastructure]
        models[models/<br/>router · offline · openai_compat · anthropic · embed]
        tools[tools/<br/>registry · policy · builtin · mcp · http_api]
        store[store.py · events.py · runctx.py · workspace.py · prompts.py]
    end
    engine --> agent
    agent --> runtime & loop & thoughts & data & skills & memory & harness
    learner --> skills & memory & evals & harness
    agent & learner & data --> models
    runtime & loop --> tools
    engine --> store
```

## Modules

| Module | Responsibility |
|---|---|
| `engine.py` | Builds everything from the workspace config. It opens and closes runs, keeps the live budgets (for `cancel`), and exposes the engine's own tools (`memory_search`, `memory_ask`, `memory_entity`, `remember`). |
| `workspace.py` | Finds the workspace: `-w`, then `NEURONIUM_HOME`, then the nearest `.neuronium/` upward, then `~/.neuronium`. Holds the config with defaults and environment overrides. Secrets are referenced by variable name only. |
| `store.py` | The SQLite store: WAL, one write lock, JSON columns. The tables are listed under [Storage](#storage). |
| `events.py` | The append-only event log with live listeners (the CLI printer, SSE); the runs table and its queries; `Budget` and `BudgetExceeded`. |
| `runctx.py` | `Ctx`, a run's context: run id, depth, harness settings, budget, the model call helpers (`ask`, `ask_json`), tool calls through the policy, and `emit`. |
| `prompts.py` | Every prompt in one registry. Each call names its *purpose* (`plan`, `verify`, `gradient` …). The purpose routes the call to a model role and lets tests script a model per purpose. |
| `models/` | Provider-neutral types; `EchoModel` (offline) and `ScriptedModel` (tests); OpenAI-compatible and Anthropic adapters over `urllib`; the role router; embedders. |
| `tools/` | The registry and the permission policy; built-in tools; the MCP client over stdio; declarative HTTP API tools. |
| `data/` | The data graph, ingestion, hybrid search, Personalized PageRank and the agentic GraphRAG loop. |
| `skills/` | The operation-graph IR, the runtime, the template/expression language, deterministic code ops, and the versioned skill library with SKILL.md import/export. |
| `reason/thoughts.py` | Reasoning graphs inside one `llm` op. |
| `agent/` | The recursive agent (plan mode) and the tool loop (loop mode). |
| `learn/` | Feedback, playbook, cases, evals, the backward pass, the learner and its gate, the self-harness. |
| `serve/` | The HTTP API and the MCP server. |
| `cli.py` | The command line. |

## The life of a run

```mermaid
sequenceDiagram
    participant U as CLI / API / MCP
    participant E as Engine
    participant H as Self-harness
    participant A as Agent
    participant R as Runtime
    participant L as Library / memories
    U->>E: run(task, skill?, inputs?, context?, harness?, graph?)
    E->>E: classify the task type, open the root run (budget)
    E->>H: choose an arm (UCB1), unless settings were given
    E->>A: solve(task, ctx)
    A->>L: context: playbook lessons, similar cases, matching skills, memory snippets
    alt a skill matches (≥ skill_threshold) or was named
        A->>R: run the skill's graph
    else plan mode
        A->>A: plan a graph (validated before it runs)
        A->>R: run it, repairing, replacing or re-planning failed ops
    else loop mode
        A->>A: tool loop (delegate = sub-agent)
    end
    A->>A: verify → refine once if the verifier found issues
    A->>L: record: case, skill stats, arm reward, a "counted" event
    A->>L: crystallize a verified new graph: a provisional skill, or the failed skill's next version
    E->>E: close the run, remember the episode in the data graph
    E-->>U: Result(run_id, status, output, score, skill, mode, issues, created_skill)
```

* **Status.** A run ends `ok`, `failed` or `cancelled`. A run that used up its budget ends `failed`, and the
  error names the budget that was exhausted.
* **Task type.** A cheap classification (`general`, `code`, `ops`, `research`, `writing`, `data` and so on)
  chooses the harness population and the default mode: loop for `code` and `ops`, plan otherwise.
* **Context.** The agent's context is assembled from:
  * the playbook bullets most relevant to the task;
  * up to three similar past cases (successes guide, failures warn);
  * skills that match the task (the whole library when fewer than five match);
  * snippets from the data graph;
  * the `context` a parent agent or the caller supplied.
* **Selection before generation.** An existing skill runs if its *relevance* to the task reaches
  `harness.skill_threshold` (0.55). Relevance is how well the skill's description, or a task it has already
  solved, fits this one. When the task carries its input inline (`Summarize these notes: …`), its instruction is
  compared with the instructions of the solved tasks, and must say nearly the same thing (≥ 0.8): otherwise two
  summaries of different notes would look unrelated, and the same notes under another instruction would look
  alike. Among the skills that qualify, the *rank* (relevance × status weight × reliability) decides which runs
  first. The threshold is not on the rank, because a fresh provisional skill would then need a near-verbatim
  repeat of its task to run again, and could never earn its promotion. If the skill fails, the agent falls back
  to planning (`skill.fallback`).
* **Verification.** A critic model checks the result against the task and returns `{pass, score, issues}`. If
  it finds issues, the agent refines once. Offline, nothing is verified and the score stays empty. The engine
  never claims a check it did not run.
* **Recording.** Recording updates the case memory, the skill's statistics and the harness arm's reward. It
  then emits a `counted` event that states what was added. A person's later feedback replaces those numbers
  instead of adding to them.
* **Crystallization.** A verified new graph becomes a provisional skill when it is a method. It must read its
  input (`{{task}}`, `{{inputs}}` or an input by name): a plan that wrote this task's particulars into its steps
  would give every later task the same answer. And it must have two or more steps, or be one model call whose
  instruction says more than the task (`Summarize these notes in one line: {{task}}`, not `{{task}}`). A graph
  for a task that an existing skill already covers (relevance ≥ 0.8) adds nothing (`skill.exists`). A graph that
  solved a task a skill had just failed becomes that skill's next version (`skill.refined`); it keeps the
  skill's name and description, and the failed version stays one rollback away.

## The data graph

Nodes are stored in `kg_nodes` and have a stable `key`, so ingesting the same source again updates it in place.

| Node type | Key | What it is |
|---|---|---|
| `document` | `doc:<source>` | a file or a text, with its hash (unchanged sources are skipped) |
| `chunk` | `chunk:<source>#n` | a passage of about 1,200 characters with 150 characters of overlap |
| `concept` / entity types | `ent:<normalized name>` | a named thing: a person, an organization, a place, a concept |
| `note` | | a fact stored with `remember` |
| `episode` | | a finished root run: task, outcome, result |

Edges are stored in `kg_edges` with a weight that accumulates.

| Edge | Meaning |
|---|---|
| `contains` | a document contains a chunk |
| `next` | one chunk follows another |
| `mentions` | a chunk or note mentions an entity |
| `co_occurs` | two entities appear in the same passage |
| any extracted relation | from a model, named in snake_case with every word kept: `founded_by`, `is_a_supplier_of` |
| `about` | a note or episode is about an entity |

**Ingestion** (`data/ingest.py`) reads text, Markdown, HTML, DOCX, PDF (with the `pdf` extra) and code. It
splits the text into chunks and extracts entities. With a model configured, entities come with types and
relations. Offline, a stated heuristic finds capitalized phrases and acronyms and drops words that are
capitalized only because they start a sentence. Names are normalized across inflections (Russian too), so
"Иваном Петровым" and "Иван Петров" become one node. The normalized form is only the key: a node keeps its name
as written, including a relation's endpoint that the model did not list as an entity (typed `other`).

**Search** (`data/search.py`) combines two channels and fuses them by reciprocal rank (RRF, k = 60), which
needs no score calibration:

* BM25 over stemmed words;
* cosine over embeddings.

A vector hit counts only above `embeddings.min_similarity`. The default is 0.2 for the offline hashing
embedder, where unrelated texts stay below it, and no floor for real models. If the embedder changes, every
vector is re-embedded.

**Walking.** `DataGraph.ppr` computes Personalized PageRank by local forward push. Damping is 0.5, as in
HippoRAG, so mass stays two or three hops around the question's entities.

**Agentic GraphRAG** (`data/rag.py`, `engine.ask`). Each round:

1. Search for every query.
2. Seed a PPR walk from the entities the hits mention, and collect the passages linked to the top-ranked
   entities (multi-hop).
3. A judge decides whether the evidence answers the question. If it does not, it names what is missing and the
   next queries.

When the evidence suffices or `rounds` is reached, the answer cites passages as `[n]`. The grounding step
then drops citations to evidence that does not exist and counts how many fact sentences carry a citation.
The result includes the evidence list, the queries, the rounds and the grounding ratio. If nothing relevant
is found, the answer says so in the question's language.

Offline, the planner is the question itself, the judge is term coverage, and the answer is extractive: the
best-matching sentences, each with its citation.

## The skill graph

A **skill** is a named, versioned graph of operations (`skills` table). Plans, skills and realized runs all
use one IR (`skills/ir.py`).

### Operations

| Kind | Field | Does |
|---|---|---|
| `llm` | `prompt`, `strategy` | one reasoning step, run as its own [reasoning graph](#the-reasoning-graph) |
| `tool` | `tool`, `args` | one tool call through the permission policy: built-in, MCP, HTTP API or engine memory |
| `code` | `code`, `args` | one deterministic operation: `template`, `json.parse`, `json.get`, `json.dump`, `text.split`, `text.join`, `text.regex`, `text.replace`, `text.truncate`, `list.filter`, `list.unique`, `list.sort`, `list.take`, `list.flatten`, `list.count`, `math.eval`, `data.csv`, `data.table` |
| `skill` | `skill`, `inputs` | calls another skill as a sub-graph in a child run |
| `agent` | `task`, plus `context`, `tools`, `role`, `check`, `mode` | a [sub-agent](#recursion) that plans and runs its own graph |
| `human` | `prompt` | asks a person and waits (CLI prompt or the API's approval queue) |

Every op may also carry:

* `when`: a condition; the op is skipped when it is false;
* `foreach`: map the op over a list, in parallel; the output is a list;
* `until` with `max_iter`: repeat until the condition holds; `prev` and `iter` are available;
* `retries`;
* `name`.

### Edges

| Edge | In a plan file | Meaning |
|---|---|---|
| `data` | `after: [ids]`, or implied by `{{id}}` in a template | the target waits for the source and may read its output |
| `cond` | `route: {from: id, label: x}` | the target runs only if the source's route label equals `x` |
| `error` | `on_error: [ids]` | the target runs only if the source failed; it reads `{{error}}` |
| `fallback` | `fallback_for: [ids]` | if the source fails, the target runs and its output stands in for the source's |

**Templates.** `{{task}}`, `{{inputs.x}}` or simply `{{x}}`, `{{op_id}}`, `{{op_id.field.0}}`, plus `{{item}}`
and `{{index}}` inside `foreach`, `{{iter}}` and `{{prev}}` inside a loop, and `{{error}}` in an error handler.
Conditions (`when`, `until`) use a small, safe expression language: literals, comparisons, `and`/`or`/`not`, `in`,
arithmetic, indexing, and a fixed set of functions (`len`, `contains`, `route`, `number`, `lower` …). There are
no attributes, no imports and no `eval`.

**A plan file**:

```json
{"steps": [
  {"id": "items", "kind": "code", "code": "text.split", "args": {"text": "{{notes}}"}},
  {"id": "summaries", "kind": "llm", "foreach": "{{items}}", "prompt": "Summarise: {{item}}"},
  {"id": "digest", "kind": "code", "code": "text.join", "args": {"items": "{{summaries}}"}, "after": ["summaries"]}
], "output": "digest"}
```

The full IR form (`{"ops": [...], "edges": [...], "output": id}`) is accepted too.

**Validation** happens before anything runs. It catches unknown tools, skills and code ops, references to
missing ops, cycles, reserved ids, delegation where it is not allowed, and graphs over `max_ops` operations.

### Runtime semantics

`skills/runtime.py` only schedules. The agent supplies what each op does, so the same runtime runs plans,
skills, sub-skills and replays.

* **Waves.** Every op whose `data`/`cond` predecessors have all finished runs in parallel, up to
  `harness.parallel`. An op runs when none of its predecessors failed and at least one completed. A join after
  an if/else therefore runs on whichever branch was taken.
* **When an op fails**, the first of these that applies is used:
  1. its `fallback` op stands in for it;
  2. its `error` handlers run, and its normal dependents are skipped;
  3. the repairer (the agent) retries it, replaces it with another op, or re-plans the remaining work, within
     `max_edits` and `max_replans`;
  4. otherwise it fails, and everything that depends on it is skipped with the note "upstream failed".
* **The result** is the output op's output. If the output op's branch was not taken, the output of the branch
  that *was* taken stands in. If no branch matched at all, the run fails with "no branch matched"; it never
  returns the router's own output as an answer.
* Each op's state (status, output, error, attempts, note) and every repair are saved with the run as its
  **realized graph**. `trace` and `GET /v1/runs/{id}/graph` show it, and the learner differentiates through it.

### The library

* **Lifecycle.** A new learned skill is `provisional`. It becomes `confirmed` after `learn.promote_after` (2)
  successful runs, and is `retired` after `learn.retire_after` (3) failures in a row. Skills you add or import
  are `confirmed`. Retired skills are never selected.
* **Versions.** An edit adds a new version and makes it current. The new version keeps the example tasks of
  the one it replaces, because they say what the skill is for, but its record (runs, successes, status) starts
  afresh. The previous version keeps its statistics. `rollback` makes the previous version current again.
* **Statistics** are kept per version: runs, ok, fail, streak, average score, per-model counts and up to ten
  example tasks. The example tasks feed matching. Per-model counts matter because a skill that works for one
  model can fail for another.
* **Links** form the skill graph proper: `uses` (one skill calls another), `derived_from` and `refines`.
  `neuronium skills graph` draws them.
* **SKILL.md.** `skills export` writes a `SKILL.md`: front matter (name, description, version, status), the
  skill's documentation, and its graph as JSON. `skills import` reads it back. A skill can travel between workspaces and be read by people.

## The reasoning graph

Inside an `llm` op, `reason/thoughts.py` runs one of these strategies. The op chooses with `strategy`, or the
harness chooses per task type.

| Strategy | Graph |
|---|---|
| `direct` | one call |
| `cot` | one call that reasons step by step; the answer follows `ANSWER:` |
| `sc` | k independent samples → majority answer; if there is no majority, a merge |
| `tot` | expand k next steps → score them → keep a beam → two levels |
| `got` | k candidates → score → aggregate the best → critique → refine (unless the critique finds no issues) |
| `heavy` | k parallel trajectories → a deliberate merge instead of a vote |

Thought graphs (nodes, edges, scores) are stored in `thoughts` and served by `trace --thoughts` and
`GET /v1/runs/{id}/thoughts`. Offline, every strategy runs as `direct`: no fake deliberation.

## Recursion

An `agent` op is a sub-agent, and so is the `delegate` tool in loop mode. It gets:

* its own child run (`parent_id`, `root_id`, `depth + 1`);
* a `task`. A task that merely restates the parent's (the same words in the same order, at most about one in
  ten changed) is reasoned inline instead (`agent.inline`), which prevents endless re-delegation. A narrower
  task is delegated, even when it shares every stem: "the founding year of X" under "the founder and the
  founding year of X";
* `context`: curated text from the parent, shown under its own header;
* `tools`: a grant that narrows the tool list;
* `role`: the model role to use;
* `check`: a postcondition the child's result must satisfy. A failed check fails the op, so the parent can
  repair it;
* `mode`: `plan` or `loop`.

The child runs `solve` with all of the above. It can select a skill, plan, or recurse again while
`depth < harness.max_depth`. At the depth limit, an `agent` op becomes a single reasoning step
(`agent.inline`).

Every run in a tree draws from the root's `Budget`: model calls, operations and seconds. Cancelling the root
(`POST /v1/runs/{id}/cancel`, or the MCP `notifications/cancelled`) stops the whole tree at its next model
call or operation, and the run ends `cancelled`.

The default depth is 1. The research says deeper recursion often hurts, and delegation stops paying once a
single agent already succeeds about 45% of the time. `max_depth` is a harness knob, so a task type that
benefits from depth 2 can learn it.

## Loop mode

`agent/loop.py` is a ReAct-style loop. The model calls tools until it answers:

* Every call goes through the registry, so it gets the policy, approvals and the trace.
* Independent read-only calls run in parallel.
* Matching skills are offered as tools, and `delegate` spawns a sub-agent.
* The transcript is kept small. Old tool outputs are elided by rule first. Only if the transcript is still too
  long does a model summarize the middle (`loop.compacted`).
* A call repeated three times with the same arguments is flagged as stuck (`loop.stuck`).

The loop's trajectory is saved as a realized graph, so verification, learning and crystallization treat both
modes the same way.

## Learning

```mermaid
flowchart LR
    fb[feedback<br/>rating · comment · correction · node] --> stats[statistics<br/>replace the self-check's numbers]
    fb --> back[backward pass<br/>diagnose the causal op → textual gradients → recurse into child runs]
    back --> props[proposals]
    props --> ea[eval_add] & pa[playbook_add] & se[skill_edit] & sn[skill_new]
    ea & pa & sn --> apply[applied: low risk, additive, reversible]
    se --> gate{gate}
    gate -->|eval cases: no regression,<br/>leaked cases excluded| v2[new version]
    gate -->|no cases: learn.no_eval| prov[low-risk → provisional version<br/>manual → pending]
    gate -->|regression| rej[rejected → shown to the optimizer next time]
```

**Feedback** (`learn/memory.py`) is a rating, a comment, a correction (the right answer) and optionally the op
it is about. Ratings are normalized to a reward in [0, 1]:

* `+`, `good` or `1` → 1.0;
* `-`, `bad` or `-1` → 0.0;
* `0` → 0.5;
* 2…5 stars → 0.25…1.

**Statistics come first.** The last `counted` event of the run says what the agent added: the case outcome,
the skill version's ok or fail, and the arm's reward. A person's verdict replaces those numbers through
`was=` instead of adding to them, and a repeated verdict is a no-op. Playbook bullets that were in the run's
context are marked helpful or harmful.

**The backward pass** (`learn/backward.py`):

1. **Diagnose.** One call names the op that *caused* the problem, with evidence and one proposed edit. Offline,
   this is a stated heuristic: the first failed op, else the op the feedback names, else the output.
2. **Propagate.** Walk the realized graph from the output back to its inputs. Each op receives the feedback of
   what came after it, says how its own output should have differed and how much it is to blame, and passes
   that on.
3. **Recurse.** An op that ran a child run (a sub-agent or a sub-skill) hands its gradient to that run as
   feedback, and the pass continues inside it.

**Proposals** (`learn/learner.py`) are the single primitive by which anything learnable changes. Each one
carries its evidence, its gate result and its fate.

| Kind | From | Gate |
|---|---|---|
| `eval_add` | a correction | applied: the case joins the `feedback` suite, so every lesson is also a regression test |
| `playbook_add` | a lesson from reflection | applied: deterministic merge; a near-duplicate strengthens the existing bullet |
| `skill_new` | a highly rated run with no skill | applied as a `provisional` skill |
| `skill_edit` | a gradient on a skill's op | one bounded edit to one instruction, which makes a new version. The gate runs the old and the new version on up to 10 eval cases: the skill's own, or cases of the same task type that name no skill. Cases derived from this very feedback are excluded, because they trained the edit. The candidate runs with the documentation its version will carry, which records the change, so it is judged as it will run. No case that passed before may fail, and the mean score may not drop by more than `learn.tolerance`. Without cases (or when the checks cannot score), `learn.no_eval` decides: `low-risk` commits it as provisional, `manual` leaves it pending |

With `learn.no_eval = manual`, *every* proposal waits for a person, the low-risk ones too. Rejected edits are kept
and shown to the optimizer next time, so it does not propose them again. You can review
any proposal with `neuronium learn --list` / `--show` / `--accept` / `--reject`, or with
`GET/POST /v1/proposals/{id}`.

**The yardstick is not optimized.** Eval suites (`.neuronium/evals/*.jsonl`) are only ever appended by
corrections from a person. The learner cannot edit cases, checks or gate code. Checks are:

* `contains` and `not_contains`;
* `regex` and `equals`;
* `json_field` (a path and a value);
* `min_len` and `max_len`;
* `similar` (lexical);
* `judge` (model-graded). Offline a judge check is skipped, and a skipped check is never counted as a pass.

**On feedback**, `learn.on_feedback = auto` learns immediately; `manual` waits for `neuronium learn`.

## The self-harness

`learn/harness.py` keeps a population of **arms** for each task type. An arm is a harness configuration: a
set of overrides on the defaults.

* **Choosing.** A run picks an arm by UCB1. Its verified score is the reward, and a person's later rating
  replaces that reward.
* **Exploring.** Once a task type has three pulls, every fourth pull adds a child arm, up to a cap on the
  population. The child changes **one** knob of a parent.
  The parent is drawn in proportion to its mean reward and inversely to its number of children, as in the
  Darwin Gödel Machine archive. The knobs are:

  | Knob | Values |
  |---|---|
  | `engine` | `plan`, `loop` |
  | `strategy` | `direct`, `cot`, `sc`, `got`, `heavy`, `tot` |
  | `k` | 2, 3, 5 |
  | `verify` | true, false |
  | `max_depth` | 0, 1, 2 |
  | `tool_top_k` | 6, 12, 20 |
  | `max_replans` | 0, 1, 2 |
  | `use_memory` | true, false |

* **Pruning.** A child that falls clearly below its parent after a fair number of pulls is retired. The
  default arm never is.
* **Turning it off.** `learn.explore = false` disables exploration. Settings you pass to a run (`--strategy`,
  `--set`) bypass the bandit for that run.

`neuronium harness` shows the arms. `neuronium harness set TYPE '{json}'` pins a configuration for a task type.

## Models and roles

`models/router.py` maps each call's purpose to a role, and each role to a model.

| Purpose | Role |
|---|---|
| `plan`, `repair`, `replan` | planner |
| `verify`, `thought.score`, `rag.judge` | critic |
| `gradient`, `update`, `reflect`, `distill` | learner |
| `extract` | extractor |
| `compact` | summarizer |
| anything else | worker |

`roles` in the config overrides the model for a role. Providers:

* `offline`: `EchoModel`, deterministic;
* `openai`, `ollama`, `vllm`, `lmstudio`, `llamacpp`: any OpenAI-compatible chat completions endpoint. When a
  call needs JSON, it sends `response_format: json_object`; set `model.json_mode: false` for endpoints that
  reject it, and the prompt alone asks for JSON;
* `anthropic`: the Messages API.

Both live adapters use `urllib` through an injectable transport, so tests never touch the network.

## Storage

One SQLite file, `.neuronium/neuronium.db`:

| Table | Holds |
|---|---|
| `runs` | the run tree: parent and root ids, kind, task, task type, skill, status, output, error, harness, arm, score, tokens, calls, depth, times |
| `events` | the append-only trace of every run (see below) |
| `graphs` | each run's realized graph (ops, edges and per-op states) |
| `thoughts` | reasoning graphs of `llm` ops |
| `kg_nodes`, `kg_edges`, `kg_vectors` | the data graph |
| `skills`, `skill_edges` | the skill graph (versions, statistics, links) |
| `feedback`, `playbook`, `cases`, `proposals` | the learner's memories and its decisions |
| `arms` | the self-harness |
| `approvals` | approval requests and their answers while serving |
| `meta` | cache versions and the embedder identity |

The file holds whatever you ingest and every trace. `neuronium init` writes a `.gitignore` that keeps it out of
git. Exported trajectories (`neuronium export trajectories`) stay wherever you write them; nothing is ever
uploaded.

## Events

Each event is `{id, run_id, ts, type, node, data}`. The id increases monotonically, so `?after=<id>` resumes a
stream.

| Group | Types |
|---|---|
| runs | `run.start`, `run.end`, `run.crash`, `context`, `solve.mode`, `budget.exceeded` |
| planning | `plan`, `plan.invalid`, `skill.selected`, `skill.fallback`, `skill.created`, `skill.refined`, `skill.exists`, `skill.confirmed`, `skill.retired` |
| the graph | `graph.start`, `graph.end`, `op.start`, `op.end`, `op.retry`, `op.iterate`, `op.fallback`, `repair`, `repair.failed` |
| recursion | `child.start`, `agent.inline` |
| models and tools | `llm.call`, `llm.result`, `thought.done`, `tool.call`, `tool.result`, `tool.denied`, `mcp.error` |
| loop mode | `loop.compacted`, `loop.stuck`, `loop.turn_limit` |
| verification and recording | `verify`, `counted` |
| memory | `rag.round`, `rag.answer`, `ingest.file`, `ingest.extract_failed` |
| learning | `learn.diagnosis`, `learn.gradients`, `learn.proposal`, `learn.done` |
| approvals | `approval.request`, `approval.expired` |

## Security model

* **Permissions.** Every tool declares a risk: `read`, `internal`, `write`, `network` or `exec`.
  * Mode `ask` (the default): reads and internal memory writes run; everything else asks a person.
  * Mode `auto`: everything runs except what a deny rule names.
  * Mode `read-only`: only reads run.
  * Rules are globs over `tool` or `tool:subject`. Deny wins over allow, and allow wins over the mode.
  * With nobody to ask, the answer is no: a non-interactive CLI, an MCP server, or an unanswered approval
    after `server.approval_timeout`.
* **MCP tools** take their risk from their annotations (`readOnlyHint`). Otherwise they are treated as `write`,
  so the default policy asks before they run.
* **Files.** `fs_*` tools are confined to the project folder. So is `POST /v1/ingest` with a `path`; outside it
  the API returns 403.
* **Execution.** `shell` and `python` are `exec`, so they always ask in `ask` mode. They run in the project
  folder with a timeout. This is a convenience, not a sandbox: deny them (`"deny": ["shell", "python"]`) or run
  the engine in a container where that matters.
* **Secrets** live only in environment variables:
  * the config names a variable (`api_key_env`, `${NAME}` in MCP env and API headers);
  * `neuronium config set` refuses keys that look like secrets;
  * the engine never writes a key to the store, the trace or an export.
* **Server.**
  * It binds to `127.0.0.1` by default.
  * A non-loopback address needs `--allow-remote` *and* a token from the variable named by
    `server.token_env`.
  * When a token is set, every route except `/v1/health` requires `Authorization: Bearer <token>`, compared in
    constant time.
  * CORS is off unless you list origins.
  * Request bodies are capped at 20 MB, and errors never include a stack trace.

## Configuration

`.neuronium/config.json` is merged over these defaults. `neuronium config show` prints the effective config.

| Section | Keys (defaults) |
|---|---|
| `model` | `provider` (`offline`), `name`, `base_url`, `api_key_env`, `timeout` (120), `json_mode` (true), `max_tokens` (2048) |
| `roles` | `{role: {provider, name, …}}` overrides per role |
| `embeddings` | `provider` (`hashing`), `dim` (1024), `name`, `base_url`, `api_key_env`, `min_similarity` (0.2 for hashing, 0 for models) |
| `harness` | `engine` (`auto`), `strategy` (`cot`), `k` (3), `verify` (true), `refine` (true), `max_depth` (1), `max_ops` (12), `max_total_ops` (60), `max_llm_calls` (80), `max_seconds` (900), `max_replans` (1), `max_edits` (3), `max_turns` (12), `parallel` (4), `tool_top_k` (12), `use_memory`, `use_cases`, `use_playbook` (true), `skill_threshold` (0.55), `context_tokens` (24000), `max_foreach` (20) |
| `ingest` | `extract` (`auto`), `chunk_chars` (1200), `overlap` (150), `max_llm_chunks` (200), `max_file_bytes` (5 MB) |
| `memory` | `episodes` (true), `rag_types` (`chunk`, `note`) |
| `permissions` | `mode` (`ask`), `allow`, `deny` |
| `mcp_servers` | `{name: {command, args, env}}` |
| `apis` | `{name: {method, url, headers, params, description, risk}}` |
| `learn` | `gate` (`eval`), `no_eval` (`low-risk`), `promote_after` (2), `retire_after` (3), `auto_skills` (true), `crystallize_min_score` (0.7), `tolerance` (0), `on_feedback` (`auto`), `max_gradients` (8), `max_prompt_rules` (8), `explore` (true) |
| `server` | `host` (127.0.0.1), `port` (8765), `token_env` (`NEURONIUM_API_TOKEN`), `approval_timeout` (300) |

These environment variables override the config at load time and are never written back:

* `NEURONIUM_PROVIDER`, `NEURONIUM_MODEL`, `NEURONIUM_BASE_URL`, `NEURONIUM_API_KEY_ENV`;
* `NEURONIUM_EMBED_PROVIDER`, `NEURONIUM_EMBED_MODEL`, `NEURONIUM_EMBED_BASE_URL`;
* `NEURONIUM_PERMISSIONS`.

`NEURONIUM_HOME` picks the workspace.
