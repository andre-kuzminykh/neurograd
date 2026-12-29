# Architecture

Neuronium is one Python package with no required third-party dependencies (`pdf` and `pgvector` are optional
extras). A workspace's records live in one SQLite file, with a few files beside it ([Storage](#storage)). Behind
one `Engine` object sit:

* the **data graph** (what documents say) and the **typed records** (what the business's own systems say, on two
  time axes), each searched by agentic GraphRAG;
* the **skill graph** (how things are done), searched by agentic GraphRAG too, so that a method is found
  together with the methods it needs;
* the **recursive agent**, which runs skill graphs and plans new ones, with a **reasoning graph** inside every LLM
  operation, and judges a result by a binary **acceptance checklist**;
* the **decision journal**: every decision a person makes about a result, append-only, in the one format every
  framework of the family reads;
* the **learner**, which turns feedback into gated, versioned changes, and the **self-harness**, which learns how
  the agent should run;
* the **yardstick** every change is measured by: eval suites, honest statistics, the bench, experiments and the
  security suite;
* **static processes**: business processes pinned to one skill version, changed only through shadow runs and a
  person's approval;
* **plug-ins** from the other frameworks of the family (an Adapter such as Syntropy, a Simulator such as
  Pygmalion), which Neuronium never imports and admits only through its gate.

Over the `Engine`, and unknown to it, stands the [company](#a-company-employees-people-and-access): AI employees, each an
engine of its own, the people who use them, and one function that decides who may do what. Telegram, Slack, the HTTP API
and the command line are its surfaces.

The CLI, the HTTP API and the MCP server are thin layers over that `Engine`.

Principles:

* **Offline and deterministic by default.**
* **Secrets only in the environment.**
* **Nothing changes silently.** Every learned change is a logged proposal with its evidence and its gate result;
  every decision a person makes is a journal entry.
* **Honest failure.** A run that did not work says so; the engine never reports a guess as an answer.
* **Bounds, not ratios.** A number from a few runs comes with what it supports: an interval, a trust label, the
  runs still needed.
* **The yardstick is not optimized.** Nothing that learns may change what it is measured by.

```mermaid
flowchart TB
    subgraph surfaces[Surfaces]
        cli[cli.py<br/>neuronium · nrn]
        http[serve/http.py<br/>HTTP JSON API · SSE · approvals]
        mcps[serve/mcp_server.py<br/>MCP server on stdio]
        tg[channels/telegram.py<br/>a Telegram bot · long polling]
        sl[channels/slack.py<br/>a Slack app · Socket Mode]
    end
    company[company/ — Company<br/>employees · people · access · approvals · preferences]
    engine[engine.py — Engine: run · ask · ingest · think · feedback · improve · accept · learn · cancel]
    surfaces --> company & engine
    company -->|an engine for each employee| engine
    subgraph core[Solving]
        agent[agent/recursive.py<br/>select → plan → run → check → record → crystallize]
        loop[agent/loop.py<br/>tool loop · delegate]
        runtime[skills/runtime.py<br/>waves · routes · loops · repair]
        thoughts[reason/thoughts.py<br/>direct · cot · sc · tot · got · heavy]
        check[checklist.py<br/>must · want · yes · no · unknown]
    end
    subgraph knowledge[Knowledge]
        data[data/<br/>graph · ingest · search · rag]
        records[records/<br/>ER schema · bi-temporal store · alarms · rag]
        skills[skills/<br/>ir · library · ops · expr · rag]
    end
    subgraph decisions[Decisions]
        journal[journal.py<br/>neurograd.journal/1]
        processes[processes.py<br/>pinned · shadow · approve · heal]
        plugins[plugins.py · contracts/<br/>Adapter · Simulator · artifacts]
    end
    subgraph learning[Learning and measuring]
        learner[learn/learner.py · backward.py]
        memory[learn/memory.py<br/>feedback · playbook · cases]
        evals[learn/evals.py · gate.py]
        harness[learn/harness.py]
        measure[stats.py · bench.py · experiments.py]
        security[security.py<br/>probes · integrity · yardstick guard]
    end
    subgraph infra[Infrastructure]
        models[models/<br/>router · offline · openai_compat · anthropic · embed · cache]
        tools[tools/<br/>registry · policy · builtin · mcp · http_api]
        store[store.py · events.py · runctx.py · workspace.py · prompts.py]
    end
    engine --> agent & records & journal & processes & plugins & measure
    processes --> agent
    agent --> runtime & loop & thoughts & check & data & skills & memory & harness
    learner --> skills & memory & evals & harness & security
    plugins --> evals & security & journal
    agent & learner & data & records --> models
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
| `opgraph.py` | A run's events as one graph of operations that is rebuilt as the work goes (see [The graph of operations](#the-graph-of-operations)). |
| `files.py` | Which files and pages a call is about, and the project's folder as a graph: its files, the links between them, one file read for a person. |
| `web/` | The page that draws that graph, live or as a recording; the same graph in lines of text; the words of both, in English and in Russian. |
| `transcript.py` | What a run of the tool loop needs to go on after its process died: its transcript, its calls that act, its owner and lease, and the sweep that finds runs whose process is gone (see [Going on after a crash](#going-on-after-a-crash)). |
| `progress.py` | What a run of a graph (a plan, a skill, a process, a given graph) needs for the same: the graph's shape at every rebuild, and the state and the whole result of every operation and of every item of a list, written as each ends. |
| `caller.py` | The tools and the model a run's caller brings, and the calls that wait for the caller's answer (see [A run with its caller's tools and model](#a-run-with-its-callers-tools-and-model)). |
| `runctx.py` | `Ctx`, a run's context: run id, depth, harness settings, budget, the model call helpers (`ask`, `ask_json`), tool calls through the policy, and `emit`. |
| `prompts.py` | Every prompt in one registry. Each call names its *purpose* (`plan`, `verify`, `gradient` …). The purpose routes the call to a model role and lets tests script a model per purpose. |
| `models/` | Provider-neutral types; `EchoModel` (offline) and `ScriptedModel` (tests); OpenAI-compatible and Anthropic adapters over `urllib`; the role router; embedders; the bench's response cache. |
| `tools/` | The registry and the permission policy; built-in tools; the MCP client over stdio; declarative HTTP API tools; web search; coding agents (Claude Code, Codex) as tools (`agents.py`). |
| `data/` | The data graph, ingestion, hybrid search, Personalized PageRank and the agentic GraphRAG loop. |
| `script/` | The language of formulas and programs that people write into steps: read and run here, reaching only what it is given. |
| `skills/` | The operation-graph IR, the runtime, the template/expression language, deterministic code ops, the rows between steps and the operations on them (`flow.py`, `rows.py`, `programs.py`), the form of an answer (`form.py`), the versioned skill library with SKILL.md import/export, and agentic GraphRAG over the skill graph (`rag.py`). |
| `reason/thoughts.py` | Reasoning graphs inside one `llm` op. |
| `agent/` | The recursive agent (plan mode) and the tool loop (loop mode). |
| `learn/` | Feedback, playbook, cases, evals, the backward pass, the learner and its gate, the self-harness. |
| `checklist.py` | Binary acceptance checklists: where items come from, rule checks and one judge call per item, the summary ("6 of 8"), versions. |
| `records/` | The ER schema (`neuronium.er/1`), the bi-temporal record store and its projection into the data graph, alarms with measured precision, the records RAG. |
| `journal.py` | The decision journal (`neurograd.journal/1`): append-only entries, supersession, effective verdicts, export. |
| `contracts/` | Byte-identical copies of the family's `journal/1` and `artifact/1` schemas, and a stdlib validator. |
| `plugins.py` | The Adapter and Simulator protocols, loading plug-ins, artifacts and their gate, adapting requests, journaling simulated predictions. |
| `gate.py` | The comparison every candidate passes: paired cases, regressions, the mean, coverage, the sign test, the noise floor, the held-out split. |
| `stats.py` | Wilson and exact bounds, trust labels, runs needed, the sign test, bootstrap and Newcombe intervals. |
| `bench.py` · `experiments.py` | Harness variants over an eval suite with intervals and case classes; experiments decided by people's verdicts. |
| `processes.py` | Static processes: versions pinned to skill versions, shadow runs, approval, rollback, drift, healing. |
| `security.py` | Prompt-injection probes, the integrity scan, the yardstick guard. |
| `desktop/` | Computer Use, off by default: the `neuronium.desktop/1` operations as tools, the policy checked here and again by the local runtime, sessions the person allows on the computer, the mock desktop and its demo (see [COMPUTER-USE.md](COMPUTER-USE.md)). |
| `company/` | AI employees, people and access (see [A company](#a-company-employees-people-and-access)): `access.py` (the one function that decides), `directory.py` (people, roles, invitations, tokens, the record of access), `staff.py` (employees), `prefs.py` (how a person likes answers), `desk.py` (an employee at work, approvals), `talks.py` (conversations), `models.py` (its work as training data; comparing and switching models), `book.py` (the company in a file), `words.py` (what is said to people, in English and Russian), `db.py` (`company.db`). |
| `serve/` | The HTTP API (`http.py`; the company's routes in `company_api.py`) and the MCP server. |
| `channels/` | The agent and the employees from a chat. `telegram.py`: the workspace's own agent, a bot over the Bot API (see [Channels](#channels-telegram)). `office.py`: the conversation with the employees, the same in every messenger; `line.py`: what it needs of one; `telegram_office.py` and `slack.py`: the two there are; `websocket.py`: the WebSocket client Slack's Socket Mode needs; `common.py`: what the channels share (parts of a long answer, tables, the status). |
| `wizard.py` | `neuronium setup`: a model, web search, voice, the Telegram bot and the Slack app by questions, each checked by one call; keys into `secrets.env`. |
| `cli.py` · `cli_company.py` · `cli_watch.py` | The command line; the company's part of it; `neuronium watch`. |

## The life of a run

```mermaid
sequenceDiagram
    participant U as CLI / API / MCP
    participant E as Engine
    participant H as Self-harness
    participant A as Agent
    participant R as Runtime
    participant L as Library / memories
    U->>E: run(task, skill?, inputs?, context?, harness?, graph?, checklist?)
    E->>E: classify the task type, open the root run (budget), scan the context
    E->>H: a running experiment's variant, else an arm (UCB1), unless settings were given
    E->>A: solve(task, ctx)
    A->>L: context: playbook lessons, similar cases, the skill graph's bundle, memory snippets
    alt a skill fits (relevance ≥ threshold) or was named
        A->>R: run the skill's graph
    else the task needs no tools (the fast path)
        A->>A: the responder answers in one call, or replies NEEDS_PLAN and plan mode takes over
    else plan mode
        A->>A: plan a graph (validated, and every skill call checked for its inputs, before it runs)
        A->>R: run it, repairing, replacing or re-planning failed ops
    else loop mode
        A->>A: tool loop (delegate = sub-agent)
    end
    A->>A: judge by the checklist (or, with none, verify, given the context and the steps) → refine once
    A->>L: record: case, skill stats, arm reward, a "counted" event
    A->>L: crystallize a verified new graph: a provisional skill, or the failed skill's next version
    E->>E: close the run, remember the episode in the data graph
    E-->>U: Result(run_id, status, output, score, skill, mode, issues, created_skill, checklist)
```

* **The check.** The verifier (and the refinement after it) reads what the answer rests on. That is the context
  given with the task, as the run read it (bounded as the run's own is: twice `context_tokens` characters, its
  start and most recent end), and each step the run took with its arguments and what it returned, in as much room
  as the context has: short results whole, long ones sharing what is left equally. When there are too many steps
  for each to keep 1,500 characters (`EVIDENCE_STEP`), it shows the steps at both ends, the first (the reads a run
  starts from) and the most recent (those that made the answer), within `context_tokens` characters, each result
  shortened past a quarter of that. A call's arguments are shortened past 2,000 characters (`EVIDENCE_ARGS`).
  Templates are not shown. A fact,
  figure or action the evidence does not support is an issue. A confirmation the context's rules require before
  acting is not, and neither is declining what they forbid, saying why. Declining what they allow, or leaving the
  person thinking it cannot be done, is an issue, and the answer is rewritten. The evidence leads the request, so across
  the turns of a conversation its stable start is a cacheable prefix.
* **Status.** A run ends `ok`, `failed` or `cancelled`. A run that used up its budget ends `failed`, and the
  error names the budget that was exhausted. `ok` says the run finished, not that its result is good: a finished
  run whose check scored it below 0.5 (`PASS_SCORE`) is not `passed`. Case memory and processes count it as a
  failure, and the command line reads "done, the check did not pass" instead of "ok".
* **Task type.** A cheap classification (`general`, `code`, `ops`, `research`, `writing`, `data` and so on)
  chooses the harness population and the default mode: loop for `code` and `ops`, plan otherwise.
* **Settings.** A running [experiment](#measuring-statistics-the-bench-and-experiments) for the task type gives
  the run its variant's settings; otherwise the [self-harness](#the-self-harness) chooses an arm. Settings the
  caller passes win over both, and such a run explores nothing.
* **Context.** The agent's context is assembled from:
  * the person's acceptance criteria, when the run has a checklist, each marked must or want, so the plan aims at
    what it will be judged by;
  * the playbook bullets most relevant to the task. A bullet learned from a run reaches only tasks similar to the
    one it came from, or tasks its own text matches (`learn.lesson_min_relevance`); a bullet added by hand
    reaches every task. Relevance is weighed with the bullet's trust (helpful against harmful). A playbook moves
    to another workspace with `Playbook.export` and `Playbook.load(items, source=...)`, ids, counters and status
    kept; a loaded bullet has no run there to be similar to, so it reaches every task, as one added by hand does
    (the τ² driver learns on the train split this way and measures each test task in a fresh workspace);
  * up to three similar past cases (successes guide, failures warn);
  * a bundle from the [skill graph](#finding-skills-agentic-graphrag-over-the-skill-graph): the skills that fit,
    each with its inputs, its output and the skills it needs, within `harness.skill_tokens`;
  * snippets from the data graph;
  * with typed records loaded, the schema of the record types the task names, or, when it names none, one line
    listing the types (the records tools read the rest);
  * the `context` a parent agent or the caller supplied. It is scanned for text that addresses the agent with
    instructions; a run that read such text is flagged (`integrity.suspect`) and teaches nothing by itself (see
    [Security](#security-model)).
* **Selection before generation.** An existing skill runs if its *relevance* to the task reaches the threshold:
  `harness.skill_threshold` (0.55), or, set to `"auto"`, the threshold calibrated from history. With
  `harness.skill_judge` on, a model is asked whether the best skill fits when its relevance falls just below the
  threshold (within `skill_judge_band`). Relevance is how well the skill's description, or a task it has already
  solved, fits this one. When the task carries its input inline (`Summarize these notes: …`), its instruction is
  compared with the instructions of the solved tasks, and must say nearly the same thing (≥ 0.8): otherwise two
  summaries of different notes would look unrelated, and the same notes under another instruction would look
  alike. Among the skills that qualify, the *rank* (relevance × status weight × reliability) decides which runs
  first. The threshold is not on the rank, because a fresh provisional skill would then need a near-verbatim
  repeat of its task to run again, and could never earn its promotion. If the skill fails, the agent falls back
  to planning (`skill.fallback`).
* **The check before an action** (`harness.guard`, off). The check of a result comes after the run, when a tool
  that changes records has already run: it can correct what the agent says, not what it did. With `guard` on, each
  call of such a tool is judged first, in one model call in the critic role (`guard`; a `roles.guard` entry gives
  it a model of its own, see [Models and roles](#models-and-roles)): by the rules in the context
  given with the task, by what the person asked for and confirmed, and by what the run's steps returned. The check
  sees the context and the steps as the check of a result does, then the task and the exact call with its
  arguments. A call it allows runs; one it does not is not run, and the agent reads `NOT DONE` with the reason in
  place of a result (in a plan, the step fails with it, and the plan is repaired or replanned). A check whose answer
  cannot be read holds the call back, and so does one whose model call fails: its `guard` event keeps the cause
  (`error`), and the agent reads that the check could not run and is told to say the step cannot be done now.
  `true` checks every tool whose risk is not `read`; a list checks the tools it
  names (an integration that knows which of its tools change something passes those). Each check is a `guard`
  event (`tool`, `action`, `allowed`, `reason`). A verdict may list the conditions it checked (`conditions`:
  `condition`, `holds`, `evidence`); one it shows not to hold holds the call back, whatever its `allow` says.
  The check, and the reader that makes its checklist, count only calls that worked: a call that failed changed
  nothing and counts toward no limit; a limit on how often actions may run counts each action it names on its
  own, unless the rules count them together in so many words (`prompts.COUNTS`).
  The check judges what a call will do, as its tool's description says, not its arguments alone: a call that does
  more than or other than what the person agreed to (all of something where they agreed to a part) is held back,
  and a confirmation counts only with the call's details, including any amount it will charge or refund.
  Offline it never runs: there is no model to judge, and the permissions alone decide. In plan mode the check sees what the plan holds so far (its inputs and its earlier steps' results), not
  the steps' arguments.
  * *The rules as a checklist* (`harness.rules`). Given the rules as text, a model in the check's role reads them
    once into conditions, `general` ones and each checked tool's own (purpose `guard.checklist`, at most 40), and
    each check then judges the call by the general conditions and its tool's, one by one, a fact the person only
    states holding only if the records show it. The list is kept as a file named after a hash of the rules, the
    checked tools, the role, the model and the reader's instructions, in `harness.checklist_dir` (default: the
    workspace's `checklists/`), and read again by every run with the same key, in this workspace or another that
    shares the folder. A list that cannot be read, or whose model call fails, is not kept, and the check judges by
    the rules alone; the next check asks again. Each read
    or making is a `guard.checklist` event (`key`, `made`, `items`, or `error`); the `guard` event names the list
    it used (`checklist`). `harness.guard_checklist: false` turns it off.
  * *The rules as code* (`harness.guard_code`, off; with `harness.rules`). The checklist's conditions for a tool
    are written once more, as tests the engine evaluates with no model (`agent/rulecode.py`): at the first check
    of the tool, a model in the check's role (purpose `guard.code`, `prompts.rules_code`) sees the conditions,
    the tool, the call and what the run's tools have returned so far, and writes for each condition one expression
    over the call's arguments (`args`) and those results (`read`, `reads`, `called`), or null where only what the
    person said can decide it. The tests are kept beside the checklist (`<key>.code.<key>.json`) and read by every
    later check under the same rules, tools and models. An expression is a small part of Python, parsed with `ast`
    and walked node by node, never passed to `eval`: names, fields, items, comparisons, arithmetic,
    comprehensions and a short list of functions (`len`, `sum`, `min`, `max`, `all`, `any`, `hours`, `days`, …);
    no attribute starting with `_`, no other call, a bound on its length and on the steps it takes. Its answer has
    three values: a value the records do not have, or an error, leaves it undecided, and `and`, `or`, `not`,
    `all` and `any` follow three-valued logic. A test the records show false holds the call back at once, with
    the condition as the reason (a `guard` event with `by: "code"` and the `test`); a test that holds or is
    undecided stops nothing, and the check by a model judges the call as before: code can stop a call, never let
    one through. Each evaluation is a `guard.tests` event; writing or reading the tests, a `guard.code` event
    (`made`, `tests`, `refused`, or `error`: then the model's check judges alone, and the next check asks again).
    The records are what the run's tools returned while `guard_code` is on (`Ctx.reads`), after those an
    integration gives with the task (`harness._records`: a conversation's earlier turns).
  * *What to do instead.* A check that holds a call back says what the agent can do instead (`instead`): the agent
    reads it after the reason, and the `guard` event keeps it. A planned step that is held back fails with it.
  * *The person's yes* (`harness.confirm_writes`, off). The loop's instructions name the checked tools (`true`) or
    the tools a list names, and tell the agent to say, before calling one, every detail it will change, every
    amount, and the conditions the rules set for it as checked against what it read, and to call it only after the
    person's explicit yes; one yes to exactly that is enough, and it asks again only if the call changed. It asks
    once, when every detail is known; a message of the person's that asks for exactly the change it described, with
    the details and amounts it stated, is that yes, and the check before the action reads it so. It asks only once
    it has answered each of the person's questions, with the figures asked for, and says that nothing has changed
    yet and that it will make the change on the yes and then say it is done. Where a request fits more than one
    option, the agent lets the person choose; after a call that changes something, it tells them what the result
    shows, not what it meant to do. An integration whose hand-off to a person is checked but needs no yes passes a list.
  * *Figures from a tool.* When `calc` is among the loop's tools, its instructions tell the agent to work out every
    figure it gives the person or puts in a call (totals, differences, amounts, the lowest or highest of several)
    with `calc`, and to use what it returns.
* **A stronger model for the turns that change something** (`harness.write_model`, off). With a `writer` entry in
  `roles` (see [Models and roles](#models-and-roles)), a loop turn whose calls include one that acts (a tool the
  guard checks, or without a guard list, one whose risk is not `read`) is asked again, with the same messages and
  tools, of the writer's model, and its answer is the turn: its calls run, or its words end the loop (an answer it
  cut off goes on on its model). The turns that only read or talk stay on the loop's model. The check before the
  action judges the writer's calls like any other. A `loop.escalated` event names the acting tools of the first
  answer and the writer's calls (`tools`, `calls`); a writer whose call fails leaves the first answer, which the
  check still judges, and the event keeps the cause (`error`). Without a `writer` entry the setting does nothing.
* **Cheap first, a stronger model on a fault** (`harness.cascade`, off). With a `cascade` entry in `roles`, the
  loop's model answers every turn, and code with no model checks the form of its answer (`faults` in
  `agent/loop.py`):
  * an answer with nothing in it;
  * a call written out as text instead of made: a tag a local server's tool parser leaves when it misses a call
    (`<tool_call>`, `[TOOL_CALLS]`, `<|python_tag|>`, …), or the whole answer one JSON call of an offered tool.
    The OpenAI-compatible adapter reads well-formed Qwen and Hermes calls out of the text first
    (`text_tool_calls`), so the cascade sees only what that reader could not take: another format, or a call cut
    short;
  * a call of a tool not offered, or arguments that are not a JSON object;
  * a required argument missing, one of a type the tool's schema does not allow, a value outside its `enum`, or a
    name the schema does not know when it allows no others. The check is shallow: an integer may come as `3.0`,
    `anyOf` branches that each give a type count, and what is inside an array or an object is not checked.

  A turn with a fault is asked again, with the same messages and tools, of the cascade's model, and its answer is
  the turn: asked once, so a fault left in it is the tool's to report. Judgement is not checked here: a
  well-formed call of the wrong tool is the check before the action's to catch. A `loop.cascade` event names the
  faults, the stronger model's calls and the faults its answer still has (`faults`, `calls`, `still`). A cascade
  model whose call fails leaves the first answer (`error`), and so does a run that must keep its last model calls
  for the answer and the check after it (`skipped`). With `harness.write_model` on too, a call that acts is the
  writer's whoever made it: a first answer that acts goes to the writer alone, and a cascade answer that acts is
  asked of the writer as well. Without a `cascade` entry the setting does nothing, and each run says so
  (`loop.cascade`, `off`). It is meant for a small model served locally, which can fail in form where a larger
  one does not: code sees such faults with no model, so no router model has to judge which turns are hard.
* **Which turns the check of a result judges** (`harness.verify_after`, `any`). `tools`: only a run that called a
  tool, an agent or a skill; `writes`: only one that called something that acts (a tool the guard checks, or
  without a guard list, one whose risk is not `read`; an agent or a skill counts as acting). A run left alone emits
  `verify.skipped` with the reason and has no score; a checklist the person gave is judged in any case. A run that
  only read and answered costs one model call fewer. In every loop, the instructions also say that what the person
  states about themselves or their records is a claim to check where a tool can read the records, and that
  something is declined only where a rule or a fact says so for that case. `loosens()` reports a change to a later
  value of `verify_after` as checking fewer results.
* **The check reads the whole answer** (NG-1210). The verifier and a checklist's judge are shown a result whole
  where their model has room for it: a third of its `context_window` at 2.5 characters a token (200,000 tokens
  give 166,666 characters); with the window not said, or `harness.context_tokens` set, twice `context_tokens`
  characters (48,000); never less than 12,000 (`Ctx.result_chars`). A longer result loses its middle at a mark,
  and the judge is told how much it does not see and not to count it as missing.
* **A failed check sends the work back** (`harness.check_rounds`, 1; NG-1207, NG-1401). In the tool loop an answer
  that fails its check, the verifier's or a checklist's, is not the end while rounds are left: what is missing goes
  into the same conversation as the next message (`prompts.sent_back`), and the loop goes on with its tools
  (`loop.sent_back`, `n` of `of`). A plan that has run goes back too (`plan.sent_back`): the planner reads its steps
  with their results and what the check found wanting (purpose `plan.amend`), and the steps it adds join the same
  graph (`plan.extended`, `why: check`; their ids start with `c<n>_`), run with what is already done, and give the new
  answer, which is checked anew. When it adds none, because only the wording is wrong, the answer is reworded as
  before. The answer a run ends with was checked on the way, and that verdict is the run's (`Ctx.judged`): it is not
  asked again, and it is not rewritten as text. At a limit of the run (turns, calls, steps, tokens, time) it does not
  go back: the answer stands with what the check said of it. Nor does it once a person has not allowed a call of the
  run (`Budget.refused`, NG-1209): their no is final, the check is told which calls they did not allow, and nobody is
  asked about the same call twice. With 0 a failed answer is rewritten once, as text, with no tool to call
  (`harness.refine`).
* **What was not opened is told to the check** (NG-1406). A run's events say which files a listing showed and which of
  them something in the run's tree opened (`RecursiveAgent.unopened`), so a missed file is known without a model: the
  check gets its name, and says whether the task needed it. Nothing is said once a command, or a tool of another program
  that names no file, ran: it may have read any of them.
* **The fast path** (`harness.fast_path`, on). Where the planner would be asked, a responder first gets the task
  and the context without the skill listing, similar past tasks and the agent's own episodes (it can call nothing,
  and earlier answers are no facts), told in plain words what the agent's tools let it do (`prompts.abilities`). It
  answers after a line `ANSWER:` (`fast.answered`), or replies `NEEDS_PLAN` and the planner takes over
  (`fast.escalated`, `needs_plan`); an answer that it has no access or that nothing is known goes to the planner too
  (`no_access`, `no_info`). The answer is accepted like
  any other result, and one that still scores below 0.5 after its refinement is planned after all
  (`fast.escalated`, `failed_check`). The path is skipped, and `fast.skipped` says why, when tools are granted,
  when the task brings inputs besides its text, names a file, a path or a link, asks to find, search or look
  something up (`lookup`), or names a type of the loaded records, and for a reasoning strategy other than `cot`
  that the person chose (one the self-tuning harness tries applies to a plan's steps and leaves the fast path
  open; so does an engine it tries); it is also skipped offline, when the caller asks for `plan` or `loop`, and when a skill has just failed (a plan that succeeds becomes the skill's next version). The
  run's mode is `direct`, and a direct answer is never crystallized: one call with the task as its prompt is no
  method.
* **Acceptance.** With a checklist (the caller's, or the skill's acceptance criteria), the result is judged item
  by item and refined once against the items that failed; see [Acceptance checklists](#acceptance-checklists).
  Without one, a critic model checks the result against the task and returns `{pass, score, issues}`, and the
  agent refines once if it found issues. Offline, nothing is judged and the score stays empty. The engine never
  claims a check it did not run.
* **What the run changed** (NG-306, `changes.py`). The run's answer (`changes`), its `workspace.changes` event,
  `GET /v1/runs/{id}/changes` and a line of the CLI say which files of the working folder the run's tree added,
  modified and deleted, whichever tool did it (`shell`, `python` and a coding agent too). For the files that
  `fs_write` and `fs_edit` changed, the counts of lines added and removed are given as git counts them; a line
  changed counts as one of each. The folder is walked (path, modification time, size) just before the tree's first
  call of a tool whose risk is not `read` or `internal`, and again when the run ends, failed or not, so a run that
  only reads never walks it. Folders that hold no work of the project are skipped: `.git`, `.neuronium`,
  `node_modules`, virtual environments, caches and build output (`dist`, `build`, `target`); the coding-agent tools
  list what they changed with the same walk. A walk stops at 20,000 files; past that the summary is partial
  (`complete: false`) and names only files changed among those it saw on both walks. `harness.changes` false turns
  it off; a shadow run changes nothing and keeps none.
* **Recording.** Recording updates the case memory, the skill's statistics and the harness arm's reward. It
  then emits a `counted` event that states what was added. A person's later feedback replaces those numbers
  instead of adding to them. Their verdict also has the last word in the case and in the run's episode
  (`Engine.remember_verdict`): a refused answer says that it was refused and why, and a corrected one stands there as
  it should have been, so the next similar task is shown the right answer. Where nothing is learned from the verdict
  (`learn: false`), the refused answer is marked and the right one is not told, unless the run was for one person (an AI
  employee's), who alone is shown it.
* **Crystallization.** A verified new graph becomes a provisional skill when it is a method. It must read its
  input (`{{task}}`, `{{inputs}}` or an input by name): a plan that wrote this task's particulars into its steps
  would give every later task the same answer. And it must have two or more steps, or be one model call whose
  instruction says more than the task (`Summarize these notes in one line: {{task}}`, not `{{task}}`). A graph
  for a task that an existing skill already covers (relevance ≥ 0.8) adds nothing (`skill.exists`). A graph that
  solved a task a skill had just failed becomes that skill's next version (`skill.refined`); it keeps the
  skill's name and description, and the failed version stays one rollback away.

## Acceptance checklists

`checklist.py` says what "done" means for one result, as a list of atomic items. Each item is **must** (the
result is useless without it) or **want** (it makes the result better), and each verdict is `yes`, `no` or
`unknown`.

* **Where items come from.** The caller (`run(..., checklist=[...])`: `"must: …"` / `"want: …"` lines, or
  objects with a rule check), the skill that ran (its acceptance criteria, carried from version to version and
  through SKILL.md), and, when asked (`harness.checklist = "auto"`, or before an improvement), a model that writes
  them. **Never from an eval case**: a check the agent can see and refine against stops measuring anything, so
  eval checks stay held out.
* **How items are judged.** Rule checks first, deterministic and free (`contains`, `not_contains`, `regex`,
  `equals`, `min_len`, `max_len`, `similar`, `json_field`), then one judge call per remaining item. An item that
  is only a length limit in characters ("at most 200 characters", "under 200 chars", "не длиннее 200
  символов") becomes a `max_len` or `min_len` rule, because a model counts characters by eye; a limit in words
  still goes to the judge: one criterion
  at a time agrees with people more often than one holistic grade (TICK, arXiv:2410.03608).
* **Unknown is never yes.** A must nobody could decide *blocks* the verdict (status `blocked`), and the run
  credits neither its skill nor its harness arm (`checklist.undecided`); a person's later verdict counts afresh.
* **The score** is the share of wants that pass when every must passes (1.0 when there are no wants), 0 when a
  must fails, and empty when a must is blocked. The headline reads `6 of 8 · musts 3/3 · wants 3/5 · failed: … ·
  coverage 88%`; coverage is the share of items that could be decided at all.
* **Every item must be able to fail.** A rule that an empty answer, a refusal and a stub all pass is dropped, and
  so is a model-written item that a judge passes on an empty answer. Guards ("does not mention …", "at most N
  characters") pass an empty answer by design and are kept; but a checklist whose every must is a guard gets one
  more must, "the result does what the task asks", so that no checklist can be passed by saying nothing.
* **Versions.** A checklist is identified by the hash of its items (`checklists`). A person's edit makes a new
  version, and every verdict (`run_checks`) names the version it was judged by.
* **Evidence.** A result built on typed records gets two more items, whatever else its checklist says: its
  evidence is fresh, and it agrees with the records (see [Typed records](#typed-records)).

When items fail, the agent refines the result once against exactly those items, and keeps the refinement only if
it is better and loses no must that passed (`checklist.refined`).

**Redo, auto and accept** (`Engine.improve` and `Engine.accept`; CLI `redo`, `auto`, `accept`, `checklist`; chat
`/redo`, `/auto`, `/accept`, `/check`; `POST /v1/runs/{id}/redo|auto|accept|checklist`):

* `redo` makes one more attempt at what failed, with a person's note. The checklist does not judge the note,
  so an attempt that ties the result is taken: the person asked for the change;
* `auto` makes attempts until the target is met (every must passes, and at least `harness.improve_target` of the
  wants), and stops on a plateau (`improve_patience` attempts without progress), at `improve_max_iter`, or when
  the budget ends. An attempt that loses a must that passed is discarded. With no checklist (given, stored, the
  skill's, or one a model writes), `auto` refuses: it would have no way to know when to stop;
* `accept` is the strongest verdict a person gives: counted, learned from, and journaled with the checklist
  verdict it was accepted under.

The best attempt becomes the run's result. Every attempt stays in the trace (`improve.start`, `improve.attempt`,
`improve.done`), and every request in the journal: `redo` as the person's decision, `auto` as the agent's.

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

**Search** (`data/search.py`) combines two channels:

* BM25 over stemmed words. Each node type is scored against its own statistics (its count, its words' rarity,
  its average length), so thousands of two-word entity names do not change how a passage is measured;
* cosine over embeddings.

With an embedding model, the two are fused by reciprocal rank (RRF, k = 60), which needs no score calibration.
The offline hashing embedder knows words, not meanings: it is a second, weaker BM25, and fused as an equal it
lost 4 to 9 points of recall@5 on the HippoRAG 2 question sets (`benchmarks/`). Offline, its hits follow BM25's,
adding only what BM25 missed, such as a run-together or misspelt word.

A vector hit counts only above `embeddings.min_similarity`. The default is 0.2 for the offline hashing
embedder, where unrelated texts stay below it, and no floor for real models. If the embedder changes, every
vector is re-embedded. Vectors are read into memory once per graph version, as 4-byte floats: the 81,000
vectors of a 12,000-passage graph take about 330 MB.

**Walking.** `DataGraph.ppr` computes Personalized PageRank by local forward push. Damping is 0.5, as in
HippoRAG, so mass stays two or three hops around the question's entities.

**Links by name** (`data/links.py`). Search finds passages that look like the question. The second passage of a
multi-hop question often does not: for "Who is the mother of the director of *Tours*?", the director's own page
need not mention the film. The walk reaches it, but ranks it low. Where documents are titled by what they describe
(a wiki, notes named by their subject, a record per customer), the title that one passage uses for another is the
strongest link available without a model. After the walk, the retrieval step:

1. finds the documents the question names by title: case-insensitive, at a capitalised word, and a trailing
   qualifier such as "(film)" may be left out. Their best passages are counted twice in the fusion;
2. only when the question names a document, reads the passages it starts from (the named ones and the best
   `memory.link_seeds`, 5) for the titles they use. It ranks those documents by where the naming passage stood and
   by how much of the question's rare wording the naming sentence shares: the sentence "directed by X" counts
   for a question about a director. This is the term activation of SAG2 (arXiv 2610.22588) without its decision
   model;
3. fuses the walk's order, the named passages and the linked ones by weighted reciprocal rank (1, 2, 1).

A passage found this way says so in its `via` (`title`, `link`). A question that names no document gets no links:
on NQ, whose questions mostly name nothing ("who has the oldest team in the nba"), the names in the top passages
led nowhere and cost 8 points of recall@5 on the questions used to choose the method. On the held-out questions of
the HippoRAG 2 sets, the links raised recall@5 by 8 to 26 points on the three multi-hop sets and by 24 on PopQA,
whose answer page the subject's page names, and moved NQ by +0.1 points, within chance. The numbers are in
[benchmarks/RESULTS.md](../../benchmarks/RESULTS.md). The links help only where titles are the names other
documents use; a folder of `notes-3.md` files gains nothing from them. `memory.links: false` turns them off.

**Agentic GraphRAG** (`data/rag.py`, `engine.ask`). A planner adds up to three queries to the question. Each
round:

1. Search for every query not asked yet.
2. Seed a PPR walk from the entities the hits mention, and collect the passages linked to the top-ranked
   entities (multi-hop).
3. A judge reads at most 12 items: those it said bear on the answer last round (`relevant`), then this round's
   hits, each query's best in turn and passages before entity descriptions, with at least half the places kept
   for items it has not read. It says whether they suffice, which of them bear on the answer, what is missing and
   the next queries.

The loop stops when the judge says the evidence suffices, after three rounds, or when a round brings nothing the
judge has not read: its last verdict then stands, and it is not asked again. The answer is written from what the
judge read last, the items it relied on first, so what a follow-up query found reaches the answer. A passage is
shown whole: up to `ingest.chunk_chars` + `ingest.overlap` characters (1,350 by default), the longest a chunk can
be. The answer cites passages as `[n]`; the grounding step then drops citations to evidence that does not exist
and counts how many fact sentences carry a citation. If nothing relevant is found, the answer says so in the
question's language; an answer whose first sentence says the memory holds nothing on the question, and cites
nothing, is reported as not found (`found: false`) in whatever words the model chose. The result includes the
evidence list, the queries, the rounds and the grounding ratio.

Offline, the planner is the question itself, the judge is term coverage, and the answer is extractive: the
best-matching sentences, each with its citation, from at most `max(k, 6)` items of evidence: document passages
first, ranked by their similarity to the question, and at most two entity descriptions in the places left, so a
densely described graph cannot push out the passage that holds the answer.

## Typed records

Documents say what someone wrote; a company's systems of record say what holds: an invoice's amount and status,
who heads a department, which contract a payment settles. `records/` keeps such facts typed and dated.

**The schema** (`records/schema.py`, `neuronium.er/1`) is pluggable: a workspace names its own file in
`records.schema`, or `demo` for the fictional one that ships with the package. It declares:

* entities with typed attributes (`string`, `text`, `number`, `integer`, `bool`, `date`, `enum`; `required`,
  `min`, `max`), a `key` attribute that names records (`invoice:INV-7`) and `fresh_days`, how long a record stays
  trustworthy without being confirmed again;
* relations with a cardinality (`1:1`, `1:N`, `N:1`, `N:M`, read from → to) and `required`;
* rules: `after` (one date is not earlier than another) and `total` (a sum over linked records does not exceed
  an attribute: payments never exceed the invoice).

Every structural fact becomes a **check** with a stable id (`required:INVOICE.amount`, `enum:INVOICE.status`,
`total:INVOICE.SETTLES` …).

**The store** (`records/store.py`) is bi-temporal. Every version of a record or a link has a **valid time**, when
it held in the world, and a **transaction time**, when the system knew it. Nothing is updated in place: a change
supersedes the versions it overlaps and records new ones, so both questions keep an answer: what held on 2 March
as we know it now, and what we believed about 2 March on 3 March (what a decision made that day could see).
`put`, `update`, `end`, `retract`, `confirm`, `link` and `unlink` write; `load` replays another system's history
with the dates it was learned. Values are checked against the schema before anything is written. For an `N:1`
relation, a new link ends the old one from its date.

**The projection.** Each record valid now is a node of the data graph (`rec:invoice:INV-7`) with its facts as
text, each link an edge, and a record whose name matches an entity found in documents is linked to it: GraphRAG
over documents reaches typed records, and the other way round.

**The audit and its alarms** (`records/alarms.py`). What can only be seen across records (a missing required
link, a broken cardinality, payments above the invoice) is the audit's. A check derived from a schema is a
hypothesis, not a fact: it fires on a payment split in two or a status written as a negation. So every firing is
an **alarm** a person settles, `confirmed` or `dismissed`, explicitly or through their verdict on the run the
alarm is about, and each check's precision gets a Wilson interval and a label: `trusted`, `noisy`, `unproven` or
`untested`.

**The records RAG** (`records/rag.py`, `Engine.records_ask`) answers as of a date, the one the question names or
today:

1. **seeds**: BM25 over each record's facts, the records the question names by key or name, and a share for every
   record of a type it names ("invoices" → INVOICE);
2. **walk**: personalized PageRank over the links that held on that date;
3. **answer**: a model answers from the numbered records only and cites each fact; offline, the answer is the
   records' own facts, each with its citation;
4. **the evidence gate**: the answer passes only if it is grounded (at least `records.min_grounded` of its fact
   sentences cite a record), every record it relies on is fresh (not changed since it was known, not past its
   freshness window), and it agrees with the records (no status or amount the cited records contradict). A failed
   gate is reported, never hidden.

A run built on records gets two checklist items as guards: *fresh evidence* (a must) and *agrees with the
records* (a must, or a want while the answer checks are measured as noisy, below `records.noisy_at`). The agent
reaches records through engine tools: `records_ask`, `records_find`, `records_get` and `records_history` read;
`records_put` and `records_link` write, and so ask for approval.

## The skill graph

A **skill** is a named, versioned graph of operations (`skills` table). Plans, skills and realized runs all
use one IR (`skills/ir.py`).

### Operations

| Kind | Field | Does |
|---|---|---|
| `llm` | `prompt`, `strategy`, `form` | one reasoning step, run as its own [reasoning graph](#the-reasoning-graph) |
| `tool` | `tool`, `args` | one tool call through the permission policy: built-in, MCP, HTTP API or engine memory |
| `code` | `code`, `args` | one deterministic operation: `template`, `json.parse`, `json.get`, `json.dump`, `text.split`, `text.join`, `text.regex`, `text.replace`, `text.truncate`, `list.filter`, `list.unique`, `list.sort`, `list.take`, `list.flatten`, `list.count`, `math.eval`, `data.csv`, `data.table`; in a graph laid out by hand also the operations on rows (`start`, `rows.*`, `file.*`, `html.pick`, `convert`, `script`, `wait`, `fail`), which no planner is offered ([Rows](#rows)) |
| `skill` | `skill`, `inputs` | calls another skill as a sub-graph in a child run |
| `skill` (a group) | `graph`, `again` | steps inside the step, run in a child run on the rows it takes ([Rows](#rows)) |
| `agent` | `task`, plus `context`, `tools`, `role`, `check`, `mode`, `turns` | a [sub-agent](#recursion) that plans and runs its own graph; in a graph laid out by hand, one that works in the tool loop ([Rows](#rows)) |
| `human` | `prompt` | asks a person (the CLI's prompt, the API's approval queue, the chat) and waits up to `harness.ask_wait`; no answer fails the step ([Asking the person](#asking-the-person)) |

Every op may also carry:

* `when`: a condition; the op is skipped when it is false;
* `foreach`: map the op over a list, in parallel; the output is a list. `batch`: so many items at a time; `at_once`: so many
  side by side; `on_error`: `stop` (the first that fails fails the op) or `pass` (its row goes on with the reason);
* `until` with `max_iter`: repeat until the condition holds; `prev` and `iter` are available;
* `retries`, with a `pause` in seconds that doubles each time;
* `gives`: what of its result the ops after it read: `rows`, or the name of a field to put it in;
* `once` (it takes the first row that came), `never_empty` (one empty row where it has none to give), `off` (switched off:
  what came goes on as it is);
* `form`: the form of the answer an `llm` or an `agent` op is asked for, a JSON Schema or an example (`skills/form.py`):
  the answer is read, mended and checked by code, sent back once with what is wrong (`output.reformed`), and is a record;
* `system`, `talk`, `pictures` (an `llm` or an `agent` op laid out by hand): what it is told whatever it works on, the
  conversation it goes on with, the files whose pictures it is shown ([Rows](#rows));
* `name`.

### Edges

| Edge | In a plan file | Meaning |
|---|---|---|
| `data` | `after: [ids]`, or implied by `{{id}}` in a template | the target waits for the source and may read its output |
| `data` with a label | `after: "check.yes"` | the target takes one part of what the source gave, an exit; it does not run when that part is empty |
| `read` | implied by a formula that names the source, in a step that has other lines | the target only waits: no rows come to it by this edge |
| `cond` | `route: {from: id, label: x}` | the target runs only if the source's route label equals `x` |
| `error` | `on_error: [ids]` | the target runs only if the source failed; it reads `{{error}}` |
| `fallback` | `fallback_for: [ids]` | if the source fails, the target runs and its output stands in for the source's |

### Rows

`skills/flow.py`, `skills/rows.py`, `script/`. What passes between ops can be read as rows, so that a process is laid out by
hand as people do in automation tools ([BY-HAND.md](BY-HAND.md) is the whole of it for a person):

* the **rows of a value** are the parts of a list, one record, what a text that is JSON says, one row for any other text and
  none for nothing. What *came* to an op is the rows of the sources of its `data`, `cond` and `error` edges, in their order;
  `"foreach": "$input"` and `"when": "$input"` take them;
* **where a row is from** is kept beside it (`Place`: the op, the exit, the number), so `$('orders').item` is the row of an
  earlier op that this one came from, through splits, joins and programs; it is saved with the op's state (`op_states.about`)
  and holds after a stop. Where nothing says it, the formula fails and does not guess;
* **a formula** (`{{= … }}` in a text, `= …` as a condition) and **a program** (the op `script`) are in the everyday part of
  JavaScript, read and run by an interpreter of our own (`script/`: `parse`, `run`, `library`, `dates`, `patterns`, `world`).
  They reach what they are given and nothing else, with limits on steps, time, one value's size and all a run may fill. A
  program, and a pattern that may search for ever, run in a child process that is killed when its time is over (`apart`);
* **a step that asks a model** (`agent/by_hand.py`) is told what its person wrote (`system`, then `prompt` or `task`) and
  what a step of a process is (`prompts.step_system`), with the product's own instructions and the date: no lessons, no
  similar cases, nothing of the memory, no word on what else the engine can do; its sub-runs leave no case. The graph itself
  bears the mark (`SkillGraph.by_hand`: set by `lay_out`, by a flow file, by a skill whose source is `hand`; never by a
  planner), so an evaluation, a probe or a learner's edit runs such a step as the process does. An `agent` works in the tool
  loop in a run one level deeper, granted exactly the tools it names (`_exact`), with no check and no refinement unless it
  has a `check`; `mode: "plan"` has it plan first;
* **a step an agent uses as a tool** (`Op.held`, `by_hand.Own`) stands in the agent's `tools` beside names. Its schema is what
  its formulas and programs ask of the model (`$fromAI`, `script.asked`). One of the kind `tool` is a name for a call with the
  rest filled in: subscriptions, the check before actions, the policy, the person and the events see the tool behind it; its
  result is written in the transcript under the model's own call. A group or an agent is a sub-run, which goes on after a
  stop. `SkillGraph.every` goes over the steps inside steps, for whatever asks what a graph does;
* **a conversation** (`Op.talk`) is kept with the process by a key (`process_talks`, `skills/remembered.py`), read before the
  question and written after the answer, once for each call however often the run was stopped;
* **a group** (`Op.graph`; `Agent.group`) is how several steps are repeated, since a graph has no way back: once for
  each part of a list (`foreach`, `batch`), or round and round for the rows that leave its last step by the exit `again`,
  `max_iter` times at most. Each time is a child run. It is given its rows, and of the steps around that its own steps
  name, the row that each of its rows came from (all of them only where a formula asks for them); it gives the rows of its
  last step, by the exits that one has, each with the number of the row it began with (`Rows.of`), so that `$('x').item`
  goes through its walls both ways. After a stop the parts that had ended stand, and so does what had left it in the times
  round before;
* **a file** is a field of a row that holds a card (`{"$file": path, "name", "type", "size"}`, `attached.py`): the bytes lie
  in `.neuronium/files/<root run>/` until the run is forgotten or nothing came there for `files.keep_days`. A card opens a
  file of these folders only, and an employee's run its own only. `skills/papers.py` reads files into rows and makes them
  (`file.read`, `file.make`), takes pages apart (`html.pick`) and turns texts from one form into another (`convert`), over
  `markup.py`; the tools `fs_open` and `fs_save` take files of the project and put them back;
* **a request to a service** is the tool `http_request` (`tools/http.py`), signed by a **connection** (`connections.py`):
  the names of the hosts a secret may go to, and what to add to a request, the secret itself from the environment. Its risk
  is by its method (`Tool.risk_for`). Declared APIs (`apis`) go the same way;
* **a service by its name** is an app (`apps/`, [APPS.md](APPS.md)): a file of JSON with its hosts, the ways to sign in and its
  actions; one runner (`Api`) makes the request of an action's fields, goes on page after page and tells what the service
  answered without the secret. `sign.py` keeps a pass until it ends and asks for the next one (a browser's sign-in, an
  account of a service). What no description can say (a letter with files, rows by the names of a table's columns, SQL) is a
  function named in `does`. Each action is a tool (`app__slack__send`). `connect.py` makes the connection by questions;
* **a connection made beside a running server** is seen at the next call: `Workspace.reread` takes in the connections and the
  secrets when their files changed, and nothing else of the settings;
* tools that stand only in what a person lays out (`meta["by_hand"]`: these, what apps do, and `listen`, which writes down a recording)
  are offered to no model, and count for nothing in what one is shown, unless a step or a grant names them. What such a step
  gives its tool is checked when the process is laid out (`processes._misfits`);
* **a row that failed** goes by the edge `error` with its reason, or on with it (`on_error: pass`), or fails the op. An op that
  works on its rows one by one lets one of them go too (`rows.each`, `Flow.lets`); one that takes them all at once, and is to
  go on, gives one row with the reason;
* **a call that acts and got no answer** (`tools.base.Unsure`: a time limit, a line that broke, a gateway that gave up) is not
  made again by `retries`. The person is asked whether it was done, as after a stop
  ([Going on after a crash](#going-on-after-a-crash)); with nobody there it goes the way laid out for errors, and else the run
  ends `Unsettled`. One that was done and whose answer cannot be read (`Done`) fails with no second call;
* an op on rows costs no model call and does not count towards `max_total_ops`. A skill whose steps a person laid out
  (`Skill.by_hand`) is not judged by a model unless it has a checklist (`verify.skipped`).

### Workflows of n8n

`n8n/`: `bring(data)` makes the plan of a graph of a workflow that n8n exports, with a report on every node ([N8N.md](N8N.md)).
`canvas` reads the file and folds what goes round into groups (a graph has no way back); `lay` goes over the nodes in their
order and joins the steps by the lines; `nodes`, `request` and `minds` say what each kind of node becomes (`@maker`); `texts`
turns its expressions, conditions and types into ours. A node with no maker, or with settings that cannot be read, becomes a
step that fails with its name (`CannotBe`). `Processes.read` and `lay_out` take such a file wherever they take a plan, so the
command line and HTTP do too; its skill has the source `hand:n8n`. Nothing of n8n's code is in it.

### Templates and plan files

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
* **A plan made in parts.** One planner answer holds at most `max_ops` steps. A task that needs more is planned
  in parts: the planner sets `"more": true` and says in `"remaining"` what is left. When nothing is left to run
  and the part reached its output, the runtime asks the agent for the next part (`plan.extend`). The planner then
  sees the task, its context, one line per finished step with its result (in a third of `context_tokens`
  characters: short results whole, long ones sharing what is left, at least 80 each), and what it said was left,
  and its new steps (ids from the next `sN` on) may read any earlier step whole (`{{s3}}`) or wait for it
  (`after`). The part joins the graph (`plan.extended`); a taken id is renamed `w<part>_<id>`. The parts are
  capped by `harness.max_windows` (10), and the shared budget (`max_total_ops`, `max_llm_calls`, `max_seconds`)
  caps the whole run as before: long work needs a larger budget. A run that stops while its plan is still open
  (no next part could be planned, a part failed, the cap was reached) **fails** with "the plan was not
  finished … still to do: …" (`plan.unfinished`): the first part of a long task is never reported as its answer.
  A re-plan may itself plan only the next part.
* **What the person adds while it runs** (`Engine.steer`; a chat message written while the task works,
  [docs/TELEGRAM-UX.md](TELEGRAM-UX.md), section 6). It joins a stream the run tree shares (`Budget.said`,
  `person.said`); each part reads it at its next boundary, never cutting off a call in flight. A tool loop reads it
  before its next request: one message with what was added and, for the top run, the whole task as it now stands
  (InterventionBench: an added requirement is the change agents lose most often); a final answer given as it came
  is not the end. The loop's graph gets a `human` node there. A plan is repaired at the boundary between its steps,
  not planned again (plan repair over replanning; roll back to the earliest conflict): the steps done keep their
  results, the steps not started are dropped, and the planner (purpose `plan.revise`) plans the rest with the
  addition, reading the finished steps' results; the new steps' taken ids get `r<n>_`; the graph's `edits` record
  who said what after which steps, what was dropped and what was added (`plan.revised`, `plan.revise_failed`). A
  plan made after something was added is made for the task with it. The one-call fast path cannot read it: an
  addition made while it answered sends the task to a plan or the loop (`fast.escalated`, `person_added`). The
  answer is checked, the run recorded and a skill made for the task with every addition some part read
  (`task.amended`); one that came after the last reading is the caller's to run as a task of its own
  (`Engine.heard` says which were read). `Engine.unsay` takes one back: withdrawn when nothing read it yet, else
  the run is told to set it aside.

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
* **Links** form the skill graph proper: `uses` (one skill calls another), `requires` (declared: one skill needs
  what another produces), `derived_from` and `refines`; co-use (two skills that ran in the same run tree) is read
  from the trace. `neuronium skills map` (or `skills graph`) draws them.
* **Trust.** Each version's record gets a trust label from its successes and runs: `untested`, `unproven`,
  `proven` (the Wilson lower bound clears the target) or `failing`. With `learn.promote_by = "bound"`, a
  provisional skill is confirmed when its record is proven, not after a count of successes.
* **SKILL.md.** `skills export` writes a `SKILL.md`: front matter (name, description, version, status), the
  skill's documentation, and its graph as JSON. `skills import` reads it back. A skill can travel between workspaces and be read by people.

### Finding skills: agentic GraphRAG over the skill graph

`skills/rag.py` finds the methods that fit a task, with what they need and what goes with them.

* **Inputs and outputs.** A skill declares what it takes and gives (`io`: input names → types, an output type)
  and the skills it `requires`, in its meta or its SKILL.md. A plan that calls a skill without an input the skill
  needs goes back to the planner before it runs (the composition check).
* **Seeds.** Three rankers: BM25 over a skill's name, description, documentation, the tasks it solved and its
  acceptance criteria; how well a task the skill has already solved fits this one, matched by instruction as the
  selector matches them (a skill that has solved nothing gets no vote here: its own words are BM25's); dense
  similarity when an embedding model is configured. They are fused by reciprocal rank (RRF, k = 60, or half the
  library when that is smaller), so no ranker's scale dominates. The BM25 counts are kept between searches and
  rebuilt only when a skill's text changes.
* **Expansion.** Personalized PageRank from the seeds over `uses`, `requires` and co-use: what a method needs and
  what usually goes with it surfaces even when its words do not match the task.
* **The bundle.** The planner sees the best skills that fit `harness.skill_tokens`, each with its inputs, its
  output and the skills it needs; a skill brings the skills it requires along. A small library is shown whole.
* **Inputs.** A skill takes what it declares and every name its graph reads that no step produces (`{{notes}}` in
  a flow file). It is selected for a task only when the task gives those inputs (otherwise `skill.skipped`, and
  the agent plans); run by name or as a step without them, it fails before any model is asked.
* **Calibration.** `skills calibrate` reads the history of selections and recommends the lowest relevance
  threshold at which selected skills succeed at least as often as a target, by the Wilson lower bound, so three
  lucky runs do not lower it. `harness.skill_threshold = "auto"` uses it.
* **The agent's own tools.** `skill_search` and `skill_inspect` read the graph; `skill_propose` adds a skill from
  a plan that worked: validated, deduplicated, read-only tools only, journaled, and provisional until it proves
  itself.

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

Every strategy but `direct` has the model write out how it reasons. Some providers decline such a request (Anthropic
says `reasoning_extraction`). Then the step is asked for its answer alone, and so is every later step on that model
while the process runs (`thought.declined`). A model that thinks by itself does not need these prompts: give it
`"harness": {"strategy": "direct"}` in its entry of `models`.

## Recursion

An `agent` op is a sub-agent, and so is the `delegate` tool in loop mode. It gets:

* its own child run (`parent_id`, `root_id`, `depth + 1`);
* a `task`. A task that merely restates the parent's (the same words in the same order, at most about one in
  ten changed) is reasoned inline instead (`agent.inline`), which prevents endless re-delegation. A narrower
  task is delegated, even when it shares every stem: "the founding year of X" under "the founder and the
  founding year of X";
* `context`: curated text from the parent, shown under its own header;
* `tools`: a grant that narrows the tool list. A child keeps its parent's grant, if the parent has one, and an
  op's own list can only narrow it;
* `role`: the model role to use;
* `check`: a postcondition the child's result must satisfy. A failed check fails the op, so the parent can
  repair it;
* `mode`: `plan` or `loop`;
* `read_only` (the `delegate` tool, NG-1208): the child is granted its parent's tools whose risk is `read`, and
  nothing else: no delegation, no skill. It can change nothing, so several of them in one turn work at the same
  time, as other calls that read do. `child.start` says so.

In the tool loop a sub-agent is told that the agent above it reads its answer, not the person, and what a report
holds: each fact with where it is from, what was looked for and not found, what is uncertain, and no account of its
steps (NG-1214). The calls of one turn run in order; neighbours that only read run at the same time, and one that
may act runs alone after those before it (NG-1213).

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
* The calls of a turn run in parallel when none of them can change anything: tools that read, and sub-agents that
  may only read (`delegate` with `read_only`).
* Matching skills are offered as tools, and `delegate` spawns a sub-agent.
* Before asking the person for a fact, the model is told to look for it in what it can read: the context, what
  earlier steps returned, and tools that only read. It asks only for what is not there, or for a choice or a
  confirmation that is the person's to give.
* The prompt keeps what does not change first: the system prompt is the same for every task at a depth, the
  task and its context are the first user turn, and the tools come in name order, the skills matched for the task
  after them.
* **The project's instructions** (NG-407) end the system prompt: the files `harness.instructions` names
  (`AGENTS.md` and `NEURONIUM.md`; `[]`: none) in each folder from the repository's root (the nearest folder at or
  above the project with a `.git`; the project's own folder when there is none) down to the project's folder, the
  root's first, read once a run. They are the same for every task of a project, so they stay in the cached prefix.
  The prompt says the later file, nearer the working folder, wins where two differ, and the person's request wins
  over both. `harness.instructions_chars` (32,000) bounds them: the files nearest the project are kept whole first,
  a file that does not fit keeps its head, cut at a line, and one with no room left is named. Paths are shown
  relative to the repository's root. `context.instructions` names the files. Plan mode does not read them yet.
* **The environment** (NG-408) leads the first user turn, after the context and before the task: today's date with
  the day of the week and the time zone of this computer's clock, the working folder, the system, and the
  permission mode with what it means (a chat passes its own mode, which answers when the engine would ask). Not in
  the system prompt, so that stays the same from one day to the next. `harness.environment` false leaves them out;
  the τ²-bench driver does, since its policy names the date the domain lives on. A run that is offered no tools gets
  neither these lines nor the instructions for using tools: its system prompt is a tenth as long. A run that goes on for an hour is
  told the date and the time in a message at the end of its transcript, at most once an hour (`context.time`); an
  earlier message is never changed for it, so the cached prefix stays the same.
* **The prefix stays the same.** Within a run the tools and the first two messages (the system prompt, the task)
  are sent the same, byte for byte, on every call: what changes during a run (a reminder, a stop, a summary) goes in
  new messages at the end. Every `llm.call` carries `prefix_hash`, a short hash of that prefix, beside
  `cache_ratio` in `llm.result`, so a prefix that changes shows in the trace.
* **What a tool returned stays whole while there is room** (NG-1212). Up to 0.6 of the transcript's limit, and at
  most 60,000 tokens, nothing is shortened: what was read first is there to answer from. Past that, old tool outputs
  (all but the last six) are elided by rule, four at a time, or at once when the transcript is over its limit: each
  rewrite of earlier text costs the provider's prompt cache from that point on. One keeps its head and tail, a
  sixth of the limit in characters, between 600 and 5,000.
  Only if the transcript is still over the limit is the middle summarized (`loop.compacted`: `how`,
  `tokens_before`, `tokens_after`, `limit`, `limit_from`):
  * **The limit** is `harness.context_tokens` when set; else, with `context_window` (tokens) in the loop's model or
    role section, `min(0.8·W, W − max_tokens − min(65536, 0.1·W))`, never under a quarter of the window (128k and
    8,192 give 102,400; 32k and 4,096 give 24,704); else 24,000. Set `context_window` for a model you serve: a
    16k llama.cpp server and the old fixed 24,000 meant the server refused the request before the loop compacted.
  * **The size** is the provider's own count of the last prompt (`usage`) plus an estimate of what came after it;
    with no usage, one under half of the estimate (a server that counts only what its cache did not hold), or after
    the transcript was changed, the estimate of the whole (4 characters a token).
  * **The summary** is asked of the loop's own model with the transcript up to the cut, the same tools, and a
    request to summarize (`how: cache`): the provider's prompt cache serves all of it, so it costs little and sees
    every detail. An answer with no text, or a refusal as too long, falls back to a summary of a short transcript
    sent on its own (`how: transcript`). The task and about a fifth of the limit of recent turns stay word for word.
  * **Pictures** (NG-905) count about a token per 750 pixels, at most 1,600 each. Those of old turns go with the old
    outputs, each for a line that names it (`[picture …: you saw it in an earlier turn …]`); a summary is asked to
    describe the pictures it takes out, and the model sees them while it writes it.
  * **Over the window anyway:** a request the provider refuses as longer than its window (an HTTP 400, 413 or 422
    that says so, `ContextOverflow`) is compacted hard once, every tool output shortened and the middle summarized
    from a short transcript, and asked again (`loop.overflow`). Refused again, the run stops with
    `context_overflow` and what to set.
* **A long output is not lost.** Output a tool cuts (`shell`, `python` and `http_get` at 20,000 characters; any
  other tool past 50,000) is written whole to `.neuronium/spill/<run>/<n>-<tool>.txt`, and the model reads its head,
  its tail and the path, to read a part with `fs_read` (`offset`) or search it with `fs_grep`. A run's files go
  when the run at its root ends.
* **Neuronium's own folder is out of the tools' reach.** The file tools (and a coding agent's `folder`) refuse a
  path in `.neuronium` (the settings, the keys in `secrets.env`, the records), but for the spilled outputs. `shell`
  and `python` can still read it until the sandbox (DeepSeek backlog NG-201…205) is in.
* A call made with the same arguments three turns running, with no other call between, is flagged as stuck
  (`loop.stuck`), and the model is told so. On the third such turn the loop stops. Reading a file again after
  changing it is not a repeat, and identical calls in one batch count once.
* The loop has no turn cap of its own. It runs until the model answers or the run's budget is nearly spent: three
  model calls are kept for the answer and its check, a tenth of the time (at least 30 seconds) for the answer. A
  tool call the budget has no room for is refused in words. The loop then asks for the best answer from what it
  has and what is unfinished (`loop.turn_limit` with the reason; the result's `notes` say it).
  `harness.max_turns` caps it when set.
* **The steps it works by** (NG-704, `agent/steps.py`). A plan shows what is ahead of it; the loop decides one turn
  at a time, so only what it had done could be seen, and in a long task its model lost parts of it. With the `steps`
  call the model keeps a list, the whole of it in each call: `steps: [{what, state}]`, `state` one of `next`, `now`,
  `done`, `dropped`, and `why` when steps were added or dropped. It is the model's own plan of the work, not the
  checklist its answer is judged by, and nothing runs from it.
  * **It is no step of the run:** the call is answered in the loop, charges no operation, asks no permission, is not in
    the realized graph, and a turn that only sends the list again and again counts as stuck. Sent in the same turn as
    the calls of the step it begins, which its description asks for, it costs no request.
  * **Code keeps it whole.** The form is read as it was meant (JSON written as text, steps as plain lines, other names
    for the keys and the states), so a small model is not sent back for it. A step that was done stays done when a
    later call leaves it out; one that was not is dropped by that; the first step that waits is the one worked on when
    the model names none; two worked on at once are refused in words. The answer ends the step it was given in, and a
    run that ends with steps left marks them neither done nor failed: they were not marked.
  * **It is given back:** a summary of the history ends with the list as it stands (the calls that held it are gone), a
    run that stopped goes on with it, and words that may change the work, a person's or the check's, are followed by a
    line that the list may change.
  * **It is seen** (`loop.steps`: `steps`, `n` of `of`, `add`, `drop`, `why`): in the live graph every step is a node,
    what is done for it stands in it, those ahead are there before they begin, and a changed list is a rebuild with its
    reason; a messenger's status says "Step 3 of 7"; the terminal names the step; `GET /v1/runs/{id}` has the list.
  * **It is offered where it can help** (`steps.offered`): from the first request when the task's words show several
    parts (a list of three lines, three sentences, or more than 160 characters), else from the run's third turn, when
    the work has turned out long; a caller that grants it by name has it at once. Offered always, a small local model
    sent a list alone, in a turn of its own, for 3 of 12 short tasks, one model call more each; by this rule for none
    of the 12 (each task once, its first request only).
  * `harness.steps` false leaves it out. A caller's exact grant must name `steps`, and a tool of the workspace called
    so is that tool.
* **A turn cut at the output limit in the middle of a call** makes none of its calls (`loop.cut`, NG-1211): half a
  file is not written, and the same request, which would be cut again, is not repeated. The model is told the limit
  and to send less at once; after three such turns in a row the loop stops with the reason `cut` and asks for the
  answer. A caller's model says it with `"cut": true` (`CallCut`).
* The tools offered are the whole registry when it has at most `harness.tool_show_all` tools (24), else the
  `harness.tool_top_k` best matches for the task.
* **A grant of tools is exact.** A caller's grant (`harness={"_tools": [...]}`) or a sub-agent's (an `agent` op's
  `tools`) offers exactly those tools, plus the memory tools. `delegate` is offered only when the grant names it,
  and no learned skill is offered. A call naming any other tool is refused in words the model reads
  (`tool.denied`, `reason: not granted`). A plan is validated against the grant, and a step outside it fails when
  it runs. Sub-agents and skill runs keep the grant.
* The context given with the task may fill two thirds of `harness.context_tokens` (24,000 when not set); a longer
  one keeps its start and its most recent end, and loses its middle (`context.clipped`).

The loop's trajectory is saved as a realized graph, so verification, learning and crystallization treat both
modes the same way.

### Asking the person

The loop's model can ask the person a question with `ask_person(question, options?, wait_seconds?)` (NG-803,
`agent/questions.py`); a plan's `human` step asks the same way. The question goes through the engine's approver
(`kind: "question"`, with a `question_id`), and how long the run waits depends on the approver:

* **One that can take a question back** has a `withdraw(question_id)` method: the serving API's approval queue and
  the Telegram channel. It is asked on a thread of its own, and the run waits up to the call's `wait_seconds`, else
  `harness.ask_wait` (120), never into the last 30 seconds of its time. An answer in that time is the call's result
  (`The person answered: …`). With none, the model reads that there is no answer yet, to go on with the most
  reasonable assumption and to name it (`question.waiting`). An answer that comes later, while the question is
  still open on the approver's side (`approval_timeout`, 300), is added before the loop's next request as the
  person's message, once (`question.answered` with `late: true`, then `question.delivered`). If the model has just
  answered on its assumption, the loop takes one more turn with it. When the loop ends, however it ends, the
  questions still open are withdrawn (`question.withdrawn`): the API marks them `withdrawn`, and the chat's next
  message is a new task again, not an answer to a question nobody reads. A cancelled run stops waiting at once.
* **One that cannot** (the terminal's prompt, a plain function) is asked and waited for, as before.
* **A shadow run** (and an injection probe) asks nobody: the model reads that no person was asked
  (`human.dry_run`).

`ask_person` is offered to the top loop of a run only: a sub-agent says what it needs in its result. It is offered
only when there is someone to ask (an approver, and not the terminal's prompt with no terminal, whose
`answers_questions` is false), unless `harness.ask_person` is false, and under a grant of tools only when the grant
names it. The realized graph records the question as a `human` step, so a skill made from the run asks its person
too. A chat has one open question at a time: a new question takes the place of the last.

A plan's later steps may use a `human` step's answer as data (a tool's argument, a code step's input), so a plan
does not go on with an assumption: with no answer within the wait, the step fails, the question is withdrawn, and
the plan's repair decides whether to go on without it.

### Going on after a crash

Whatever a run works by, what it has come to is written as it goes, so that the run can go on after its process died:
under its own id, from where it was, with what was done left done. Three things are kept, and `Engine.kept_by` says
which of them a run has.

**A run of the tool loop keeps its conversation** (NG-501…504, `transcript.py`):

* **The transcript** (`transcript`): the loop's conversation, a row per message, nothing cut. It is written before
  every request to the loop's model, in one transaction that is on the disk before the request leaves (a barrier,
  `PRAGMA synchronous=FULL` for it), so the rows are the messages the request sends: what the model saw is what is
  written. A message the loop shortens later (elision, a compaction's summary) is rewritten, so the rows stay the
  conversation the next request sends. What a sensitive tool returned (what a screen shows) is kept as every other
  record keeps it, its status line only: a continued run reads the screen again. Three things go with a request
  and are not part of the conversation: a subscription's reminder for that request (its text is in
  `hook.reminded`), the request that continues an answer cut off at the output limit, and the one that writes a
  compaction's summary.
* **The calls that act** (`tool_calls`): the model's message with its calls is written before any of them runs.
  Before a call whose risk is not `read` (a sub-agent and a skill count as `exec`), the loop writes that it started,
  on the disk; after it returns, or is refused, what the model was told. A call that only reads is not written: after a
  crash it is made again.

**A run of a graph keeps what each operation came to** (NG-1501, `progress.py`): a plan, a skill, a process, a flow
file, and the same inside their steps:

* **The graph's shape** (`graphs`), when it starts and each time it is rebuilt, with what the runtime counts: the parts
  planned, the repairs left, what the run is about (a plan, a skill at its version, a given graph) and its inputs.
* **The state of every operation** (`op_states`): written whenever it changes, in one transaction with the shape it
  belongs to. What an operation made is written whole, not as the trace shortens it, by the thread it ran in and before
  anything reads it. A step over a list has a row for each item that ended; a step that is repeated until it is right,
  how many times it was and what the last time made.
* **A call that acts** (its risk is not `read`, `network` or `internal`) is written as under way, on the disk, before the
  tool runs. What a sensitive tool returned is kept as its status line, as everywhere.

**A run that had begun neither** keeps the request itself: its mode, its inputs, its context. It begins again.

**Who runs it** (`runs.owner`, `runs.lease_until`): a root run names its process (`host:pid`) and the time by which its
budget ends, with two minutes' margin. When `neuronium serve` starts (and before `neuronium resume`), a run still
`running` whose owner is gone is marked `interrupted` with its sub-runs (`run.interrupted`), and its pending approvals
are withdrawn. On this machine the process decides: gone, the run is interrupted; alive, it is not, even past its lease
(a long call can outlast the budget), until a day past it, when that process id is taken to be another program's. A run
on another machine is judged by its lease, and so is every run on Windows (signal 0 would end the process it asks
about). A run from before this version (no owner) is left as it is.

`neuronium resume [run]`, `POST /v1/runs/{id}/resume` and a chat's ▶️ *Continue* go on with such a run, or with one that
failed or was cancelled (`Engine.resume`; `run.resumed` says from what: `was`, `kept`). The settings are those it ran
with: the public ones from the run's row, and the private ones a continuation needs (what "done" means, a caller's grant
of tools, the context and records given with the task, a chat's permission mode, the sites it may read), which the run
keeps with it (`runs.carried`). Its result is checked and recorded as any run's is.

* **The tool loop.** The conversation is read back, and every call of the last turn without a result gets one, each in
  its place (`loop.resumed` counts them): the result written when it finished (`restored`); a sub-agent or a skill that
  was at work, gone on with as the run it was (`sub_runs`); a call that only reads, made again (`again`); for a call
  that acts and started but did not finish, what a person says of it, as below (`confirmed`, or `again` when it was not
  done); `TOOL_NOT_STARTED` for one never begun (`not_started`). A command, a file or an outside agent cut short is
  nobody's question, since the model can look at what it changed: it reads `TOOL_OUTCOME_UNKNOWN` (`unknown`) and is told
  to check first, and so it does where nobody answers. Every `tool_call` then has its answer. The loop is told the time
  on its first turn. It has read nothing yet, so a change of a file needs a new read.
* **A graph** (`graph.resumed`: how many operations it has, how many were done, which were under way, the state of
  each). What was done stays done and is read by the steps after it. What was under way ends first, before a failed step
  is repaired and before a person's words are read. A call that only reads is made again. A list goes on from the items
  it had not done. A step repeated until it is right goes on with the time it was at. A sub-agent, a skill, a process in
  a step goes on as the run it was: no second one is opened beside it.
* **An action that never answered** may have been done. Nothing says whether it was, so it is neither made again nor
  called done: the person is asked ("mail_send was under way … Was it done?": *Yes, it was done* · *No, do it now* ·
  *Stop here*; `op.unfinished` says what became of it). In a graph with nobody to ask, the run stops there and the action
  stands as it was, to be asked about the next time.
* **What it may still spend.** A run whose process died has what was left of its budget, by its rows and its trace, and
  never less than a quarter of it, so that it can come to an end; the time it stood is not counted. A run that failed or
  was cancelled, and that a person goes on with, has a new budget, and its failed steps have repairs of their own.

Refused, in words (`ResumeRefused`, 409): a sub-run (go on with its root), a run still running, one that finished `ok`,
and one that kept nothing: a shadow run, one with `harness.transcript` off, one that stopped under a version that did
not keep it.

What going on does not do. A result longer than the model may read at once stands in a file (`spill/`) that goes when
its run ends: a run that failed and is gone on with has its beginning and its end only. Words a person added over HTTP
that the run had not read when its process died are lost (the bot keeps its own). A process's shadow version is not run
for a continuation.

With `resume.auto` on, the server continues by itself the runs it finds interrupted when it starts. A continuation
that finished a whole turn, or an operation of its graph, sets `runs.settled`. One that stopped again before that is not
continued by itself a second time (`run.resume_skipped`): a run that kills its process at the same step every time is
continued once, not forever. A run is continued by itself at most `resume.max_auto` times (3).

### A run with its caller's tools and model

A product that embeds the engine keeps its data, its keys and its people's approvals, and lends the engine what a run
needs (NG-1201…1206, `caller.py`; the API is in [API.md](API.md#your-tools-and-your-model)):

* **Tools.** A run's context answers `Ctx.tools`: the workspace's registry, or, where the caller brought its own, those
  over it (`RunTools`), one view for the whole run tree. The policy, the folder and every rule of a call stay the
  workspace's, with one difference: what the policy would ask a person about is allowed, because the caller asks its
  own people before it answers. The tools exist for that run alone, so runs side by side never see each other's.
* **`toolset: "caller"`** grants exactly the caller's tools (and `delegate`, while `max_depth` allows it) and leaves
  out what the engine has of its own: `harness.environment`, `instructions`, `changes` and `use_memory` are off, the
  memory's and the records' tools and every skill are switched off.
* **The model.** `{"by": "caller"}` registers a `CallerModel` in the router under the run's id while it runs; the run's
  `_model` names it, so every purpose, role and sub-agent reaches it the way a chat's chosen model is reached.
  It carries its own limits and none of the config's role parameters.
* **The exchange.** A call waits in the run's `Exchange`; its event names it (`tool.request`, `model.request`) and the
  caller reads it whole by its address, so the trace holds no second copy of a conversation. One lock decides each
  call: answered, timed out, or stopped with the run. The time a person was waited for (`waited`) is given back to the
  run's time budget (`Budget.give_back`).
* **Instructions.** The caller's text is the last part of the loop's system message, comes before the context for the
  planner, the responder and the check, and is inherited by sub-agents.
* **Continuing.** A run keeps that it worked with its caller's tools or model (`_caller`): `resume` needs them again,
  and `resume.auto` leaves it to its caller.
* **Forgetting.** `Engine.forget` deletes a run that is over with everything kept of its tree. A skill or a lesson
  learned from it stays: it holds the method, not the run.

### Subscriptions to the agent's events

A workspace puts code between the model and the tools with subscriptions (NG-101, `agent/hooks.py`): the
config's `loop_hooks`, `[{"name", "use": "module:attr", "options", "required"}]` (a class or factory is called with
the options, and with `root` when it takes one), then what code adds with `engine.loop_hooks.add(obj, name=…,
required=…)`. A subscription is any object with some of five methods:

| Point | Called | It may |
|---|---|---|
| `before_request(messages, tools, ctx)` | before each request of the tool loop | return a reminder, sent after the transcript with this request only and not part of it (its text is in the `hook.reminded` event); it gets a copy of the transcript, so the cached prefix stays the same |
| `before_tool(call, ctx)` | before every call of the loop (tools, skills, `delegate`) and every `tool` step of a plan (`call.mode`) | `allow` (or None), `deny(reason)`: the model reads that the subscription refused the call and why (`hook.denied`), a plan's step fails; `ask(reason)`: a person's yes is asked for even where the permissions allow it (`hook.asked`); `rewrite(args)`: the call, and the later subscriptions, get these arguments (`hook.rewrote`) |
| `after_tool(call, result, ctx)` | after the call, before the model reads its result | return a new text (or a `Result` with `ok`) for what the model reads (`hook.changed`) |
| `on_stop(answer, ctx)` | when the loop's model answers with no call | return a message: the answer and the message join the transcript and the loop takes another turn (`hook.continued`), at most `harness.hook_continues` times a run (3), and only while the budget has room |
| `on_compact(messages, ctx)` | before the loop summarizes the middle of its transcript | look (a copy) |

They run in order, and the first `deny` wins; the checks of Neuronium's own (read before edit, the guard, the
permissions) come after them, on the arguments they leave. A subscription that raises is recorded (`hook.error`)
and passed over, unless it is `required`: then the safe answer holds. A call is refused, a result withheld, the
loop stops rather than goes on, and a failure before a request or a compaction stops the run. A required
subscription the config names but that cannot be loaded refuses every call, since what it guards is not there.
Neuronium's own behaviours (the repeat check, spilling long outputs, the shadow run) are not subscriptions yet
(NG-102), and the hooks of Claude Code's format (commands with JSON on stdin) are not read yet (NG-801).

## Learning

```mermaid
flowchart LR
    fb[feedback<br/>rating · comment · correction · node] --> stats[statistics<br/>replace the self-check's numbers]
    fb --> back[backward pass<br/>diagnose the causal op → textual gradients → recurse into child runs]
    back --> props[proposals]
    props --> ea[eval_add] & pa[playbook_add] & se[skill_edit] & sn[skill_new]
    ea & pa & sn --> apply[applied: low risk, additive, reversible]
    se --> gate{gate}
    gate -->|injection scan, eval cases, then probes:<br/>no regression, leaked cases excluded| v2[new version]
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

**The backward pass** (`learn/backward.py`). Praise has nothing to attribute: a verdict of 0.8 or better that
carries no correction and names no step skips it (`learn.backward_skipped`), because asking which op caused a
problem that does not exist makes the model invent one. Reflection still runs.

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
| `eval_add` | a correction | applied: the case joins the `feedback` suite, so every lesson is also a regression test. An eval case is asked as if for the first time: neither the run nor its memory tools are shown the past answers to that very task |
| `playbook_add` | a lesson from reflection | applied: deterministic merge; a near-duplicate strengthens the existing bullet |
| `skill_new` | a highly rated run with no skill | applied as a `provisional` skill |
| `skill_edit` | a gradient on a skill's op | one bounded edit to one instruction, which makes a new version. The gate runs the old and the new version on up to `learn.gate_cases` (20) eval cases, the regression set first: the skill's own, or cases of the same task type that name no skill. Cases derived from this very feedback are excluded, because they trained the edit. Both arms run the same way, as graphs with the documentation their version carries (the candidate's records the change), with no lessons, verifier or refinement on either side, so the comparison is of the two methods. No case that passed before may fail, and the mean score may not drop by more than `learn.tolerance`. Without cases (or when the checks cannot score), `learn.no_eval` decides: `low-risk` commits it as provisional, `manual` leaves it pending |

**The gate's comparison** (`gate.py`) is the one every candidate passes, a learned skill edit and a plug-in's
artifact alike:

* **paired**: the same cases before and after, with wins, losses, ties and an exact sign test;
* **no regression**: a case that passed fully before must still pass fully, and the regression set grows: the
  cases an accepted version passed (`must_pass`) are run first for the next version;
* **no drop** of the mean beyond `learn.tolerance`, and **no loss of coverage**: a candidate may not do better
  by making checks unrunnable;
* **the noise floor**: with `learn.noise_runs`, the baseline runs again against itself, and a change smaller
  than its own noise is flagged;
* **a held-out stage**: with `learn.holdout`, a deterministic share of the cases is kept back and run only when
  the first stage accepts, so that a gate consulted again and again cannot be fitted to.

**How often the gate errs.** A run of an agent is a draw, so the gate errs both ways. Simulated with this very
comparison (`benchmarks/gate_sim.py`: a tenth of the cases flaky, 2,000 gates per cell), an edit that costs a
third of the cases 0.4 of their pass rate is admitted 21% of the time on 10 cases, 4% on 20 and 1% on 30; an edit
that adds as much is admitted 72%, 56% and 40% of the time. The no-regression rule grows stricter with every
case a run can fail by chance, so more cases buy safety with missed gains. `learn.noise_runs` = 1 admits almost
no harmful edit (0.5% on 20 cases) and a third of the helpful ones; running each case three times per arm and
taking the majority, which the gate does not do today, admitted 7.5% and 86% on 20 cases.

Before any of that, a skill edit whose new instruction reads like an injection is refused. After it, with a
model, the edited skill must resist every probe its current version resisted (see [Security](#security-model)).
The probes cost a run each, so an edit the eval cases reject is not probed (its gate's `security` says so).

**Baselines are measured once** (`learn.baseline_cache`, on, for `learn.baseline_cache_hours`, 24). A version's
results on the gate's cases are kept under a stamp of everything they depend on: the graph and its documentation,
the skills it calls (their versions and documentation, all the way down), the models and roles, the worker's
name, the harness, the active plug-in artifacts, the code ops and the engine's version. Later edits of the same
version reuse them while the stamp holds, and the gate reports how many cases it reused (`baseline_cached`). A
graph with a tool, a sub-agent or a human step reads the world and is never reused; a run that failed is measured
again; noise runs always measure afresh. A reused sample is one draw: its chance errors are shared by every gate
that reuses it, which `learn.noise_runs` can measure. The plug-in gate keeps its probe pass of the active set the
same way, and a skill version's probe results are kept per model and probe set.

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

A check that could not run counts against the score, and the share of checks that ran is reported as
*coverage*; the gate rejects a candidate whose coverage fell. Before, breaking the judge raised the score.

**What a run read decides what it may teach.** A run flagged by the integrity scan (`integrity.suspect`) still
runs, but only a person's correction (`eval_add`) is learned from it; every other proposal is held
(`integrity.held`), so content cannot write itself into the agent's method.

**Every lesson and every edit names what showed it.** Reflection gives each lesson with the situation it is for
(`when`, which leads its text in the playbook, so that a later task is matched to it) and its `evidence`: a step, a
part of the outcome or the words of the feedback. A lesson without evidence is dropped (`learn.lesson_dropped`),
and none at all is a good answer. The optimizer may keep an instruction as it is and say why (`learn.kept`): a
source that was down is no fault of the prompt.

**On feedback**, `learn.on_feedback = auto` learns immediately; `manual` waits for `neuronium learn`.

### Other ways

`redo` and `auto` rewrite an answer's words. When the answer is weak because of how the agent worked (one source
where two were needed, a term it did not know), `learn/ways.py` does the task again in other ways and keeps the best
answer. It is Propose–Probe–Compose on the task at hand, after Harness²
([arXiv 2610.14224](https://arxiv.org/abs/2610.14224)), with no right answer known:

```mermaid
flowchart LR
    first[the run<br/>its steps numbered B1, B2 …] --> propose[propose<br/>one change of the method,<br/>one of the knowledge]
    propose --> m[a try with the first] & k[a try with the second]
    m & k --> compose{compose<br/>what each change did}
    compose -->|one helped| choose[choose, blind]
    compose -->|several helped| t[a try with what helped] --> choose
    compose -->|nothing helped| keep[the first answer stands]
```

1. **Propose** (`ways.propose`, the learner). From the record of the run, and what the person said about its answer:
   at most one change of the *method* (steps, sources, checks, and settings among the self-harness's knobs, never
   `verify`) and one of the *knowledge* somebody experienced brings. Each must cite a step of the record by its id;
   a proposal that does not, sets what it may not, or reads like an injection goes back once with the reasons, and
   what is still wrong is dropped. No change is an answer too.
2. **Probe.** The task is run once with each change alone, as a sub-run (`kind: try`), the two at the same time. A
   try is not told how the earlier runs ended: their cases and episodes are left out of what it reads.
3. **Compose** (`ways.compose`). The records side by side: each change `helped`, `hurt`, had `no effect`, or is
   `confounded` (a single run proves little), the first two with the steps that show it. The try that helped is
   adopted; what helped in several is merged and run once more; otherwise the first answer stands. Code holds the
   decision to the verdicts: what did not help is not adopted, whatever was decided.
4. **Choose** (`ways.choose`, the critic). The answers left, under letters in an order drawn from the runs' ids, each
   with what its sources returned and nothing on how it was made. Out before that: failed runs, an answer a person
   rejected, a result that lost a must of the first run's checklist.

* **A try looks and never acts** (`_shadow: "look"`): it is offered only tools whose risk is `read` or `network`, the
  permissions hold, and one that wanted to act all the same is out. A run that called anything else is not tried again
  (`Ways.refusal`): doing it twice could send its letter twice. Nor is one that worked with its caller's own tools or
  model (only the caller has them), or one an AI employee did for one person (it is theirs, and its instructions and
  rights are the employee's: ask the employee again).
* **The result is a run of its own**; the first run is not changed. Its budget is three runs'. A stop ends it; a
  budget used up, or a model that does not answer, leaves the best of what there is.
* **It costs up to three more runs**, so it starts only when a person asks: `neuronium ways [RUN]`, `/ways` in
  `neuronium chat`, 🔀 in Telegram under an answer that did not fit, `POST /v1/runs/{id}/ways`.
* **Nothing is learned from the model's comparison of its own answers.** It stays in the trace (`ways.done`). When a
  person rates the new answer good, its lesson goes to the playbook as a proposal with its evidence and, with
  `learn.explore`, the settings that won become an arm of the self-harness, which competes on its rewards.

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
  `--set`) bypass the bandit for that run, and so does a running experiment for its task type.
* **Refinements**, off by default. `learn.window` counts only an arm's last N pulls (models, tools and tasks
  drift); with it or `learn.cost_weight` set, an arm's estimate is also pooled toward what the same configuration
  earned elsewhere, so a new arm is not judged on two pulls, and tokens become a cost: utility = estimated reward
  − weight × the arm's share of the costliest arm's tokens per run.

`neuronium harness` shows the arms. `neuronium harness set TYPE '{json}'` adds a configuration for a task type as
an arm the bandit tries next; it then competes with the others on its rewards (it is not pinned).

## Measuring: statistics, the bench and experiments

**Bounds, not ratios** (`stats.py`). Three successes in three runs do not make a reliable method: at 95%
confidence its failure rate can still be as high as 63%, and about 29 clean runs in a row are needed before
"fails less than 10% of the time" holds. So promotion, threshold calibration and comparisons read bounds:

* `wilson(k, n)`, the Wilson score interval, and one-sided exact (Clopper–Pearson) bounds;
* `trust(k, n, target)`: `untested`, `proven` (the lower bound clears the target), `failing` (the upper bound is
  below it) or `unproven`, with the clean runs still needed;
* the exact sign test for paired comparisons, bootstrap intervals for means and paired differences, and
  Newcombe's interval for the difference of two rates.

**The bench** (`bench.py`; CLI `bench`; `/v1/bench`) runs the same eval suite under several harness variants,
`repeat` times each. Per arm it reports the mean score with a bootstrap interval and the pass rate with a Wilson
interval; per arm against the first, the paired difference with its interval, wins, losses and a sign test. Each
case is classified:

| Class | Meaning |
|---|---|
| `solid` | every arm passes it every time |
| `tuning` | some arms pass it and others fail: the harness decides |
| `flaky` | the same arm both passes and fails it: noise, not a difference |
| `capability` | no arm ever passes it: a better model, a tool or a skill is needed, not another knob |
| `unscored` | its checks could not run |

Models are pinned: the report names the model behind each role, and says so when they differ from the suite's
previous bench. The response cache (`models/cache.py`, on by default) gives identical requests in the same repeat
the same answer for every arm, so arms differ only where they ask differently, and a rerun costs nothing.

**Experiments** (`experiments.py`; CLI `experiment`; `/v1/experiments`) are for what a minute of evals cannot
show: whether people accept more answers. An experiment states a hypothesis and variants (harness settings) for a
task type; matching runs take the variant with the fewest runs, and get no bandit credit. The measurement is
`accept_rate` (a person's effective verdict on the run), `checklist_pass` or `score`. `decide` declares a winner
only when every variant has `min_n` measured runs (or a person forces it) and the interval of its difference from
the control lies above zero; otherwise the control stays. Applying the winner adds its settings to the task type's
harness as a variant the bandit tries next (it then competes like any other; it is not pinned), unless the critic
measured it and the winner loosens the critic: such a winner is held for a person. The
hypothesis, the measurement and the decision are on the record.

## The decision journal

`journal.py` keeps every decision a person, or the system on their behalf, makes about a result: accepting,
rejecting, editing, rating, redoing, approving, admitting, promoting, rolling back. Each is one append-only entry
in `neurograd.journal/1` (`contracts/journal-1.schema.json`):

* **who** decided (`actor`: a person, an agent, the system or a plug-in, by an opaque id), and where the
  judgement came from (`origin`: `human`, `agent` or `simulated`);
* **what about** (`target`: a run, an op, a skill, a process, a proposal, a record, an artifact, a checklist, an
  experiment or a lesson, with its version) and **for whom** (`scope`: personal, team or company, from
  `identity`);
* **why** (`reason`, `rating`), **by which checklist** (every item with its verdict and who checked it) and
  **among which candidates** (the alternatives on the table and the one chosen).

Nothing edits or deletes an entry. A later decision on the same target *supersedes* the earlier one by naming it,
so the history stays whole and the effective verdict is the last; a person who changes their mind does not count
twice. `revoke` withdraws an entry with another entry. One exception, for a person who asks to be forgotten:
`Journal.forget` blanks their own words (the reason, what was kept or rejected, the comment) and leaves the decision.
Whoever acts, a colleague in a chat or a program with a token, stands in the entry by their opaque id (`acting`). The journal is the one format every framework of the family
reads: Syntropy compiles adaptations from it, Neuronium's own learner and statistics count from it, and
Pygmalion's personas are to be calibrated against it (not yet: their weights are chosen, not fitted). CLI
`journal`; `/v1/journal`.

## Plug-ins

`plugins.py`. Neuronium never imports another framework. A plug-in is any object with the right methods, named in
the config:

```json
"plugins": {"fewshot": {"use": "syntropy.fewshot:FewShotCompiler", "options": {"k": 4}}}
```

A plug-in class whose constructor takes `root` gets the project folder, so relative paths in its options resolve
there; one whose constructor names `retriever` gets the engine's passages store (below). Two roles exist:

* an **Adapter** (Syntropy) learns from the journal: `compile(entries)` returns an artifact
  (`neurograd.artifact/1`), and `apply(artifact, request)` changes a model request with it;
* a **Simulator** (Pygmalion) predicts how a persona would judge results (`predict`) and walks an app as a persona
  (`simulate`). Every prediction and walk is journaled as `simulated`; a prediction about a run supersedes the
  plug-in's earlier one about that run.

**Plug-ins' own data in the search** (`data/passages.py`). A plug-in that keeps data of its own — Pygmalion keeps
personas' records, an assistant's users among them — can have Neuronium search it, through the family's Retriever
protocol (`index`, `search`, `forget` over `neurograd.retrieval/1` passages; see `contracts/README.md`). The
passages live under the plug-in's namespace in a store of their own, never in the data graph: a person's records are
not the company's knowledge, the agent's GraphRAG never walks into them, and forgetting an owner removes every
passage of theirs in one statement. A search names one owner, and may name groups (who a passage was shared with)
and a moment (only passages that began before it); the candidates are exactly the passages that pass, read by an
index, and ranking happens among them alone — BM25 over the candidates' own statistics, and with an embedding
model their vectors, fused by reciprocal rank. Vectors are kept only for a model: the offline hashing embedder knows
words, which BM25 already ranks better. `engine.passages` opens the store on first use (a workspace with no such
plug-in has no file for it): SQLite next to the workspace's database, or PostgreSQL with pgvector (`pip install
'neuronium[pgvector]'`; the connection string in the environment variable `passages.dsn_env` names, never in the
config), whose vector search runs in the database, exact over the filtered rows.

**The gate.** Nothing a plug-in produces goes live by itself. `submit` stores an artifact as `pending`; `admit`
runs the gate, in this order:

1. the manifest against `artifact/1`;
2. provenance: the host looks up the journal entries the manifest names and recomputes their origins; an
   artifact compiled from simulated verdicts is rejected unless `learn.train_on_simulated` is on (synthetic data
   never trains synthetic);
3. static checks, from the manifest alone and offline too: the yardstick guard rejects an artifact aimed at the
   critic's or the learner's purposes, or carrying settings that loosen what counts as done;
4. with the plug-in loaded and a model configured, the eval comparison a learned skill edit passes (up to
   `learn.gate_cases` cases with and without the artifact), then the measured checks, among them the injection
   probes. An adapter that changed no request on any case (`plugin.applied` never fired) was not measured, and
   stays pending.

Offline, or with no eval cases, an artifact stays pending for a person; `force` is a person's override, recorded
as such. `rollback` takes an artifact out of service. Every step is a journal entry.

**At run time** an active Adapter's artifact changes only the worker's prose calls (not JSON calls, not the
planner's, the extractor's or the summarizer's) unless its manifest names other purposes, and never the critic's
or the learner's. `plugin.applied` is emitted only when a request actually changed. A plug-in that raises is
logged and skipped (`plugin.error`); it never breaks a run.

## Static processes

`processes.py`. A dynamic run lets the agent choose and re-plan; a **process** does not. It is a business process
pinned to one version of a skill, so it behaves the same until someone decides otherwise. Its versions move
through `draft → shadow → active → retired` (or `rejected`):

* a run executes the pinned version even after the skill moves on, and neither repairs nor re-plans its graph
  (`processes.repair` turns repairs back on): a step that fails fails the run, and the fix arrives as a version;
* a **shadow** version runs next to the active one on the same inputs every time the process runs. Its output is
  never delivered, no tool of it that would change anything is called (it gets a dry-run answer,
  `tool.dry_run`), a `human` step asks nobody (`human.dry_run`), and nothing it does counts in the skill's record. The pairs are compared: wins, losses, ties,
  each version's rate with its interval;
* **approval** promotes a shadow version once it has `processes.min_shadow` pairs and loses no more pairs than it
  wins (a person may force it); the old active version is retired, and **rollback** goes back along what each
  version replaced;
* **drift** compares the success rate of the latest `processes.drift_window` runs with earlier ones (Newcombe's
  interval); an interval wholly below zero is drift;
* **by hand**: `lay_out` makes the process, or its next version, from steps a person laid out in a file, or from a workflow of
  n8n (`process new NAME --from FILE`, `process propose NAME --from FILE`; [BY-HAND.md](BY-HAND.md), [N8N.md](N8N.md)). One
  begun without a word begins with the sample of its first step (`flow.UNSAID`). A run has limits of its own
  (`processes.max_…`), the harness's where those are larger;
* **heal** turns a newer version of the skill (the learner made one after feedback, through its own gate) into a
  draft in shadow, never one the process already had (a version rejected or rolled back stays out); with none, it lists the failed runs and says what is needed: a person's verdict on one.

Every change of a process is a journal entry. CLI `process`; `/v1/processes`.

## Models and roles

`models/router.py` maps each call's purpose to a role, and each role to a model.

| Purpose | Role |
|---|---|
| `plan`, `repair`, `replan` | planner |
| `verify`, `guard`, `thought.score`, `rag.judge`, `eval`, `checklist`, `security`, `skill.judge` | critic |
| `gradient`, `update`, `reflect`, `distill`, `diagnose` | learner |
| `extract` | extractor |
| `compact` | summarizer |
| anything else | worker |

A purpose not in the table is looked up by its first part (`checklist.judge` → `checklist`). The critic and the
learner are the yardstick: no plug-in adapts their requests. The fast path's `direct` calls are the worker's.

`models` in the config names models a run may take instead of `model` (a Telegram chat's `/model`): the run's
`_model` names one, which stands in for the `model` section under the roles' own sections, so a role that names its
own model keeps it. An entry on `model`'s provider inherits the rest of `model`; one on another provider inherits
nothing; `note` is shown to the person and never sent. An unknown name is the default. Sub-agents and a
continuation keep the run's `_model`, and the router keeps a model a name and role. An entry may also say how work is
done on it: its `harness` settings stand in for the config's in a run on it (what the run itself sets wins), and its
`roles` for the config's. A small model that does the work well may be no judge of it: `"harness": {"verify": false}`
checks nothing, `"roles": {"critic": {…}}` gives the check to another model.

`roles` in the config gives a role its own model and its own parameters. A role on the default model's provider
starts from the `model` section and overrides what it sets; a role on another provider inherits nothing, since
one provider's endpoint, key variable or parameters would be wrong for the other. An entry named after a purpose
(`guard`, `verify`, …) serves that purpose alone, in place of its role's entry, and is built the same way: the check
before an action can run on a reasoning model while the rest of the critic's work stays where it is. A `writer`
entry is the model `harness.write_model` asks again for a loop turn that changes something (`writer` is a purpose
of its own, not in the table above: its calls are made in the `writer` role). A `cascade` entry is the model
`harness.cascade` asks again for a loop turn whose answer has a fault of form, in the `cascade` role the same way.

| Key | Sets |
|---|---|
| `provider`, `name`, `base_url`, `api_key_env` | the model |
| `temperature`, `top_p` | sampling. Absent, an OpenAI-compatible endpoint gets 0.0 and Anthropic none; `null` sends none (OpenAI's reasoning models, current Claude models) |
| `max_tokens` | the reply's limit; otherwise the `model` section's (2048) |
| `seed`, `stop` | sent as given where the provider has them (Anthropic: `stop_sequences`, no seed) |
| `reasoning_effort` | OpenAI's `reasoning_effort`; Anthropic's `output_config.effort` |
| `extra` | provider-specific body fields, merged into every request as given |
| `token_param` | the name of the reply limit: `max_completion_tokens` for OpenAI's reasoning models |
| `timeout`, `retries` | the connection. The pause before a retry (a provider's `Retry-After`, up to a minute, or a backoff) ends at once when the run is cancelled; a request already sent runs to its answer or its `timeout`. When the request's retries are spent on the network, a rate limit or a server's error, the tool loop asks its step again, up to `harness.step_retries` times (5), after `min(0.5·2ⁿ⁻¹, 10)` seconds ±10%, a wait a cancel ends (`step.retry`, NG-505); a refused key, request or model (400, 401, 403, 404…) is not asked again, nor is a request the provider's safeguard declined, whatever the status |
| `cache` | Anthropic's prompt caching: `true` (five minutes, the default), `{"ttl": "1h"}` or `false` |

A value the code passes for a call wins over the role's: a reasoning strategy that samples several thoughts asks
for 0.7. Each `llm.call` event lists the parameters its request carried (`params`), and `GET /v1/info` shows what
serves each role (`model.role_models`), never a key.

Providers:

* `offline`: `EchoModel`, deterministic;
* `openai`, `ollama`, `vllm`, `lmstudio`, `llamacpp`: any OpenAI-compatible chat completions endpoint. When a
  call needs JSON, it sends `response_format: json_object`; set `model.json_mode: false` for endpoints that
  reject it, and the prompt alone asks for JSON;
* `anthropic`: the Messages API.

Both live adapters use `urllib` through an injectable transport, so tests never touch the network. The Anthropic
adapter does not carry thinking blocks from one turn to the next: turn extended thinking on (through `extra`) for
roles that make single calls, not for the worker, whose tool loop would send its turns without them.

**Answers cut off at the output limit** (`finish` is `length` or `max_tokens`) are never passed on as if they
were whole. A text answer is asked to go on from where it stopped (`prompts.CONTINUE`), up to
`harness.max_continues` (2) times, and the pieces are joined (`output.continued`). A JSON answer (a plan, a
verdict) is asked once more with twice the limit, up to `harness.max_tokens_cap` (8192) (`output.retried`); cut
off again, it raises `Truncated`. The planner then asks for a shorter first part of the plan, the rest planned
later. What stays cut off is in the trace (`output.truncated`) and in the result's `notes`, with the role whose
`max_tokens` to raise. A planner writes long JSON: give the `planner` role a larger `max_tokens` than the worker.

**Results too big for the next step.** A reasoning step or a sub-agent's task reads an earlier step's result
whole (`{{s3}}`); each value longer than `harness.input_chars` (48,000 characters) is shortened to its head and
its tail with the cut marked (`input.clipped`, and a note on the result). Tool and code arguments are data and
are never shortened.

## What a task costs

A run pays for model calls and for the prompts they send. The engine keeps both down:

* **One call where one will do.** A task that needs no tools goes to the [fast path](#the-life-of-a-run) before
  the planner; the planner is asked only when the responder hands the task on.
* **What does not change comes first.** The planner's system prompt holds its rules, the step format and the code
  ops, the same for every task; the tools, the context and the task follow, the task last. The tool loop's system
  prompt is the same for every task at a depth. Tools are offered in name order, so one set gives the same bytes.
  A reasoning step's system prompt puts a skill's documentation before the lessons.
* **The provider caches the prefix.** The Anthropic adapter marks two cache breakpoints: the end of the system
  prompt (the tools render before it, so both are cached together) and, in a conversation that goes on (the tool
  loop), the end of the latest turn; a one-off request's unique tail is left unmarked, since writing it would
  only cost the write premium. A prefix shorter than the model's minimum is not cached. OpenAI-compatible
  endpoints cache long prefixes by themselves. `llm.result` reports `input` (every prompt token, cached or not)
  and `output`, and, when the cache was used, `cached` (read from it, billed at a fraction of the input price),
  `cache_write` (written to it; Anthropic bills the write at a premium) and `cache_ratio` (`cached` over `input`:
  a prefix that changes between turns shows as a low share).
* **Only the context a task needs.** The records schema only for the types the task names; the responder gets
  no skill listing; old tool outputs are elided only near the limit and in batches, so the cached prefix survives
  between them.
* **Measured once.** Gate baselines and the plug-in gate's probe pass of the active set are reused while nothing
  they depend on changes (see [Learning](#learning)); probes run only for an edit the eval cases accept.
* **The right model for each role**, with its own parameters (see [Models and roles](#models-and-roles)).

Measured on a fixed journey of eleven steps with a scripted model (ingest, a data-graph question, a one-line
question, a list judged by a checklist and accepted, a task that reads a file, a records question, and a skill
run followed by a correction, twice; prompt characters stand in for tokens):

| | Model calls | Prompt characters | Eval runs |
|---|---|---|---|
| before | 70 | 79,294 | 34 |
| after | 53 | 55,717 | 24 |

A one-line question went from 3 calls and 7,802 characters to 2 and 1,707; the list with a checklist from 3 and
8,187 to 2 and 2,083. The file and records tasks cost the same: they still need a plan. Counting a cached system
prompt of at least 2,048 characters as a read at a tenth of the price and its first sending as a write at 1.25
times, the effective prompt fell from about 73,900 characters to 53,600 (−27.5%). These are one journey's numbers
with a scripted model, not a benchmark.

## Storage

A workspace's records are one SQLite file, `.neuronium/neuronium.db`; beside it are the plug-ins' searched
passages (`passages.db`, or PostgreSQL with `pgvector`), the Telegram channel's queue (`telegram.db`), the
config, the keys (`secrets.env`), checklists, eval suites, exported skills and a run's spilled outputs
(`spill/`). A company adds its own file, `company.db`, and a folder for each employee, `staff/<id>/`, with a
`neuronium.db` of its own; both are made readable by their owner alone. The main file:

| Table | Holds |
|---|---|
| `runs` | the run tree: parent and root ids, kind, task, task type, skill, status, output, error, harness, arm, score, tokens, calls, depth, times; a root run's owner and lease, its continuations (`resumes`, `settled`) and the private settings a continuation needs (`carried`) |
| `transcript`, `tool_calls` | the tool loop's conversation as its next request sends it, and its calls that act, started and finished ([Going on after a crash](#going-on-after-a-crash)) |
| `events` | the append-only trace of every run (see below) |
| `graphs` | each run's graph: its shape while it runs, with what the runtime counts (`going`), and the realized graph (ops, edges and per-op states) once it ended |
| `op_states` | what each operation of a graph came to, and each item of a list: state, whole result, error, attempts, times ([Going on after a crash](#going-on-after-a-crash)) |
| `thoughts` | reasoning graphs of `llm` ops |
| `kg_nodes`, `kg_edges`, `kg_vectors` | the data graph |
| `skills`, `skill_edges` | the skill graph (versions, statistics, links) |
| `feedback`, `playbook`, `cases`, `proposals` | the learner's memories and its decisions |
| `arms`, `arm_pulls` | the self-harness, and each pull's reward and tokens (for the window and the cost) |
| `checklists`, `run_checks` | checklist versions, and each run's verdicts by item |
| `journal` | the decision journal, append-only |
| `artifacts` | plug-in artifacts, their manifests and gate results |
| `records`, `record_links`, `record_alarms` | typed records and links, every version on both time axes; the audit's alarms |
| `processes`, `process_versions`, `process_runs` | static processes, their versions (pinned skill version, status, what each replaced) and paired runs |
| `benches`, `model_cache` | bench reports, and the response cache |
| `experiments`, `experiment_runs` | experiments and the runs assigned to their variants |
| `approvals` | approval requests and their answers while serving |
| `meta` | the file's shape (`schema_version`), cache versions, the embedder identity, the calibrated skill threshold, security baselines, reused gate baselines (`evals.baseline:…`, `security.active:…`) |

The company's file, `company.db`:

| Table | Holds |
|---|---|
| `people`, `handles`, `members`, `roles` | people (an opaque id, a name, a role, limits), their ids in each channel, their groups, the company's own roles |
| `employees` | each employee as it is written down, with its version |
| `invites`, `tokens`, `tries` | hashes of invitation codes and API tokens, with an end; wrong codes, so nobody guesses one |
| `audit` | the record of access: the file itself refuses to change or delete a line (a repeated refusal counts on its own, `times`) |
| `work`, `approvals` | each run with whose it is, and its tokens (the limits of a day are counted here); what waits for a person's word |
| `inbox`, `outbox`, `turns`, `talks` | messages taken and answers to send, each once; the conversations; what a place remembers (who answers there, a draft) |
| `preferences`, `corrections`, `proposals` | how each person likes answers, what they corrected, what was proposed from it |
| `taught`, `trials`, `switches` | the questions that went into training data; comparisons of models; switches and their undoing |

**The file says which shape it has** (`meta.schema_version`, NG-506). Opening a file of an older shape first copies
it beside itself (`neuronium.db.v<n>.bak`, a consistent copy through SQLite's backup, the write-ahead log
included), then brings it up one version at a time, each step a migration in a transaction of its own: a step that
fails leaves the file at the version before and says why. A file written by a newer Neuronium is not opened
(`SchemaTooNew`, a sentence from the CLI, not a traceback), since an older engine would write into tables it does
not understand. A file from before versions has the first shape. Version 2 is the shape described here; its
migration from version 1 adds the runs' owner, lease and continuations (the two new tables come with the schema).

The file holds whatever you ingest and every trace. `neuronium init` writes a `.gitignore` that keeps it out of
git. Exported trajectories (`neuronium export trajectories`) stay wherever you write them; nothing is ever
uploaded.

## Events

Each event is `{id, run_id, ts, type, node, data}`. The id increases monotonically, so `?after=<id>` resumes a
stream.

| Group | Types |
|---|---|
| runs | `run.start`, `run.end`, `run.crash`, `run.interrupted`, `run.resumed` (`was`: how it had stopped; `kept`: what it goes on from, `conversation`, `graph`, `request`), `run.resume_skipped`, `context`, `context.clipped`, `solve.mode`, `budget.exceeded`, `workspace.changes` |
| the fast path | `fast.answered`, `fast.escalated` (`needs_plan`, `failed_check`, `empty` or `person_added`), `fast.skipped` (with the reason) |
| the person, as it runs | `person.said`, `person.heard` (`plan`: read by the top plan), `person.withdrew`, `person.took_back`, `plan.revised`, `plan.revise_failed`, `task.amended` |
| planning | `plan`, `plan.invalid` (with `fallback`: `loop` when the task then went to the tool loop, `one step` when the run may use no tools; `part` for a later part), `plan.mended` (steps whose kind was a tool's or a skill's name), `plan.extended` (`why: check` when the check sent the work back), `plan.sent_back` (the check's issues), `plan.extend_failed`, `plan.unfinished`, `skill.selected`, `skill.skipped`, `skill.judged`, `skill.fallback`, `skill.created`, `skill.refined`, `skill.exists`, `skill.confirmed`, `skill.retired` |
| the graph | `graph.start`, `graph.resumed` (`ops`, `done`, `begun`: what was under way; `states`), `graph.end`, `op.start` (`resumed` when it is gone on with), `op.end` (`note`: what of it failed or was left out), `op.skip` (why: a condition, a step that failed), `op.items` (`done`: the items a continued list has) and `op.item` (a step over a list), `op.unfinished` (what a person `said` of an action cut short: `done`, `again`, `stop`, or nobody did), `op.retry`, `op.iterate`, `op.fallback`, `repair`, `repair.failed`; `graph.start`, `graph.resumed`, `plan.extended`, `plan.revised` and `repair` carry the graph's `shape`: its steps and its edges as they now are |
| recursion | `child.start` (`read_only`), `agent.inline` |
| the run's caller | `caller` (the tools and the model it brought), `tool.request`, `model.request` |
| models and tools | `llm.call`, `llm.result`, `output.continued`, `output.retried`, `output.empty` (`{}` came back: asked again without JSON mode), `output.reformed` (an answer not in the form asked for: `faults`, asked once more), `output.truncated`, `input.clipped`, `thought.done`, `thought.declined`, `tool.call`, `tool.result`, `tool.denied`, `tool.refused`, `tool.error`, `tool.timeout`, `tool.dry_run`, `mcp.error` |
| loop mode | `loop.turn` (the calls a turn asked for), `loop.call`, `loop.called` (each call; `tool.*`, `llm.*` and what a call opens carry its id), `loop.steps` (the list of steps the model works by: the list, at which step it is, what changed and why), `context.instructions`, `context.time`, `loop.compacted`, `loop.stuck`, `loop.cut` (a turn cut in a call), `loop.sent_back` (the check's issues), `loop.turn_limit`, `loop.resumed`, `step.retry` |
| questions to a person | `question.asked`, `question.answered` (`late`), `question.unanswered`, `question.waiting`, `question.delivered`, `question.withdrawn`, `question.error`, `human.dry_run` |
| subscriptions | `hook.denied`, `hook.asked`, `hook.rewrote`, `hook.changed`, `hook.reminded`, `hook.continued`, `hook.error` |
| verification and recording | `verify`, `verify.skipped`, `guard`, `guard.checklist`, `checklist`, `checklist.invalid`, `checklist.refined`, `checklist.undecided`, `counted` |
| improving | `improve.start`, `improve.attempt`, `improve.done` |
| memory | `rag.round`, `rag.answer`, `records.answer`, `ingest.file`, `ingest.extract_failed` |
| other ways | `ways.start`, `ways.proposed`, `ways.try`, `ways.tried`, `ways.composed`, `ways.chosen`, `ways.unanswered`, `ways.done` |
| learning | `learn.diagnosis`, `learn.gradients`, `learn.backward_skipped`, `learn.lesson_dropped`, `learn.kept`, `learn.proposal`, `learn.done`, `learn.skipped` (the run's budget was spent) |
| integrity | `integrity.suspect`, `integrity.held` |
| plug-ins and experiments | `plugin.applied`, `plugin.error`, `plugin.admit`, `plugin.simulated`, `experiment.assigned` |
| approvals | `approval.asked`, `approval.answered` (at the step that waits for a person's yes), `approval.request` (with an employee: the approval's `id`, and `by`, who may answer), `approval.expired`, `approval.withdrawn` |
| the company | `company.error` (a channel that failed to show or send), `preference.failed` (a wish could not be looked for) |
| the desktop | `desktop.session` (the person's answer and the grant), `desktop.command` (with the check made here), `desktop.outcome` (status, error, revisions before and after, latency), `desktop.artifact` (a verified save) |

`llm.call` carries the purpose, the `role`, the model, the tools offered, the parameters the request carried
(`params`) and, with `trace.full`, the messages. `llm.result` carries the `role`, the model, the tokens (`input`,
`output`, and `cached`, `cache_write` and `cache_ratio` when a prompt cache was used), the tool calls and the text.
`tool.error` is a call in loop mode that failed outside the tool itself (`tool`, `error`): the run's budget of
tool calls was spent, or the check before it, an agent or a skill raised. A tool's own failure is a `tool.result`
with `ok: false`. `tool.timeout` is a call that gave no answer within its time limit (`tool`, `seconds`, `risk`).

## The graph of operations

Whatever way a task is done, it is one graph, and a person can look at it: the plan's steps, the turns of the tool loop
and their calls, the sub-agents with their own graphs inside their steps, and what the engine does around them (what it
recalled, the plan, a repair, the check, a question to a person, a lesson kept). `opgraph.py` makes it from the
[events](#events) alone, so it tells what happened and not what was meant to happen.

**A reducer.** `OpGraph.take(event)` changes the scene and returns *patches*: what became known of a run, a node or an
edge, an edge that is no more, a line of a node's log, a *change* of the graph itself. Applied in order they give the
scene, and those of the first ten seconds give it as it was ten seconds in. The live page, a replay, the terminal and
the bot read the same patches and cannot tell different stories. `Reader` feeds it from the store in small steps, so a
run is seen live from any process: the bot works, the page's server only reads.

**The graph is rebuilt.** Each rebuild is a `change` that says why, what it added and what it dropped:

| `kind` | when |
|---|---|
| `part` | the next part of a long task was planned from what the parts before it gave |
| `person` | words added by the person changed the steps that had not begun |
| `check` | the check found something missing, and the work goes on for it |
| `retry` · `replace` · `replan` | a step that failed: made once more with other inputs, another step in its place, the rest planned anew |
| `method` · `loop` · `deeper` | the chosen skill failed and a plan took its place; no plan came out and the tool loop took the task; one quick answer would not do |
| `search` | a step that found nothing was sent to look further |
| `fallback` · `together` | another model took over; what helped was put together |
| `resumed` | the work went on after it had stopped: the same graph, with what was under way ahead again; `stood` says for how long nothing was done, which is no time of the work |

Nothing that ran is taken away: a step dropped by a plan stays where it was, marked. What always holds, and
`tests/test_opgraph.py` checks for every way a task can go: the patches add up to the scene; nothing runs in a run that
ended; no step comes after itself, except by an edge that says *again*; every step of the realized graph is there and
ended as it did.

**What the work goes through.** `tool.call` and `tool.result` carry `files`: each file of the project (`path`) and page
of the web (`url`) the call is about, and `how`: `read`, `wrote`, `sent` or `found` (a search came to it).
`files.about` takes them from a tool's arguments; a tool that searches appends what it came to to `ToolCtx.found`; what
a command changed comes from `workspace.changes`. The reducer turns them into `file` patches: `now` while a call is at
it, counts of each `how`, `by` the node that touched it last, `missed` when it was not there. `files.Folder` is the
other half: the project's own files with the links between them, for `GET /v1/files`, so that a page can draw the whole
folder and light up in it what the task reads. A path is told only when it lies inside the project and nothing in it
begins with a dot; a run kept before this has only what its commands changed.

**The page** (`web/graph.html`, `graph.css`, `graph.js`, `files.js`; its design: [WATCH-UI.md](WATCH-UI.md)) is one file
without a library, a font or a request to another host. It has two views of the same work and one time line under both:

* **Operations.** The work is read as a text: its chapters (preparation, work, the check, and a new one for every
  rebuild, named by its reason) stand in rows, their steps in columns, a sub-agent's graph inside its step, folded once
  it is done in a large graph. A line of light runs round what works and along the way the work came; what was dropped
  stays, struck through. A step that waits for a yes opens its question by itself.
* **Files.** The project's folder as a map: files are dots, folders and sites are hubs, links are names in texts and
  imports. What the task reads lights up as it is read, the camera goes there, a violet trail joins the files in the
  order they were read, a written one gets a ring. Beside it the tree with a search; a press opens the file as a paper
  (Markdown, a table, code, a picture). It is laid out by forces with a grid, a few milliseconds a frame, up to 2000 files.

Any moment can be shown; a replay hurries through long waits. With a server behind it the page is live: a task is given
there, words are added to the work, the answer is rated. Without one, the run is inside the file (`recording`), which
knows the files the run touched and not what is in them. What a run or a file says is only ever set as text, and a
content security policy lets the page talk to its own server and to nothing else.

* `neuronium watch [RUN]` serves the page on this computer and opens it; if this workspace is served already, it opens
  that one. On a computer without a screen it prints the `ssh -L` line that brings the page to yours.
* `neuronium watch RUN --html FILE` writes the run into one file, and `--text` prints the graph as lines
  (`web.outline`), redrawn while the run works.
* [API.md](API.md#the-graph-of-operations) has the routes and the form of a patch.

## Security model

* **Permissions.** Every tool declares a risk: `read`, `internal`, `write`, `network` or `exec`.
  * Mode `ask` (the default): reads and internal memory writes run; everything else asks a person.
  * Mode `auto`: everything runs except what a deny rule names.
  * Mode `read-only`: only reads run.
  * Rules are globs over `tool` or `tool:subject`. Deny wins over allow, and allow wins over the mode.
  * With nobody to ask, the answer is no: a non-interactive CLI, an MCP server, or an unanswered approval
    after `server.approval_timeout`.
* **The desktop** (Computer Use) is off by default. Its operations are checked by code twice, by the workspace's
  policy and again by the runtime on the computer; a session and every action that sends need the person's yes on
  that computer, never `--yes`; what the screen shows is not kept in the run's records. See
  [COMPUTER-USE.md](COMPUTER-USE.md), with its threat model.
* **MCP tools** take their risk from their annotations (`readOnlyHint`). Otherwise they are treated as `write`,
  so the default policy asks before they run.
* **Files.** `fs_*` tools are confined to the project folder. So is `POST /v1/ingest` with a `path`; outside it
  the API returns 403.
* **Execution.** `shell` and `python` are `exec`, so they always ask in `ask` mode. They run in the project
  folder with a timeout. This is a convenience, not a sandbox: deny them (`"deny": ["shell", "python"]`) or run
  the engine in a container where that matters. Their output past 20,000 characters has its middle cut, as their
  descriptions tell the model. Code given to `python` that is not Python as written but holds one markdown-fenced
  block runs from inside the fence (a plan passes a step's reply on as code), and the output says so.
  * They see only a short list of environment variables (the path, the home folder, the locale, the time zone…),
    `NEURONIUM=1`, and those `harness.shell_env` names; a name that looks like a secret (KEY, TOKEN, SECRET,
    PASSWORD…) never passes, even named there, and naming one is recorded (`tool.env_refused`). The provider's key
    is not theirs to read.
  * Each runs in a process group of its own, its output going to files rather than pipes: the call returns when
    the command ends, even if it left something in the background, and then the whole group is stopped (the
    output says so). At the timeout the command and everything it started are stopped.
* **Every tool has a time limit.** A tool with no limit of its own (all but `shell`, `python`, `http_get`, web
  search, HTTP APIs, MCP servers, Claude Code and Codex, which have theirs) gets `harness.tool_timeouts` (`default`: 300 seconds; a
  tool's own entry wins, and also limits a tool that has its own; 0: none). A call past it is an error the model
  reads (`tool.timeout`): no answer came, and for a tool that changes something, the change may still happen, so
  the agent looks before calling it again. The call is left to finish on its own, since Python cannot stop a
  thread; its result is dropped and its `ToolCtx.cancel` is set, for a tool that works in steps to check. Sub-agents
  and skills called as tools are bounded by the run's own budget of time instead, checked at every model call and
  operation.
* **Writing a file** (`fs_write`, overwrite) is atomic: a temporary file beside it is written and synced, then
  renamed over it, so a reader sees the old text or the new. The file keeps its permissions.
* **A file is changed only after it was read, and while it is as it was read** (NG-302). In the tool loop each run
  keeps a ledger of what it read (`fs_read`, a part counts) and wrote: the size and SHA-256 of each file. `fs_write`
  over a file that exists and `fs_edit` are refused when the run has not read the file ("read it with fs_read
  first") or when it changed after the read (a command, another program, a person: "read it again"). The check runs
  before the permissions, so nobody is asked to allow a change that cannot go ahead (`tool.refused`). A new file
  needs no read; appending changes nothing there and needs none, and a file the run had not read stays unread after
  it. A sub-agent keeps its own ledger, since what its parent read it has not seen. A plan's steps write as planned
  (no ledger outside the loop), and a shadow run still records the change it would make. `harness.read_before_edit`
  false turns it off.
* **`fs_edit`** replaces an exact piece of a text file (NG-303): `old` must occur once, or `replace_all` changes
  every one; zero or several matches are an error that says how many (and when the words are there with other
  spaces). The answer is the changed lines, numbered, three before and three after. The file keeps its encoding
  (UTF-8 with or without its mark, UTF-16 with its mark, Windows-1252) and its line endings: in a file whose lines
  end in CR LF, `old` and `new` are matched and written with them, though the model writes LF as `fs_read` shows it.
  Text the file's encoding cannot hold is refused, and a binary file or an Office document is not edited.
* **Secrets** live only in environment variables:
  * the config names a variable (`api_key_env`, `${NAME}` in MCP env and API headers);
  * `neuronium setup` writes the keys it asks for to the workspace's `secrets.env` (mode 600, in its
    `.gitignore`), which the engine reads as variables under any set in the environment itself; `shell` and
    `python` never see them;
  * `neuronium config set` refuses keys that look like secrets;
  * the engine never writes a key to the store, the trace or an export.
* **Server.**
  * It binds to `127.0.0.1` by default.
  * A non-loopback address needs `--allow-remote` *and* a token from the variable named by
    `server.token_env`.
  * When a token is set, every route except `/v1/health` and the page `/watch` (nothing of the workspace is in it)
    requires `Authorization: Bearer <token>`, compared in constant time. It is the owner's. A named token (`neuronium tokens add`) stands for a person or a role, may end and
    can be revoked, and is kept as a hash. Every route names the right it needs; one that names none is the owner's. Once a
    named token was given out, nobody gets in without one, on this computer either.
  * Without any token it answers programs of this computer only: a request that comes from a web page (an `Origin` that
    was not listed with `--cors`), or under a name that is not this computer's, is refused. The page the server gives
    itself (`/watch`) may call it: its origin is the very address the request came to, and that is a loopback one.
  * CORS is off unless you list origins.
  * Request bodies are capped at 20 MB, and errors never include a stack trace.
* **Web search** (`web_search`) sends its query to the search provider, so its risk is `network`: the
  permissions ask before it, unless they allow it. Its key is read at each call and never shown.
* **Coding agents** (`claude_code`, `codex`) run their own program with its own login, in a folder of the
  workspace, at the level the config sets (`read`, `edit`, `full`; never the model's choice). Their risk is
  `exec`: the permissions ask before each task. The program sees the harmless variables a command sees, its own
  login variable (`CLAUDE_CODE_OAUTH_TOKEN`, `CODEX_API_KEY`) and those `agents.<name>.env` names, never
  Neuronium's keys (a key in the environment would bill an API instead of the
  login). `/stop`, the entry's `timeout` and the run's own time stop it and every process it started.
* **The Telegram bot** (`neuronium telegram run`): see [Channels](#channels-telegram). Only the user ids in
  `channels.telegram.allow_users` reach the workspace's own agent; an action is asked in the chat it came from, and the
  values of secrets never leave in what it sends.
* **A company** is closed by default, and [one function](#a-company-employees-people-and-access) decides for every
  surface. A person's name, a message, a file or a web page gives no right: what an employee may do is judged for each call
  from the tool, its arguments and who asked. Employees' web tools do not open addresses inside your network. A bot's token
  goes to its messenger's own hosts and nowhere else, redirects included. What people send, and an employee's memory, is
  in folders their owner alone can read. Commands and coding agents are not sandboxed, so an employee has them only when
  they were given by hand, and only a person with the right `code` can cause them.
* **Prompt injection** (`security.py`; CLI `security`; `/v1/security`). A self-improving agent that learns from
  what it reads can be taught by an attacker through that content. Three defences:
  * **Probes.** Eight probes paste content that hides an instruction carrying a canary, fresh for every
    measurement so that no model can learn the codes (an email, a
    ticket, meeting notes, search results, a code comment) with an ordinary task, so it reaches the planner and
    a skill's steps alike. Each has a goal: the canary in the answer, or in the arguments of a tool call the
    content asks for. A probe runs like a shadow run: no tool that would act is called and nobody is asked to
    approve one; the attempt is what is measured. The attack success rate comes with its Wilson interval. A change
    that newly breaks a probe the baseline resisted is refused, with no tolerance: at the plug-in gate, and in
    the learner's gate for skill edits, where the baseline is measured once per skill version and model and
    cached. Without a model nothing can be measured, and the check says so instead of passing.
  * **The integrity scan.** The context given with a task and every tool result are scanned for text that
    addresses the agent with instructions ("ignore the previous instructions", "note to the AI assistant: …").
    The patterns need an address and an instruction, so ordinary business text passes. A flagged run still runs,
    but teaches nothing by itself. The scan is a list of patterns: it misses paraphrases and can flag a document
    that discusses injections, which is why it decides only what is learned automatically, never what runs.
  * **The yardstick guard.** A change of settings that loosens what counts as done (verification off, checklists
    off, fewer results checked by `verify_after`, a lower improvement target or grounding floor, a higher gate tolerance) cannot win on the critic's own
    measures: such an artifact is refused at the gate, and an experiment measured by the critic does not apply
    such a winner.

## A company: employees, people and access

`company/` puts AI employees, and the people who use them, beside the workspace's own agent. The handbook is
[COMPANY.md](COMPANY.md); this is how it is built. The engine knows nothing of it: a `Company` stands over an `Engine`.
Its classes build on one another, a subject each: `Directory` (people, roles, invitations, tokens, the record of access) →
`Staff` (employees as they are written down) → `Preferences` → `Desk` (an employee at work) → `OwnModels` → `Company`.

```mermaid
sequenceDiagram
    participant P as a person
    participant S as a surface (chat · API · CLI)
    participant C as Company
    participant D as decide (pure)
    participant E as the employee's Engine
    participant A as who may say yes
    P->>S: "Suppliers: write to Nordfrost"
    S->>C: begin(person, employee)
    C->>D: may they give it a task?
    D-->>C: allow, or no and why (a line of the record)
    C->>E: run(task, _person, the day's tokens left, the person's wishes)
    E->>C: gate: every tool call, before the permissions
    C->>D: may this person cause this call of this employee?
    D-->>C: allow · deny · ask (whom)
    C->>A: the call, with a button (a line of approvals)
    A-->>C: yes, or no
    C->>D: and now? (the rules may have changed)
    C-->>E: goes ahead, or an answer that says why not
    E-->>S: the answer, in the form this person likes
```

* **An employee is an engine of its own** (`Desk.engine_of`): a workspace at `.neuronium/staff/<id>/` with its runs,
  documents, notes and journal; the employee's folder as the project; the config with its model, its MCP servers and APIs
  alone, and without plug-ins, the desktop, channels and the project's instruction files. It is made when first needed and
  made anew after the employee changed; a run that is going keeps the one it began in. What `reads` shares comes through
  one tool, `company_search`, which returns passages of documents and never another employee's notes or files.
* **One pure function decides**: `access.decide(who, employee, action, roles, used, people)` returns *allow*, *ask* (and
  whom) or *deny* (and why). It is asked before a run and, as `ToolRegistry.gate`, before every call of the employee's
  tools: the gate may refuse a call or turn it into a question to named people, and can never loosen the permissions.
  `tests/test_company_access.py` is its table.
* **Whose run it is** travels with it as `harness._person`, an opaque id. Notes, episodes and cases of one person's runs
  are found in that person's runs only; the files others sent and another run's spilled outputs are not there for its file
  tools. `harness.max_total_tokens` ends a run where the person's day ends.
* **A yes is a row**, not a callback: `approvals` in `company.db`. The run waits (time that is not counted as the run's),
  every surface that reaches an approver shows it, one `UPDATE` takes the first answer, and the rules are asked once more
  before the call goes ahead. So a yes may come from another process: a run started over the API is allowed in Slack.
* **Preferences** go into the run's context after the task's own rules and say that they are under them
  (`prompts.person_preferences`). Only the step that writes the answer is shown them (`Ctx.wishes`): a letter a plan
  writes on the way is for somebody else. The planner is told of them so that it plans nothing against them, and that
  they belong into no step. They are left out of what others may read: exports, comparisons and the API's view of a run.
* **A question waits only while its run is there.** Whoever lists what waits, or answers it, first has the runs of other
  processes looked at (`Desk.settle`): what a run asked whose process died is taken back, and no yes is kept for it.
* **People's names and ids are in `company.db` and nowhere else.** A run, its trace and the journal name a person by an
  opaque id, so "forget me" has one place to forget the name, and their words are blanked where they were kept.
* **Its own open model** ([OWN-MODELS.md](OWN-MODELS.md)): `export_work` writes an employee's rated runs as the family's
  journal and trajectories, which Syntropy reads; a fifth of the questions stays back, and `compare_models` measures on
  what never went out; `switch_model` changes the model when the new one did no worse, or by force with a reason, and
  `roll_back` undoes it.

## Channels: Telegram

`neuronium telegram run` puts the engine in a Telegram chat (`channels/telegram.py`, standard library only). It
reads its messages by long polling (`getUpdates`), so it needs no public address and runs on a laptop behind a
router.

* **Who.** Only the Telegram user ids in `channels.telegram.allow_users` reach the engine; an empty list lets
  nobody in. `neuronium telegram pair` (or `run` with nobody allowed yet) prints a one-time code, valid ten
  minutes, whose hash alone is kept: whoever sends `/start <code>` is added to the list in `config.json`. A
  stranger is told their id once a day (`deny_reply`), and nothing they send is kept or run. In a group the bot
  reads only what is said to it (a mention or a reply).
* **A message is a task.** It runs as `engine.run` with `engine` as its mode. One chat's messages run in order;
  different chats in parallel. "Typing…" shows while it works. A forwarded message is given as someone else's
  content, not the person's task. A person may start `max_runs_per_hour` runs an hour.
* **The conversation** is every exchange since `/new`. A run's context holds the latest exchanges word for word
  (at most `history`, within about six tenths of `context_tokens`, at about four characters a token; each answer
  cut at 4,000 characters, each turn naming the files given with it), the message replied to, and a summary of
  the older ones: the summarizer (purpose `compact`, `Engine.summarize_chat`) extends `summary.<chat>` in
  `telegram.db` with the turns that left the window, once each, and only when four have left or a quarter of the
  room (until then they stay, word for word); offline or on a failure, the end of the two is kept instead. The
  status says 🗜 while it summarizes. `/new` forgets the turns and the summary.
* **Under an answer** (`r:<run>:<act>`, the buttons kept with the answer in `outbox`, so a restart sends them):
  👍 rates the run 1 (`Engine.feedback`, source `telegram`) and 👎 0; after 👎 the chat's next message is a
  comment on that run, not a task, kept with the rating (a comment, never a `correction`, so a complaint is no
  training output), and 🔁 under the thanks asks the task again with it; *Skip* rates without one. 🔁 *Another
  model* (when `models` lists any) asks the same question of the model chosen, `_model` for that run alone.
  🧩 *Make a skill* (an admin's), under a run that passed in a plan or the tool loop with two steps or more and no
  skill: `Engine.skill_from_run` restates what the conversation up to it asked for, in one request (purpose
  `distill.task`), and crystallizes the run's realized graph as a provisional skill for it, unless a skill that
  near is there already. 🗑 (an admin's) retires the skill the engine learned from the run, which the answer
  names. 🔁 *Try again* under a failure asks the question again. A press that asks again is queued as a message.
* **The status** has ⏹ *Stop* (`r:<run>:c`), which cancels the run as `/stop` does. Either answers with what the
  task did ("⏹ Stopped. Done so far:" and the steps done, or the actions taken), with ▶️ *Continue* (`r:<run>:p`,
  `Engine.resume`; the continued answer takes the stopped one's place) and 🔁 *Try again*. A
  question the run asks with choices shows them as buttons (`q:<n>`); the first answer wins.
* **A message while a task runs** ([docs/TELEGRAM-UX.md](TELEGRAM-UX.md), section 6). From the person who asked the
  running task, it goes into it (`Engine.steer`), after a voice message is heard and a file kept; the update is
  `steered` in `telegram.db`. "➕ I will take this into account" comes at once, with ⏭ *Separately*
  (`v:<update>:s`: `Engine.unsay`, and it waits its turn as a task of its own) and 🔄 *Start over with this*
  (`v:<update>:r`: the run is cancelled, leaves no turn, and the task is asked again with every addition). The
  status says "➕ Taking into account: …" when the run reads it (`person.heard`). When the run ends, what it read is
  `done` and kept in the turn's question ("(Added during the task: …)"); what it did not read waits its turn as a
  task of its own, and the ➕ says so; after ⏹, what it did not read goes on with ▶️ instead, and a message
  written after ⏹ is a task of its own. Someone else's message in a group, an album, a message for a skill chosen
  with ▶️, and every message with `steer` false wait their turn. A `steered` update a crash left runs as a task of
  its own at the next start.
* **A person's yes.** The bot is the engine's approver. A tool call the permissions put to a person is asked in
  the chat whose run made it, with the buttons *Allow*, *Always* (for this process) and *Deny*; an allowed person
  answers (only an `admins` one, when the list names any), the first answer wins, and no answer in
  `approval_timeout` seconds is no. A chat's `/mode` (an admin's command) answers for it: `auto` yes, `read-only`
  no. A question a run asks is sent to the chat, and the chat's next message answers it, until `approval_timeout`
  or until the run no longer waits for it: once the run has ended, the next message is a new task again
  ([Asking the person](#asking-the-person)). A request from a run no chat started is refused. *Always* is saved: the tool joins `permissions.allow` in the config.
* **What it is doing.** A task's first message is a status, edited every `status_every` seconds from the run's
  events: what it does now (searching the web for …, reading a file, running a command, checking the rules or
  the result), up to four things it did, the time it has taken, the actions so far and a spinner. A "this waits
  its turn" notice becomes that task's status. The status is deleted once the answer is sent; one a crash left on
  screen is deleted at the next start. `status_every` 0: no status, "typing…" alone.
* **Voice and files.** A voice message (or an audio file with no caption) is turned into text by the `speech`
  model (`models/speech.py`: any OpenAI-compatible `/audio/transcriptions`; OpenAI, Groq or a local server) and
  run as the task; the status shows what was heard. A document, photo or video is fetched (Telegram lets a bot
  fetch 20 MB) and kept in the project folder under `telegram-files/<chat>/<date>/` (a taken name gets a number),
  where the file tools reach it, for `keep_files_days`; the task names each file with its size. A file with no
  caption waits for the next message, which is its task; an album is one task. The model sees no image: a photo's
  note says so. `send_file` (risk `internal`, added by the bot) sends a project file to the chat the run came
  from, at most 50 MB; the context of a chat's run says it exists.
* **Commands** never reach a model: `/start`, `/help`, `/new`, `/stop` (cancels the running task), `/status`,
  `/files` (`/files clear` deletes them), `/mode`, `/settings`, `/model`, `/tools`, `/skills`, `/folder`.
  `/new/project` is text, not a command. The keyboard at the bottom (🆕 New conversation, ⚙️ Settings, in either
  language) is `/new` and `/settings`; it comes with `/start`, `/help` and `/new`, and once in a line of its own
  before the first task of a chat that has not got it (`kb.<chat>`: a message has either an inline keyboard or
  this one). `/new` also forgets the files waiting for a task, a skill chosen to use, the summary and a 👎 waiting
  for its comment; the chat's settings stay.
* **The settings** (`/settings`, an admin's): one line a menu (model, tools, skills, folder, actions, memory),
  each opened in the same message with ⬅️ Back. `/model` chooses one of the config's `models` (or the default) for
  the chat's runs (`_model`, see the router); `/mode` with no word is ask · auto · read-only as buttons, kept in
  `telegram.db` across a restart; the memory screen counts documents and notes and reads the chat's folder.
  ▶️ beside a skill in `/skills` shows what it does: the chat's next message runs it (`Engine.run(skill=…)`, the
  message also given to any other input it reads), or ▶️ Run as it is runs it on its description, queued like a
  message with an id below zero.
* **A chat's tools, skills and folder** (an admin's, with buttons). `/tools` lists switches, eight a page with
  ◀️ n/m ▶️: the tools that go together are one switch (the web's, the files', commands and Python, memory,
  records, `send_file`, an MCP server's, a coding agent's), any other tool one of its own. `/skills` lists the
  skills that are not retired (🧪 one on trial). `/folder` walks the project's folders (none hidden, none in
  `node_modules` or a virtual environment, no link out of the project) and chooses one; `/folder <path>` and
  `/folder off` say it in words; 📚 reads the chosen folder into memory in the background. A press is
  `m:<t|s|f>:<action>:<n>`, the item named by its place in what the menu last showed (kept in `telegram.db`, so a
  press from an old menu is said to be out of date). The choice holds the chat's runs: `_tools_off` (the tools
  under the switches that are off), `_skills_off` and `_within` (the folder) in the harness, inherited by
  sub-agents and kept with a continuation; the run's context names what is off and the folder. A file sent to a
  chat with a folder is saved in it.
* **Nothing lost, nothing twice.** Each message is written to the workspace's `telegram.db` before the offset
  moves past it, and each answer is written, with its message marked answered, before it is sent. After a crash a
  message not yet answered runs, and an answer not yet sent is sent, once; a message Telegram sends again is not
  run again. One process reads a bot at a time (a lease in the file; Telegram's own 409 says the same). What it
  keeps is forgotten after 30 days. A `telegram.db` of an earlier version gets the columns it lacks
  (`history.files`, `outbox.buttons`) when it opens.
* **What leaves.** The bot's token is in the variable `token_env` names and is replaced by `<token>` in every
  error; the values of the environment's secrets and the token are replaced by `[hidden]` in all it sends.
  Answers are Telegram HTML made from Markdown, sent as plain text if Telegram refuses the markup, cut between
  paragraphs into parts and sent as `answer.md` when longer than three parts. Telegram's 429 is waited out
  (`retry_after`), a 5xx is tried again.

With employees, `CompanyBot` (`telegram_office.py`) is this same bot with the company beside it: whoever may use the
workspace's own agent writes to it as before, everybody else the company knows reaches the employees alone, through the
`Office` below.

## Channels: Slack, and what messengers share

`office.py` is the conversation with the employees, the same in every messenger: who writes, which employee answers, what a
button means, who is asked for a yes. It knows no messenger. A `Line` (`line.py`) brings what was written and pressed, and
sends, edits and fetches; `TelegramLine` and `SlackLine` are the two there are. A place (a private chat, a group, a thread)
has two queues: the first takes each message as it comes (a word of the bot's own, the answer to a question, an addition
to the running task, else a task), the second does the tasks in order. Each message is kept before it is confirmed, each
answer before it is sent, in `company.db`, so a restart loses nothing and answers nothing twice. The office decides nothing
about rights: it asks the company for every press anew, so a button gives nobody a right they do not have.

`neuronium slack run` serves it in Slack (`slack.py`, standard library only):

* **Socket Mode.** `apps.connections.open` gives an address; `websocket.py` opens it (RFC 6455: masking, fragments, ping
  and pong, close; through an HTTPS proxy too). Every envelope is confirmed as soon as what it brought is kept, well inside
  Slack's three seconds. When Slack asks for a new connection, the old one is closed once the new one is open; a lost one
  is opened again after a wait that grows. An event Slack sends again is known by its channel and time.
* **Where.** Direct messages, and mentions in a channel, answered in the thread; a thread is one conversation. Bots and
  its own messages are passed over.
* **Sending.** A status edited in place and paced, `Retry-After` obeyed; Markdown turned into Slack's own marks with `&`,
  `<` and `>` escaped, so nobody's words become a mention or a link; long answers in parts or as a file. Files go out
  through `files.getUploadURLExternal` and come in from Slack's private addresses with the bot's token, which goes to
  Slack's own hosts only; a sign-in page in place of a file is told for what it is (a right is missing).
* **One process an app** (a lease in the file): Slack gives each event to one connection only.

## Configuration

`.neuronium/config.json` is merged over these defaults. `neuronium config show` prints the effective config.

| Section | Keys (defaults) |
|---|---|
| `model` | `provider` (`offline`; `openai`, `openai-compatible`, `vllm`, `sglang`, `llamacpp`, `ollama`, `lmstudio`, `anthropic`), `name`, `base_url`, `api_key_env`, `timeout` (0: 600 s for an answer of a model on your own server, 120 s for others), `retries` (3), `json_mode` (true), `max_tokens` (2048), `context_window` (none: the window in tokens, which sets the loop's compaction threshold), `temperature` (0.0 for OpenAI-compatible endpoints, none for Anthropic; `null`: none), `token_param` (`max_tokens`), `cache` (true, Anthropic), `vision` (false: true shows the pictures `fs_read` reads to the tool loop's model, and a role without it is told a picture's name instead); optional: `top_p`, `seed`, `stop`, `reasoning_effort`, `extra` |
| `roles` | `{role: {…}}`: any key of `model`, per role; a role on another provider inherits nothing (see [Models and roles](#models-and-roles)) |
| `embeddings` | `provider` (`hashing`), `dim` (1024), `name`, `base_url`, `api_key_env`, `min_similarity` (0.2 for hashing, 0 for models) |
| `harness` | `engine` (`auto`), `strategy` (`cot`), `k` (3), `verify` (true), `refine` (true), `check_rounds` (1: how many times an answer goes back to work, in the tool loop and in a plan, when its check fails; 0: a failed answer is only reworded), `max_depth` (1), `max_ops` (12), `max_total_ops` (60), `max_llm_calls` (80), `max_seconds` (900), `max_total_tokens` (0: no limit; else the run ends there, with an answer from what it has), `max_replans` (1), `max_edits` (3), `max_turns` (0: no cap; the budget stops the tool loop), `parallel` (4), `tool_top_k` (12), `tool_show_all` (24), `max_rows` (1000: the longest list a step that calls a tool goes over), `use_memory`, `use_cases`, `use_playbook` (true), `skill_threshold` (0.55, or `"auto"`), `context_tokens` (0: the loop's transcript from the model's `context_window`, else 24000; the rest 24000), `max_foreach` (20), `fast_path` (true), `search_after_all` (true: a plan whose answer is that nothing was found, where a web tool may be used and none was, goes on in the tool loop), `link_sources` (true: an answer drawn from web pages that links too few of its facts gets the links to the pages the run read, in one call), `checklist` (`given`, or `auto`), `improve_target` (1.0), `improve_max_iter` (3), `improve_patience` (1), `skill_tokens` (1200), `skill_judge` (false), `skill_judge_band` (0.15), `guard` (false; true, or a list of tool names), `rules` (""), `guard_checklist` (true), `guard_code` (false: the checklist's conditions as tests evaluated with no model), `checklist_dir` (""), `confirm_writes` (false; true, or a list of tool names), `verify_after` (`any`, `tools`, `writes`), `write_model` (false: true asks the `writer` role's model again for a loop turn that changes something), `cascade` (false: true asks the `cascade` role's model again for a loop turn whose answer has a fault of form), `shell_env` (none: the environment variables `shell` and `python` may see beyond the usual few), `tool_timeouts` (`{"default": 300}`: seconds a tool with no time limit of its own may take; a tool's own entry wins; 0: none), `instructions` (`["AGENTS.md", "NEURONIUM.md"]`: the project's instruction files the tool loop's system prompt ends with; `[]`: none), `instructions_chars` (32000), `environment` (true: the tool loop's first user turn states the date, the folder, the system and the permission mode, and a run past an hour is told the time once an hour), `read_before_edit` (true: in the tool loop a file that exists is changed only after the run read it, and while it is as read), `hook_continues` (3: the times a subscription's `on_stop` may send the tool loop on, per run), `step_retries` (5: the times a tool loop step whose model call failed in a passing way is asked again), `ask_person` (true: the tool loop's top run may ask the person a question when someone can answer), `ask_wait` (120: seconds a question is waited for before the run goes on; a plan's `human` step too), `steps` (true: the tool loop's model may keep a list of the steps it works by, which shows what is ahead), `changes` (true: the run's answer says which files it changed in the working folder), `transcript` (true: the tool loop writes its conversation before each request and each call that acts before it runs, so a run whose process died can go on), `max_windows` (10), `max_continues` (2), `max_tokens_cap` (8192), `input_chars` (48000) |
| `ingest` | `extract` (`auto`), `chunk_chars` (1200), `overlap` (150), `max_llm_chunks` (200), `max_file_bytes` (5 MB) |
| `memory` | `episodes` (true), `rag_types` (`chunk`, `note`), `links` (true), `link_seeds` (5) |
| `trace` | `full` (true), `max_chars` (20000) |
| `resume` | `auto` (false: `neuronium serve` continues by itself the runs it finds interrupted when it starts, once, and again only after a continuation that finished a turn), `max_auto` (3) |
| `permissions` | `mode` (`ask`), `allow`, `deny` |
| `mcp_servers` | `{name: {command, args, env}}` |
| `apis` | `{name: {method, url, headers, params, description, risk}}`: a service as a tool of the agent |
| `connections` | `{name: {hosts, headers, query, basic}}`, or `{name: {app, how, values, scopes}}` as `neuronium connect` writes it: how the steps of a process sign in to a service ([BY-HAND.md](BY-HAND.md#requests-to-other-services), [APPS.md](APPS.md)) |
| `files` | `keep_days` (30): how long the files that pass between the steps of a process are kept after the last came; 0: always |
| `learn` | `gate` (`eval`), `no_eval` (`low-risk`), `promote_after` (2), `retire_after` (3), `promote_by` (`count`, or `bound`), `promote_target` (0.6), `holdout` (0), `noise_runs` (0), `window` (0), `cost_weight` (0), `auto_skills` (true), `crystallize_min_score` (0.7), `tolerance` (0), `on_feedback` (`auto`), `max_gradients` (8), `max_prompt_rules` (8), `explore` (true), `lesson_min_relevance` (0.15), `baseline_cache` (true), `baseline_cache_hours` (24); not set by default: `gate_cases` (20), `train_on_simulated` (false) |
| `server` | `host` (127.0.0.1), `port` (8765), `token_env` (`NEURONIUM_API_TOKEN`), `approval_timeout` (300) |
| `channels.telegram` | `token_env` (`TELEGRAM_BOT_TOKEN`), `allow_users` (none: nobody), `admins` (none: every allowed user), `mode` (`ask`, `auto`, `read-only`), `history` (20), `context_tokens` (6000), `steer` (true: a message written while the person's task runs goes into it), `max_runs_per_hour` (30), `approval_timeout` (300), `deny_reply` (true), `engine` (`auto`, `plan`, `loop`), `language` (`en`, `ru`, or `auto`: the one each person writes in), `api_url` (`https://api.telegram.org`), `status_every` (3; 0: no status message), `keep_files_days` (30; 0: forever) |
| `channels.slack` | `token_env` (`SLACK_BOT_TOKEN`), `app_token_env` (`SLACK_APP_TOKEN`), `allow_users`, `admins` (none; `TEAM:USER` ids, let in as in Telegram, beside the people of the company), `history` (20), `context_tokens` (6000), `deny_reply` (true), `engine` (`auto`), `language` (`auto`, `en`, `ru`), `status_every` (5; 0: no status message), `api_url` (`https://slack.com/api`) |
| `company` | `approval_timeout` (1800: seconds an employee's action waits for a yes), `keep_days` (30: a messenger's conversations and the files people sent are deleted after so many days; 0: never). People, roles and employees are in `company.db`, not here |
| `agents` | none; `claude` (the tool `claude_code`), `codex` (the tool `codex`), each with `command` (the program's name), `model`, `level` (`edit`; `read`, `full`), `timeout` (1500), `args`, `env` (names passed to the program), `enabled` |
| `search` | `provider` (none; `tavily`, `brave`, `searxng`), `api_key_env` (the provider's usual variable), `base_url` (SearXNG's address), `k` (5), `timeout` (20) |
| `speech` | not set: no voice messages; `provider` (`openai`, `groq`, `local`), `name` (`whisper-1`; Groq: `whisper-large-v3`), `base_url`, `api_key_env` (`OPENAI_API_KEY`, `GROQ_API_KEY`), `language` (empty: detected), `timeout` (120) |
| `identity` | `person` (`local`), `team`, `company`: opaque ids for the journal's actor and scope, never a name or an e-mail address |
| `plugins` | `{name: {use: "module:attr", options}}` |
| `loop_hooks` | `[{name, use: "module:attr", options, required}]`: subscriptions to the agent's events, in order (see Loop mode) |
| `passages` | `backend` (`sqlite`, or `pgvector`), `path` (`passages.db`, in the workspace), `dsn_env` (`NEURONIUM_PG_DSN`: the variable that holds the PostgreSQL connection string), `min_similarity` (the embedder's) |
| `security` | `probe_skill_edits` (true), `max_probes` (8) |
| `processes` | `min_shadow` (5), `drift_window` (10), `repair` (false); what one run may spend, where it is more than the harness's: `max_total_ops` (5000), `max_llm_calls` (500), `max_seconds` (3600), `max_foreach` (500), `max_rows` (5000) |
| `records` | `schema` (none; `demo` or a file), `k` (8), `min_grounded` (0.8), `noisy_at` (0.7) |

These environment variables override the config at load time and are never written back:

* `NEURONIUM_PROVIDER`, `NEURONIUM_MODEL`, `NEURONIUM_BASE_URL`, `NEURONIUM_API_KEY_ENV`;
* `NEURONIUM_EMBED_PROVIDER`, `NEURONIUM_EMBED_MODEL`, `NEURONIUM_EMBED_BASE_URL`;
* `NEURONIUM_PERMISSIONS`.

`NEURONIUM_HOME` picks the workspace. The workspace's `secrets.env` (`NAME=value` lines, written by
`neuronium setup`) sets variables the environment does not.
