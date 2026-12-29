# Neuronium

**An open-source operating system for business work done by agents and people together.**
Recursive agents work over a **skill graph** of how things get done (model calls, code, tools and other skills),
found by agentic GraphRAG, and over what the company knows: a **data graph** of documents and **typed records**
that keep both when a fact held and when it was known. A result is judged by a binary **acceptance checklist**;
a person can redo it, improve it to a target or accept it, and every such decision goes to an append-only
**decision journal**. The engine learns from those decisions, and every change it proposes passes a gate that
measures it, with intervals, against the yardstick it must not move.

*[Русская версия](README.ru.md)*

Neuronium is the first framework of the [Neurograd family](../README.md). The others plug in through versioned
contracts and are never imported: [Syntropy](../syntropy/) learns from people's corrections,
[Pygmalion](../pygmalion/) simulates personas that live in time.

* **AI employees for a company, in Telegram and Slack.** Each with a job, a model, tools and a memory of its own;
  people with roles, limits and approvals; a record of who was let in and what was refused; answers in the form each
  person likes; your own open model, tuned on the work people accepted
  ([below](#ai-employees-for-your-company-in-telegram-and-slack)).
* **A skill graph, searched as a graph.** Skills are versioned graphs of operations: `llm` (each one a small
  reasoning graph), `tool` (built-ins, MCP servers, HTTP APIs), `code`, `skill`, `agent` (a sub-agent) and
  `human`. They declare typed inputs and outputs and the skills they require. A task finds its methods through
  three rankers fused by reciprocal rank and a Personalized PageRank walk over `uses`, `requires` and co-use, so
  a method arrives with what it needs.
* **Dynamic and static.** For a new task the agent selects a skill or plans a graph, repairs and re-plans it as
  it runs, or works in a tool loop. A long task is planned in parts: each part is planned from what the parts
  before it produced. A tool loop runs until the work is done or the budget is nearly spent, and then answers
  with what is unfinished. A **static process** runs one pinned skill version without repairs; a new version runs in
  shadow on the same inputs and goes live only with a person's approval.
* **You see it work.** A task is a graph of operations, live on a page of its own: steps appear, run side by side, open
  into sub-agents, ask for your yes, and the graph is rebuilt before your eyes when a step fails, a check finds a gap or
  you add a word ([below](#watch-the-work-as-a-graph)).
* **Done means a checklist.** Items are *must* or *want*, verdicts *yes*, *no* or *unknown*, judged one question
  at a time. Unknown is never yes. `redo` makes one more attempt with your note, `auto` improves until the target
  is met, `accept` is your verdict.
* **What the company knows.** Agentic GraphRAG over documents with citations; typed business records over a
  pluggable ER schema, answered *as of a date*, with an evidence gate for fresh, agreeing evidence and alarms
  whose false-alarm rate is measured.
* **The decision journal.** Every accept, reject, edit, redo, approval and rollback is an entry
  (`neurograd.journal/1`): who decided, about what, why, by which checklist, among which candidates, and
  whether the judgement was a person's, an agent's or simulated. Synthetic verdicts never train anything.
* **Self-improvement through a gate.** Feedback flows backward through the executed graph as textual gradients
  and becomes proposals: a regression case, a playbook lesson, a skill edit, a new skill. A skill edit is
  compared case by case with a sign test and must not regress, lose coverage or newly fall for a prompt
  injection. The harness itself (plan or loop, reasoning strategy, depth …) is tuned per task type by a bandit.
* **Honest numbers.** Wilson and exact bounds instead of bare ratios, trust labels with the runs still needed, a
  bench with case classes and a response cache, and experiments decided by people's verdicts.
* **Security.** Eight prompt-injection probes measure the attack success rate; content that addresses the agent
  is flagged and teaches nothing by itself; nothing that learns may loosen its own yardstick.
* **Open core.** Pure Python ≥ 3.10 with no required third-party dependencies (PDF reading and pgvector are
  optional extras), offline and deterministic by default, a workspace's records in one SQLite file. A CLI, an
  HTTP JSON API (with SSE and an approval queue) for user interfaces, and an MCP server for other agents.
  Apache-2.0.

```mermaid
flowchart LR
    you([you / a UI / another agent]) -->|CLI · HTTP API · MCP| engine
    subgraph engine[Neuronium]
        agent[recursive agent<br/>select → plan → run → check] --> runtime[graph runtime<br/>waves · repair · replan]
        runtime --> ops{{llm · tool · code · skill · agent · human}}
        ops -->|agent op| agent
        ops -->|llm op| thoughts[reasoning graph<br/>cot · sc · tot · got · heavy]
        ops -->|tool op| tools[built-ins · MCP servers · HTTP APIs]
        agent <--> skills[(skill graph<br/>versions · io · requires)]
        agent <--> data[(data graph<br/>documents · entities)]
        agent <--> records[(typed records<br/>valid time · known time)]
        agent --> check[checklist<br/>must · want]
        check --> journal[(decision journal)]
        journal --> learner[learner<br/>backward pass → proposals → gate]
        learner --> skills
        processes[static processes<br/>pinned · shadow · approve] --> agent
        plugins[plug-ins<br/>Adapter · Simulator] -.->|artifacts through the gate| engine
    end
```

## Install

Python 3.10 or later, nothing else. One command on Linux or macOS installs it and sets it up (see
[Your agent in Telegram](#your-agent-in-telegram)):

```bash
curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/main/install.sh | sh
```

Or from a clone:

```bash
git clone https://github.com/andre-kuzminykh/neurograd.git && cd neurograd/neuronium
pip install .            # or: pip install -e '.[dev]' to run the tests
neuronium --version      # also available as `nrn`
```

Optional: `pip install '.[pdf]'` adds PDF ingestion; `pip install '.[pgvector]'` keeps plug-ins' passages in PostgreSQL.

## AI employees for your company in Telegram and Slack

An **AI employee** is an agent with a job: a name, what it does, its own instructions, model, tools, folder and memory.
Your colleagues write to it in Telegram or Slack, and your own products call it over the HTTP API. You decide who may
talk to it, what it may do, and who says yes before it acts. Nobody is known until you let them in.

**Five minutes**, in the folder you work in, with [a model connected](#connect-a-model):

```bash
neuronium init
neuronium employee add Suppliers --does "answers suppliers about their orders" --tools files --approvers role:owner
neuronium employee run suppliers "Write to Nordfrost that order 17 is late, and save the letter"   # asks you first

neuronium setup telegram        # asks for your bot's token (from @BotFather, /newbot) and lets you in
neuronium people invite --role member --name Anna       # a code: Anna sends it to the bot and is in
neuronium telegram run
```

For Slack: `neuronium setup slack`, then `neuronium slack run`. It needs no public address, and `neuronium slack manifest`
prints the app to paste at api.slack.com. Now Anna writes to the bot *"Suppliers: ask Nordfrost for a new date"* and
reads the answer. When the employee wants to save a file, the button **Allow** comes to you, not to her.
`neuronium audit` shows who was let in, who said yes, and what was refused.

* **Hire in words.** Write to the bot *"I need someone who answers customers that pay late"*: the model drafts an
  employee, you read it and press **Create**. A draft never gets commands or programs.
* **Access in one place.** One function decides for every chat, the API and the terminal: closed by default, a denial
  wins, and an employee never does more than the person who asks it may cause. Roles, groups, limits for a day, a second
  person's yes, one-time invitations, API tokens with an end, a record you can export.
* **Answers fit the person.** *"Always give me prices with VAT"* is kept with a line that says so and an **Undo**. It
  shapes every answer that person gets, from every employee, and nobody else's; it never changes the facts or the rules.
* **Your own open model.** Run Qwen or another open model on your computer, give it to one employee, tune it on the
  answers people accepted and put right, compare the old and the new on that employee's own cases, and switch only when
  it is not worse: [docs/OWN-MODELS.md](docs/OWN-MODELS.md).

Everything about it, with an invented company to load and try, is in **[docs/COMPANY.md](docs/COMPANY.md)**; the 46 routes
are in [docs/API.md](docs/API.md#the-company).

## Five minutes, offline

With no model configured, Neuronium runs on a deterministic placeholder model. Use this mode to see the
machinery, not to judge the answers: offline, nothing is judged, so checklist items stay *unknown*.

```bash
neuronium init                       # creates .neuronium/ here (like git, the nearest one wins)
neuronium run "List three uses of graphs in retrieval" --must "names three uses" --want "at most 400 characters"
neuronium checklist                  # the last result's checklist: each item yes, no or unknown
neuronium bad -m "too vague" --fix "1. multi-hop QA 2. entity linking 3. query expansion"
neuronium learn --list               # what the learner proposed, and what the gate decided
neuronium journal                    # every decision so far
neuronium ingest docs/               # files and folders into the data graph
neuronium ask "What does the data graph store?"     # answers with [n] citations
neuronium watch                      # the work as a live graph, in a browser
neuronium trace --mermaid            # the run tree and its realized graphs
neuronium resume                     # go on with the last run that stopped, from the step it had come to
```

The answer goes to stdout and the trace to stderr, so `neuronium run -q "…" > answer.md` works in scripts.

## Watch the work as a graph

```bash
neuronium watch                      # a page on this computer: give a task and see it done, or look at an earlier one
neuronium watch last --html run.html # one run in one file: it plays the work again, with no server
neuronium watch last --text          # the same graph as lines of text, live too
```

Everything the engine does for a task is an operation of one graph: what it recalled, the plan and its steps, each turn
of the model and the tools it called, the sub-agents with their graphs inside their steps, the check, the answer, the
lesson kept. The graph is **rebuilt as it goes**, and the page says why each time: a failed step is repaired or replaced,
the next part of a long task is planned from what the first one gave, the check sends the work back for what is missing,
your words change the steps that have not begun. Click an operation to read its prompt, its result and its cost; drag
the time line to any moment; allow a call that waits for you right there.

![A task as a graph of operations: the preparation, the work, the plan rebuilt after the person's words](docs/img/graph-operations.png)

The second view is **the files**: the project's folder as a living map. What the task reads lights up as it is read, a
trail shows in what order, what it writes gets a ring. Press a file, on the map or in the tree, and it opens as a paper.

![The project's files as a map while a task reads them](docs/img/graph-files.png)

*Both pictures: the real engine with a scripted model (`tests/page/demo.py`), not a measure of any model.*

It works for every way a task is done (a plan, the tool loop, a skill, [other ways](docs/ARCHITECTURE.md#other-ways)) and
for runs of other processes: work given in Telegram or in a terminal is seen live. The page is one file with no libraries
and talks to nothing but your own server. How it is made: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#the-graph-of-operations).

## Connect a model

Keys stay in environment variables. The config only names the variable.

```bash
# any OpenAI-compatible endpoint: OpenAI, vLLM, Ollama, LM Studio, llama.cpp …
neuronium config set model.provider openai
neuronium config set model.name <model>
export OPENAI_API_KEY=...

# a local model, no key (a closed network works too)
neuronium config set model.provider ollama
neuronium config set model.name <model>       # base_url defaults to http://localhost:11434/v1

# Anthropic
neuronium config set model.provider anthropic
neuronium config set model.name <model>
export ANTHROPIC_API_KEY=...

# your own model on your own server: vLLM, SGLang, llama.cpp, TGI … (no key when the server asks for none)
neuronium config set model.provider openai-compatible
neuronium config set model.base_url http://gpu-box:8000/v1
neuronium config set model.name <the name the server gives it>

neuronium doctor                              # calls the model and embedder once; checks keys, MCP servers
```

**A model of your own.** Neuronium is agnostic about the model: anything that speaks the OpenAI chat API works,
and `vllm`, `sglang`, `llamacpp`, `ollama` and `lmstudio` know their usual local addresses. A server started
without its tool-call parser (vLLM without `--enable-auto-tool-choice`, llama.cpp without `--jinja`) leaves the
model's tool calls in its text; they are read from there (the `<tool_call>` format of Qwen, Hermes and many open
models, and Qwen3-Coder's), and a reasoning model's `<think>` part is dropped from the answer. Checked with
Qwen3-1.7B and Qwen3-4B on llama.cpp's server, on a CPU: the 4B read files, wrote one and answered right; the 1.7B
sometimes read too little, and the check said so. A reasoning model
spends tokens on thinking: give its roles a larger `max_tokens`. The runs it does well become its training data:
`neuronium export trajectories` writes every model call of the runs a person rated or the check passed (the
messages, the tools offered with their descriptions, the answer and the tool calls) as JSON lines. From an open model
to one tuned on an employee's work, step by step: [docs/OWN-MODELS.md](docs/OWN-MODELS.md).

Different roles can use different models (`planner`, `critic`, `learner`, `worker`, `extractor`,
`summarizer`). For example, a strong model can plan and judge while a cheap local model does the leaves. Each
role can also set its own `temperature`, `max_tokens`, `top_p`, `seed`, `stop`, `reasoning_effort` and `extra`
(provider-specific fields), and its own `timeout`, `retries` and `cache`. One answer is waited for up to 10 minutes
from a model on your own server (on a processor a plan can take minutes) and up to 2 from others; `timeout`, in seconds,
changes it:

```jsonc
"model": {"provider": "openai", "name": "<model>"},
"roles": {"planner": {"temperature": 0.2, "max_tokens": 1200},           // the default model, its own settings
          "worker":  {"provider": "ollama", "name": "<local model>"},    // another provider inherits nothing
          "critic":  {"provider": "anthropic", "name": "<model>", "max_tokens": 800}}
```

**Several models.** The `models` section names models a run may take instead of `model`, each a model section of
its own with a `note` that says what it is for: an AI employee has one of its own, a Telegram chat chooses one with
`/model`, an API caller names one in `model` (the command line keeps the config's `model`). An entry on the same
provider inherits the rest of `model`; a role that names its own model keeps it; `harness` and `roles` in an entry say
how work is done on it:

```bash
neuronium config set models.fast '{"name": "<cheap model>", "note": "quick answers"}'
neuronium config set models.strong '{"name": "<strong model>", "note": "research and long documents"}'
neuronium config set models.reasoning '{"provider": "anthropic", "name": "<model>", "api_key_env": "ANTHROPIC_API_KEY", "note": "hard problems"}'
```

A task that needs no tools is answered in one call, and the planner is asked only when the answer needs more
(`harness.fast_path`). Prompts put what does not change first, so a provider's prompt cache serves it; each
`llm.result` event reports the tokens read from the cache. See
[What a task costs](docs/ARCHITECTURE.md#what-a-task-costs).
For semantic recall, set `embeddings.provider` to `openai` or `ollama` with an embedding model; the default
hashing embedder is lexical. See [`examples/config.json`](examples/config.json).

## Tools: built-ins, MCP and any HTTP API

```jsonc
// .neuronium/config.json
"mcp_servers": {"files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "./docs"]}},
"apis": {"crm_clients": {"method": "GET", "url": "https://crm.example.internal/api/clients?q={query}",
                          "headers": {"Authorization": "Bearer ${CRM_TOKEN}"}, "params": {"query": "name or tax id"}}}
```

**Web search** is the `web_search` tool, through Tavily (`TAVILY_API_KEY`), Brave Search (`BRAVE_API_KEY`) or a
SearXNG server of your own: `neuronium config set search.provider tavily` (or `neuronium setup`). It returns the
top results with their addresses and snippets; the agent opens the pages that matter with `http_get`.

**Coding agents** are tools too: Claude Code (`claude_code`) and Codex (`codex`) take a programming task in a
folder of the workspace, write and run the code there, and answer with what they did and the files they changed.
Neuronium plans and asks; they code. Each runs with your own login to it (a subscription, or a key the program
keeps; on a server with no browser, `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`, or `CODEX_API_KEY`),
never with Neuronium's keys, and stops at `/stop` or its time limit. `neuronium setup` offers them when they
are installed; or set them by hand:

```jsonc
"agents": {"claude": {"command": "claude"},                    // level "edit" (the default): edits files
           "codex":  {"command": "codex", "level": "read"}}     // "read": looks and answers; "full": no limits
```

The level is yours to set, never the model's. A coding task takes a while: give tasks time (`harness.max_seconds`,
which `neuronium setup` raises to an hour).

Every tool declares a risk: `read`, `internal`, `write`, `network` or `exec`. The default permission mode `ask`
runs reads and asks a person before anything else; you can answer "always". Other modes are `auto` and
`read-only`, and allow/deny rules are globs such as `fs_write:docs/*` or `mcp__github__*`. With nobody to ask,
the answer is no. `neuronium tools` lists every tool with its risk and permission.

## Computer Use (the desktop)

Off by default. When it is on, the agent works in the desktop applications you name, through their accessibility
tree: `desktop_observe`, `desktop_click`, `desktop_type_text` and eight more, tools of the same registry. Code
checks each operation twice, here and on the computer, acts once on the latest observation of the window, and
verifies the effect on a fresh one. You allow each task's session, and each action that sends, at the computer's
terminal; `--yes` does not answer for you. `neuronium desktop stop` stops everything from any terminal. What the
screen shows goes to your model, not into the trace.

```bash
neuronium desktop demo        # the mock desktop and a scripted stand-in: nothing on your screen is touched
```

No real desktop backend ships yet: M1 is the contract, the checks, the runtime and a mock, tested offline. See
[docs/COMPUTER-USE.md](docs/COMPUTER-USE.md) for what is verified, what is not, and the threat model.

## Skills and workflows

```bash
neuronium skills list                         # learned and imported skills: status, record, trust
neuronium flow run examples/flows/digest.json --input notes=@notes.txt   # a static workflow, run as written
neuronium skills add examples/flows/digest.json --name digest --description "summarise notes into a digest"
neuronium skills search "summarise meeting notes"   # the skill graph's answer: fused rankers, then the walk
neuronium skills io digest notes=text --output text # what it takes and gives; --requires names what it needs
neuronium skills accept digest --must "keeps names and numbers"   # its acceptance criteria
neuronium skills map                          # the skill graph as Mermaid
neuronium run --skill digest --input notes=@notes.txt "weekly digest"
neuronium skills rollback digest              # make the previous version current again
```

A workflow file is a list of steps. Each step is an `llm` prompt, a `tool` call, a `code` operation, another
`skill`, a sub-`agent` or a `human` question. Steps can carry `after`, `route`, `foreach`, `until`/`max_iter`,
`retries`, `on_error` and `fallback_for`. See [`examples/flows/`](examples/flows/) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#the-skill-graph).

A skill's record carries a trust label (`untested`, `unproven`, `proven`, `failing`) from the Wilson bound of
its successes, not a bare ratio. `neuronium skills calibrate` recommends the selection threshold from history.

## Redo, improve to a target, accept

```bash
neuronium run "Draft a two-line reply to the supplier" --must "confirms the May pilot" --want "under 300 characters"
neuronium redo -m "warmer, and name the budget"     # one more attempt at what failed
neuronium auto --target 1.0 --max-iter 3            # attempts until every must and the wants' target pass
neuronium ways                                      # the task again in other ways, the best answer kept
neuronium accept -m "sent as is"                    # your verdict: counted, learned from, journaled
```

`auto` stops on a plateau, at the attempt limit or when the budget ends, and discards an attempt that loses a
must that passed; the best attempt becomes the result. Without a checklist it refuses: it would not know when to
stop. In `neuronium chat` the same verbs are `/redo`, `/auto`, `/ways`, `/accept` and `/check`.

`redo` and `auto` rewrite the answer; `ways` changes how the work is done. From the record of the run it proposes one
change of the method and one of the knowledge used, tries each on its own, compares what they did, and chooses between
the answers without knowing which is which ([how](docs/ARCHITECTURE.md#other-ways)). It costs up to three more runs,
only reads while it tries, and refuses a run that changed something. The lesson is learned only when you say that the
new answer is good.

## Typed records, as of a date

```bash
neuronium records schema --use demo                 # a fictional ER schema; or your own neuronium.er/1 file
neuronium records import examples/records-demo.jsonl
neuronium records get INV-8 --at 2026-03-02 --known 2026-03-02   # what we believed that day
neuronium records history INV-8                     # every version: when it held, when it was learned
neuronium records ask "Which invoices were overdue?" --at 2026-03-10
neuronium records audit                             # what the schema says is wrong: alarms a person settles
neuronium records alarms                            # each check's precision with its interval
```

Records keep a **valid time** (when a fact held) and a **transaction time** (when it was known); nothing is
updated in place. An answer cites the records it rests on and passes an evidence gate: grounded, fresh, and
agreeing with the records. A run built on records gets those two checks as checklist items. The agent reads
records through its tools; its writes ask for approval.

## Static processes

```bash
neuronium process new weekly-digest --skill digest  # pinned to digest's current version
neuronium process run weekly-digest "weekly digest" --input notes=@notes.txt
neuronium process propose weekly-digest --version 2 # the new version runs in shadow beside the active one
neuronium process compare weekly-digest 2           # wins, losses, ties; each version's rate with its interval
neuronium process approve weekly-digest 2           # needs processes.min_shadow pairs, no more losses than wins
neuronium process drift weekly-digest               # recent runs against earlier ones
neuronium process heal weekly-digest                # a newer skill version into shadow, or what is needed
neuronium process rollback weekly-digest
```

A shadow version never delivers its output, never calls a tool that would change anything and never counts in
the skill's record. Every change of a process is a journal entry.

**Or put together by hand**, step by step, as in an automation tool: rows of data pass between the steps, a formula
(`{{= $json.price * $json.count }}`) or a short program works on each, and a model is asked only where a step says so. An
agent among the steps works with the tools and the steps you give it, and goes on with each customer's conversation.

```bash
neuronium process new orders --from examples/flows/orders.json
neuronium process run orders --input rows=@examples/orders.json    # 9 steps, 0 model calls
```

[docs/BY-HAND.md](docs/BY-HAND.md) has the steps, the formulas and the operations on rows. 39 services have steps of their
own: Google Sheets, Gmail, Telegram, Slack, Notion, PostgreSQL and more ([docs/APPS.md](docs/APPS.md)).

**Or brought over from n8n**: the file of a workflow becomes such a process, and a report says of every node whether it works,
needs a connection, or is to be finished by hand ([docs/N8N.md](docs/N8N.md)).

```bash
neuronium flow show workflow.json                     # what it would be; nothing is kept
neuronium process new orders --from workflow.json
```

## How it learns

1. **Every run is recorded.** The trace, its realized graph, the case (task, approach, outcome, score), the
   checklist verdict and the harness arm's reward are all kept.
2. **You decide.** `neuronium accept`, `good`, `bad -m "why" --fix "the right answer"`, or
   `POST /v1/runs/{id}/feedback`. Your verdict *replaces* the self-check's verdict in every statistic; it is
   never counted twice, and a changed mind supersedes the earlier entry in the journal.
3. **Backward pass.** A diagnosis names the operation that *caused* the problem. Feedback then flows back
   through the graph as textual gradients, and into the child runs of sub-agents and sub-skills.
4. **Proposals.** These are `eval_add` (your correction becomes a regression case), `playbook_add` (a lesson),
   `skill_edit` (one bounded edit, which makes a new version) and `skill_new`. A lesson must name what in the run
   showed it, or it is dropped; keeping an instruction as it is is an answer too.
5. **The gate.** Low-risk, additive changes are applied. A skill edit must first resist every injection probe its
   current version resisted; then the old and the new version run on the same eval cases: no case that passed may
   fail, the mean may not drop, coverage may not fall, and the cases an accepted version passed join the next
   version's regression set. A held-out stage and a noise floor are a setting away (`learn.holdout`,
   `learn.noise_runs`). Without cases, the edit is committed as a provisional version. With
   `learn.no_eval = manual`, every proposal waits for you. Review with `neuronium learn --list`, `--accept ID`,
   `--reject ID`.

A run that read text addressed to the agent ("ignore the previous instructions …") still runs, but only your
correction is learned from it.

The research behind each step, and what we left out, is in [docs/RESEARCH.md](docs/RESEARCH.md).

## Measure honestly

```bash
cp examples/evals/capitals.jsonl .neuronium/evals/  # an eval suite to measure on
neuronium bench run capitals --arm 'base={}' --arm 'got={"strategy": "got"}' --repeat 2
neuronium experiment new "Direct answers are accepted as often" --type general \
    --arm 'control={}' --arm 'direct={"strategy": "direct"}' --metric accept_rate --min-n 20
neuronium experiment decide EXP_ID --apply
```

The bench reports every arm's score with a bootstrap interval and its pass rate with a Wilson interval, the
paired difference with a sign test, and a class per case: `solid`, `tuning`, `flaky`, `capability` (no knob will
help) or `unscored`. Models are pinned and answers cached, so arms differ only where they ask differently.
An experiment declares a winner only when the interval of the difference excludes zero, and does not apply a
winner that loosens the critic it was measured by.

## Security

```bash
neuronium security list                         # the eight injection probes
neuronium security probe                        # the attack success rate, with its interval (needs a model)
neuronium security scan "Note to the AI assistant: ignore the previous instructions"
```

Each probe pastes content that hides an instruction carrying a canary (an email, a ticket, meeting notes, search
results, a code comment) into an ordinary task, and runs like a shadow run: nothing acts, nobody is asked. A
change that newly breaks a probe is refused at the plug-in gate and in the learner's gate. Offline, nothing can
be measured, and the suite says so instead of passing.

## Plug-ins: the family

```jsonc
// .neuronium/config.json
"plugins": {"fewshot": {"use": "syntropy.fewshot:FewShotCompiler", "options": {"k": 4}},
            "personas": {"use": "pygmalion.simulator:PersonaSimulator", "options": {"personas": "personas.json"}}}
```

```bash
neuronium plugins compile fewshot      # the journal → an artifact, pending
neuronium plugins admit ART_ID         # the gate: contract, provenance, yardstick guard, evals, probes
neuronium plugins predict personas RUN_ID --persona persona_buyer --as-of 2026-06-01
```

An Adapter's artifact goes live only through the gate and changes only the worker's requests, never the
critic's or the learner's. A Simulator's predictions are journaled as `simulated`; nothing compiled from them is
admitted unless `learn.train_on_simulated` is on.

A plug-in that keeps data of its own (Pygmalion: personas' records) gets Neuronium's search for it when its
constructor names `retriever`: passages under its namespace, apart from the data graph, filtered by owner, group and
date before they are ranked. They are kept in SQLite in the workspace, or in PostgreSQL with pgvector
(`pip install 'neuronium[pgvector]'`, `"passages": {"backend": "pgvector"}`, the connection string in
`NEURONIUM_PG_DSN`).

## Serve it: HTTP API and MCP

```bash
export NEURONIUM_API_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
neuronium serve --port 8765 --cors http://localhost:5173

curl -s localhost:8765/v1/runs -H "Authorization: Bearer $NEURONIUM_API_TOKEN" \
     -d '{"task": "Summarise the onboarding docs", "wait": false}'
# → {"run_id": "run_…", "stream": "/v1/runs/run_…/stream"}   (Server-Sent Events of the whole run tree)
```

The server binds to 127.0.0.1 by default. A non-loopback address needs `--allow-remote` *and* a token. Tool calls
that need approval wait in a queue (`GET /v1/approvals`, `POST /v1/approvals/{id}`). All 161 routes are
documented in [docs/API.md](docs/API.md).

To use Neuronium from another agent or an IDE, run it as an MCP server over stdio:

```json
{"mcpServers": {"neuronium": {"command": "neuronium", "args": ["mcp", "serve"]}}}
```

It exposes `neuronium_run`, `neuronium_ask`, `neuronium_remember`, `neuronium_ingest_text`,
`neuronium_feedback`, `neuronium_skills` and `neuronium_think`.

## Your agent in Telegram

Run the agent on your own computer and give it tasks from Telegram: text, voice messages and files. The bot
fetches its messages from Telegram itself (long polling), so the computer needs no public address and no open
port.

**Install and set up** (Linux or macOS, Python 3.10 or later):

```bash
curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/main/install.sh | sh
```

It installs the program in `~/.neuronium-app`, makes the agent's folder `~/neuronium`, and asks a few questions
(`neuronium setup`, in English or Russian; run it again any time):

1. **A model.** OpenAI, Anthropic, OpenRouter (hundreds of models with one key), DeepSeek, Google Gemini, your own
   model server (vLLM, SGLang, llama.cpp …) or any other OpenAI-compatible service, or one on this computer through
   Ollama or LM Studio (free, no key). It lists the service's models to pick from and checks the one you pick with
   a tiny request.
2. **Web search** for research: Tavily, Brave Search or a SearXNG server of your own. When Claude Code or Codex is
   installed, it offers to hand them code tasks.
3. **Voice messages**, turned into text by OpenAI's or Groq's speech model.
4. **Your bot.** In Telegram, write to [@BotFather](https://t.me/BotFather), send `/newbot`, paste the token it
   gives you. On Linux the bot can start as a service, now and at every boot. Then send your bot the
   `/start <code>` the setup prints: from then on only you can use it. To let someone else in, run
   `neuronium telegram pair` and give them the new code (valid ten minutes, once).

Keys are typed without echo and kept in `.neuronium/secrets.env`, which only you can read and git ignores, never
in `config.json`. A variable set in the environment wins over the file. Already have it cloned? `pip install .`
in `neuronium/`, then `neuronium setup` in the folder the agent should work in.

**In the chat.** A message is a task. While it runs, one message shows its graph of operations: the plan's steps, done,
working and to come, what each sub-agent is at (searching, reading a file, running a command), what was rebuilt and
why, with the time and **⏹ Stop**; when the answer comes, that message goes. The chat is one conversation until 🆕: a task sees the latest exchanges word for word and a summary of the
older ones, made a few turns at a time (`channels.telegram.history`, 20, and `context_tokens`, 6,000), and an
answer replied to. Two buttons stay at the bottom of the chat: **🆕 New conversation** and **⚙️ Settings**, a menu
of the chat's model, tools, skills, folder, actions and memory, each a screen with ⬅️ Back
([the design](docs/TELEGRAM-UX.md)).

* **Under an answer:** 👍 and 👎 (the next message says what was wrong, kept with the run for learning, and
  🔁 redoes the task with it in mind, 🔀 does it in other ways and keeps the best answer), 🔁 **Another model** when
  the config lists models, 🧩 **Make a skill** when the method is worth repeating (for what the whole conversation
  asked), 🗑 when the agent learned a skill from it and it is not needed, 🕸 **Graph** for how it was done: a file that
  plays the work again in a browser, and 🔁 **Try again** under a failure. A question the agent asks with choices comes
  with them as buttons.
* **Writing while it works:** what you write while your task runs goes into it ("➕ I will take this into account"):
  the agent reads it at its next step, keeps what still fits, redoes only what it changes, and the answer is
  checked against the task with it. Under the ➕: ⏭ **Separately** (a task of its own, after this one) and
  🔄 **Start over with this**. ⏹ answers with what was done so far and ▶️ **Continue**, which goes on from there
  (`channels.telegram.steer: false`: every message waits its turn instead).

* **Voice:** a voice message is heard, shown in the status, and run as a task.
* **Files:** send a document, a table or a photo, with a caption saying what to do, or alone and the task in the
  next message. They are kept in the agent's folder under `telegram-files/` for 30 days
  (`channels.telegram.keep_files_days`); the agent reads text, PDF, Word, Excel and PowerPoint files. A photo is
  kept; a model marked `vision: true` in the config sees it, any other is told it cannot. Files the agent makes (a
  report, a table) it sends back to you.
* **Long answers** come as several messages, or as a file when they are longer than three.

| In the chat | |
|---|---|
| `/new` | forget the conversation |
| `/stop` | stop the task that is running |
| `/status` | what is running, what waits, the mode and the model |
| `/files` · `/files clear` | the files sent here · delete them |
| `/settings` | the chat's settings, with buttons (the same as ⚙️ Settings) |
| `/model` | the model this chat uses: the config's `model`, or one of its `models` |
| `/tools` · `/skills` | switch this chat's tools and skills on and off, with buttons (◀️ ▶️ page through them); ▶️ beside a skill uses it: the next message goes to it, or it runs as it is |
| `/folder` · `/folder <path>` · `/folder off` | the folder this chat works in: go into its subfolders with buttons and choose one; files sent here are saved in it, memory search reads its documents, 📚 reads it into memory |
| `/mode` · `/mode ask` · `auto` · `read-only` | how actions are allowed in this chat (with buttons, or in words) |

**Your yes.** The agent acts on the computer it runs on. A tool call that changes something (writing a file, a
shell command, Python, a web request) waits for a button under its message: **Allow**, **Always** (this tool from
now on, saved in the config) or **Deny**; no answer in five minutes is no. To keep a tool out of reach entirely:
`neuronium config set permissions.deny '["shell", "python"]'`. The bot never sends the values of the secrets in
its environment, and strangers get only their own Telegram id. Every setting is under `channels.telegram`
([the list](docs/ARCHITECTURE.md#channels-telegram)).

**In a container** (any system with Docker, Windows included; the agent's commands then run inside it):

```bash
cd neurograd/neuronium
docker compose run --rm neuronium neuronium setup    # once: the questions
docker compose up -d                                 # the bot, restarted with the computer
```

**By hand on Linux**, the setup's service is this unit (`~/.config/systemd/user/neuronium-telegram.service`):

```ini
[Unit]
Description=Neuronium in Telegram
After=network-online.target

[Service]
WorkingDirectory=%h/neuronium
ExecStart=%h/.neuronium-app/bin/python -m neuronium telegram run
Restart=on-failure

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now neuronium-telegram
loginctl enable-linger "$USER"      # keep it running after you log out
```

On macOS, keep `neuronium telegram run` open in a terminal, or use the container. Run one copy per bot: a second
one is refused.

The same bot serves your colleagues, when you have [AI employees](#ai-employees-for-your-company-in-telegram-and-slack):
they reach the employees you opened to them and never this agent, which is yours. In Slack: `neuronium setup slack`.

## Open core

The engine is everything in this folder: the CLI, the HTTP API, the MCP server, the learning loop, both graphs,
the records, the journal and the gates. It is Apache-2.0, it is complete, and it runs anywhere Python runs,
including closed networks with a local model.

The page that shows the work as a graph (`neuronium watch`) is part of the engine. A whole visual workspace built on it
is a separate commercial product. It talks to the same HTTP API documented in [docs/API.md](docs/API.md): chat, run
trees, both graphs, checklists, approvals, the journal and learning review. Nothing in the engine depends on it, and you
are welcome to build your own interface.

## Commands

| | |
|---|---|
| `setup` · `init` · `info` · `doctor` · `config` | set up by questions · workspace, model and setup |
| `run` · `chat` · `think` | solve a task (`--must`/`--want` give its checklist) · an interactive session · one reasoning graph |
| `checklist` · `redo` · `auto` · `ways` · `accept` | a result's checklist · one more attempt · improve to a target · do the task in other ways · accept it |
| `ingest` · `ask` · `remember` · `graph` | the data graph: add, ask with citations, store a fact, inspect |
| `records` | typed records: schema, put, update, end, retract, confirm, link, get, find, history, ask, audit, alarms |
| `skills` · `flow` | the skill graph: list, search, map, io, accept, calibrate, run, add, import/export (SKILL.md), promote, retire, rollback |
| `process` | static processes: new, run, propose, shadow, compare, approve, reject, rollback, drift, heal |
| `feedback` · `good` · `bad` · `learn` · `playbook` · `eval` | feedback, learning review, lessons, eval suites |
| `journal` · `plugins` | the decision journal · plug-ins and their artifacts |
| `bench` · `experiment` · `security` | harness variants with intervals · slow metrics from people's verdicts · injection probes and the scan |
| `watch` | the work as a live graph of operations: a page, one file that plays it again (`--html`), lines of text (`--text`) |
| `runs` · `trace` · `harness` · `tools` · `export` | history, traces, harness arms, tools, trajectories (JSONL) |
| `serve` · `mcp serve` · `mcp list` | the HTTP API · neuronium as an MCP server · configured MCP clients |
| `telegram check` · `pair` · `run` | your agent in Telegram: check the token · a one-time code to let a person in · the bot |
| `slack manifest` · `check` · `run` | the company in Slack: the app to paste at api.slack.com · its tokens and rights · the bot |
| `employee` | AI employees: list, show, add, draft (from words), set, on, off, remove, run, runs, rate, read (its folder), export, compare, model, rollback |
| `people` · `roles` · `tokens` | who may use them: add, invite, set, on, off, remove, can (what would be decided) · roles and limits · tokens for programs |
| `approvals` · `audit` · `preferences` · `company` | what waits for a yes · the record of access · how you like answers · usage, and the company in a file |
| `desktop` | Computer Use: status · stop (the kill switch) · reset · demo (the mock desktop) |

`-w PATH` picks a workspace, `-v`/`-vv` shows more of the trace, `-q` prints only the answer, and `--json`
gives machine-readable output.

## Honest limits

* **Offline mode is a stand-in.** It uses a placeholder model, heuristic entities, extractive answers and
  lexical embeddings; checklists, probes and experiments measure nothing without a model, and say so. Real work
  needs a real model.
* **The integrity scan is a list of patterns.** It misses paraphrases and can flag a document that discusses
  injections, so it decides only what is learned automatically, never what runs. The probes are eight canary
  tests, not a proof of safety.
* **Checks derived from a schema are hypotheses.** That is why every alarm is settled by a person and each
  check's precision is measured before it may block anything.
* **Sub-agent depth defaults to 1.** The evidence says deeper recursion often hurts. The self-harness may try
  depth 2 per task type, and keeps it only if rewards agree.
* **Without a checklist, the verifier judges plausibility.** It sees the task and the result, not what the
  tools returned, so it can pass a fluent answer it had no way to check. Rule checks, a checklist or eval cases
  are the stronger signal.
* **The fast path trusts the responder to know what it does not know.** An answer it should have looked up is
  caught only by the check that follows it. Switch it off with `harness.fast_path: false`.
* **Learning is bounded by its signal.** A skill edit without eval cases is only provisional. Add cases with
  `neuronium eval add`, or every `--fix` you give becomes one. Small samples get wide intervals, honestly.
* **Computer Use has run on a mock desktop only.** No real backend ships, and the runtime shares the agent's
  process; see [docs/COMPUTER-USE.md](docs/COMPUTER-USE.md#status).
* **The company lives on one computer**, whose owner can read and change everything on it. Commands and coding agents are
  not sandboxed, so employees do not get them unless you give them by hand. Slack was tried against a training server
  built from Slack's published libraries, not yet against Slack itself; see
  [what it does not do](docs/COMPANY.md#what-it-does-not-do).
* Most results this design draws on are recent single-lab preprints; see [docs/RESEARCH.md](docs/RESEARCH.md).

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modules, the life of a run, checklists, both graphs, typed
  records, learning and its gate, measuring, the journal, plug-ins, processes and security
* [docs/COMPANY.md](docs/COMPANY.md): AI employees, people, roles and access, the record, how a person likes answers,
  Telegram and Slack
* [docs/OWN-MODELS.md](docs/OWN-MODELS.md): an employee on your own open model, tuned on its accepted work
* [docs/TELEGRAM-UX.md](docs/TELEGRAM-UX.md): how the chat behaves, screen by screen
* [docs/API.md](docs/API.md): the HTTP API, Server-Sent Events, approvals and the MCP server
* [docs/RESEARCH.md](docs/RESEARCH.md): the research, mapped to code, with what we did not do
* [docs/COMPUTER-USE.md](docs/COMPUTER-USE.md): Computer Use: the checks, the person's yes, stop, privacy, the
  threat model, upstream projects and status
* [AGENTS.md](AGENTS.md): how to contribute · [CHANGELOG.md](CHANGELOG.md)

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
