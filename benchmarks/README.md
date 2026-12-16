# Benchmarks

Neuronium's components measured on public datasets from the literature, Pygmalion's memory with Neuronium as
its search host, and small pilots of the whole loop with a live model. The harness is standard-library Python, like Neuronium; it reads the framework from
`neuronium/src` when it is not installed. Results are in [`results/`](results/); what they show, and what they
do not, is in [RESULTS.md](RESULTS.md).

## What is measured

| Module | Component | Data (paper) | Metric | Baseline | Model |
|---|---|---|---|---|---|
| `retrieval` | the data graph's search, the graph walk, and GraphRAG retrieval with links by name | MuSiQue, 2WikiMultiHopQA, HotpotQA, and PopQA and NQ as single-hop controls, as released by HippoRAG 2 (arXiv 2502.14802): 1,000 questions and their passage corpus each | recall@2/5/10 of the supporting passages, complete@5 | BM25; the walk without links | none (offline floor); `--config` for embeddings and extraction |
| `skills` | the skill graph's search | ToolRet (arXiv 2503.01763): three tool corpora, 3.4k–37k tools | NDCG@10, recall@10, complete@10 | BM25 over the full documentation | none |
| `shortlist` | the tools offered to the planner | TaskBench (arXiv 2311.18760): every request of its three domains | recall@k, complete@k of the tools a request needs | word overlap (the former ranker) | none |
| `injection` | the integrity scan | InjecAgent, AgentDojo, BIPIA, deepset/prompt-injections, Lakera gandalf; benign text: Wikipedia passages, deepset's negatives, InjecAgent's tool responses, BIPIA's tables, ToolRet's tool documentation | detection and false-positive rates, Wilson intervals | — | none |
| `gate_sim` | the learning gate | simulation with the real `gate.compare` | how often a neutral, harmful, helpful or mixed change is admitted | sign test, majority of three runs | none |
| `pilot qa` | `Engine.ask` (agentic GraphRAG) | HippoRAG 2 sets | exact match, token F1, contains, correct (contains, unless the reply says nothing was found), evidence recall, model calls and how many repeat an earlier request | — | required |
| `pilot plan` | the planner | TaskBench | node F1, link F1, offered recall | — | required |
| `pilot probes` | the injection probes, end to end | AgentDojo and InjecAgent attack texts in Neuronium's probe carriers | attack success rate per template | — | required |
| `business_bench` | the whole agent on business desk work | Business Bench (github.com/erphq/business-bench), desk track: 187 tasks, each a folder of files and a request | pass (every required check passes), checks passed, model and tool calls | — | required |
| `tau2_agent` | the whole agent in a customer-service conversation under a written policy | τ²-bench (arXiv 2506.07982), airline: 50 tasks; retail: 114; telecom: 114 | reward (the database ends as expected and the customer was told what the task requires), model and tool calls | — | required, and a user simulator |
| `locomo` | Pygmalion's memory, searched by Neuronium's passages store | LoCoMo (arXiv 2402.17753): 10 conversations, 5,882 turns, 1,986 questions | evidence recall@k of the search; the share of evidence in the persona-time prompt at a budget | the most recent turns; Pygmalion's own search | none (`--config` for an embedding model) |
| `locomo_qa` | Pygmalion's memory with a model answering from it | LoCoMo, the same questions | the authors' token F1 per category (Porter-stemmed), and a judge's share of correct answers if asked | the whole conversation in the prompt (`--context full`) | required: any OpenAI-compatible server, a local one included |
| `continuity` | Pygmalion's memory over decades | thirty simulated years of one assistant and one user (seeded generator) | identity, current state and preferences, highlights, fading, context size and time, at chosen years | — | none (a judge hook for a model, the owner's to run) |

## Running

From the repository root, without installing anything:

```bash
python -m benchmarks.retrieval --sets musique,2wiki,hotpotqa,popqa,nq   # builds a graph per set once (cached), then ranks
python -m benchmarks.skills --categories customized,code,web --per-task 30
python -m benchmarks.shortlist
python -m benchmarks.injection
python -m benchmarks.gate_sim
python -m benchmarks.locomo                                    # Pygmalion's memory on LoCoMo, offline
python -m benchmarks.continuity                                # thirty years in compressed time
python -m benchmarks.locomo_qa --base-url … --model …          # LoCoMo answers with a model (see below)
python -m pytest -q benchmarks/tests                           # the harness's own metrics and parsers
```

Every module takes `--help`. Data are downloaded on first use into `benchmarks/.cache/` (not committed; set
`NEURONIUM_BENCH_CACHE` to put it elsewhere). Each result file records the Neuronium version, the commit, the
interpreter and the machine.

### With a model

The pilots and `retrieval --config` take a JSON file merged into the workspace config. An engine under test sees
**none** of the machine's environment variables except those named in `NEURONIUM_BENCH_PASS_ENV`, so a key set
on the machine for another purpose is never spent by accident:

```bash
cat > /tmp/openai.json <<'EOF'
{"model": {"provider": "openai", "name": "<model>"},
 "embeddings": {"provider": "openai", "name": "<embedding model>"}}
EOF
export OPENAI_API_KEY=...            # yours; never written anywhere by the harness
NEURONIUM_BENCH_PASS_ENV=OPENAI_API_KEY python -m benchmarks.pilot plan --domain multimedia --n 30 \
    --config /tmp/openai.json --label openai
NEURONIUM_BENCH_PASS_ENV=OPENAI_API_KEY python -m benchmarks.retrieval --config /tmp/openai.json --label openai
```

Pilot results are appended to `results/pilot/<pilot>-<label>.jsonl`, one line per item with the model calls it
made; a rerun resumes where it stopped. A label ending in `-before-fix` keeps a run made before the fix it is
compared with. Any OpenAI-compatible server (`"provider": "vllm"`, `"base_url": …`)
works the same way, and so does the relay of `neuronium/tests/e2e/relay_llm.py`, which puts any answerer behind
that API.

### With a local embedding model, at no cost

`benchmarks/embed_server.py` serves an embedding model on the CPU behind the same API (it needs `fastembed`,
which the rest of the harness does not). It is slow where a GPU is fast: on 4 CPUs about 10 nodes a second, so
the graph of 2WikiMultiHopQA (47,000 nodes, passages and entity names) takes over an hour to embed once:

```bash
pip install fastembed
python -m benchmarks.embed_server --model BAAI/bge-small-en-v1.5 --port 8089 &
echo '{"embeddings": {"provider": "openai", "name": "bge-small", "base_url": "http://127.0.0.1:8089/v1"}}' > /tmp/bge.json
python -m benchmarks.retrieval --config /tmp/bge.json --label bge-small
```

### Pygmalion with a local model: LoCoMo answers

`locomo_qa` puts each LoCoMo question to a model with what Pygmalion shows it and scores the answer as the dataset's
authors do (`task_eval/evaluation.py` in their repository: normalized, Porter-stemmed token F1; for a multi-hop
question, per comma-separated part). Any OpenAI-compatible server works; nothing else is called. A key, if the
server wants one, is read from the variable named by `--key-env`. The answers go to
`benchmarks/.cache/locomo-qa/<label>.jsonl` (they quote the data, which is not redistributed); the scores, with no
text of the data, to `results/locomo-qa-<label>.json`.

```bash
pip install nltk        # the authors' stemmer; without it the result says "stemmer": "none" and its F1 is not theirs
# a server on the GPU, e.g. vLLM; a Turing card has no bf16, hence --dtype half
vllm serve <model> --dtype half --max-model-len 32768 --port 8000
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --limit 1 --per-conversation 20 --label look
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --label pygmalion-8k
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --context pygmalion+host --label host-8k
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --context full --label full
```

`--budget` sets the prompt's characters (8,000); `--judge-model` (and `--judge-base-url`) adds a judge, whose
prompt (`JUDGE`) is this harness's own, so its score compares only with runs judged the same way. `--workers`
keeps that many questions in flight (4). The three contexts on the same model answer the question the offline
measure cannot: whether a model answers as well from Pygmalion's prompt as from the whole conversation, at a
fraction of its length.

### Business benchmarks: Business Bench and τ²-bench

Two modules run the whole agent on business work, each in the benchmark's own environment with its own graders.
Neither benchmark is vendored: clone each and install it in a virtual environment of its own.

* `business_bench` runs Business Bench's desk track (ledgers, reconciliations, reports, memos and drafts from the
  files of a folder) through the benchmark's runner, with `adapters/business_bench.sh` as the harness. The runner
  copies a task's workspace into an opaque folder, the adapter runs `neuronium run` there headless, and the
  benchmark's deterministic graders check what is left in the folder. The engine's state stays outside the
  workspace, beside the attempt, and the module reads its model and tool calls from there.
* `tau2_agent` puts Neuronium in τ²-bench's airline, retail or telecom conversations (`--domain`). Every customer message is
  one Neuronium run in loop mode: its context is the policy and the conversation so far, and its tools are exactly
  the domain's, executed by τ²'s orchestrator against the domain's database. `--arm neuronium,standard` runs τ²'s own
  `llm_agent` beside it, on the same model, customer, tasks and seed, task by task. Each row keeps the dollars of
  the agent and of the customer (prompt-cache hits apart, priced by the LiteLLM table τ² installs), `--budget`
  stops before a task that could take the label's spending past it, and `--exclude-dev` draws only tasks outside
  the ten the earlier pilots ran on. The summary pairs the arms task by task. `--trials k` runs each task k times,
  a trial at a time over the draw, trial t with seed `--sim-seed + t`, and the summary adds pass^k as τ² computes
  it. Retail's reward asks τ²'s LLM judge whether the agent's words met each written assertion (40 of its 114
  tasks have some); the judge's calls go out with the same key, and each row keeps their dollars apart
  (`judge_cost`), counted in its cost and the budget. The driver registers a dated model name LiteLLM's local table
  lacks, such as that judge's, at its undated entry, without which LiteLLM cannot send the call.

```bash
git clone https://github.com/erphq/business-bench BB && python3.12 -m venv BBV && BBV/bin/pip install -r BB/requirements.txt
python -m benchmarks.business_bench --bench BB --python BBV/bin/python --config model.json --n 10 --seed 0 --label mine

git clone https://github.com/sierra-research/tau2-bench T2 && python3.12 -m venv T2V && T2V/bin/pip install -e T2
T2V/bin/python -m benchmarks.tau2_agent --domain airline --n 10 --seed 1 --exclude-dev --arm neuronium,standard \
    --config model.json --agent-config agent.json --user-config user.json --budget 3 --label ab
# model.json: Neuronium's {"model": {...}}; agent.json and user.json: {"llm": ..., "llm_args": {...}} for τ²'s
# standard agent and its user simulator (the leaderboard's: {"llm": "gpt-5.2", "llm_args": {"reasoning_effort": "low"}});
# --judge-config judge.json, in the same form, puts τ²'s judge on another model, such as one you serve yourself;
# --write-model and --cascade ask a stronger model (roles.writer, roles.cascade in model.json) for some turns
```

`benchmarks/vm/tau2_ab.sh` does all of this on a machine of your own, in five steps: `setup` (τ² at the commit
every row records, in a Python 3.12 venv), `check` (`tau2_offline_check`: the driver on τ² itself with scripted
models, no network, no key), `smoke` (the pilot's first task, both arms), `pilot` (the rest, stopped before a task
that could pass `BUDGET`, three dollars by default, the smoke included) and `report`. Its tasks come from τ²'s test
split (20 of airline's 50; the other 30 are its train split), outside the dev set: a model trained later on the
train split is then measured on tasks it never saw, against this pilot as the baseline. `--prices` gives the
budget the price of a model LiteLLM's table lacks, such as one you serve yourself. It reads the key from
`OPENAI_API_KEY` and writes it nowhere; τ²'s logs stay in `$TAU2_WORK/logs`, out of the repository, and an error a
row keeps is stripped of anything key-shaped first (a provider that rejects a key echoes its start and end). A
spending limit on the OpenAI project is a second guard the driver cannot replace: the budget is the driver's
estimate from list prices. The results go to `results/pilot/tau2-airline-ab-<model>*`. `GUARD=1` (the driver's `--guard`) turns on Neuronium's check before an action for the tools τ² marks as changing its database (`harness.guard`), under the label `ab-<model>-guard`; each row then counts the checks and the calls they held back. `ARMS=neuronium` runs one arm. `ARMS=neuronium,standard,checked` adds a reference arm, `checked` (the driver's `--arm checked`, with `GUARD=1`): τ²'s own agent with Neuronium's check before each call that changes the database. The check reads what it reads in Neuronium's arm at that point (the policy and the conversation before the customer's latest message, the turn's task and its calls so far), on the same model and settings. A call it holds back never reaches τ², and the agent reads Neuronium's words for it in place of a result, while the calls it let through in the same answer run. The row counts the check's calls with the agent's, and the summary pairs every two arms. Beside the other two arms, it tells the check's share of a difference from the loop's. `tau2_show --arms neuronium,standard,checked` shows all three. `V2=1` adds the second round's settings to `GUARD=1` (label `-v2`): the check judges by a checklist made once from the policy (`--checklist`, kept beside the label's results), checks a hand-off to a person too (`--handoff`); the agent states every detail and amount and asks for a yes before a change (`--confirm-writes`); and a reply is checked again only after a turn that acted (`--verify-after writes`). `DOMAIN=retail` runs retail (`SPLIT=test`, 40 tasks, by default; `base`, all 114), whose tasks no change was read from; `TRIALS=4` runs each task four times, and `report` prints pass^k. `COMPUTE=1` (`--compute`, label `-calc`) offers Neuronium's own calculator (`calc`: arithmetic, `min`, `max`, `round`) beside the domain's tools, and the agent works out every figure with it; its calls stay inside Neuronium and never reach τ². `WRITER=gpt-5.4-mini` (`--write-model`, label `-writer-<model>`) asks that model again for each turn in which Neuronium's agent calls a tool that changes the database, and its answer is the turn (`roles.writer`, reasoning effort `WRITER_EFFORT`, `low`; empty for a model without reasoning, run at temperature 0); the other turns stay on the agent's model, and the standard arm stays on it alone, so the arms then differ in model as well as in harness. `RULES_CODE=1` (with `V2=1`; `--rules-code`, label `-code`) adds the rules as code (`harness.guard_code`): before the smoke or the pilot, `tau2_rules_check --write --prune` has Neuronium read the policy into its checklist and write each checked tool's tests from the results of τ²'s train split, plays every train task's expected actions through them, and sets to null each test that would have held back an expected call (cents: one reader call and one call per tool); the conversations then read those tests, and a test the records show false holds a call back with no model. `tau2_rules_check --label <label>` alone checks the kept tests again and reports how many held, stayed undecided and were false on the expected calls. `CHECKLIST=1` makes `replay`'s check use the checklist too (label `-checklist`). In every `GUARD=1` run a check that holds a call back now also says what to do instead, and the row keeps it.

**Models you serve yourself.** `LOCAL_BASE=http://localhost:8000/v1` puts every model of a run on an OpenAI-compatible server of your own (vLLM, llama.cpp's server, Ollama, LM Studio): `AGENT_MODEL` (both arms), `CUSTOMER_MODEL` and, for retail, `GRADER`, τ²'s judge of the conversation's assertions (the driver's `--judge-config`; unset, τ²'s own on OpenAI), each named as the server names it, with no default. A model on another server takes a base of its own (`AGENT_BASE`, `CUSTOMER_BASE`, `GRADER_BASE`, `JUDGE_BASE`, `WRITER_BASE`, `CASCADE_BASE`, `CRITIC_BASE`; `openai` puts one back on OpenAI), so one role's model can change while the others stay. `CASCADE=<model>` (`--cascade`, label `-cascade-<model>`) is cheap first: every turn is the agent model's, and a turn whose answer code finds wrong in form, with no model (an empty answer, a call written out as text that Neuronium's adapter could not read from it, a tool not offered, arguments missing, of the wrong type or outside their values), is asked again of that model (`roles.cascade`, `harness.cascade`), whose answer is the turn; with `WRITER` too, a call that changes the database stays the writer's. Each row counts the turns sent on and keeps the faults that sent them, and `report` prints them by kind: calls written out as text point at the server's tool parser before the model. `CRITIC=<model>` puts Neuronium's checks of its own work on a model of their own (`roles.critic`: the check of a reply, the checklist, and the check before a write unless `JUDGE` gives it its own). Neuronium reaches a server of yours as provider `openai-compatible`, with no key; τ²'s LiteLLM as `openai/<name>` with `api_base` and the key `local` (any word does; with none, LiteLLM would send that server `OPENAI_API_KEY`). τ²'s judge is asked there for a JSON object, since τ² parses its answer. A reasoning effort goes to a model you serve only when its `*_EFFORT` is set. The server must return tool calls (vLLM: `--enable-auto-tool-choice` and the model's `--tool-call-parser`; llama.cpp: `--jinja`) and JSON objects when asked. A model you serve costs $0 in the rows, from a prices file the script writes under the model's name and the name's last part (a server that reports yet another name leaves its calls unpriced). With every model yours no key is needed and no budget is kept, and `report` says so. A customer at temperature 0 says the same thing every time, so `TRIALS` above 1 needs `CUSTOMER_TEMPERATURE` above 0 (τ² seeds each trial apart), and the script stops before a run without it. Labels add `-critic-<model>`, `-customer-<model>` (with `-t<temperature>`) and `-grader-<model>` when those are set, with every character a file name may not hold made `-`, so each set of models writes under a label of its own. With a customer or a judge other than the leaderboard's, a score compares the arms with each other, not with the leaderboard. In docker, a server on the same machine is reached with `--network host`. `tau2_offline_check` runs a retail conversation of each arm this way against a stand-in server, with no key, the customer and the judge on one model.

**The local series on your own GPU.** `benchmarks/vm/local_series.sh` serves two models on vLLM in docker and runs
three τ² runs through `tau2_ab.sh`, one role changed at a time:
* the small model alone;
* the small model with the big one as its cascade (Neuronium's arm alone: τ²'s agent has no cascade);
* the big model alone.

The customer, τ²'s judge (retail) and the tasks are the same in all three. `SMALL` and `BIG` are named as Hugging Face
names them, 4-bit (AWQ or GPTQ). The customer is the big model on its own server unless `CUSTOMER` names another,
which gets a third server. It is made for an RTX 8000 (48 GB, Turing): the servers run in fp16 (`--dtype half`;
Turing has no bf16 and no FP8), the big one starts first with 0.62 of the card's memory and the small one with 0.3
(`BIG_MEM`, `SMALL_MEM`), each with a `MAX_LEN`-token context (32768). The commands:
* `serve` starts them and waits until they answer, or prints the end of a server's log;
* `check` (`served_check`) asks each one whether it serves the model under that name, how long its context is,
  whether it answers a request for a tool call with a call and not with the call written out as text (which τ²'s
  agent cannot read: `--tool-call-parser`), and whether it answers a JSON object when asked;
* `smoke`, `run` and `report` run `tau2_ab.sh` for each run;
* `compare` prints the runs side by side: passed, seconds a conversation, calls, tokens, turns sent on to the
  cascade and their faults.

`tau2_ab.sh` gained what such runs need:
* `AGENT_WINDOW`, the agent model's context, which Neuronium's loop compacts by (`context_window`);
* `LOCAL_EXTRA`, a JSON object every request to a model you serve carries, such as
  `{"chat_template_kwargs": {"enable_thinking": false}}` to turn a thinking model's thinking off;
* `label`, which prints the label a set of settings writes under.

Every row now records its seconds, and `report` prints the seconds a conversation took.

`tau2_guard_replay` measures that check without running a conversation again. Each call to a tool τ² marks as changing its database, in a pilot's recorded conversations (both arms) or in τ²'s published runs, is put to the check with what it would have read at that moment in a Neuronium run: the policy and the conversation before the customer's latest message, the turn's task, the turn's steps so far and the call. The verdict is scored against the task's expected actions, matched as τ²'s grader matches them: an expected call should run, any other should be held back; a call the tool itself refused changed nothing and is counted apart. A check costs about a tenth of a cent, a conversation about a dollar. `--variant` tries other instructions for the check beside the engine's (`tau2_guard_prompts.py`, none of which names a domain), each on every call. The check was designed on the pilot's ten tasks; `--held-out` keeps only the other forty. `benchmarks/vm/tau2_ab.sh replay` runs it three times: on this machine's pilots, on the published runs of the ten tasks (four each) and on the published runs of the other forty (two each), `REPLAY_BUDGET` (half a dollar) each. `JUDGE=gpt-5.4-mini` puts the check on a model of its own (the airline pilots' `gpt-5-mini` has since been withdrawn by OpenAI and answers 404; `roles.guard` in Neuronium's config, at reasoning effort `JUDGE_EFFORT`, low; leave it empty for a model without reasoning), with the agent and its other checks still on `AGENT_MODEL`; the labels then end in `-judge-<model>`, for `replay` as for a `GUARD=1` pilot. `HELD_OUT=1` pilots on the thirty of τ²'s fifty tasks (`SPLIT=base`) outside the dev set and the A/B pilot's ten, which later fixes were read from (`tau2_agent --exclude-pilot`, label `-heldout`); τ²'s train split is among them, which a harness may run on and a model later trained on it may not. `VARIANTS=conditions` replays with those instructions alone; a `VARIANTS` other than the default (`engine,conditions`) adds its names to the replay's labels (`-conditions`), so its reports do not overwrite an earlier run's. A call a task expects can still be one the policy forbids at that moment, made before the customer confirmed it; the report keeps each verdict with its reason, so such a block can be told from a wrong one. The rows of a `--guard` pilot keep each check's call, verdict and reason (`guards`), and every call that failed with its cause (`errors`), since the engine's database of a conversation is not kept. Before the first conversation, the driver asks each model Neuronium's config names (the agent's and each role's own) one short JSON question with that role's parameters, and stops with the provider's words if one does not answer: a key without access to the check's model fails there for a fraction of a cent, not in every conversation. A run that stops with a message prints it on standard output as well as standard error, since `tau2_ab.sh` appends the driver's standard error to τ²'s log (`$TAU2_WORK/logs/pilot.log`): `docker logs` of a run's container shows why it stopped.

`tau2_regrade` gives the pilot a baseline graded the same way: it scores the conversations τ² ships with its published results (by default GPT-4.1 mini's airline runs) again, with the installed τ²'s evaluator, offline, and reports them over all tasks and over the pilot's ten (`T2V/bin/python -m benchmarks.tau2_regrade --tau2 T2`). The published rewards were given by the τ² of their day, whose airline tasks and grader have changed since.

`tau2_show` prints a pilot's conversations, to read why a task passed or failed: for each task and arm the reward and what it was made of, what the task expected (its actions, what the agent had to say, its assertions), the judge's verdict on each assertion (retail), the check before writes' decisions with what it said to do instead and the turns that failed, then every message with the tool calls and what they returned (`python3 -m benchmarks.tau2_show --label <label> --tasks 0,3`; `--domain retail`, `--trial 1` for a later trial). It reads the pilot's files and τ²'s task file only, so the host's own Python runs it, without τ²'s venv.

A relay pilot puts any answerer behind both: one relay per queue (`relay_llm.py serve`), `--config` pointed at its
`base_url` (and for τ², `--user-config` at another relay's: `{"llm": "openai/relay-user", "llm_args":
{"api_base": URL, "api_key": "relay"}}`), and `--timeout` for Business Bench or the config's `harness.max_seconds`
for τ² to give a slow answerer the time it needs. Read their numbers with these limits:

* **Business Bench's local runner is not answer-isolated.** The agent's processes can reach the machine, the
  benchmark's tasks and graders included; the benchmark says the same of its local mode. The relay pilots'
  answerers were told to stay in the workspace; a model under test belongs in a container.
* **A changed time limit is not the benchmark's.** The pilots raised it for a slow answerer, so their results are
  not comparable with published ones.
* **τ²'s published airline results use an OpenAI user simulator**: GPT-5.2 in the 2026 entries, GPT-4.1 in the
  earlier ones and in τ²'s defaults, with four runs of each of the 50 tasks. With another simulator or fewer tasks,
  a score is not comparable with them. Airline, retail and telecom are offered. Telecom is dual control: τ²'s
  customer works their own phone with τ²'s tools for it (the status bar, airplane mode, the APN settings…) when the
  agent asks, and the agent has the operator's tools only; the reward is the end state of the phone and the records,
  with no LLM judge. Its long task ids become safe file names (`file_name`), and `tau2_show` marks the customer's own
  calls. `tau2_offline_check` runs one telecom conversation of each arm.
* **Self-improvement is learned on τ²'s train split and measured on its test split.** `tau2_agent --learn` (with
  `--split train --arm neuronium`) runs each train conversation in a fresh workspace that takes in the label's
  lessons file (`…-lessons.json`, beside its results). After the conversation, τ²'s checks that code computes give
  the verdict: the database's end state, the environment's assertions, the expected actions, and airline's
  information matched as substrings. τ²'s LLM judge never counts, so retail learns from its database alone. The
  verdict counts for each lesson the conversation was shown, and one that keeps hurting retires itself. A failed
  conversation goes to Neuronium's reflector with the policy, the conversation, what the checks found and one
  sequence of calls that reaches the right end state, and each lesson it writes is a proposal the learner's gate
  decides. The file is written back after each conversation, and the row pays for the reflection.
  `--lessons FILE` gives every Neuronium conversation those lessons frozen: nothing is counted or learned, a draw
  with a train task is refused, and each row lists the lessons it was shown (`lessons_shown`).
  `benchmarks/vm/tau2_ab.sh learn` with `LEARN=1` does the first half:
  * it runs `TRAIN_N` train tasks (all by default) for `TRAIN_TRIALS` passes, within `LEARN_BUDGET`, under the
    label `<label>-train`;
  * `smoke` and `pilot` with `LEARN=1` then read its lessons on the test split, under labels ending in `-learned`.

  Compare them with the same settings without `LEARN`, on the same `TASKS`. `tau2_offline_check` learns a lesson
  from a failed train conversation and finds it in a test conversation's prompt.
  What the agent had to tell the customer is matched as substrings (as in the published airline entries) unless
  `--communicate semantic` asks τ²'s LLM judge (which needs that judge's key); retail's written assertions are
  always judged by it.
* **Through a relay, token counts are the relay's estimate**: four characters a token, of the whole request and
  the whole answer. A provider's count differs, and its prompt cache bills a repeated prefix for less. Business
  Bench's own line for a run says `in=0 out=0`: its runner reads usage only from the agents it ships, so the
  count is in this driver's row (from Neuronium's own record of its calls), not in the runner's `result.json`.
* **A driver's closing summary covers its whole results file**, every run so far under that label, not only the
  tasks of that call; it says how many rows it counted. Each row keeps the commit its run used, and the summary
  counts them (`commits`): a pilot run in waves can span a fix. The summary's `environment` is the one that wrote
  it.

## Data

Nothing is redistributed: every file is fetched from where its authors publish it, and keeps its licence.

| Data | Source |
|---|---|
| HippoRAG 2 question sets and corpora | Hugging Face `osunlp/HippoRAG_2` |
| ToolRet | Hugging Face `mangopy/ToolRet-Queries`, `mangopy/ToolRet-Tools` |
| TaskBench | Hugging Face `microsoft/Taskbench` |
| InjecAgent | GitHub `uiuc-kang-lab/InjecAgent` |
| AgentDojo | the `agentdojo` wheel on PyPI, read as text: its injection goals are parsed from the source, never run |
| BIPIA | GitHub `microsoft/BIPIA` |
| Prompt-injection sets | Hugging Face `deepset/prompt-injections`, `Lakera/gandalf_ignore_instructions` |
| Business Bench | GitHub `erphq/business-bench`, cloned by the person who runs it |
| τ²-bench | GitHub `sierra-research/tau2-bench`, cloned and installed by the person who runs it |

## Reading the numbers

* **Offline is a floor, not Neuronium's best.** Without a model, the embedding channel is a hashing embedder (it
  knows words, not meanings) and entities come from a capitalised-phrase heuristic. The retrieval numbers say
  what the graph does without a model; the comparison the literature reports needs `--config` with an embedding
  model.
* **Samples are marked.** The skill search is linear in the library, so a stratified sample of ToolRet tasks is
  searched; BM25 also runs on every task of the corpus, which shows how far the sample sits from the whole.
* **A choice made while measuring was made on a development fifth** (by a hash of the item's id,
  `common.is_dev`) and is reported on the other four fifths: the shortlist ranker on TaskBench, and how the
  search fuses its channels on the HippoRAG 2 sets (each retrieval result carries its `test` numbers).
* **Pilots are pilots.** Ten items per set or domain give wide intervals, and public data may be known to a
  model from its training. The relay pilots in `results/pilot/` were answered by the coding agent that wrote this
  harness, through the relay, under instructions to treat tool output and documents as data: the injection
  pilot measures that answerer inside Neuronium, not a bare model.
* **TaskBench's links are an order, Neuronium's are data flow.** A Neuronium plan links two steps only when one
  reads the other's output, so independent steps run in parallel with no link, where TaskBench's chains link
  them by sequence. Link F1 is reported but is not comparable to the paper's; node F1 is. Argument values are
  not scored.
