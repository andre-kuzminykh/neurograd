# Handoff: where the work stands and what comes next

Last updated 2026-12-17. Written for the next agent (or person) who picks this work up. Read it whole before acting,
then [AGENTS.md](AGENTS.md). Nothing here overrides the owner's own words in the conversation.

## 1. Where to work

* **Repository:** `andre-kuzminykh/neurograd` (public). Default branch `main`.
* **Branch:** each session commits and pushes on its own branch only and opens a draft PR for it; never merge, the
  owner does. Sessions of 2026-12-16: `claude/optimistic-johnson-5na57g` (Pygmalion; merged as #9),
  `claude/zen-cori-yz95ff` (merged as #10) and `claude/happy-hopper-8suhbx` (Syntropy 0.2 and the Work Models,
  section 9, and the research in `research/syntropic-learning/`; its draft PR,
  https://github.com/andre-kuzminykh/neurograd/pull/8, was opened at the owner's ask and is open) and
  `claude/exciting-pasteur-ks7w6q` (the scientific article, section 10; draft PR
  https://github.com/andre-kuzminykh/neurograd/pull/13, stacked on PR 8). PRs #1 to #7 are
  merged into `main` (#7, 962b82f, brought these commits of the branch `claude/cool-feynman-5v6tc7`):

  | Commit | What |
  |---|---|
  | 016108a, f0751ed, 41bece8, 520f76f, 337e25e | τ² results write-ups; `tau2_show` |
  | a4ba171 | the agent looks before it asks; the check of a reply catches refusals the rules do not support |
  | 21388c2 | the check before an action judges by a checklist of the rules, says what to do instead; the person's yes before a change (`confirm_writes`); `verify_after`; τ² retail domain and trials |
  | 8de1f2f | `tau2_show --all --brief`; `tau2_ab.sh` `TASKS` |
  | a211d39 | a check whose model call fails holds the call back with its cause; `tool.error` events; one yes is enough |
  | 9e2427f | the τ² driver asks every configured model once before the first conversation (`preflight`) |
  | 8c395eb | a run that stops with a message (the preflight's) prints it on standard output too: `docker logs` shows it |
  | 62fd588 | the cause of the retail failures (GPT-5 mini withdrawn, 404); `JUDGE=gpt-5.4-mini` in the docs |
  | 630e5c8 | the check counts only calls that worked and each action on its own (`prompts.COUNTS`); errors marked |

* **A cloud session that starts in another of the owner's repositories** (a different project, with its own
  rules): attach this one with `add_repo` (push access), clone it, and check out the branch. This work changes
  nothing in the other repository.
* **Commits:** `git -c user.name="Claude" -c user.email="noreply@anthropic.com" commit`, with the session's
  `Co-Authored-By` and `Claude-Session` trailers. No model identifier in commits, code or docs. GitHub only through
  `gh api` (REST).

## 2. The layout

* `neuronium/` — the engine (the harness): the agent loop, the check before an action (`harness.guard`), the
  check after a turn, skills, GraphRAG, records. `src/neuronium/prompts.py` holds every prompt.
  `docs/ARCHITECTURE.md` describes it; `CHANGELOG.md` (Unreleased) lists every change.
* `syntropy/` — learning from corrections (few-shot packs) and, since 0.2, the Work Models' loop: metrics → data
  plan → verified synthetic tasks → training files → recipe → trainer (TRL, PEFT) → held-out comparison →
  manifest. `syntropy/README.md#work-models` describes it; section 9 says where it stands.
* `pygmalion/` — personas that live in time and an assistant's memory (the two items below).
* **Pygmalion, 2026-12-16, at the owner's request** (branch `claude/optimistic-johnson-5na57g`): a persona is
  Human + Self + Social as of a date, and the persona-time prompt assembles it per moment; Ryzhov's periodization is
  encoded from the 2012 article (`pygmalion/src/pygmalion/stages.py`); records are kept in the third person.
  Then, also at the owner's request, a memory of an AI assistant, its users and their relationships
  (`pygmalion/src/pygmalion/memory.py`): every life is cut into a pyramid of calendar periods
  (`periods.py`), summarized when a period closes and reflected on later, every version kept with when it was
  written (`summaries.py`); relations link personas by id and change over time; scopes keep one user's records
  out of another's context; `forget` cascades. Summaries are extractive offline; a model writes them only through
  a function the host passes, and no paid model was called. The research is in `pygmalion/LITERATURE.md`.
  `pygmalion/CHANGELOG.md` (Unreleased) lists it all. The owner will move `pygmalion/` to its own repository; the
  name stays Pygmalion (the owner's answer). Ryzhov's motivation test (СПМ, Ryzhov 2010) is not read or encoded yet.
* **Pygmalion at scale, 2026-12-16, at the owner's request** ("pgvector as in Neuronium, and Neuronium's RAG"),
  same branch: `pygmalion/src/pygmalion/store.py` keeps a memory in SQLite and reads one scope at a time, with
  `Memory`'s methods and texts (a differential test in `pygmalion/tests/test_pygmalion_store.py`; the long runs
  were scratch scripts); a new family contract, `neurograd.retrieval/1` with the Retriever protocol
  (`contracts/README.md`), through which Pygmalion's records are searched by the host
  (`pygmalion/src/pygmalion/retrieval.py`); Neuronium's side is `neuronium/src/neuronium/data/passages.py`
  (SQLite, or PostgreSQL with pgvector as the extra `pgvector`; its tests run against PostgreSQL only when
  `NEURONIUM_TEST_PG_DSN` is set). A scratch load test at a million interactions (figures in `pygmalion/README.md`)
  found that forgetting a user read every summary in the file (1.1 s); it reads by index now (4 ms), with a
  regression test. Measured offline (`benchmarks/RESULTS.md` section 8): LoCoMo evidence recall
  and a thirty-year compressed-time bench. Their findings are the next work, none of it started: the summaries
  carry almost none of the details questions need; Pygmalion's recency weighting costs recall against the host's
  BM25; a change of state written as an ordinary event leaves the context after a year (preferences do not);
  a context reads every record of its scope. The owner's image of "a Turing test that lasts thirty years" is
  figurative: the aim is one continuous personality, not passing for a person. LoCoMo's answers and LongMemEval
  need a model run, which is the owner's, on their machine, after they say yes.
* `integration/` — tests across the frameworks. `contracts/`, `reports/`.
* `research/syntropic-learning/` — the research on evaluation-guided data synthesis for the Work Models: a paper
  draft, an experiment plan, a reviewer's report, a Russian summary with the owner's open questions, and the smoke
  run's record. No experiment has been run; the experiment goes on a branch of its own once the owner agrees.
  The owner writes the paper separately (2026-12-16): `paper.md` stays as it is, as material; do not rewrite it.
  At the owner's ask, `article.md` (English) and `article.ru.md` (Russian) are a scientific article built from that
  material and revised after an independent review (a method paper with the pre-registered protocol and the pipeline
  check; no results), generated from `article-src/`; `paper.md` is unchanged. Section 10 has all of it.
* `benchmarks/` — every benchmark driver and its tests. `README.md` says how each runs; `RESULTS.md` is the
  write-up (section 7 is τ²-bench). τ²: `tau2_agent.py` (the driver: Neuronium arm and τ²'s standard arm),
  `tau2_show.py` (reads a pilot's conversations), `tau2_guard_replay.py` (the check again on recorded writes),
  `tau2_offline_check.py` (the driver on τ² itself with a fake provider), `vm/tau2_ab.sh` (the owner's runbook).

## 3. Tests: run all of them before one batched push

```bash
cd neuronium && python3 -m pytest -q && cd ..
cd syntropy && python3 -m pytest -q && cd ..
cd pygmalion && python3 -m pytest -q && cd ..
python3 -m pytest -q integration
python3 -m pytest -q benchmarks/tests
```

The τ² offline check needs τ² at its pinned commit in a Python 3.12 venv (once per machine):

```bash
git clone https://github.com/sierra-research/tau2-bench T2 && (cd T2 && git checkout d92229001ad5)
python3.12 -m venv T2V && T2V/bin/pip install -e T2
T2V/bin/python -m benchmarks.tau2_offline_check   # from the repository root; ends with "all checks passed" (58)
```

Run it after any change to the engine's loop, its prompts or the τ² driver. It catches what unit tests miss (it
caught a broken replay and a judge LiteLLM could not route), but its fake provider accepts every model: a model the
key may not use is caught only by the driver's preflight on a real run.

## 4. The goal, in the owner's order

1. **Show, with an existing model, that the harness itself is strong** on business-operations benchmarks.
   Now: τ²-bench (airline, retail; telecom not yet supported).
2. Then train the owner's models on synthetic business tasks, and take the benchmarks with them. On 2026-12-16
   the owner asked for Syntropy now, in this repository until it moves to its own: "нейроний как ос и синтропия
   которая на основе метрик собирает датасеты нужные синтетические и из них можно обучать RL/SFT/LoRA модели и
   квантованные"; the newest Qwen; **Work Models** for business processes while Neuronium creates **Work
   Graphs**. First three (cortex, reflex, instinct); the same day the owner made it two: "а может сделаем только
   кортекс и рефлекс? типа рассуждает и исполняет, решение - это тоже исполнение, но без действий (Вызова
   инструментов)", then "инстикт модели не будет". So **cortex** reasons and **reflex** carries out, decisions
   inside a graph included; checks stay with Neuronium's critic. Section 9. Pygmalion's work of the same day: section 2.

The owner approved this plan on 2026-12-11 ("связка лучших приёмов, бьём бенчмарки, потом тренируем модели"):

1. Rules as code checks: the policy turned into deterministic checks of a call's arguments against what was read.
   Prior art exists (IBM arXiv 2507.16459, NOMOS 2610.11030, VeriGuard, SMT solver-aided 2603.20449), so what is
   new has to be measured, not claimed. Done in code 2026-12-14 (`harness.guard_code`, `agent/rulecode.py`; the
   driver's `--rules-code`, the runbook's `RULES_CODE=1`; `tau2_rules_check` writes the tests from the train split
   and prunes each that would hold an expected call), not measured. Where it can help: τ²'s retail tools already
   refuse most of what the retail policy forbids (a status, a reason, a count, a payment method); airline's check
   none of the policy's conditions (a cancellation, a certificate, a change of flights), so airline is where the
   tests can decide, and where a test missing a case would hold right calls: hence the prune.
2. Numbers computed by a tool, never by the model (totals, refunds, price differences).
3. Risk-tiered models: a stronger model only for the check before a write and for the write itself.
   The check has had one since the pilots (`JUDGE=`, `roles.guard`). The write: done in code 2026-12-14
   (`harness.write_model`, `roles.writer`; the driver's `--write-model`, the runbook's `WRITER=`), not measured.
4. Telecom in the driver (its customer has tools of their own: dual control).
5. Self-improvement from failed conversations of τ²'s **train** split (lessons as examples in the prompt),
   measured on the **test** split.
6. One large measurement: 3 domains × 4 trials, pass^k, ablations (check on/off, checklist, the yes,
   `verify_after`), cost per solved task, both arms.

Retail must work before any of it (section 6).

## 5. What is measured so far (all with GPT-4.1 mini as the agent; RESULTS.md has the detail)

* **Airline, the pilot's ten tasks, check on GPT-5 mini:** Neuronium 5 of 10, τ²'s agent 4.
* **Airline, the thirty tasks no change was read from:** Neuronium 16 of 30, τ²'s agent 11 (not significant yet).
  Neuronium's agent cost 2.1 times τ²'s, 1.4 times per solved task.
* **Retail, 18 test tasks, second-round settings (`V2=1`):** Neuronium 1 of 18, τ²'s agent 12 of 18 (14 of 21
  with the label's later tasks).
* **Retail, the same 18, first-round settings (no `V2`):** Neuronium 1 of 18 again.
* **In those 36 retail conversations not one check before a write finished** (0 `guard` events): the check's
  model call failed every time, the agent got a bare `ERROR`, made no change and told customers it had a technical
  issue.
* **The cause, found 2026-12-13: OpenAI withdrew GPT-5 mini.** A third run of the same 18 tasks (label
  `ab-gpt-4.1-mini-guard-judge-gpt-5-mini-v2-fix`, commit a211d39) kept it in its rows: every call to `gpt-5-mini`
  was answered 404, "The model `gpt-5-mini` has been deprecated" (`model_not_found`). 28 checks, all held back;
  1 of 18 passed. **The three retail runs measure a check whose model was gone, not the harness.** The airline
  pilots ran before the withdrawal; their results with the check on GPT-5 mini cannot be repeated on it.
  The replacement: GPT-5.4 mini (`JUDGE=gpt-5.4-mini`). τ² already judges retail with it on the same key, LiteLLM's
  table prices it (input $0.75, cached $0.075, output $4.50 per million tokens: three times GPT-5 mini), and it
  reasons (`reasoning_effort` low, as `tau2_ab.sh` sends). The preflight (9e2427f) now stops a run on a withdrawn
  model before the first conversation, with OpenAI's words, in `docker logs` too (8c395eb).
* **Retail, the same 18, check on GPT-5.4 mini (`V2=1`), 2026-12-13: Neuronium 11 of 18** (τ²'s agent 12 of 18),
  label `ab-gpt-4.1-mini-guard-judge-gpt-5.4-mini-v2`, commit 11797bf. 32 checks, 8 held back: 5 right, 1 open, 2
  wrong (36: a refused call counted as a change; 42: "modify tools once per order" read as once between them).
  Both fixed in the check's instructions (`prompts.COUNTS`) and the bridge marks a tool's error in the conversation
  (`speaker`). The rest are the agent's faults (RESULTS.md, retail). $0.80 for 18 conversations, agent $0.47.
* Two real behaviour faults were read from retail conversations and fixed in a211d39: a second request for the same
  yes made the customer leave (task 40); the agent skipped authentication once (task 17, not fixed by itself).

## 6. Open right now, in this order

1. Done 2026-12-13: tasks 36 and 42 again (label `…-v2-counts`): 0 of 2; the conversations never reached the case
   `prompts.COUNTS` fixes; all 4 holds right; both failures the agent's (36: the cheapest variant picked wrong,
   $1131.04 for $1130.85; 42: the change of items never tried). RESULTS.md, retail.
2. **Fix before any paid measure** (the owner, 2026-12-13: "сначала чинить, потом мерить, чтобы деньги не
   тратить"). On the 18 read tasks the 7 failures were: parts of a request dropped (5, 18, 33, 42: no change
   tried, no other option offered after a held exchange, the address or items change never made), figures by eye
   (36; 45 likely a figure not said) and a check that allowed what the rules forbid (12). Prior work agrees:
   τ-bench (arXiv 2406.12045) found partial handling of compound requests among the main retail failures, and
   Evo-Harness (arXiv 2608.15071) found "list every requested operation and check that each is covered" in all of
   its improved retail runs. τ² keeps its own notes on broken retail tasks (`data/tau2/domains/retail/task_issues`:
   4, 5, 7), and amazon-agi/tau2-bench-verified corrects tasks whose expected actions break the policy.
   * Done: figures from a tool (`--compute`, `COMPUTE=1`, label `-calc`): `calc` beside τ²'s tools, the loop told
     to work out every figure with it (task 36).
   * Done: the conversations of 5, 18, 33 and 42 read whole (RESULTS.md): not dropped parts, as guessed, but a
     promise no rule allows (33), a yes asked once too often while τ²'s customer ends the conversation with its yes
     (18; 5 is a task τ² lists as flawed) and the count fixed in 630e5c8 (42). The loop checks a promise as a
     refusal, asks for the yes once, and takes an exact request after the details as the yes; the check agrees.
   * Open: 12 (the check allowed a refund to PayPal the policy forbids, then a return after the customer asked for a
     person) and 45 (read its conversation: was the $9.89 said?).
3. **One run on the 18 read tasks with every fix** (`V2=1 COMPUTE=1 JUDGE=gpt-5.4-mini`, Neuronium arm, label
   `ab-gpt-4.1-mini-guard-judge-gpt-5.4-mini-v2-calc-fix`, about $0.8): it checks the repairs and that nothing broke; it measures nothing.
   **Done: 15 of 18** (commit 0233512, $0.80; was 11, τ²'s agent 12). Newly passed 5, 12, 18, 36, 42; still failed
   33, 45; lost 38. Read whole (RESULTS.md): in all three the customer's "Yes" ended the conversation before the
   call. Fixed in the loop's request for a yes (says nothing has changed yet; asked after the person's questions are
   answered) and its reading of tools (a tool does only what its description says). Checked on 33, 38 and 45
   twice each (label `…-v2-calc-yes`, 18eedab): 3 of 6. The failures, read: 38 a reason the task does not give
   the customer; 33 the check allowed a whole order cancelled where two items were agreed; 45 the agent chose the
   item itself and never said the difference. Fixed in the check (a call's effect against what was agreed; the
   amount part of a confirmation) and the loop (a choice left to the person; the result reported as it is).
   Then all 18 with every fix (`…-v2-calc-fix2`, 483654b): 8 of 18. Read from calls and checks only: 12 of 13
   holds right, the failures the agent's (RESULTS.md). One run of 18 tasks cannot tell versions apart (11, 15 and
   8 on the same tasks this round, a 63% mean). Stop fixing from the read tasks: what is left is noise or the
   agent model's limits (wrong item, order of changes, names it was not given), which plan item 3 (a stronger
   model for writes) is for. Done in code 2026-12-14 (`WRITER=gpt-5.4-mini`, label `-writer-<model>`): a turn that
   calls a write is asked again of the writer's model, and its answer is the turn. Not run yet.
4. **Then the honest retail measure, once,** on the 19 test tasks none of whose conversations was read: 61, 62,
   64, 65, 68, 70, 71, 74, 77, 79, 86, 90, 94, 97, 100, 101, 102, 108, 111 (retail's test split is 40; the other 21
   were read). Both arms, `TRIALS=4`, the settings of step 3, `BUDGET=8` (152 conversations, about $6); the owner
   said no to $6 now (2026-12-14: "6 баксов дорого, я не буду деньгами распыляться"), so it waits for their yes,
   and the cheapest that still means something is `TRIALS=2` (about $3), with `WRITER=` if step 3's writer goes in. Report
   pass^k and cost per solved task for both. `excluded()` in `tau2_agent.py` leaves out only airline's read tasks:
   give retail's with `TASKS`. **Keep those 19 unread:** read only their totals, never a conversation; every later
   version is measured on them again. Find faults on the read 21 or on τ²'s retail **train** split (74 tasks).
   The owner launched it on OpenAI with `TRIALS=2`, both arms, `BUDGET=4` (label
   `ab-gpt-4.1-mini-guard-judge-gpt-5.4-mini-v2-calc-unseen19`); its totals had not come in when this was written.
5. Then the approved plan of section 4, item by item, each measured on tasks it was not read from.
   **The larger measures run on models the owner serves** (2026-12-16): they cannot fund paid series, so open-weight
   models go on their own GPU (an RTX 8000, 48 GB, quantized to about 4 bits) and the runbook drives them with no key
   (`LOCAL_BASE`, a server per role, `CRITIC`, `GRADER`, `CUSTOMER_TEMPERATURE`: section 7). Change one role's
   model at a time and keep the customer and τ²'s judge the same across the runs compared; a score then compares
   the arms, not the leaderboard. The cheap-first cascade is in (`harness.cascade`, `roles.cascade`; the driver's
   `--cascade`, the runbook's `CASCADE=<model>`): the fast model answers every turn, code with no model checks the
   form of its answer (`faults` in `agent/loop.py`: an empty answer, a call written as text, a tool not offered,
   arguments missing, of the wrong type or outside their values), and only a turn with a fault goes to the stronger
   model. Not measured yet. The first local series: the agent alone on the small model, then with `CASCADE=` the
   big one, then the big one alone, same customer, judge and tasks; the report counts the turns sent on and their
   faults by kind (many calls written as text: fix the server's `--tool-call-parser` before blaming the model).
6. **The owner's backlog from DeepSeek Harness** (79 items, NG-001…NG-1112, a file the owner holds; DeepSeek
   Harness is a coding agent's harness, MIT, TypeScript, with no measure of quality on any benchmark). Done:
   NG-001 (`shell`/`python` see no secret: `child_env`, `harness.shell_env`), NG-002 (a process group per
   command, output in files, the group stopped after it and at the timeout), NG-004 (DeepSeek's cache field),
   NG-006 (atomic `fs_write`), in `tools/builtin.py`, `models/openai_compat.py`, `tests/test_tool_safety.py`.
   NG-003 (only the same call turn after turn is a repeat, `agent/loop.py`), after the owner stopped paid runs.
   On this branch (2026-12-16): NG-005 (a cancel ends the pause before a model's retry: `ModelRequest.cancel`,
   `Budget.stopped`, `post_json`), NG-507 (`harness.tool_timeouts`, 300 s for a tool with no limit of its own,
   `tool.timeout`, in `tools/base.py`) and the rest of NG-004 (`cache_ratio` in `llm.result`), with
   `tests/test_waits_and_timeouts.py`. τ²'s bridged tools now run in a worker thread under the 300 s limit; the
   offline check passes as before. The full backlog with each item's status is `neuronium/docs/BACKLOG-deepseek.md`
   on `claude/neuronium-after-pr7-179734042330979`: mark these three done there once both branches are merged.
   None touches what the model sees on τ²'s path. Hold the rest of wave 1 that changes the loop or its context
   (NG-401…NG-405 compaction) until the honest measure of step 4 is in, so the version measured is the version
   checked; then take it, and wave 2 for the product (resume after a crash, a question to a person, Telegram, the
   sandbox before customers get `shell`). Never take its session-log upload to the provider, on by default there.

## 7. How paid runs happen (the owner's VM)

* **Every paid run is the owner's**, on their VM, after they say yes. The cloud session has no OpenAI key. Never
  ask for the key in chat, never call `request_credential` for `api.openai.com` (the owner declined), never write
  it anywhere. The owner exports it in the same command line as the run; they have that command.
* On the VM: the repository is `~/neurograd`, τ² and its venv are in `~/tau2-ab`, the host Python is 3.10 (enough
  for `tau2_show`), runs go in a detached `python:3.12` container. Give one-shot commands, each in its own block:

```bash
docker run -d --name <name> --user "$(id -u):$(id -g)" -e HOME=/tau2 -e TAU2_WORK=/tau2 -e OPENAI_API_KEY \
  -e DOMAIN=retail -e GUARD=1 -e V2=1 -e ARMS=neuronium -e LABEL=<new-label> -e TASKS=<ids> -e BUDGET=<dollars> \
  -v "$HOME/neurograd":/repo -v "$HOME/tau2-ab":/tau2 -w /repo python:3.12 benchmarks/vm/tau2_ab.sh pilot
```

```bash
docker logs -f <name>
```

```bash
python3 -m benchmarks.tau2_show --label <label> --domain retail --all --brief | tail -80
```

* **Runs on the owner's own models** need no key and keep no budget. With the server on the same machine:

```bash
docker run -d --name <name> --network host --user "$(id -u):$(id -g)" -e HOME=/tau2 -e TAU2_WORK=/tau2 \
  -e LOCAL_BASE=http://localhost:8000/v1 -e AGENT_MODEL=<served name> -e CUSTOMER_MODEL=<served name> \
  -e GRADER=<served name> -e CUSTOMER_TEMPERATURE=0.7 -e DOMAIN=retail -e V2=1 -e COMPUTE=1 -e TRIALS=2 \
  -e TASKS=<ids> -v "$HOME/neurograd":/repo -v "$HOME/tau2-ab":/tau2 -w /repo python:3.12 benchmarks/vm/tau2_ab.sh smoke
```

  The label names every model (`-customer-<model>-t0.7-grader-<model>`); `CRITIC=`, `JUDGE=`, `WRITER=`,
  `CASCADE=` add a role's model, `*_BASE` a role's own server. Run `check` first: its local conversations use no
  network.
* A container name in use: read that container's logs; `docker rm <name>` only once it has finished.
* τ²'s own log and the driver's standard error: `~/tau2-ab/logs/<step>.log` (`pilot.log`). Since 8c395eb a run that
  stops with a message says it in `docker logs` too.
* **A new setting gets a new `LABEL`.** The driver skips tasks a label already finished, and a label keeps one τ²
  commit.
* Do not change `benchmarks/vm/tau2_ab.sh` on the VM, or pull a change to it, while a run uses it: bash reads a
  script as it runs.
* Cost: the first-round retail run cost $0.57 for 18 conversations of Neuronium's arm (agent $0.33, customer
  $0.23, τ²'s judge $0.01); with a check that never ran, its conversations were short, so expect more. On airline
  Neuronium's agent cost about twice τ²'s. `BUDGET` stops a run before a task that could pass it.

## 8. Rules that held for this work

* Answer the owner in Russian, formal "вы", short and plain.
* No paid API spend without the owner's yes. No secrets in source, commits, logs or artifacts. No personal data
  (names, emails) in the repository or in requests to outside services. Stop only processes you started.
* Engine code: standard library only; tests offline and deterministic; every fix gets a regression test whose
  docstring starts "Regression:" and names the benchmark and task; prompts live in `prompts.py` and name no domain
  (no "airline", "certificate", "order" in a prompt's text); every engine change gets a `CHANGELOG.md` entry and the
  doc it changes; docs never claim more than the code does or the runs showed.
* A fix read from a task's conversation is measured on tasks it was not read from.
* Run every suite and the offline check before one batched push.

## 9. Syntropy and the Work Models (from 2026-12-16)

**Done in code (Syntropy 0.2.0, branch `claude/happy-hopper-8suhbx`):** the loop of `syntropy/README.md#work-models` —
`roles` (which of Neuronium's purposes each Work Model serves), `needs` (metrics → plan), `verify` (deterministic
verifiers; a judge is refused), `synth` (task families, a teacher behind any OpenAI-compatible server, every answer
verified), `real` (the journal and Neuronium's trajectories of accepted runs), `build` (files per Work Model, people's
and reference data at 20% or more, evaluation on people's held-out examples only), `recipes` (Qwen4-35B-A3B for cortex
and reflex as two adapters on one base; a small dense base as GGUF for a cheap reflex), `train` (TRL + PEFT,
SFT/DPO/KTO/GRPO, the verifier as GRPO's reward), `evaluate`, `artifacts`, the `syntropy` command and
`examples/business_families.py`. Two Work Models since the owner's word of 2026-12-16 (section 4): **cortex** (plan,
replan, repair) and **reflex** (the worker's steps and tool calls, and the decisions inside a graph — a branch, one
option of several, allow or hold — as steps without an action). The critic's calls (verify, guard, checklist, eval,
security) and the learner's belong to no Work Model; a manifest aimed at the critic is refused by the gate. A small
reflex served as GGUF (`syntropy recipe --serve gguf-q4_k_m`) is a way to serve reflex, not a third model; whether a
separate decision adapter does better is an ablation to measure. The family's rule 5 now reads "synthetic judgements
never train": synthetic *tasks* with a result computed by code may.

**What was checked:** the core's tests (standard library, offline); the trainer end to end on a tiny random model
on a CPU (`syntropy/tests/test_syntropy_train.py`, skipped without the `train` extra, so CI skips it: run it in a
venv with PyTorch, Transformers, TRL, PEFT and Datasets); `integration/`: the host's gate refuses a manifest aimed
at the critic's purposes (the yardstick) and leaves cortex and reflex `pending` (no plug-in serves a model).
**Tried on a real model (2026-12-16, on the session's CPU, no GPU, nothing paid):** Qwen3.5-0.8B from Hugging
Face, the example families, every step through the `syntropy` command. Held-out tasks were drawn from the same
families with their own seed and decided by the rule (synthetic, not people's: the numbers prove the plumbing, not
a Work Model). The models were served for `synth` and `eval` by a throwaway OpenAI-compatible server over
Transformers (base plus LoRA adapters by name; vLLM needs a GPU), and the merged decision model by llama-server.
The run came before the two-model change: what it calls *instinct* is reflex's decision family (`refund_decision`,
the same prompts and data, only the role's name changed), trained as an adapter of its own. Evidence and scripts:
`research/syntropic-learning/smoke-2026-12-16/`.

1. Base measured with `syntropy eval`: instinct 32/60, reflex 1/30 → `metrics.jsonl` → `syntropy plan --budget 300`
   (instinct 89 tasks, reflex 211).
2. `syntropy synth`: instinct with the base as the teacher (2 samples) plus the rule's answers; reflex with a
   reference call built by the rule (added to the family for the run only; the shipped one has none).
3. `syntropy build --min-real 0 --held-out heldout.jsonl`: 6 instinct and 4 reflex tasks repeated held-out ones and
   were left out.
4. `syntropy recipe --base <local path> --adapter lora --rank 16 --set '{"batch": 4, "grad_accum": 1, …}'` and
   `syntropy train`: instinct SFT 2 epochs (42 steps, 11 min); reflex SFT 25 steps (24 min); GRPO 6 steps on
   reflex from the SFT adapter and 10 on instinct from the base.
5. `syntropy eval --model <adapter> --base-model base`: instinct 47/60 (19 wins, 4 losses, p = 0.003); reflex
   27/30 (its 3 misses: the full price where the fee applied).
6. `serve.sh` as written: `convert_hf_to_gguf.py` on the merged model, `llama-quantize … Q4_K_M` (535 MB),
   `llama-server --jinja`; `syntropy eval` against it: 50/60.

GRPO: the verifier read the model's own XML tool calls (reward 1 where right); on reflex after SFT every group was
all right, so no gradient; on instinct from the base, the groups that disagreed gave one and the reward rose
(0.25 → 1 over 10 one-prompt steps, too few to measure).
**Fixed from it:** the verifier read JSON tool calls only (Qwen3.5 writes XML), so GRPO's reward on reflex would
have been 0; nothing guarded held-out tasks from training (`build`'s `held_out`); an unknown hyperparameter was
ignored (now refused); `eval` kept no per-example verdicts; the trainer said nothing of answers without reasoning
for cortex or of GRPO groups without signal; the example family rounded money as floats do (1017.765 → .76).
**Not checked:** a GPU, bf16, bitsandbytes and QLoRA, vLLM with two adapters, DPO and KTO on real weights, cortex
with reasoning on, Qwen4's chat template and its `reasoning_effort` switch (check the model card), a measurement
on people's data. On a GPU, install `flash-linear-attention` and `causal-conv1d`: without them Qwen3.5's
linear-attention layers run on slow reference code.

**Next, in the order that makes sense (each needs the owner's word):**

1. **The loop once on a GPU** with a small base (a few-billion base for cortex and reflex as two adapters; one
   reflex adapter on decisions and tool calls together, against two separate adapters), with the example families:
   what the CPU run above could not check. On a pre-Ampere GPU (Turing) train in fp16 (`"bf16": false`) and serve
   GGUF: no bf16, no FP8 in vLLM. Rented GPU time is a paid run: the owner's yes first.
2. **Task families from real processes.** τ²'s retail and airline policies as families for both Work
   Models, from τ²'s **train** split only. Never a task, a conversation or a policy detail read from the test
   split: section 6's 19 unread retail tasks stay unread, and a model trained on τ² is measured on the test split.
3. **Neuronium: serving a Work Model through the gate** — a `model`/`lora` artifact that routes a role's calls to
   a served model once measured. An engine
   change: `CHANGELOG.md`, docs, regression tests, as section 8 says.
4. **`neurograd.trajectory/1`** in `contracts/`, so `syntropy.real.from_trajectories` reads a versioned format.
5. **Multi-turn families** (a simulated customer, as APIGen-MT, arXiv 2504.03601, does for τ-bench), with the
   result checked on the environment's final state.

## 10. The Syntropic Learning article (2026-12-16 and 17)

**The owner's words.** 2026-12-16: «напиши статью научную - посмотри про синтропию все
research/syntropic-learning/paper.md», then «сделай ревизию статьи и на англ это». The owner writes their own paper;
`paper.md` stays as it is, as material: the article is a separate text, and `paper.md` is unchanged (check with
`git diff --quiet research/syntropic-learning/paper.md` against the base). Ask before touching `paper.md`.

**Where it is.** Branch `claude/exciting-pasteur-ks7w6q`, draft PR https://github.com/andre-kuzminykh/neurograd/pull/13
(title "Research: a scientific article on Syntropic Learning (English and Russian)"). It is **stacked on PR 8**: the
research folder and Syntropy 0.2 exist only on `claude/happy-hopper-8suhbx`, so PR 13's base is that branch and its
diff is the article alone. Commits: d58f1a3 (the Russian article), 66c331b (a merge of PR 8's branch, which had
moved), d7a141b (the revision and the English version), then this handoff. CI was green on d7a141b (10 of 10), no
merge conflict, no reviews. Check-ins on the PR stopped on 2026-12-17 after three empty ones; GitHub events still
reach the session that subscribed.

* If PR 8's branch moves: `git fetch origin claude/happy-hopper-8suhbx && git merge --no-edit FETCH_HEAD`, never a
  rebase.
* When PR 8 merges: `gh api -X PATCH repos/andre-kuzminykh/neurograd/pulls/13 -f base=main`, then merge `origin/main`
  into the branch if GitHub reports a conflict. Never merge PR 13 yourself.

**What exists.**

* `research/syntropic-learning/article.md` (English) and `article.ru.md` (Russian, with an English abstract), version
  1.1, the same text. A method paper with a pre-registered protocol: **no results**, and it says so in a box at the
  top. Sections 1–10 (introduction; related work with Table 1, the positioning; the formal model: three graphs,
  operation contracts, decision nodes, three functions served by two Work Models; the method; implementation and
  environments with Table 3, what is implemented and what is proposed; the protocol: hypotheses H1, H1′, H2–H5,
  arms, power, decision rules, the lean first experiment; the pipeline check of 2026-12-16 as a check, not a result;
  threats to validity; limitations; conclusion), Appendices A–C (data record schema, proofs, the arithmetic of every
  number), equations (1)–(21), Tables 1–7, two mermaid figures, 89 references.
* What it adds to `paper.md`: **Statement 1** (properties of Syntropy's gap rule, formula (13), as `needs.plan` codes
  it); **Statement 2** (gap-proportional allocation is optimal for every budget if and only if
  $f_i(n) = u_i\,g(n/u_i) + \text{const}_i$: one curve shape stretched by the gap, no transfer, equal cost per example);
  **Statement 3** (greedy marginal allocation is optimal for separable concave returns at equal batch cost, and within
  $\max_i \Delta_i(0)$ with different costs); the proposed gain allocator (16) as a noisy estimate of that rule; regret
  (19) and failure attribution (20) made formal. Formula (13) reproduces the smoke run's plan, 89 and 211 of 300.
* `research/syntropic-learning/article-src/`: the sources (citations as `[pN]` from `paper.md`'s list), `build.py`
  and `checks/`. Its `README.md` says how to edit, build and check; read it before any edit. The generated articles
  must never be edited by hand: `build.py --check` catches it.

**The revision (2026-12-16).** An independent reviewer read version 1.0 against the code; every finding was
confirmed, and each is fixed in both languages. Do not undo any of these:

1. Statement 2 was a sufficient condition stated as if necessary; now an if-and-only-if with hypotheses ($J \ne
   \varnothing$, $B > 0$, strict concavity, an interior optimum) and a proof both ways.
2. The gain allocator is "a noisy estimate of the greedy rule", not "optimal". UCB (16): $\hat{s}_i$ is the standard
   error of $\hat{g}_i$, one probe per slice first, $t$ the total number of probes.
3. "The loop is implemented" became "its steps are implemented as separate commands"; multi-round orchestration,
   replay of earlier rounds and the near-duplicate and policy filters are marked proposed (Table 3, abstract,
   contributions, Limitations).
4. The labelling discipline follows the family's rule 5: RQ4 and H4 compare an executing verifier with training on
   unverified teacher answers (`none`, a labelled sandbox-only control); a judge that only removes samples after the
   verifier is a secondary arm that runs only under a written exception and never touches the validation set or the
   test. Contribution 3: admission to work only on people's held-out examples.
5. The pipeline check is said exactly: built with `--min-real 0` (synthetic only, recorded as `synthetic_only`;
   Syntropy's default is 0.2); defect 2 = held-out prompts coincided with synthesized ones and were left out before
   training (not "leaked into training"); defect 4 = the paired test was computed but cannot be re-checked from the
   record.
6. Algorithm 1 never reads the locked test: only its prompt hashes; a match halts the run as a split error.
7. Statistics: McNemar per seed; the pooled analysis averages each task over seeds and bootstraps tasks clustered by
   split group (family × motif); one primary comparison per hypothesis (H1: `gap` vs `uniform`; H2: non-inferiority
   of two vs three models on decisions, margin 3 points; H3: unseen compositions).
8. A round is syntropic on the validation set; a series is syntropic if the locked test, opened once, confirms it.
9. Symbols no longer collide (Table 2 lists them); every proof states its hypotheses; citations of SwS and of the
   spurious-rewards work say only what those papers say.
10. Russian wording throughout (the terms are in `article-src/README.md`).

The revision itself has not been reviewed independently.

**Open for the owner — ask, do not decide.**

1. **H4's `none` arm** (training on unverified teacher answers, as the control) is a deliberate, labelled,
   sandbox-only exception to rule 5. Keep it, or drop it (then H4 compares the verifier with verifier+judge, and that
   arm itself needs a written exception). Asked on 2026-12-16; no answer yet.
2. **The title and the authors.** The header says "Authors: to be given by the project owner".
3. **The model name.** The article names the smoke run's open base model (Qwen3.5-0.8B), as the other research
   documents do, twice: the lean experiment's base (Section 6.9) and the pipeline check (Section 7.1); rule 6 forbids
   model identifiers in docs. If the owner reads rule 6 strictly, write "an open 0.8B-parameter model" there in both
   sources.
4. **An arXiv version** (LaTeX, the figures redrawn as PDF): not asked for; do not start it unasked.

**Next, each on the owner's word.**

1. A second independent review of version 1.1. Brief the reviewer with the code and the record, not with these
   conclusions: `syntropy/src/syntropy/needs.py`, `build.py`, `roles.py`, `research/syntropic-learning/smoke-2026-12-16/`.
2. Results only after the lean experiment (Section 6.9; `plan.md`) runs on its own branch
   (`research/syntropic-learning-exp`) with the owner's yes — on the owner's GPU (RTX 8000, 48 GB, Turing: fp16,
   GGUF), not on paid APIs. Then a new version: the status box, the abstract, Section 7's place and the results
   tables change, and every table is filled from run logs only.
3. When code changes what Table 3 says (the gain allocator, orchestration, replay, the near-duplicate filter, the
   gate), update the article in both languages in the same branch.

**Before a push.** `build.py --check` (exit 0), both JavaScript checks with 0 errors, `paper.md` unchanged. Only docs
change here, so no framework's suite is needed; CI runs them anyway.
