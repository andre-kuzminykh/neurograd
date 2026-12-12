# Handoff: where the work stands and what comes next

Last updated 2026-12-12. Written for the next agent (or person) who picks this work up. Read it whole before acting,
then [AGENTS.md](AGENTS.md). Nothing here overrides the owner's own words in the conversation.

## 1. Where to work

* **Repository:** `andre-kuzminykh/neurograd` (public). Default branch `main`.
* **Branch:** `claude/cool-feynman-5v6tc7`. Commit and push only there. PRs #1 to #6 from this branch are merged into
  `main`. Eleven commits since #6 are on the branch and in no PR (and this file's own):

  | Commit | What |
  |---|---|
  | 016108a, f0751ed, 41bece8, 520f76f, 337e25e | τ² results write-ups; `tau2_show` |
  | a4ba171 | the agent looks before it asks; the check of a reply catches refusals the rules do not support |
  | 21388c2 | the check before an action judges by a checklist of the rules, says what to do instead; the person's yes before a change (`confirm_writes`); `verify_after`; τ² retail domain and trials |
  | 8de1f2f | `tau2_show --all --brief`; `tau2_ab.sh` `TASKS` |
  | a211d39 | a check whose model call fails holds the call back with its cause; `tool.error` events; one yes is enough |
  | 9e2427f | the τ² driver asks every configured model once before the first conversation (`preflight`) |
  | 8c395eb | a run that stops with a message (the preflight's) prints it on standard output too: `docker logs` shows it |

  No PR is open. Do not open one, and never merge, unless the owner asks.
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
* `syntropy/`, `pygmalion/` — skeleton frameworks (learning from corrections; synthetic personas). Not in scope
  now. `syntropy/README.md` holds the instruction for a dataset and a fine-tune, which the owner asked for earlier.
* `integration/` — tests across the frameworks. `contracts/`, `reports/`.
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
T2V/bin/python -m benchmarks.tau2_offline_check   # from the repository root; ends with "all checks passed" (41)
```

Run it after any change to the engine's loop, its prompts or the τ² driver. It catches what unit tests miss (it
caught a broken replay and a judge LiteLLM could not route), but its fake provider accepts every model: a model the
key may not use is caught only by the driver's preflight on a real run.

## 4. The goal, in the owner's order

1. **Show, with an existing model, that the harness itself is strong** on business-operations benchmarks.
   Now: τ²-bench (airline, retail; telecom not yet supported).
2. Then train the owner's models (nr-1-cortex for planning, nr-1-reflex for execution) on synthetic business
   tasks, and take the benchmarks with them. Syntropy, Pygmalion and training are the next step, **not now**.

The owner approved this plan on 2026-12-11 ("связка лучших приёмов, бьём бенчмарки, потом тренируем модели"):

1. Rules as code checks: the policy turned into deterministic checks of a call's arguments against what was read.
   Prior art exists (IBM arXiv 2507.16459, NOMOS 2610.11030, VeriGuard, SMT solver-aided 2603.20449), so what is
   new has to be measured, not claimed.
2. Numbers computed by a tool, never by the model (totals, refunds, price differences).
3. Risk-tiered models: a stronger model only for the check before a write and for the write itself.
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
* **In those 36 retail conversations not one check before a write finished** (0 `guard` events). In the second
  round the checklist's model was asked 3 to 6 times a conversation and no checklist file was ever written. The
  check's own model call (GPT-5 mini, `roles.guard`) failed every time, the agent got a bare `ERROR`, made no change
  and told customers it had a technical issue. **Those two runs measure a broken check, not the harness.** The runs
  kept no cause. The likeliest one: the key used now comes from a different place than the one the airline runs
  used, and may not have access to GPT-5 mini. Unproven.
  What the code says (read 2026-12-12, nothing paid): the failure was an exception other than `ValueError` (an
  unreadable or cut-off answer would have left a `guard` event), most likely `ModelError`, an HTTP answer that was
  not 2xx; the request's parameters for the check are the same as in the airline runs that worked (no engine or
  config change between them); the customer (GPT-5.2) and τ²'s judge (GPT-5.4 mini) answered on the same key
  through LiteLLM, so a project that allows only some models is likelier than a key with no GPT-5 access. The
  cause of the old runs cannot be recovered: each conversation's engine database lives in a temporary folder.
* Two real behaviour faults were read from retail conversations and fixed in a211d39: a second request for the same
  yes made the customer leave (task 40); the agent skipped authentication once (task 17, not fixed by itself).

## 6. Open right now, in this order

1. **The diagnostic run.** The owner started a 3-task run on their VM: container `tau2-retail-v2fix`, label
   `ab-gpt-4.1-mini-guard-judge-gpt-5-mini-v2-fix`, `TASKS=5,17,40`, `V2=1 GUARD=1 JUDGE=gpt-5-mini`, budget
   $0.5, on commit 9e2427f. A second start of the same command said the name is in use, so a container of that
   name exists. Which run it is, is not certain: an earlier message proposed the same name and label for all 18
   tasks on a211d39 (no preflight, but rows keep `errors`). Either way its cause is readable. **Where:** before
   8c395eb the driver's standard error, the preflight's words included, went only to `~/tau2-ab/logs/pilot.log`
   on the VM (`tau2_ab.sh` appends it there), so `docker logs` of that container may show nothing. Ask for
   `docker ps -a --filter name=tau2-retail-v2fix`, `docker logs --tail 30 tau2-retail-v2fix`,
   `tail -40 ~/tau2-ab/logs/pilot.log` and the `tau2_show --brief` of the label. It ends one of two ways:
   * **The preflight stopped it** ("a model Neuronium's config names did not answer", with OpenAI's words): no
     money spent. Either the owner enables GPT-5 mini in the key's OpenAI project, or the check runs on the agent's
     model (drop `JUDGE`; the label loses `-judge-gpt-5-mini`).
   * **It ran:** read `failed call …` and `error:` lines in `tau2_show --brief` (rows keep `errors`; a held check
     keeps `error`). Fix the cause with a regression test that names the task.
2. **All 18 tasks with the fix**, new label, Neuronium arm only; compare with τ²'s agent's 12 of 18. These tasks'
   conversations were read, so this checks the repair; it measures nothing.
3. **An honest retail measure** on test tasks none of whose conversations was read: retail's test split has 40;
   the 21 of label `…-v2` were all seen in `--brief` form (5, 9, 12, 17, 18, 26, 27, 32, 33, 36, 38, 39, 40, 42,
   45, 49, 51, 53, 56, 60 and one more: list them from that label's rows). Both arms, `TRIALS=4`. Note:
   `excluded()` in `tau2_agent.py` leaves out only airline's read tasks; give retail's with `TASKS`.
4. Then the approved plan of section 4, item by item, each measured on tasks it was not read from.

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
