# Handoff: where the work stands and what comes next

Last updated 2026-12-27. Written for the next agent (or person) who picks this work up. Read "Start here" whole before
acting, then [AGENTS.md](AGENTS.md) and [neuronium/AGENTS.md](neuronium/AGENTS.md). Nothing here overrides the owner's
own words in the conversation.

## Start here (2026-12-27)

**In one line:** the engine is whole and on one branch; a task is a live graph of operations in the browser, in the
terminal and in Telegram, beside a living map of the files it reads. What is left first: **the owner's word on the
page, then the gaps beside other harnesses** (a list of steps in the tool loop, a sandbox).

### A. Repositories and branches

| Repository | Access | What for |
|---|---|---|
| `andre-kuzminykh/neurograd` (**public**, default branch `main`) | read and write | everything |
| the owner's product (private; its name is in the conversation, never in this file) | **read only, and only the interface of its graphs of operations and of files** | the look of the page. Everything needed is already written down in [neuronium/docs/WATCH-UI.md](neuronium/docs/WATCH-UI.md); it need not be opened again |
| `google-research/harness2` (Apache 2.0), read at commit `6868817` | read only | only to compare "Other ways" with its source. Never run it, copy no code |
| `sierra-research/tau2-bench` at `d92229001ad5` | public clone | the τ² offline check (section 3) |

| Branch | State | What to do with it |
|---|---|---|
| **`claude/gallant-fermi-h2wag7`** | **everything**: 18–27.12, with `claude/nifty-cori-e43hhk` merged in (`f9995e5`) | **start here** |
| `claude/nifty-cori-e43hhk` | the parallel session's branch (AI employees, own models); all of it is in the branch above | push nothing to it |
| `main` (016b963) | everything up to PR #12; `install.sh` from the README still installs this | the target of a PR, when the owner says yes |
| the other `claude/*` | merged, old, or the owner's open drafts (#8, #13, #14, #15) | leave them |

```bash
git fetch origin claude/gallant-fermi-h2wag7 && git checkout -B <your-branch> origin/claude/gallant-fermi-h2wag7
```

Push only to your own branch. **No PR without the owner's yes.** Another session of the owner's works on the product
that embeds this engine (its "step 4": employees and processes read the web and connected systems by themselves; nearly
written there, not checked, not committed). That is its work: do not touch it.

### B. What was done, 24–27.12

| Commit | What | Where |
|---|---|---|
| `f9995e5` | Both branches joined, every suite passed | |
| `fca0e85` | **NG-1401** a plan goes back to work after a failed check, with new steps; a damaged plan never loses steps silently; the answer is in the person's language. **NG-1402** every step of a run is an event, `opgraph.py` folds them into one graph | `agent/`, `opgraph.py` |
| `bd989ce` | **NG-1403** the page: `neuronium watch`, live or as one file, a time line to any moment, a yes given in its node, words added | `web/`, `cli_watch.py`, `serve/http.py` |
| `d4b7d1e` | The same graph in the status of Telegram and Slack, and the button 🕸 that sends the recording; a secret cut in the middle is masked too | `channels/` |
| `3973845` | **NG-1406** the check is told which files the run saw in a list and did not open; on a phone the wires no longer cross the cards of sub-agents | `agent/recursive.py` (`unopened`), `prompts.py`, `web/graph.js` |
| `6334d9f`, `581017f` | A model on the person's own server is waited for up to 600 s and never asked the same twice | `models/router.py` (`patience`, `is_own`), `models/base.py` |
| `3a73393` | A list written out in `foreach` is gone over item by item | `skills/ir.py`, `skills/runtime.py` |
| `1a58d2a` | **NG-1405** the page in the look the owner chose, with a second view: the graph of files, the tree, a file as a paper | `web/`, `docs/WATCH-UI.md`, `tests/page/` |
| `76efbd7` | **NG-1404** every call says which files and pages it reads, writes, sends or found; `GET /v1/files` gives the project's folder as a graph | `files.py`, `opgraph.py`, `tools/base.py` |

Checked here, on the last commit of 27.12: the engine's suite with e2e, integration, Syntropy, Pygmalion, and the changed
parts on Python 3.10; the branch installs from scratch with `install.sh` in 6 s. The page was looked at in a browser: live and as a recording,
wide and on a phone, dark and light, and with a real run. `6334d9f` alone has one failing test, mended by `581017f`.

**Live, with a real small open model (4 billion parameters) on a processor, free.** One task: read all the notes of a
folder, add up an estimate, write a summary. (1) Plan mode: a plan takes about 100 s, and on the
busy machine 120 s were not enough (mended); then its plan was
refused twice (Python in `code` steps, a list given to one `fs_read`), the engine said so and the tool loop did the task,
10 minutes in all. It had skipped one of three files, made up a line, and the check gave 1.00: NG-1406. (2) The tool loop
on the mended code, 6 minutes: the check named the file, the work went back, the file was read, the summary corrected; a
made-up line stayed in it, and the run ended honestly with "the check did not pass", 0.30. So the harness catches what a
small model misses, and does not make it a strong one. **Never tried live:** a sub-agent, *Other ways*, the example
company, a real Telegram or Slack with 🕸.

### C. What to do next, in order

1. **The page (NG-1405) is built: let the owner look at it,** then mend what they name. Their words: tasks are seen as a
   graph of operations, everything is a graph, it is rebuilt on the way, and this must be the most striking thing the
   engine has. The design with its numbers and what is not done: [neuronium/docs/WATCH-UI.md](neuronium/docs/WATCH-UI.md).
   To see it with no model and no network (a run as a file; the page live; pictures by a browser):
   ```bash
   cd neuronium && python tests/page/demo.py /tmp/run.html 0.05 && node tests/page/shot.js /tmp/run.html /tmp/shot 1440 900 dark end
   ```
   ```bash
   cd neuronium && python tests/page/demo.py --serve 8791 .3
   ```
   ```bash
   cd neuronium && node tests/page/live.js http://127.0.0.1:8791/watch /tmp/live 390 844 light
   ```
2. **More live runs with a real small model:** a sub-agent, *Other ways*, the example company, the page live beside it;
   section 3 says how to have a free model. Each defect: a fix and a regression test. Seen in the last runs and not done:
   a plan's `code` step with Python in it could become a call of the `python` tool, when it is allowed, instead of a
   refused plan; a file tool given a list could go over it; an answer that only says "it is in the file" could be judged
   together with that file.
3. **The harness beside Harness², Claude Code and Codex** (the owner wants it on a par). Checked in the code on
   2026-12-27: none of these is there yet. NG numbers: section 9 and `neuronium/docs/BACKLOG-deepseek.md`. In this order:
   1. **A list of steps in the tool loop, ticked as it goes** (NG-704). It also gives the loop the graph a plan has. A
      sketch: a tool `steps` that only the loop offers, one call with the whole list `[{what, state: next | now | done |
      dropped}]`; the loop keeps it, emits `loop.steps` and puts it back after a compaction (`agent/loop.py`, where
      `loop.turn` is emitted); `opgraph.py` (`_on_loop_turn`) puts the turns made while a step is `now` into that step's
      chapter, shows the next ones as waiting nodes and a changed list as a `change`; `chapters()` in `web/graph.js` and
      the status in `channels/` already know both for a plan.
   2. **A sandbox** for `shell` and `python` (NG-201…205). It needs the owner's word on what may be installed.
   3. **Going back to a step:** the files and the talk as they were before it, and on from there. `changes.py` knows what
      a run changed, the transcript (NG-501) holds the talk; no copy of a file before a change is kept today.
   4. **The answer as it is written.** No model adapter streams (`models/`); the page and the chats get it whole.
   5. **A plan shown for a yes, or a change, before it runs.** Questions and approvals exist, a plan is not one of them.
   6. **Long commands in the background** (NG-701; today what a command leaves running is stopped) and helpers (NG-702).
   7. **An edit of several places or files in one call** (NG-304); `fs_edit` changes one.
   8. **Work on code:** a language server (NG-907), a git copy per run (NG-1003), pull requests and CI (NG-1004).
   9. **MCP over HTTP with a login** (NG-904); `tools/mcp.py` starts local programs only.
   10. **Hooks in Claude Code's format** (NG-801), a reviewer for the `auto` mode (NG-802), **schedules** (NG-1002).
   11. **A measure:** the same tasks on code and office work, one model, beside Claude Code and Codex. Paid calls, so it
       needs the owner's yes. Until then "on a par" is an opinion.

   For small local models also: JSON held to a schema; a recorded run replayed without a model as a test.
4. **The owner's live test in Telegram** (commands in E): write while a task runs (➕ ⏭ 🔄); ⏹ then ▶️; 👎, say what is
   missing, 🔀; and 🕸. Then read `neuronium trace last --events`.
5. **Measure** *Other ways* and `harness.check_rounds` on tasks whose right result code can check, before saying they
   help; run the τ² offline check (section 3), which was not run since `c7dab61`.
6. **From the parallel session:** try `neuronium setup slack` in a real workspace; decide what a company needs first of
   "What it does not do" in COMPANY.md; measure `"harness": {"strategy": "direct"}` for models that think by themselves.
7. **A PR into `main`** when the owner says yes. Then the product's open items (section 8.1; its item 2, the refine step
   without tools, is solved).

### D. Waiting on the owner

* A PR into `main`: yes or no.
* The names of their models for the config's `models` (the bot's model list; never write them into code or docs).
* `learn.cost_weight 0.3`: suggested, because the verifier passes nearly everything and the bandit cannot tell a costly
  strategy from a cheap one.
* Knowledge bases from folders (`neuronium kb add/list/sync`, `/kb`, internal search before the web); a `/trace`
  command in the bot; Google Drive through an rclone copy of one folder, or an MCP server with their own OAuth client.
* What the voice message said that the bot answered about Shakespeare.
* The measures (section 11), and the paper's open questions (end of the history below).

### E. The owner's VM, and commands to give them

**To try this branch beside an installed engine** (Mac or Linux; its own folder, touches nothing else; it asks for a
model, search, a voice and a bot's token: for a test, a new bot from @BotFather, not the working one):

```bash
curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/main/install.sh | NEURONIUM_REF=claude/gallant-fermi-h2wag7 NEURONIUM_APP=$HOME/.neuronium-test NEURONIUM_AGENT=$HOME/neuronium-test NEURONIUM_BIN=$HOME/neuronium-test/bin sh
```

**The working one:**

Neuronium is in a venv, `~/.neuronium-app`; the agent's folder is `~/neuronium`; the bot is the systemd user service
`neuronium-telegram`; Python there is 3.10. A new build is installed by its full commit id, after the push:

```bash
~/.neuronium-app/bin/python -m pip install --quiet --force-reinstall --no-deps "neuronium[pdf] @ https://codeload.github.com/andre-kuzminykh/neurograd/tar.gz/<FULL_SHA>#subdirectory=neuronium"
```

```bash
systemctl --user restart neuronium-telegram
```

```bash
cd ~/neuronium && ~/.neuronium-app/bin/neuronium trace last --events
```

```bash
journalctl --user -u neuronium-telegram -n 100
```

### F. How to work here

* **With the owner:** Russian, formal «вы», short and plain; they often dictate by voice. They want things done, not
  discussed: decide, do, report. Each command in its own block. Say plainly what was not tested.
* **Never without their yes:** a paid API call, a PR, a merge, a release. Never ask for a key in the chat and never call
  `request_credential` for the model provider they declined; keys go only into their server's terminal. Do not add rclone's
  download host to the cloud environment.
* **This file is public.** No personal data, no secrets, no model identifiers here, in code, docs or commits.
* **Before a push:** every suite (section 3), with the real exit code: `… > out.txt 2>&1; echo EXIT=$?`, not a pipe into
  `tail`. `bash neuronium/tests/suite.sh` runs the engine's tests in four parts at once, about a minute. The engine's
  pytest prints no count of tests: look at the exit codes. CI runs only on a PR or on `main`, so nothing on this branch
  has been through it.
* **Every change:** a test (a bug: a docstring that starts `Regression:`), `CHANGELOG.md`, the doc it changes. A new
  route goes into `docs/API.md`, a new purpose into both role tables: tests check both.

### G. Facts of the code that save time

* **A run:** `Engine.run` → `open_run` → `_conclude(ctx, task_type, work)` → `Agent.solve` (fast path, plan or loop) →
  `close_run`. A new kind of run (as `Ways.run`) should go through `_conclude`: a stop, steering and the status then
  work as for any other.
* **Private settings of a run** are harness keys that start with `_`; they are not stored with the run, and a sub-run
  gets only those in `INHERITED` (`agent/recursive.py`). A new one that must hold for the whole tree goes there; its
  absence was the shadow-run bug.

  | Key | Meaning |
  |---|---|
  | `_request`, `_earlier` | the person's own words now and before: the language of the answer |
  | `_context` | the conversation or material given with the task |
  | `_tools_off`, `_skills_off`, `_within`, `_model` | what a chat chose |
  | `_shadow` | `True`: nothing but `read` tools is really called; `"look"`: the network too |
  | `_way`, `_again` | the change a try is given; the runs whose task it does afresh |
  | `_checklist`, `_permission_mode`, `_bandit` | the acceptance items, how actions are allowed, the knobs under trial |

* **Tests:** `make_engine(handlers, config)` → `(engine, model)`; `ScriptedModel` answers by purpose (a string, a dict, a
  callable, or a list used in order; `a.b` falls back to `a`, then to `*`); the fast path is off there. Telegram:
  `make_bot`, `message()`, `press()`, `feed()` in `tests/test_telegram.py`.
* **Telegram buttons** carry `r:<run>:<letter>`; the letters are listed in the docstring of `on_reply`.
* **The graph:** `OpGraph.take(event) → patches`; the page, the recording, the terminal and the bot fold the same
  patches. A new thing the engine does needs an event, a branch in `opgraph.py`, a word in `web/words.json` in both
  languages (`tests/test_watch.py` finds a missing one), and a case in `tests/test_opgraph.py`.
* **A tool that searches** appends what it came to (paths, addresses) to `t.found`; one that sends a file has
  `meta={"how": "sent"}`: then the graph of files shows it.

## The parallel session's notes (2026-12-25)

* **Branch now:** `claude/nifty-cori-e43hhk`, pushed. Since `7a4be31` it holds **AI employees for a company, in Telegram
  and Slack, with access, wishes and models of their own** (NG-1301…1353). Why: the owner opens the engine to
  developers, who will connect it to messengers, hire employees, manage access and tune open models on their own work.
  No PR and no move of `main`: both are the owner's to decide.
* **Read** [`neuronium/docs/COMPANY.md`](neuronium/docs/COMPANY.md) (the handbook), then
  [`neuronium/docs/OWN-MODELS.md`](neuronium/docs/OWN-MODELS.md), then "A company: employees, people and access" in
  [`neuronium/docs/ARCHITECTURE.md`](neuronium/docs/ARCHITECTURE.md).
* **Where it is.** `neuronium/src/neuronium/company/`, one class on another: `Directory` (people, roles, invitations,
  tokens, the record) → `Staff` (employees) → `Preferences` → `Desk` (runs, approvals, limits, "forget me") →
  `OwnModels` (export, compare, switch, roll back) → `Company`. **One pure function decides**, `access.decide`; every
  surface asks it, and `tests/test_company_access.py` is its table. In a chat: `channels/office.py` is the same company
  for every messenger, `line.py` is what a messenger must be able to do, `slack.py` and `telegram_office.py` do it;
  `websocket.py` is a client on the standard library. Over HTTP: `serve/company_api.py`. In the terminal:
  `cli_company.py`. The engine itself got three small things: a run may belong to one person, a gate beside the
  permissions (`ToolRegistry.gate`), and a model's entry that says how work is done on it.
* **Tests** need no network: `tests/slack_server.py` is a training Slack (the Web API and Socket Mode over a real
  WebSocket on 127.0.0.1). At `3adc1d8`: Neuronium 1687 passed, 6 skipped (no PostgreSQL test database) on Python 3.13
  and 3.10; Syntropy 102 passed, 1 skipped (108 passed where its trainer is installed); Pygmalion 168; `integration/` 23;
  `benchmarks/tests` 96.
* **Seen live** with a real model: an employee hired in words, two people with different wishes asking the same thing (the
  same facts, another form), a yes and a no pressed by somebody else, a guest refused. Slack was the training one: **nothing
  has been tried against the real Slack**, whose documentation this session could not reach; what it expects was read from
  Slack's own packages. A small open model was tuned on an employee's work on a CPU; the numbers are in OWN-MODELS.md.
* **Walked by a second pair of eyes** (25.12, a clean folder, the README's and COMPANY.md's own commands, a real model):
  a person's wish leaked into a letter to a supplier ("amount, including VAT"), so only the step that writes the answer
  is shown the wishes now (`Ctx.wishes`): of ten letters, five by a plan and five by the tool loop, none carried it;
  before, four of four in the loop did. A letter was signed with the employee's own name; a run killed in its terminal went on
  asking, and took a yes that led nowhere; `… | head -1` ended with a traceback. All with their tests.
* **Run `integration/` after any change to prompts, purposes or memory.** It holds what the three frameworks promise each
  other: here it caught a correction that reached the planner, and Syntropy's copy of the purposes left behind.
* **Next, in this order:** try `neuronium setup slack` in a real workspace; read "What it does not do" in COMPANY.md and
  decide what a company needs first (a sandbox for employees with commands is the largest gap); measure
  `"harness": {"strategy": "direct"}` as the default for models that think by themselves. The default prompt asks for
  step-by-step reasoning, which a provider of such a model may decline; the engine now asks once more for the answer
  alone, at the price of a call.

## The parallel session's notes (2026-12-22)

* **Branch then:** `claude/nifty-cori-e43hhk`: all of `claude/gallant-fermi-h2wag7` plus **a run with its caller's tools,
  instructions and model** (NG-1201…1206, `neuronium/src/neuronium/caller.py`, `tests/test_caller.py`,
  `docs/API.md` "Your tools and your model"). Why: the owner's product runs its agents on this engine, and its data,
  rights, approvals, budgets and model keys must stay in the product. The engine asks for each tool call and each
  model call over the run's stream, and the product answers. No PR: the owner has not asked for one.
* **Three things the loop does better since then** (NG-1207…1209, `tests/test_back_to_work.py`; the third: a
  person's no is final, the check is told of it and nothing goes back to work over it): with
  `harness.check_rounds` an answer that fails its check goes back to work with its tools instead of being reworded
  (off by default: no benchmark has measured it yet; the owner's product sets 2), and `delegate` with
  `read_only: true` gives sub-agents that may only read, which work at the same time.
* **Long documents, 23.12** (NG-1210…1214, `tests/test_long_answers.py`), found when the owner's product gave its AI
  employees documents to write: the check reads the whole answer (it saw the first 12,000 characters and sent a
  finished document back as cut off); an old tool result stays whole until the conversation nears its limit (0.6 of
  it, or 60,000 tokens) and then keeps up to 5,000 characters, not 600; a call cut by the model's output limit is not
  made and not repeated: the model is asked for a smaller one, and after three in a row the run answers with what it
  has (`loop.cut`, reason `cut`); neighbouring reads of one turn run at the same time, writes keep their order;
  a sub-agent is told that only its last message is read, so it says there what it found. Whole suite: 890 tests, 6
  skipped, one failure (old pictures, which now stay while there is room), its test amended and green. Not measured
  on a benchmark with a live model yet.
* **Ideas read in another harness (`deepseek-ai/deepseek-harness`, MIT; ideas, no code), not done:** take up a running
  run again after the caller restarts (`/calls`, `/events?after=`); a tool that edits a long draft in place instead of
  writing it again; a plan the person sees with its steps ticked; a recorded run replayed without a model as a test.
* **Not done:** pictures from a caller's tool (an answer's `content` is text or data); `redo`/`auto` of a run that
  worked with its caller's model asks the workspace's own model, and stops as `offline` where there is none; a skill
  learned from such a run names the caller's tools, and another run without them fails its steps (use
  `record: false`).

## This branch, 18–23.12

### B. What was done, 18–23.12

All of it is pushed, with tests. **Tested offline only, with scripted models, unless a line says the owner tried it.**

| Commits | What | Where |
|---|---|---|
| 5aacb08 | Pictures reach a model that sees them (NG-905) | `models/`, `tools/builtin.py`, `tests/test_pictures.py` |
| d42005e … 159f98f | Fixes from the owner's first live test in Telegram: current things are looked up, answers in the person's language, today's date, the steps in the status, a plan that found nothing searches the web | `prompts.py`, `agent/recursive.py`, `channels/telegram.py` |
| ddd02ea | An answer from web pages links each fact to its page | `agent/recursive.py` (`linked`) |
| 293dbd1, 65c8da0 | Tools, skills and folder chosen for a chat with buttons, and held to by the run | `channels/telegram.py`, `_tools_off`, `_skills_off`, `_within` |
| 4dee929, 2d132d6, d6f355c | The bot's interface: designed, then built: keyboard, settings, model list, 👍 👎, 🔁, 🧩, 🗑, ⏹, conversation with a summary | `docs/TELEGRAM-UX.md`, `channels/telegram.py` |
| 21a689c | From the owner's second live test (phone prices): 🔁 keeps the answers its run was given | `channels/telegram.py` |
| da8ed47 | A message written while a task runs goes into that task | `Engine.steer`, `Budget.said`, `tests/test_steer.py` |
| **c7dab61** | **Other ways** (🔀) and **lessons that name their evidence**, after Harness²; a shadow run's sub-agent no longer acts | `learn/ways.py`, `learn/learner.py`, `tests/test_ways.py` |

**The last piece in more detail**, since nobody has used it yet:

* **Flow** (`Ways.run` → `_search`): `_propose` (from the run's numbered steps `B1…`: at most one change of the method
  and one of the knowledge, each citing a step) → `_probe` (each tried alone, a sub-run of kind `try`, two threads) →
  `_compose` (`helped`, `hurt`, `no effect`, `confounded`; then adopt, merge with one more try, or keep) → `_choose`
  (blind, under letters) → `_finish` (graph, verdict and mode of the chosen try copied to the new run; `ways.done`).
* **Purposes:** `ways.propose`, `ways.compose` (learner), `ways.choose` (critic); in `models/router.py` **and** in
  `syntropy/src/syntropy/roles.py`, which an integration test keeps equal.
* **Safety:** a try has `_shadow: "look"`: it is offered only tools of risk `read` and `network`. `Ways.refusal` refuses
  a run that called anything else, still runs, is a sub-run, or has no model.
* **Learning:** only after a person's good rating (`Learner._way_won`): the lesson as a `playbook_add` proposal, the
  settings as a harness arm when `learn.explore` is on.
* **Where a person asks for it:** `neuronium ways [RUN]`, `/ways` in `neuronium chat`, `POST /v1/runs/{id}/ways`, 🔀 in
  Telegram after 👎 (also after *Skip*) and under a failure.
* **Evidence:** `reflect` returns `when`, `text`, `evidence`; no evidence, no lesson (`learn.lesson_dropped`). `update`
  may answer "keep" (`learn.kept`).

**Known gaps of what was built:**

* Other ways refuses a run that used `shell` or `python` (their risk is `exec`), a pure calculation too. It shows no
  estimate of the cost beforehand, only a warning in words.
* Two tries that plan at the same moment share one reading position for what the person adds; one may plan without an
  addition. Its answer is still checked against the whole task.
* A sub-agent's plan (depth > 0) is not repaired when the person adds something; only its loop reads additions. ▶️
  *Continue* works for the tool loop only: a plan keeps no conversation.
* A picture given as a run's input, and pictures in plan mode, are not done.

## The branch's history in detail (17–23.12)

* **The branch:** `claude/gallant-fermi-h2wag7`: all of `claude/vibrant-hopper-clrjap` (below) plus **NG-905, pictures
  to the model** (section 9). Neuronium 768 passed, 6 skipped, on Python 3.13 and 3.10; integration 23. No PR: the
  owner has not said yes to one; do not open one without it. The notes below about `claude/vibrant-hopper-clrjap`
  still hold for its part.
* **NG-905 in one line:** `vision: true` on the loop's model or role, then `fs_read` of a PNG, JPEG, WebP or GIF
  shows the picture (OpenAI `image_url`, Anthropic `image` in the `tool_result`); a role without it gets the name;
  old pictures give way to a line; schema version 3 keeps them for a continued run; a Telegram photo for a model
  that sees goes to the tool loop. Offline only: no model that sees was run live. Not done: a picture attached to
  the task itself (a run's input, not a file), pictures in plan mode, `render` of office files (NG-906).
* **The owner's live test in Telegram (18.12, a model with vision on), fixed on this branch after NG-905:** the
  responder refused the weather ("no access") and "find everything about" a company ("no information; search
  LinkedIn"): a lookup now skips it, and such answers go to the planner; it copied its own earlier answer to "what
  can you do" (cases and episodes are no longer in its context); a plan's steps answered in English (they get the
  person's words, `_request`/`_earlier`), knew no date (`today()`), and did not see the conversation (they read
  `_context` now); research is planned in parts (`prompts.RESEARCH`: search again when thin, check key facts in a
  second, official source); Telegram's status lists the plan's steps by number, the head is the time alone, tables
  become cards. Then, from the owner's trace (`neuronium trace last --events`): a plan that answers "nothing found"
  without a web tool goes on in the tool loop (`solve.retried found_nothing`); a step whose kind is a tool's name is
  mended (`plan.mended`); a plan unusable twice goes to the tool loop; a strategy the bandit tries no longer skips the
  fast path (`_bandit`); the responder and plan steps are told what the agent can do (`prompts.abilities`).
  Neuronium 785 passed, 6 skipped; integration and benchmarks 119. HEAD 159f98f.
* **Then the links and the buttons (18.12):** an answer drawn from web pages links each fact to its page
  (`answer.linked`, ddd02ea); a run honours the tools and skills the person switched off (`_tools_off`,
  `_skills_off`, 293dbd1); Telegram's `/tools`, `/skills` (checkboxes, ◀️ ▶️ pages) and `/folder` (walk into
  subfolders, choose one; files sent are saved there; memory's documents are its files only, `_within`; 📚 reads it
  into memory) are built (65c8da0). **The whole bot interface is designed in `neuronium/docs/TELEGRAM-UX.md`**;
  its step 1 is built: a bottom keyboard (🆕 New conversation, ⚙️ Settings), a settings menu with ⬅️ Back, a model
  list from the config's `models` (the run's `_model`; no model names in code: the owner lists theirs), actions and
  memory screens, ▶️ beside a skill to use it by hand (2d132d6). **Steps 2 to 4 are built too:** under an answer
  👍 👎 (👎 takes a comment, kept with the rating, never a correction; 🔁 redoes the task with it), 🔁 Another
  model, 🧩 Make a skill (`Engine.skill_from_run`, the task restated from the conversation), 🗑 for a skill the
  engine learned, 🔁 Try again; ⏹ Stop on the status; a conversation of the latest turns and a summary of the
  older ones (`Engine.summarize_chat`, a few turns at a time; `history` 20, `context_tokens` 6000); a reply's
  quote; a question's choices as buttons. **Next:** the owner's live test of these buttons in Telegram.
* **Then (19–20.12), from the owner's live test and their question "what if I write more while it works":** a turn
  keeps the answers its run was given (🔁 asks with them), an answer links the pages its sub-agents read, the status
  names the skill a task uses (21a689c). **A message written while a task runs now goes into it**, after research
  (products steer at the next boundary or queue; InterventionBench: an added requirement is the change agents lose
  most; plan repair beats replanning; sources in `neuronium/docs/TELEGRAM-UX.md`, section 6): `Engine.steer`,
  `unsay`, `heard`, `resumable`; the stream is `Budget.said`; the tool loop reads it before its next request (a
  `human` node), the top plan is repaired between steps (`plan.revise`, `plan.revised`), the fast path hands the
  task on, the check uses the task with what was read (`task.amended`). Telegram: ➕ with ⏭ Separately and
  🔄 Start over; ⏹ says what was done, with ▶️ Continue (`Engine.resume`). Tests: `tests/test_steer.py` and the
  last section of `tests/test_telegram.py`. Not done: a sub-agent's plan (depth > 0) is not repaired, only its
  loop reads additions; ▶️ works for the tool loop only (a plan keeps no conversation). **Next:** the owner's live
  test of it; their trace of the phone-prices run (27 file listings, prices possibly invented) is still awaited.
* **Harness² (23.12), the owner's question "is there something important to take?":** read (Apache 2.0, nothing
  copied, nothing run), compared code to code, two things taken. (1) **Other ways** (`learn/ways.py`, `engine.ways`,
  ARCHITECTURE "Other ways"): a finished run's task done again with one change of the method and one of the knowledge,
  each citing a step of its record; each tried alone by a run that only reads (`_shadow: "look"`); compared; what
  helped adopted or merged; the answer chosen blind. Asked for by a person only: `neuronium ways`, `/ways`,
  `POST /v1/runs/{id}/ways`, 🔀 in Telegram after 👎 and under a failure. Learned from only after 👍. (2) **Evidence
  discipline**: a lesson without `evidence` is dropped, an edit may be "keep it". A bug found on the way and fixed:
  `_shadow` was not inherited, so a shadow run's sub-agent acted. Tests: `tests/test_ways.py`, the `ways` tests in
  `tests/test_telegram.py`. Neuronium 866 passed, 6 skipped; integration and benchmarks 119. **Not measured:** nothing
  of it was run with a real model, so whether the second answer is better, and how often the blind choice errs, is
  unknown. More in "Start here", B and C.
* **Suggested to the owner, not done:** `learn.cost_weight 0.3` (the verifier passes nearly everything, so the bandit
  cannot tell a costly strategy from a cheap one); Google Drive through an rclone copy of one folder, read-only,
  indexed into memory (fits the knowledge-bases plan), or the `workspace-mcp` server (stdio, `--read-only`, needs
  the owner's own Google OAuth client); a `/trace` command in the bot. Asked and not answered: what the
  voice message said (the bot answered about Shakespeare); whether to build knowledge bases from folders (the plan
  given: `neuronium kb add/list/sync`, `/kb` in Telegram, internal search before the web, [док]/[веб] citations).
* **Branch before:** `claude/vibrant-hopper-clrjap`, HEAD after 513b0e8, pushed, clean. No PR yet: the owner was asked
  whether to open a draft PR into `main` and has not answered. Do not open one without their yes.
* **Done on it:** DeepSeek backlog wave 1 whole, and from wave 2 NG-306, 501…504, 505, 506, 803 (status table at the
  top of `neuronium/docs/BACKLOG-deepseek.md`: 37 done, 2 partial, 40 not started). The last piece, resume after a
  crash, is `neuronium/src/neuronium/transcript.py`, `Engine.resume`/`continuation`/`recover`,
  `ToolLoop._close_tail`, `neuronium resume`, `POST /v1/runs/{id}/resume`; tests in `tests/test_resume.py`. The
  store is schema version 2. Its gaps are listed in section 9.
* **Verified offline:** Neuronium 751 passed on Python 3.10–3.13; integration 23; `benchmarks/tests` 96; the τ²
  offline check; Syntropy 98, Pygmalion 168; CLI smoke in a fresh venv; all three packages build. Nothing of the
  branch was run against a paid model.
* **What the owner was told about the product:** the open-source library is an alpha, fit for a pilot with
  conditions, not for production without them. The pilot plan for the product team is a Claude Doc, «План пилота
  Neuronium для продукта» (https://claude.ai/artifact/T99wi8bcnwbBrRY61C1xak); keep what you tell the owner in
  line with it.
* **The paper's review** (of the owner's article and its brief) was given to the owner in the chat of 2026-12-17
  and is deliberately not in the repository (no disclosure before the owner's approval); ask the owner for it if
  you need it.
* **Waiting on the owner, do not act without them:** the measures (section 11), the live test on their VM
  (section 6), the paper's open questions (the 19-task retail totals or removing that measure, a paid re-run of
  about $4–8, releasing per-task rows, the venue, where the revised paper lives; the revision is not committed and
  must not be), any release or PyPI upload.
* **Rules that bit before:** answer the owner in Russian, formally, short; no paid API calls without a yes; no
  personal data or model identifiers in code, docs or commits; run every suite locally before a push (CI only runs
  on a PR or `main`); a new HTTP route needs `docs/API.md` (a test checks it).

## 0. In one screen

* **What Neuronium is now:** a control system over models and agents, agnostic about the model. It plans, asks a
  person before acting, checks results, remembers and learns. Any OpenAI-compatible model can drive it, the
  owner's own model included; Claude Code and Codex are its tools for code. It ships as an open-source product:
  **your own agent in Telegram, installed with one command** (`install.sh`, `neuronium setup`).
* **State:** PRs #1 to #7 and #9 to #12 are merged into `main`. #12 brought everything that was on
  `claude/zen-cori-yz95ff`: the commits after PR #7, Syntropy 0.2 (PR #8's branch), the work of section 8.2
  (context compaction, telecom, self-improvement on the train split, the reference arm `checked`, the local series
  on vLLM), and Computer Use M1 (PR #16). `install.sh` from `main` installs all of it. Open: #8, whose last commit
  alone is not in `main` (0de4cc7, Syntropy's eval reads a decision's labels as the trainer does); #13 and #15
  (research articles); #14 (Pygmalion's search).
  * Run live in a cloud session: a real Qwen3 (1.7B and 4B) on llama.cpp's server, on a CPU; a real
    `neuronium telegram run` against a local stand-in for the Bot API; the real Claude Code and Codex programs
    (flags checked, not logged in).
  * Never run live: Telegram itself, a logged-in Claude Code or Codex, vLLM, macOS, Windows.
* **The newest work is on `claude/gallant-fermi-h2wag7`** ("Start here"). It holds `claude/vibrant-hopper-clrjap`
  (2026-12-17 and 18, Neuronium only, no PR yet): the harness items of the DeepSeek backlog (section 9). Wave 1 is complete: subscriptions to the agent's events
  (NG-101), read before an edit and `fs_edit` (NG-302, 303), the project's `AGENTS.md` and the environment's lines
  in the loop (NG-407, 408). From wave 2: a question to the person with a wait and a late answer (NG-803), what a
  run changed in the folder (NG-306), a step retried after a passing failure (NG-505), a schema version with
  migrations (NG-506), and a run that goes on after its process died (NG-501…504: the transcript written before
  each request, the calls that act written before they run, `neuronium resume` and `POST /v1/runs/{id}/resume`,
  `resume.auto` with a guard against crash loops; the store is now schema version 2). One line changed outside
  `neuronium/`: `benchmarks/tau2_agent.py` turns the environment's lines off, since τ²'s policy names its own date; the offline τ² check passes as before. All offline and tested; nothing of it
  was run against a paid model.
* **Computer Use (M1)** came on `claude/computer-use-179746541812765` as PR #16, which the owner merged into
  `claude/zen-cori-yz95ff` on 2026-12-17, and so into `main` with #12 (push nothing more to it; its two later fixes
  are in too). Section 14: the desktop as
  tools of the registry, checked twice by code, on a mock desktop only.
* **Next, beside "Start here", C:**
  1. The owner runs the measures (section 11 has the commands): the local series on their GPU first, free; LEARN
     and the arm `checked` beside it. Fix what the runs find, on tasks not counted.
  2. The owner's live test on their VM (section 6). Fix what it finds.
  3. The totals of the honest τ² retail measure on the 19 unseen tasks (the owner launched it, section 7).
  4. Then the owner's Work Models (section 10). Data comes first. The bot's open items and the sandbox come after.
  5. In Neuronium's harness, next: the sandbox (NG-201…205), section 9. Pictures to the model (NG-905) are done
     on `claude/gallant-fermi-h2wag7`.

## 1. Where to work

* **Repository:** `andre-kuzminykh/neurograd` (**public**). Default branch `main`.
* **Branch** ("Start here", A, has today's): each session commits and pushes on its own branch only; a PR only when the
  owner says yes; never merge, the owner does. Sessions of 2026-12-16: `claude/optimistic-johnson-5na57g` (Pygmalion; merged as #9 and #11),
  `claude/happy-hopper-8suhbx` (Syntropy 0.2 and the Work Models, section 10, and the research in
  `research/syntropic-learning/`; its draft PR #8 is open) and `claude/zen-cori-yz95ff` (merged as #10, then whole
  as #12, with `claude/neuronium-after-pr7-179734042330979` and `claude/happy-hopper-8suhbx` merged into it). Session
  of 2026-12-17: `claude/vibrant-hopper-clrjap`, from `main` after #12: Neuronium's harness (section 0); push
  nothing more to `claude/zen-cori-yz95ff`. Session of 2026-12-18: `claude/gallant-fermi-h2wag7`, from
  `claude/vibrant-hopper-clrjap`'s head (058cd99): NG-905; it holds all of that branch, so a PR from it alone covers
  both.
  * PRs #1 to #7 came from `claude/cool-feynman-5v6tc7` and are merged. Push nothing more to it, nor to
    `claude/neuronium-after-pr7-179734042330979`: its commits are in this branch.
  * A merged PR takes no later pushes: check `gh api repos/andre-kuzminykh/neurograd/pulls/<n> --jq .merged` before
    telling the owner that a change is "in the PR".
* **What PR #7 held, and what came after it:**

  | Commits | What |
  |---|---|
  | 016108a … 630e5c8 | τ² work: results write-ups, `tau2_show`, the check before an action by a checklist of the rules, the person's yes, preflight, the withdrawn GPT-5 mini found, the check's counts |
  | d71184d, 0233512, 18eedab, d06309e, 4bbd3c0, ddf2679 | τ² fixes read from retail conversations: figures from `calc`, a promise checked as a refusal, one yes, a call's effect against what was agreed; retail 15 and then 8 of 18 on the read tasks |
  | 483654b, 20119ca | `shell` and `python` see no secrets and their leftovers are stopped; only the same call turn after turn is a repeat (DeepSeek backlog NG-001, 002, 003) |
  | b41dfc6, a336bde, 8903fb8 | a stronger model for the loop turns that change records (`harness.write_model`); the rules as code (`harness.guard_code`); the runbook |
  | b9fa2ce | the Telegram bot: `neuronium telegram check \| pair \| run` |
  | ebab48f | `install.sh`, `neuronium setup`, `web_search`, the Telegram status, voice messages, files both ways, Docker |
  | **after #7, in `main` since #12:** 6a040bf | `setup` saves a key kept from the shell, so the bot's service sees it |
  | b4d778a, a1bbb33 | Claude Code and Codex as tools; a model of your own on any server; `export trajectories` carries the tools |
  | ff84283 | found with a real Qwen: a tool call's turn is sent with empty content, not null; the bot says when its check did not pass |
  | **PR #10, merged:** 45039f5 | the τ² runbook per role on models the owner serves (`LOCAL_BASE`, `CRITIC`, `GRADER`, `CUSTOMER_TEMPERATURE`) |
  | ac9065b | the cheap-first cascade (`harness.cascade`, `roles.cascade`, `CASCADE=`) |
  | cd5c2b9 | NG-005 (a cancel ends a retry's wait), NG-507 (a time limit on every tool), NG-004 (`cache_ratio`) |
  | **after #10, for the next PR:** f2e94cd, eb8c8d9, 7cfef94 | merges: the backlog branch, `main` after #10 and #11, Syntropy's PR #8 branch |
  | 4f2abd7 | NG-401…406: the loop's context follows the model (`context_window`), long output spilled, not lost |
  | ad5878e | τ² telecom in the driver: dual control, both arms |
  | 0e47c49 | self-improvement on τ²'s train split (`--learn`, `--lessons`, `LEARN=1`), measured on test; `Playbook.export`/`load` |
  | e71ed8b | the reference arm `checked`: τ²'s agent with Neuronium's check before writes; `tau2_guard_replay` reads the policy again (it read 2 characters under the new default `context_tokens` 0) |
  | 5e26458 | the local series on vLLM (`benchmarks/vm/local_series.sh`), `benchmarks/served_check.py` |

* **`HANDOFF.md` is public**, on `main` too (an older version). It holds working notes and a few of the owner's
  words. Whether it stays on `main` is the owner's decision. Never add personal data to it.
* **A cloud session that starts in another of the owner's repositories** (a different project, with its own
  rules): attach this one with `add_repo` (push access), clone it, and check out the branch. This work changes
  nothing in the other repository.
* **Commits:** `git -c user.name="Claude" -c user.email="noreply@anthropic.com" commit`, with the session's
  `Co-Authored-By` and `Claude-Session` trailers. No model identifier in commits, code or docs. GitHub only through
  `gh api` (REST); `gh pr` and GraphQL are refused.

## 2. The layout

* `neuronium/`: the engine and the product.
  * **The engine:**
    * the agent loop (`agent/loop.py`), plans and checks (`agent/recursive.py`), the check before an action (`harness.guard`), the rules as code (`agent/rulecode.py`);
    * skills, GraphRAG and typed records;
    * `src/neuronium/prompts.py`, which holds every prompt.
  * **The product, all in `src/neuronium/`:**

    | Part | Where |
    |---|---|
    | The Telegram bot | `channels/telegram.py`: the Bot API client, a SQLite store, the status message, voice, files, commands, approval buttons |
    | The setup wizard | `wizard.py` |
    | Web search | `tools/search.py` |
    | Claude Code and Codex as tools | `tools/agents.py` |
    | Speech to text | `models/speech.py` |
    | Any OpenAI-compatible model, with tool calls read from the text | `models/openai_compat.py` |

  * **Packaging:**
    * `install.sh` sits at the repository root.
    * `neuronium/Dockerfile` and `neuronium/docker-compose.yml`.
  * **Docs:**
    * `README.md` and `README.ru.md`;
    * `docs/ARCHITECTURE.md`, with the config table and the security notes;
    * `docs/BACKLOG-deepseek.md`, the DeepSeek Harness backlog with each item's status (section 9);
    * `CHANGELOG.md`, which lists every change under Unreleased.
* `syntropy/`: learning from people's corrections (few-shot packs) and, since 0.2 (PR #8), the Work Models' loop:
  metrics → data plan → verified synthetic tasks → training files → recipe → trainer (TRL, PEFT) → held-out
  comparison → manifest. `syntropy/README.md#work-models` describes it; section 10 says where it stands.
* `research/syntropic-learning/`: the research on evaluation-guided data synthesis for the Work Models: a paper
  draft, an experiment plan, a reviewer's report, a Russian summary with the owner's open questions, and the smoke
  run's record. No experiment has been run; the experiment goes on a branch of its own once the owner agrees. The
  owner writes the paper separately (2026-12-16): `paper.md` stays as it is, as material; do not rewrite it.
* `pygmalion/` (PR #9, at the owner's request): a persona is Human + Self + Social as of a date, and the
  persona-time prompt assembles it per moment; Ryzhov's periodization is encoded from the 2012 article
  (`stages.py`); records are kept in the third person.
  * A memory of an AI assistant, its users and their relationships (`memory.py`): every life is cut into a pyramid
    of calendar periods (`periods.py`), summarized when a period closes and reflected on later, every version kept
    with when it was written (`summaries.py`); relations link personas by id and change over time; scopes keep one
    user's records out of another's context; `forget` cascades. Summaries are extractive offline; a model writes
    them only through a function the host passes.
  * At scale: `store.py` keeps a memory in SQLite and reads one scope at a time; a family contract,
    `neurograd.retrieval/1` with the Retriever protocol (`contracts/README.md`), through which Pygmalion's records are
    searched by the host (`retrieval.py`); Neuronium's side is `neuronium/src/neuronium/data/passages.py` (SQLite,
    or PostgreSQL with pgvector as the extra `pgvector`; its tests run against PostgreSQL only when
    `NEURONIUM_TEST_PG_DSN` is set).
  * Measured offline (`benchmarks/RESULTS.md` section 8): LoCoMo evidence recall and a thirty-year compressed-time
    bench (PR #9).
  * What those measures found, fixed (PR #11, the owner: "fix everything that is bad, test it, then I will"):
    current facts (`Event.facts`, `Persona.facts`, a `## Current facts` section; `interact(facts_b=…)`), defining
    moments above the pyramid, a context that passes unused budget on and keeps to it, the Self's search weighing
    words by rarity, recency counting half when a question is asked (chosen on LoCoMo's first five conversations
    and the thirty-year bench, reported on all ten and on the other five), a `Store` that parses each record once.
  * The owner's kit: `benchmarks/locomo_qa.py` (LoCoMo answers scored as the authors score them, against any
    OpenAI-compatible server) and `pygmalion/examples/chat.py` (a chat that remembers). Both are tested with
    made-up models only; the owner runs them on their own GPU.
  * Still open: the summaries carry almost none of the details questions need; a context reads every record of
    its scope; LongMemEval is not wired. "A Turing test that lasts thirty years" is the owner's figure of speech:
    one continuous personality, not passing for a person.
  * The owner will move `pygmalion/` to its own repository; the name stays Pygmalion. `pygmalion/LITERATURE.md`
    holds the research, `pygmalion/CHANGELOG.md` the changes.
* `integration/`: tests across the frameworks. `contracts/`, `reports/`.
* `benchmarks/`: every benchmark driver and its tests.
  * `README.md` says how each runs. `RESULTS.md` is the write-up; section 7 is τ²-bench.
  * τ² files:
    * `tau2_agent.py`, the driver (Neuronium's arm and τ²'s standard arm);
    * `tau2_show.py` (reads a pilot's conversations);
    * `tau2_guard_replay.py` (the check again on recorded writes);
    * `tau2_offline_check.py` (the driver on τ² itself with a fake provider);
    * `vm/tau2_ab.sh`, the owner's runbook.

## 3. Tests: run all of them before one batched push

```bash
cd neuronium && python3 -m pytest -q && cd ..      # includes tests/e2e (real CLI processes)
cd syntropy && python3 -m pytest -q && cd ..
cd pygmalion && python3 -m pytest -q && cd ..
python3 -m pytest -q integration benchmarks/tests
```

* **Python 3.10** is the lowest version CI runs, and the owner's VM has it. Run neuronium's suite on 3.10 too:
  ```bash
  uv venv -p 3.10 v310
  uv pip install -p v310 -e 'neuronium[dev]'
  v310/bin/python -m pytest
  ```
  CI also runs a CLI smoke test (`init`, `-q run "Say hello"`, `doctor`) and `python -m build` (see `.github/workflows/ci.yml`).
* **The seven PostgreSQL tests** (`tests/test_passages.py`) skip unless `NEURONIUM_TEST_PG_DSN` names a database
  with pgvector. On Ubuntu: `apt-get install postgresql-16 postgresql-16-pgvector`, a cluster of your own on a
  spare port, then `pip install -e 'neuronium[pgvector]'`. Run that way on 2026-12-17: all 693 passed, none skipped.
* **A suite started in the background from a script** (`./run.sh &`) hands its children an ignored Ctrl-C. Tests
  that stop a process with Ctrl-C start it with the default handler (`AS_FOREGROUND` in
  `tests/e2e/test_e2e_telegram.py`); a new such test must do the same, or it passes in CI and hangs there.
* **`benchmarks/adapters/business_bench.sh` runs Python with `-P`** (3.11 and later), so its test fails on 3.10.
  CI runs the benchmarks on 3.12 and the benchmark runs use a 3.12 venv; not fixed (the owner, 2026-12-17: only
  Neuronium now).
* **The τ² offline check** needs τ² at its pinned commit in a Python 3.12 venv (once per machine):

  ```bash
  git clone https://github.com/sierra-research/tau2-bench T2 && (cd T2 && git checkout d92229001ad5)
  python3.12 -m venv T2V && T2V/bin/pip install -e T2
  T2V/bin/python -m benchmarks.tau2_offline_check   # from the repository root; ends with "all checks passed"
  ```

  * Run it after any change to the engine's loop, its prompts or the τ² driver. It catches what unit tests miss (it
    caught a broken replay and a judge LiteLLM could not route).
  * Its fake provider accepts every model. A model the key may not use is caught only by the driver's preflight on a real run.
* **A real model, for free, in a cloud session.** Fakes miss what real servers do: the null-content bug passed every test. Run this after a change to how requests are built:
  1. Switch the session to the cloud environment **"Neuronium"**. It allows `huggingface.co` and its file host `us.aws.cdn.hf.co`; `switch_environment`, or start the session in it.
  2. Build the server with `pip install "llama-cpp-python[server]"` in a venv. It compiles, about 5 minutes.
  3. Download the model and check its sha256 against the Hugging Face API (`?blobs=true`):
     ```bash
     curl -L -o Qwen3-4B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
     ```
  4. Start the server:
     ```bash
     python -m llama_cpp.server --model … --model_alias qwen3-4b --port 8082 --n_ctx 16384
     ```
  5. Point Neuronium at it: `model.provider llamacpp`, `base_url http://127.0.0.1:8082/v1`.

  It runs on a CPU, at 3 to 5 minutes a task. The scripts used on 2026-12-15 do not survive a session: a task runner and a Telegram run against a local stand-in for the Bot API. Rewrite them from section 5.

## 4. The goal, in the owner's order

**The owner's direction, 2026-12-14 to 16:**

* Make the product first: an open-source agent anyone installs and talks to in Telegram, with their own model.
* Neuronium is the orchestrator, the control system over all the models and agents, and agnostic about the model.
* The owner will serve their own Qwen (they named "Qwen 4"), any way they like. They will train it to reason, decide and act better.
* Claude Code and Codex are tools Neuronium hands code tasks to.
* Web search is a basic tool. Voice is accepted in Telegram.
* A long task shows an animated, updating status that disappears when the answer comes.
* The missing sandbox is acceptable for now; it is the owner's own machine.
* **The larger measures run on models the owner serves** (2026-12-16): they cannot fund paid series, so
  open-weight models go on their own GPU (an RTX 8000, 48 GB, quantized to about 4 bits). One model per role,
  changed one role at a time and compared.

**Before that, still standing:**

1. **Show, with an existing model, that the harness itself is strong** on business-operations benchmarks.
   Now: τ²-bench (airline, retail, telecom).
2. Then train the owner's models on synthetic business tasks, and take the benchmarks with them. On 2026-12-16
   the owner asked for Syntropy now, in this repository until it moves to its own: "нейроний как ос и синтропия
   которая на основе метрик собирает датасеты нужные синтетические и из них можно обучать RL/SFT/LoRA модели и
   квантованные"; the newest Qwen; **Work Models** for business processes while Neuronium creates **Work
   Graphs**. First three (cortex, reflex, instinct); the same day the owner made it two: "а может сделаем только
   кортекс и рефлекс? типа рассуждает и исполняет, решение - это тоже исполнение, но без действий (Вызова
   инструментов)", then "инстикт модели не будет". So **cortex** reasons and **reflex** carries out, decisions
   inside a graph included; checks stay with Neuronium's critic. Section 10.

**The approved plan of 2026-12-11** («связка лучших приёмов, бьём бенчмарки, потом тренируем модели»), with statuses:

1. **Rules as code checks.** The policy becomes deterministic checks of a call's arguments against what was read.
   * Prior art exists (IBM arXiv 2507.16459, NOMOS 2610.11030, VeriGuard, SMT solver-aided 2603.20449), so what is new has to be measured, not claimed.
   * **Done in code** 2026-12-14, **not measured:** `harness.guard_code`, `agent/rulecode.py`; the driver's `--rules-code`, the runbook's `RULES_CODE=1`. `tau2_rules_check` writes the tests from the train split and prunes each that would hold an expected call.
   * Where it can help: retail's tools already refuse most of what its policy forbids. Airline's tools check none of the policy's conditions, so airline is where the tests can decide, and where a test missing a case would hold right calls; hence the prune.
2. **Numbers computed by a tool,** never by the model: totals, refunds, price differences. **Done:** `calc`, `COMPUTE=1`.
3. **Risk-tiered models:** a stronger model only for the check before a write and for the write itself.
   * The check has had one since the pilots (`JUDGE=`, `roles.guard`).
   * The write is **done in code** 2026-12-14, **not measured:** `harness.write_model`, `roles.writer`; the driver's `--write-model`, the runbook's `WRITER=`.
   * The cheap-first cascade, 2026-12-16, **done in code, not measured:** the fast model answers every turn, code with no model checks the form of its answer (`faults` in `agent/loop.py`), and only a turn with a fault goes to the stronger model (`harness.cascade`, `roles.cascade`; `--cascade`, `CASCADE=`).
4. **Telecom in the driver.** Its customer has tools of their own (dual control). **Done in code** 2026-12-16,
   **not measured:** `--domain telecom`, `DOMAIN=telecom`; splits base 114, train 74, test 40.
5. **Self-improvement from failed conversations of τ²'s train split** (lessons as examples in the prompt), measured on the test split. **Open.**
6. **One large measurement:** 3 domains × 4 trials, pass^k, ablations (check on/off, checklist, the yes, `verify_after`), cost per solved task, both arms. **Open.**

## 5. What is built for the product, and what was run live

* **The bot** (`neuronium telegram check | pair | run`) works by long polling, so it needs no public address. It is standard library only.
* **Who may use it:** only paired user ids. Pairing is a one-time code; only its hash is stored, valid 10 minutes.
* **A message is a task.**
  * A status message is edited every 3 seconds while the task works: a spinner, the time, the actions, «✓ done» lines and «→ now».
  * It is deleted when the answer is sent; a status left over from a crash is deleted at start.
  * An answer whose own check did not pass ends with «⚠️ … did not pass: <reason>».
* **Media:**
  * Voice messages go through any OpenAI-compatible `/audio/transcriptions`: OpenAI, Groq or local.
  * Documents, photos and albums are kept in `telegram-files/<chat>/<date>/` for 30 days.
  * `send_file` gives the agent's files back.
* **Commands:** `/new`, `/stop`, `/status`, `/files`, `/mode`.
* **Approvals:** a change waits for *Allow / Always / Deny* buttons; «Always» is saved to `permissions.allow`.
* **Reliability:** an update is stored before the offset moves, so nothing is lost or answered twice. Secrets are masked in everything sent.
* **Install:** `install.sh` puts a venv in `~/.neuronium-app` and the agent folder in `~/neuronium`, then runs `neuronium setup`.
  * It asks, in English or Russian: a model from the service's own list, checked by one call; web search; voice; Coding agents when found; Telegram; a systemd user service on Linux.
  * Keys go to `.neuronium/secrets.env` (mode 600, git-ignored), never the config.
  * Docker: `neuronium/docker-compose.yml`, a non-root user.
* **Coding agents** (`agents` in the config):
  * `claude_code` runs `claude -p --output-format json --permission-mode …`; `codex` runs `codex exec --skip-git-repo-check --cd … --output-last-message … --sandbox …`.
  * Each runs in a folder of the workspace with the person's own login, never Neuronium's keys. Only its own login variable passes: `CLAUDE_CODE_OAUTH_TOKEN`, `CODEX_API_KEY`.
  * The person sets the level (`read`, `edit`, `full`), never the model. The risk is `exec`.
  * It stops at `/stop`, at its time limit and before the run's own time is up, together with every process it started.
  * The answer is the agent's last message and the files created, changed or deleted.
  * The flags were checked against Claude Code 2.1.347 and Codex 0.177.4.
* **A model of your own:**
  * The providers `vllm`, `sglang`, `llamacpp`, `ollama`, `lmstudio` and `openai-compatible` each know their usual address.
  * Tool calls a server left in the text are read from there: Qwen and Hermes `<tool_call>` JSON, Qwen3-Coder `<function=…>`, and an answer that is only such a call. Only the request's tools are taken.
  * `<think>` is dropped, a lone `</think>` too (Qwen3's template opens it in the prompt).
  * `neuronium export trajectories` writes each model call with the tools it was offered, plus those tools' descriptions.
* **Waits and limits** (2026-12-16): `/stop` ends a retry's wait at once (NG-005); every tool has a time limit,
  300 s unless `harness.tool_timeouts` names another, and a tool that keeps its own (`shell`, `http_get`, …) is
  bounded by that (NG-507).

**Live checks of 2026-12-15** (cloud session, 4 CPUs, no GPU; llama-cpp-python 0.3.38 serving the official GGUF with its own chat template, which does not parse tool calls):

| Task | Qwen3-1.7B (Q8_0) | Qwen3-4B (Q4_K_M) |
|---|---|---|
| Say hello | ✓ 29 s | ✓ 28 s |
| The launch date in `notes/plan.txt` | ✗ read only line 1 (`limit: 1`), answered "no date"; the check caught it | ✓ "14 March", 260 s |
| Read it, write `summary.md` | ✓ | ✓ 302 s |
| Telegram path (real bot process, stand-in Bot API), in Russian | — | ✓ status, «✓ Читаю notes/plan.txt», answer at 2:57, status deleted |

**Bugs only the live runs found** (each has a regression test):

* The assistant's turn with a tool call was sent with a null content. llama.cpp's server refuses it and Qwen's template fails on it, so every tool task failed.
* The bot sent an answer whose check failed as if it had passed.
* `CLAUDE_CODE_OAUTH_TOKEN` and `CODEX_API_KEY` were stripped, so the program said it was not logged in.

## 6. What the owner does next: the live test on their VM

Give them these, each in its own block. Everything up to PR #12 is in `main`:

```bash
curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/main/install.sh | sh
```

To try the newest work before it is merged, install from its branch (an installed bot is updated by commit id:
"Start here", E):

```bash
curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/claude/gallant-fermi-h2wag7/install.sh | NEURONIUM_REF=claude/gallant-fermi-h2wag7 sh
```

1. In Telegram, @BotFather → `/newbot` → copy the token.
2. The OpenAI key on their VM:
   ```bash
   export OPENAI_API_KEY=$(docker exec dataist-service printenv OPENAI_API_KEY)
   ```
   The wizard's Enter keeps it and saves it for the service (a5fb751).
3. Answer the wizard: language, model (OpenAI, or «Свой сервер с моделью» with the address of their Qwen), search
   (Tavily has a free plan), voice, Claude Code or Codex if installed (log in to each once: `claude`, `codex login`),
   the bot token, the service.
4. Send the bot `/start <code>`. Then give it real tasks: a question, a file, a voice message, a search, a code task.
5. For their Qwen on vLLM: `--enable-auto-tool-choice --tool-call-parser hermes` (Qwen3-Coder: `qwen3_coder`), and
   `--reasoning-parser qwen3` to keep the reasoning out of the text. Without the flags Neuronium still reads the
   calls from the text.

Ask them for what went wrong in words or screenshots. The bot's log: `journalctl --user -u neuronium-telegram -f`.
Fix with regression tests; the bot's code is in section 2.

## 7. What is measured on τ² (all with GPT-4.1 mini as the agent; RESULTS.md has the detail)

* **Airline, the pilot's ten tasks, check on GPT-5 mini:** Neuronium 5 of 10, τ²'s agent 4.
* **Airline, the thirty tasks no change was read from:** Neuronium 16 of 30, τ²'s agent 11. Not significant yet.
  Neuronium's agent cost 2.1 times τ²'s, 1.4 times per solved task.
* **Retail, 18 test tasks, before the check's model was found withdrawn:** Neuronium 1 of 18 in two runs, τ²'s agent 12 of 18.
  * The check's model was GPT-5 mini, withdrawn by OpenAI: every call was answered 404 `model_not_found`.
  * Those runs measure a check whose model was gone, not the harness.
  * The airline pilots ran before the withdrawal and cannot be repeated on that model.
  * The replacement is GPT-5.4 mini (`JUDGE=gpt-5.4-mini`): input $0.75, cached $0.075, output $4.50 per million tokens.
  * The preflight (9e2427f) now stops a run on a withdrawn model before the first conversation, in `docker logs`
    too (8c395eb).
* **Retail, the same 18, check on GPT-5.4 mini (`V2=1`):** Neuronium 11 of 18, τ²'s agent 12; $0.80 for 18 conversations.
* **With figures from `calc` and the fixes read from conversations:** 15 of 18 (0233512), then 8 of 18 with later
  fixes (483654b).
  * One run of 18 tasks cannot tell versions apart: 11, 15 and 8 on the same tasks, a 63% mean.
  * In the 8-of-18 run, 12 of 13 holds were right and the failures were the agent's.
  * Fixing from the read tasks stopped there.
* **The honest retail measure** on the 19 unseen tasks: the owner launched it on OpenAI with `TRIALS=2`, both arms,
  `BUDGET=4` (label `ab-gpt-4.1-mini-guard-judge-gpt-5.4-mini-v2-calc-unseen19`); its totals had not come in when
  this was written. Read only its totals.

## 8. Open, in order

### 8.1 The product

1. **The owner's live test** (section 6), and what it finds.
2. **The refine step cannot use tools.** Done on `claude/nifty-cori-e43hhk` as `harness.check_rounds` (NG-1207, off by
   default, not measured); it comes with the merge. When the check fails because the answer read too little, refine answers again from the same evidence. This was Qwen3-1.7B's case.
   * The fix: return to the tool loop once, with the check's issues as the instruction, then check again.
   * Where: `agent/recursive.py`, `verify()` and the loop's caller.
   * Measure on τ²'s read tasks; it touches the loop.
3. **Reasoning models and the check.** With Qwen3-4B the verifier once returned `{}`: its thinking was cut by the output limit, and the result went unchecked without a word.
   * Say «not checked» when the verdict is empty.
   * Give reasoning roles a larger `max_tokens`.
   * On vLLM and SGLang, `roles.critic.extra = {"chat_template_kwargs": {"enable_thinking": false}}` turns the thinking off for checks. llama-cpp-python ignores it.
4. **Pictures:** done offline (NG-905, section 9): a model with `vision: true` sees the photos `fs_read` reads.
   Left: run it once on a real model that sees; a picture as a run's input (the HTTP API, not a file).
   * Telegram already saves them.
   * Send them as `image_url` content parts to a model that can see, and say so to one that cannot.
5. **Coding agents:**
   * Their progress in the status: Claude's `--output-format stream-json --verbose`, Codex's `--json`.
   * Continue the last session for a follow-up: `claude --resume <session_id>` from the JSON, or `codex exec resume`.
   * A run with a real login.
6. **Telegram:**
   * ~~a message while a task runs goes into that task~~ done, da8ed47; the chat as a session (the rest of NG-1111)
     waits for NG-1001;
   * schedules that report to the chat (NG-1002);
   * group chats;
   * a webhook instead of polling (NG-1109).
7. **Servers:**
   * Fall back without `response_format` when a server refuses it; today the person sets `model.json_mode false`.
   * Read `reasoning_content` when a server splits it out (vLLM with a reasoning parser): a trace for training.
8. **Platforms:**
   * `install.sh` on macOS has not been run.
   * The service is systemd only; macOS needs a launchd agent.
   * Windows is not supported; say so or add a PowerShell installer.
9. **The sandbox before anyone but the owner gets `shell`** (NG-201…205). The owner accepted the risk for their own machine.

### 8.2 τ² and the measures

The owner's request of 2026-12-16 ("закрыть полностью весь код, чтобы потом ты протестил и потом я уже буду
гонять"), their choice "everything the measures need":

1. Merge the open branches into this one. **Done:** the backlog branch, `main` after PRs #10 and #11, and
   Syntropy's PR #8 branch.
2. Context compaction, NG-401…406 (section 9). **Done:** set `context_window` for a model you serve; it touches the
   loop, so the next measure is of the new version.
3. Telecom in the τ² driver (plan item 4), both arms, with the offline check and the runbook. **Done:**
   `DOMAIN=telecom`; dual control is τ²'s own (the customer gets the phone's tools), scored on the end state.
4. Self-improvement from the train split, measured on test (plan item 5). **Done:** `LEARN=1`, `tau2_ab.sh learn`.
   Only code's verdict teaches (the database, the environment's assertions, the expected actions, the facts to
   say as substrings); τ²'s LLM judge never does, so retail learns from its database alone. A failed conversation
   goes to the reflector with τ²'s reference calls; its lessons pass the learner's gate.
5. A reference arm: τ²'s agent with Neuronium's check, on the same judge model. **Done:** `ARMS=…,checked` with
   `GUARD=1`; the summary pairs every two arms.
6. A script for the local series on vLLM (the RTX 8000 is Turing: no bf16; fp16, AWQ or GPTQ): the small model
   alone, small with `CASCADE=` the big one, the big one alone; the same customer, judge and tasks. The report
   counts the turns sent on and their faults by kind (many calls written as text: fix the server's
   `--tool-call-parser` before blaming the model). **Done:** `benchmarks/vm/local_series.sh`; its `check`
   (`benchmarks/served_check.py`) asks each server for a tool call and a JSON object before any conversation.
   Tested with a stand-in for docker and the servers only; vLLM never ran here.
7. Then a full test pass, the docs, and one push. **Done** on 2026-12-16: Neuronium 624 passed (6 skipped),
   Syntropy, Pygmalion, integration and benchmarks (119) passed, `tau2_offline_check` "all checks passed".

Standing rules for every measure:

* **Keep the 19 unseen retail tasks unread:** 61, 62, 64, 65, 68, 70, 71, 74, 77, 79, 86, 90, 94, 97, 100, 101,
  102, 108, 111. Read only their totals, never a conversation. Find faults on the other 21 read tasks or on
  retail's train split (74 tasks). Give retail's tasks with `TASKS`; `excluded()` leaves out only airline's read
  ones.
* Change one role's model at a time and keep the customer and τ²'s judge the same across the runs compared; a score
  then compares the arms, not the leaderboard.
* Report pass^k and cost per solved task for both arms.

### 8.3 How to improve what we have: the method

* **Measure before you claim.** Every change to the loop, a prompt or the checks gets a run on tasks it was not read from.
  * A run of 18 tasks moves by ±3 on noise alone; use `TRIALS≥2` and pass^k.
  * Report cost per solved task beside accuracy. The owner weighs it: cheaper, or much better.
* **Real models over fakes for the request path.** Run the free real-model check of section 3 after a change to how requests are built.
* **Read failures whole, fix the cause, add a regression test that names the task.** Prompts name no domain.
* **Product changes are measured by the owner's use.** Ask them what failed, keep a list, and fix in order of how often it bites.

## 9. The DeepSeek Harness backlog: what to take

The owner's backlog of 79 items, NG-001 to NG-1112, about 165 person-days, read from DeepSeek Harness, is in [`neuronium/docs/BACKLOG-deepseek.md`](neuronium/docs/BACKLOG-deepseek.md) (in Russian), each item with what to do, when it is done and its status in the code. That harness is a coding agent's, MIT-licensed, in TypeScript, and has no quality measure on any benchmark. **Take ideas and write our own code, with tests; measure what touches the loop.**

**Done (in Neuronium's own code):**

| Item | What |
|---|---|
| NG-001 | `shell` and `python` see no keys |
| NG-002 | A process group per command; leftovers stopped |
| NG-003 | Only the same call turn after turn is a repeat |
| NG-004 | DeepSeek's cache counted; `cache_ratio` in `llm.result` |
| NG-005 | A cancel ends a retry's wait (`ModelRequest.cancel`, `Budget.stopped`) |
| NG-006 / NG-301 | Atomic `fs_write` |
| NG-101 | Subscriptions to the agent's events (`loop_hooks`): refuse, ask, rewrite a call, change a result, send the loop on, remind, see a compaction |
| NG-302 / NG-303 | Read before an edit, refused if the file changed since; `fs_edit`, an exact replacement that keeps the encoding and line ends |
| NG-306 | What a run changed in the folder, `shell`'s changes too: the answer's `changes`, `workspace.changes`, `GET /v1/runs/{id}/changes`, a line of the CLI |
| NG-401…406 | The loop's context: a stable prefix (`prefix_hash`), a summary the cache serves, the limit from `context_window`, one hard compaction after a refusal as too long, long output spilled to `.neuronium/spill/`, the size from the provider's count |
| NG-407 / NG-408 | The project's `AGENTS.md` and `NEURONIUM.md` end the loop's system prompt; the date, folder, system and mode lead its first turn, the time once an hour after |
| NG-501…504 | A run goes on after its process died: the transcript written before each request (what the model saw is what is written), the calls that act written started and finished, every call of the last turn answered on resume (`TOOL_OUTCOME_UNKNOWN`, `TOOL_NOT_STARTED`), `interrupted` runs found when `serve` starts, `neuronium resume`, `POST /v1/runs/{id}/resume`, `resume.auto` continued once unless the continuation finished a turn |
| NG-505 | A loop step asked again after a passing failure (`step.retry`) |
| NG-506 | The database names its schema version; a backup, then migrations; a newer file refused |
| NG-507 | A time limit on every tool (`harness.tool_timeouts`, `tool.timeout`) |
| NG-707 | An outside agent as a helper: `claude_code`, `codex` |
| NG-803 | `ask_person`: the loop asks, waits a while, goes on with a named assumption, and takes a late answer; questions withdrawn at the end |
| NG-901 | Web search |
| NG-1101…1106, NG-1112 | The Telegram bot, its access, reliable intake, buttons, commands, safety |
| NG-905 | Pictures to a model that sees them (`vision: true`): `fs_read` shows PNG, JPEG, WebP, GIF in each provider's format; a role without it gets the name; old ones give way to a line; schema v3 keeps them |
| NG-1107 | Files both ways (photos seen by a model with `vision: true`; no "send changed files" button) |
| NG-1108 | Voice |
| NG-1110 | The live status (no `notify_chat` for runs started elsewhere yet) |

Wave 1 of the backlog is complete. Not done in it, by choice: Neuronium's own checks as subscriptions (NG-102), and
plan mode reading `AGENTS.md`.

Resume after a crash (NG-501…504) is done offline; what it does not cover yet: a run of a plan or a skill (no
transcript; only the tool loop's runs go on), a sub-agent's own loop (its root goes on; the sub-agent's call reads
as of unknown outcome), the Telegram channel (it does not sweep or continue; `neuronium resume` does), and a live
crash on a paid model (never run).

**Take next, in this order:**

1. ~~NG-905: pictures to the model~~ done on `claude/gallant-fermi-h2wag7`.
2. **NG-201…205:** the sandbox (bwrap or Landlock on Linux, the macOS sandbox), before strangers get `shell`.
3. **NG-1001:** a running task as a conversation that can be interrupted (its session reads the transcript of NG-501).
   The message that goes into a running task (half of NG-1111) is done: `Engine.steer` (da8ed47). **NG-1002:** schedules.
4. **NG-102, NG-801, NG-802:** Neuronium's own checks as subscriptions, hooks in Claude Code's format, a reviewer
   for `auto`.

**Later:**

* background helpers and a todo list (NG-701…706);
* `run_code` (NG-705);
* goals with rounds (NG-601…603);
* MCP over HTTP and OAuth (NG-903, 904);
* office files (NG-906);
* LSP (NG-907);
* the run search, telemetry and statistics (NG-1007…1010);
* GitHub webhooks (NG-1004);
* a git worktree per run (NG-1003);
* SDK and ACP (NG-1006).

**Never:** its session-log upload to the provider, which is on by default there.

## 10. The owner's own models: Syntropy and the Work Models

**The aim:** the owner's Qwen drives Neuronium and does better than the API model it replaces, at lower cost.

* **cortex** reasons: plan, replan, repair (Neuronium's `planner`).
* **reflex** carries out: the worker's steps and tool calls, the loop, and the decisions inside a graph (a branch,
  one option of several, allow or hold) as steps without an action.
* The critic's calls (verify, guard, checklist, eval, security) and the learner's belong to no Work Model; a
  manifest aimed at the critic is refused by the gate. A model is not trained to grade itself.

Neuronium already routes by role (`roles` in the config), so each model is one config entry.

### Where Syntropy stands (0.2.0, PR #8, merged into this branch)

**Done in code:** the loop of `syntropy/README.md#work-models`: `roles` (which of Neuronium's purposes each Work
Model serves), `needs` (metrics → plan), `verify` (deterministic verifiers; a judge is refused), `synth` (task
families, a teacher behind any OpenAI-compatible server, every answer verified), `real` (the journal and Neuronium's
trajectories of accepted runs), `build` (files per Work Model, people's and reference data at 20% or more,
evaluation on people's held-out examples only), `recipes` (a mixture-of-experts Qwen base for cortex and reflex as
two adapters on one base; a small dense base as GGUF for a cheap reflex), `train` (TRL + PEFT, SFT/DPO/KTO/GRPO, the
verifier as GRPO's reward), `evaluate`, `artifacts`, the `syntropy` command and `examples/business_families.py`. A
small reflex served as GGUF (`syntropy recipe --serve gguf-q4_k_m`) is a way to serve reflex, not a third model;
whether a separate decision adapter does better is an ablation to measure. The family's rule 5 now reads "synthetic
judgements never train": synthetic *tasks* with a result computed by code may.

**What was checked:** the core's tests (standard library, offline); the trainer end to end on a tiny random model
on a CPU (`syntropy/tests/test_syntropy_train.py`, skipped without the `train` extra, so CI skips it: run it in a
venv with PyTorch, Transformers, TRL, PEFT and Datasets); `integration/`: the host's gate refuses a manifest aimed
at the critic's purposes (the yardstick) and leaves cortex and reflex `pending` (no plug-in serves a model).

**Tried on a real model (2026-12-16, on the session's CPU, no GPU, nothing paid):** a 0.8B Qwen from Hugging Face,
the example families, every step through the `syntropy` command. Held-out tasks were drawn from the same families
with their own seed and decided by the rule (synthetic, not people's: the numbers prove the plumbing, not a Work
Model). The run came before the two-model change: what it calls *instinct* is reflex's decision family
(`refund_decision`), trained as an adapter of its own. Evidence and scripts:
`research/syntropic-learning/smoke-2026-12-16/`.

1. Base measured with `syntropy eval`: instinct 32/60, reflex 1/30 → `metrics.jsonl` → `syntropy plan --budget 300`
   (instinct 89 tasks, reflex 211).
2. `syntropy synth`: instinct with the base as the teacher (2 samples) plus the rule's answers; reflex with a
   reference call built by the rule (added to the family for the run only; the shipped one has none).
3. `syntropy build --min-real 0 --held-out heldout.jsonl`: 6 instinct and 4 reflex tasks repeated held-out ones and
   were left out.
4. `syntropy recipe … --adapter lora --rank 16` and `syntropy train`: instinct SFT 2 epochs (42 steps, 11 min);
   reflex SFT 25 steps (24 min); GRPO 6 steps on reflex from the SFT adapter and 10 on instinct from the base.
5. `syntropy eval --model <adapter> --base-model base`: instinct 47/60 (19 wins, 4 losses, p = 0.003); reflex
   27/30 (its 3 misses: the full price where the fee applied).
6. `serve.sh` as written: the merged model converted to GGUF, `Q4_K_M` (535 MB), `llama-server --jinja`;
   `syntropy eval` against it: 50/60.

GRPO: on reflex after SFT every group was all right, so no gradient; on instinct from the base the reward rose
(0.25 → 1 over 10 one-prompt steps, too few to measure). **Fixed from it:** the verifier read JSON tool calls only
(the model writes XML); nothing guarded held-out tasks from training (`build`'s `held_out`); an unknown
hyperparameter was ignored (now refused); `eval` kept no per-example verdicts; the trainer said nothing of answers
without reasoning for cortex or of GRPO groups without signal; the example family rounded money as floats do.
**Not checked:** a GPU, bf16, bitsandbytes and QLoRA, vLLM with two adapters, DPO and KTO on real weights, cortex
with reasoning on, the newest Qwen's chat template and its reasoning switch (check the model card), a measurement
on people's data. On a GPU, install `flash-linear-attention` and `causal-conv1d`: without them the linear-attention
layers of the newer Qwen run on slow reference code.

**Next for Syntropy, in order (each needs the owner's word):**

1. **The loop once on a GPU** with a small base (cortex and reflex as two adapters; one reflex adapter on decisions
   and tool calls together, against two separate adapters), with the example families. On the owner's RTX 8000
   (Turing) train in fp16 (`"bf16": false`) and serve GGUF: no bf16, no FP8 in vLLM. Rented GPU time is a paid
   run: the owner's yes first.
2. **Task families from real processes.** τ²'s retail and airline policies as families for both Work Models, from
   τ²'s **train** split only. Never a task, a conversation or a policy detail read from the test split: the 19
   unread retail tasks (section 8.2) stay unread, and a model trained on τ² is measured on the test split.
3. **Neuronium: serving a Work Model through the gate**: a `model`/`lora` artifact that routes a role's calls to a
   served model once measured. An engine change: `CHANGELOG.md`, docs, regression tests.
4. **`neurograd.trajectory/1`** in `contracts/`, so `syntropy.real.from_trajectories` reads a versioned format.
5. **Multi-turn families** (a simulated customer, as APIGen-MT, arXiv 2504.03601, does for τ-bench), with the
   result checked on the environment's final state.

The steps below are the method around that loop.

### Step 0. Baseline, before any training

1. Serve the base model on vLLM:
   ```bash
   vllm serve <model> --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
   ```
2. Point Neuronium at it: `model.provider vllm`, `base_url`.
3. Run τ²'s retail read tasks and airline, with the same settings as GPT-4.1 mini's runs. This is the number to beat.
   * The runbook drives every role on servers the owner runs, with no key: `LOCAL_BASE`, a server per role
     (`*_BASE`), `CRITIC`, `GRADER`, `CUSTOMER_TEMPERATURE` (section 11). The customer and the judge then cost
     only GPU time too.
   * A local customer or judge makes scores incomparable with the published ones; keep them the same across the
     runs compared.
4. Keep the 19 unseen retail tasks for the final measure only.

### Step 1. Data, with provenance

1. **Neuronium's own runs:**
   * Set `trace.full: true` and `trace.max_chars` high (the default 20000 clips the trace's messages) before collecting.
   * Export with `neuronium export trajectories --min-score 0.8 -o data.jsonl`. Each record is a run; each call has its messages, the tools offered, the answer and the tool calls, and the run has the tools' descriptions.
   * **The label must come from outside the model:** a person's rating (`neuronium good` / `bad --fix`), or a benchmark's verifiable check. The engine's own verifier alone is an agent judging itself, and Syntropy's provenance rule refuses such labels (`syntropy/README.md`). Use it as a filter, not as truth.
2. **τ²'s train split as an environment.**
   * Retail has 74 train tasks; airline has its own.
   * Run a strong teacher through Neuronium many times and keep the conversations τ² scores as passed. The reward is the database state, which is verifiable.
   * Never use the test split.
3. **Synthetic business tasks** (the owner's plan).
   * Each task needs an end state a program can check: records, a file, a ledger.
   * Never a persona's or a model's verdict as the reward: AGENTS.md rule 5, synthetic never trains synthetic.
   * Mix in real people's decisions: the decision journal exported by `syntropy.export` gives `sft.jsonl`, `pairs.jsonl` and `binary.jsonl`.
   * Also mix in reference data, against model collapse (`syntropy/README.md`).
4. **Format:** the model's own chat template with tools; Qwen writes calls as `<tool_call>{…}</tool_call>`. Put the loss on assistant turns only. Split train and validation by task, not by turn.

### Step 2. Prompt-level first, because it is cheap

GEPA-style reflective prompt evolution beat GRPO with up to 35× fewer rollouts (`syntropy/README.md`). Plan item 5 (lessons from train-split failures as examples) is this step. Do it before spending GPU.

### Step 3. SFT

* Train a LoRA adapter first: it learns less and forgets less. `syntropy recipe` and `syntropy train` (TRL + PEFT)
  do it; LLaMA-Factory or Unsloth also read the files `syntropy build` writes.
* A start point to tune: rank 16 to 64, learning rate about 1e-4, 1 to 3 epochs, context up to 16k.
* One 24 to 48 GB GPU is enough for 4B to 8B.

### Step 4. The gate

* Serve the adapter (vLLM `--enable-lora`) and run the baseline's tasks with the same harness and settings: pass^k, cost per solved task.
* Only a better result goes on. It enters Neuronium as a `lora` or `model` artifact through the gate (the contracts in `contracts/`).

### Step 5. RL with verifiable rewards

* GRPO-style, with rollouts through Neuronium's own loop against vLLM, so the harness at training time is the harness at test time.
* The reward: the task's check passed. Subtract for a rule the guard caught and for wasted calls.
* Tools: verl, OpenRLHF, TRL's GRPOTrainer, ART.
* Start with one domain, Qwen3-4B and a group size of about 8. It needs one to eight 80 GB GPUs, depending on size.

### Step 6. Measure

Measure on the 19 unseen retail tasks, and then on the large measurement of plan item 6, with both arms.

**What this repository lacks for it:** a rollout server for RL through Neuronium's own loop, and an adapter plug-in that serves a `lora` (Syntropy's next item 3). Syntropy has the training loop now. None of it may be imported by Neuronium; integration goes through `contracts/`.

## 11. How paid runs happen (the owner's VM)

* **Every paid run is the owner's**, on their VM, after they say yes.
  * The cloud session has no OpenAI key.
  * Never ask for the key in chat, never call `request_credential` for `api.openai.com` (the owner declined), never write it anywhere.
  * The owner exports it in the same command line as the run; they have that command.
* On the VM:
  * the repository is `~/neurograd`;
  * τ² and its venv are in `~/tau2-ab`;
  * the host Python is 3.10 (enough for `tau2_show`);
  * runs go in a detached `python:3.12` container.

  Give one-shot commands, each in its own block:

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
* **The local series** (section 8.2, item 6), free. On the host, from `~/neurograd`, the servers and their check
  (`serve` takes the weights' download and up to `READY_TIMEOUT` a server; `stop` removes only `ng-series-*`):

```bash
SMALL=<org/small-model-AWQ> BIG=<org/big-model-AWQ> benchmarks/vm/local_series.sh serve
```

```bash
SMALL=<org/small-model-AWQ> BIG=<org/big-model-AWQ> benchmarks/vm/local_series.sh check
```

  Then the runs, in the τ² container on the host's network (`smoke` first, then `run`, then `report`):

```bash
docker run -d --name series --network host --user "$(id -u):$(id -g)" -e HOME=/tau2 -e TAU2_WORK=/tau2 \
  -e SMALL=<org/small-model-AWQ> -e BIG=<org/big-model-AWQ> -e DOMAIN=retail -e GUARD=1 -e V2=1 -e TASKS=<ids> \
  -v "$HOME/neurograd":/repo -v "$HOME/tau2-ab":/tau2 -w /repo python:3.12 benchmarks/vm/local_series.sh smoke
```

  A `check` that finds calls written as text: change `TOOL_PARSER` for the model's family before any run. A
  thinking model: `REASONING_PARSER`, or `LOCAL_EXTRA` to turn the thinking off.
* **Self-improvement:** `LEARN=1` with the pilot's settings, `learn` first (train split, within `LEARN_BUDGET`),
  then `smoke` and `pilot` with the same settings (labels end in `-learned`); compare with the same run without
  `LEARN` on the same `TASKS`. On the owner's models it needs no key.
* **The reference arm:** `ARMS=neuronium,standard,checked` with `GUARD=1`; `tau2_show --arms neuronium,standard,checked`.
* A container name in use: read that container's logs; `docker rm <name>` only once it has finished.
* τ²'s own log and the driver's standard error: `~/tau2-ab/logs/<step>.log` (`pilot.log`).
* **A new setting gets a new `LABEL`.** The driver skips tasks a label already finished, and a label keeps one τ²
  commit.
* Do not change `benchmarks/vm/tau2_ab.sh` on the VM, or pull a change to it, while a run uses it: bash reads a
  script as it runs.
* Cost: about $0.8 for 18 retail conversations of Neuronium's arm. On airline Neuronium's agent cost about twice
  τ²'s. `BUDGET` stops a run before a task that could pass it.

## 12. Cloud environments

* **"Default":** limited network (package registries, GitHub).
* **"Neuronium"** (created 2026-12-15, personal): the same, plus Hugging Face (`huggingface.co`, `us.aws.cdn.hf.co` and three of its storage hosts) for real-model checks. The session that created it moved onto it.
* **What these sessions cannot reach:** Telegram, OpenAI and Anthropic APIs, Ollama's registry. GitHub beyond the owner's repositories is also out: there is no llama.cpp release binary, so build `llama-cpp-python` from PyPI.
* The scratchpad, its models and venvs do not survive the session.

## 13. Rules that held for this work

* Answer the owner in Russian, formal «вы», short and plain. Work in minutes, not weeks: fix first, then measure.
* **No paid API spend without the owner's yes.**
* **Secrets and personal data:**
  * no secrets in source, commits, logs or artifacts;
  * never ask for a key in chat;
  * no personal data (names, emails) in the repository or in requests to outside services.
* Stop only processes you started.
* **Engine code:**
  * standard library only;
  * tests offline and deterministic;
  * every fix gets a regression test whose docstring starts «Regression:» and names what found it;
  * prompts live in `prompts.py` and name no domain;
  * every change gets a `CHANGELOG.md` entry and the doc it changes;
  * docs never claim more than the code does or the runs showed.
* A fix read from a task's conversation is measured on tasks it was not read from.
* Run every suite and the τ² offline check before one batched push. CI is the gate, not the debugger.

## 14. Computer Use (M1): PR #16, merged into `claude/zen-cori-yz95ff`, in `main` since #12

* **Asked by the owner** (2026-12-17) in a brief, on a separate branch: an optional Computer Use execution adapter
  for Neuronium, not a new framework; M0 (audit) and M1 (a vertical slice on a mock); M2 and later only once
  there is a real computer to test on.
* **Built:** `neuronium/src/neuronium/desktop/` and `neuronium/docs/COMPUTER-USE.md`, which holds the architecture,
  the threat model, the requirement table, the upstream comparison with pinned commits and licenses, and the
  VERIFIED / IMPLEMENTED_UNVERIFIED / PARTIAL / NOT_IMPLEMENTED table. 62 tests in `tests/test_desktop.py`, two
  in `tests/e2e/test_e2e_desktop.py`.
* **Not built, and why:** no real macOS or Windows backend and no paired runtime (no computer to test on here);
  nothing has run on a real desktop or with a real model driving it.
* **Upstream** was read only, nothing run or copied. One repository the brief lists could not be read: adding it
  to the session was refused; it is not assessed. Do not work around that refusal.
* **Fixed after M1 (2026-12-17):** the person's yes at the terminal never worked. `adapter.TerminalApprover`
  opened `/dev/tty` in text mode for reading and writing at once, which any terminal refuses (it cannot seek); the
  failure read as "no terminal", so every session and every send was a no nobody was asked for, and
  `neuronium desktop demo` in a terminal saved nothing. The unit tests answered for the person with a function, so
  none saw it. It opens the terminal twice now; `test_the_terminal_prompt_asks_the_person_and_reads_the_answer` and
  `tests/e2e/test_e2e_desktop.py` type the answers into a pseudo-terminal. COMPUTER-USE.md's status says VERIFIED
  for it now (in a pseudo-terminal; no person's terminal window, no real desktop).
* **The open PRs, checked together on 2026-12-17** (#12 has been merged since): #8, #12 (with #16 in it), #13, #14
  and #15 each pass every
  suite, and merged into one copy (#12, then #8, #13, #14, #15) they pass too, with the τ² offline check
  (75 checks), the PostgreSQL tests and the three package builds. Only `HANDOFF.md` and `neuronium/CHANGELOG.md`
  conflict: the CHANGELOG is a union of both sides; each branch rewrote HANDOFF, and this branch's is the fullest.
* **Next (M2), when the owner has a test computer:** a macOS accessibility backend behind the `Backend` protocol,
  then the runtime as its own process with its own config (the ceiling), then pairing with a server. Read
  COMPUTER-USE.md's threat model first: in M1 the runtime shares the agent's process.
