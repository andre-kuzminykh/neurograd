# Handoff: where the work stands and what comes next

Last updated 2026-12-15. Written for the next agent (or person) who picks this work up. Read it whole before acting,
then [AGENTS.md](AGENTS.md) and [neuronium/AGENTS.md](neuronium/AGENTS.md). Nothing here overrides the owner's own
words in the conversation.

## 0. In one screen

* **What Neuronium is now:** a control system over models and agents, agnostic about the model. It plans, asks a
  person before acting, checks results, remembers and learns. Any OpenAI-compatible model can drive it, the
  owner's own model included; Claude Code and Codex are its tools for code. It ships as an open-source product:
  **your own agent in Telegram, installed with one command** (`install.sh`, `neuronium setup`).
* **State:** [PR #7](https://github.com/andre-kuzminykh/neurograd/pull/7) was merged into `main` on 2026-12-14 (up
  to ebab48f: the Telegram bot, `install.sh`, `neuronium setup`, search, voice, files, status). **Five commits came
  after it and are not in `main`**: the setup key fix, Claude Code and Codex as tools, a model of your own on any
  server, the fixes a real Qwen found, and this file. They sit on the branch `claude/neuronium-after-pr7-179734042330979`, on top of `main`. They need a new PR
  when the owner asks for one. Until then, `install.sh` from `main` installs the version without them: install from
  the branch (section 6). Every suite passes (section 3).
  * Run live in a cloud session: a real Qwen3 (1.7B and 4B) on llama.cpp's server, on a CPU; a real
    `neuronium telegram run` against a local stand-in for the Bot API; the real Claude Code and Codex programs
    (flags checked, not logged in).
  * Never run live: Telegram itself, a logged-in Claude Code or Codex, vLLM, macOS, Windows.
* **Next, in order:**
  1. The owner's live test on their VM (section 6). Fix what it finds.
  2. The honest τ² retail measure on the 19 unseen tasks. It needs the owner's yes (about $3).
  3. The improvements of section 8.
  4. The owner's own model (section 10). Data comes first.

## 1. Where to work

* **Repository:** `andre-kuzminykh/neurograd` (**public**). Default branch `main`.
* **Branch:** `claude/neuronium-after-pr7-179734042330979`, started from `main` after PR #7 with the five newer commits on top. Commit and push only
  there.
  * PRs #1 to #7 came from `claude/cool-feynman-5v6tc7` and are merged. That branch still holds the same five
    commits on its old base (up to 8ef081b). Restarting it from `main` needed a force-push, which was refused, so
    the work moved here. Push nothing more to the old branch.
  * A merged PR takes no later pushes: check `gh api repos/andre-kuzminykh/neurograd/pulls/<n> --jq .merged` before
    telling the owner that a change is "in the PR".
  * Never merge, and do not open another PR unless the owner asks.
* **What PR #7 held, and what came after it:**

  | Commits | What |
  |---|---|
  | 016108a … 630e5c8 | τ² work: results write-ups, `tau2_show`, the check before an action by a checklist of the rules, the person's yes, preflight, the withdrawn GPT-5 mini found, the check's counts |
  | d71184d, 0233512, 18eedab, d06309e, 4bbd3c0, ddf2679 | τ² fixes read from retail conversations: figures from `calc`, a promise checked as a refusal, one yes, a call's effect against what was agreed; retail 15 and then 8 of 18 on the read tasks |
  | 483654b, 20119ca | `shell` and `python` see no secrets and their leftovers are stopped; only the same call turn after turn is a repeat (DeepSeek backlog NG-001, 002, 003) |
  | b41dfc6, a336bde, 8903fb8 | a stronger model for the loop turns that change records (`harness.write_model`); the rules as code (`harness.guard_code`); the runbook |
  | b9fa2ce | the Telegram bot: `neuronium telegram check \| pair \| run` |
  | ebab48f | `install.sh`, `neuronium setup`, `web_search`, the Telegram status, voice messages, files both ways, Docker |
  | **after #7, not in `main`:** 6a040bf | `setup` saves a key kept from the shell, so the bot's service sees it |
  | b4d778a, a1bbb33 | Claude Code and Codex as tools; a model of your own on any server; `export trajectories` carries the tools |
  | ff84283 | found with a real Qwen: a tool call's turn is sent with empty content, not null; the bot says when its check did not pass |
  | this file's commits | this handoff; the DeepSeek backlog with statuses |

* **`HANDOFF.md` is public**, on `main` too (its older version, 2026-12-12). It holds working notes and a few of the
  owner's words. Whether it stays on `main` is the owner's decision. Never add personal data to it.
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
* `syntropy/`, `pygmalion/`: skeleton frameworks.
  * Syntropy learns from people's corrections. Its `README.md` holds the dataset export and the provenance rule (section 10).
  * Pygmalion makes synthetic personas.
* `integration/`: tests across the frameworks. `contracts/`, `reports/`.
* `benchmarks/`: every benchmark driver and its tests.
  * `README.md` says how each runs. `RESULTS.md` is the write-up; section 7 is τ²-bench.
  * τ² files:
    * `tau2_agent.py`, the driver;
    * `tau2_show.py`;
    * `tau2_guard_replay.py`;
    * `tau2_offline_check.py`;
    * `vm/tau2_ab.sh`, the owner's runbook.

## 3. Tests: run all of them before one batched push

```bash
cd neuronium && python3 -m pytest -q && cd ..      # 543, under a minute; includes tests/e2e (real CLI processes)
cd syntropy && python3 -m pytest -q && cd ..       # 58
cd pygmalion && python3 -m pytest -q && cd ..      # 35
python3 -m pytest -q integration benchmarks/tests  # 67
```

* **Python 3.10** is the lowest version CI runs, and the owner's VM has it. Run neuronium's suite on 3.10 too:
  ```bash
  uv venv -p 3.10 v310
  uv pip install -p v310 -e 'neuronium[dev]'
  v310/bin/python -m pytest
  ```
  CI also runs a CLI smoke test (`init`, `-q run "Say hello"`, `doctor`) and `python -m build` (see `.github/workflows/ci.yml`).
* **The τ² offline check** needs τ² at its pinned commit in a Python 3.12 venv (once per machine):

  ```bash
  git clone https://github.com/sierra-research/tau2-bench T2 && (cd T2 && git checkout d92229001ad5)
  python3.12 -m venv T2V && T2V/bin/pip install -e T2
  T2V/bin/python -m benchmarks.tau2_offline_check   # from the repository root; ends with "all checks passed" (41)
  ```

  * Run it after any change to the engine's loop, its prompts or the τ² driver.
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

**The owner's direction, 2026-12-14 and 15:**

* Make the product first: an open-source agent anyone installs and talks to in Telegram, with their own model.
* Neuronium is the orchestrator, the control system over all the models and agents, and agnostic about the model.
* The owner will serve their own Qwen (they named "Qwen 4"), any way they like. They will train it to reason, decide and act better.
* Claude Code and Codex are tools Neuronium hands code tasks to.
* Web search is a basic tool. Voice is accepted in Telegram.
* A long task shows an animated, updating status that disappears when the answer comes.
* The missing sandbox is acceptable for now; it is the owner's own machine.

**Before that, still standing:**

1. **Show, with an existing model, that the harness itself is strong** on business-operations benchmarks.
   Now: τ²-bench (airline, retail; telecom not yet supported).
2. Then train the owner's models (nr-1-cortex for planning, nr-1-reflex for execution) and take the benchmarks
   with them.

**The approved plan of 2026-12-11** («связка лучших приёмов, бьём бенчмарки, потом тренируем модели»), with statuses:

1. **Rules as code checks.** The policy becomes deterministic checks of a call's arguments against what was read.
   * Prior art exists (IBM arXiv 2507.16459, NOMOS 2610.11030, VeriGuard, SMT solver-aided 2603.20449), so what is new has to be measured, not claimed.
   * **Done in code** 2026-12-14, **not measured:** `harness.guard_code`, `agent/rulecode.py`; the driver's `--rules-code`, the runbook's `RULES_CODE=1`. `tau2_rules_check` writes the tests from the train split and prunes each that would hold an expected call.
   * Where it can help: retail's tools already refuse most of what its policy forbids. Airline's tools check none of the policy's conditions, so airline is where the tests can decide, and where a test missing a case would hold right calls; hence the prune.
2. **Numbers computed by a tool,** never by the model: totals, refunds, price differences. **Done:** `calc`, `COMPUTE=1`.
3. **Risk-tiered models:** a stronger model only for the check before a write and for the write itself.
   * The check has had one since the pilots (`JUDGE=`, `roles.guard`).
   * The write is **done in code** 2026-12-14, **not measured:** `harness.write_model`, `roles.writer`; the driver's `--write-model`, the runbook's `WRITER=`.
4. **Telecom in the driver.** Its customer has tools of their own (dual control). **Open.**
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

Give them these, each in its own block. While the five commits after PR #7 are not in `main`, install from the
branch:

```bash
curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/claude/neuronium-after-pr7-179734042330979/install.sh | NEURONIUM_REF=claude/neuronium-after-pr7-179734042330979 sh
```

Once they are in `main`:

```bash
curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/main/install.sh | sh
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
  * The preflight (9e2427f) now stops a run on a withdrawn model before the first conversation.
* **Retail, the same 18, check on GPT-5.4 mini (`V2=1`):** Neuronium 11 of 18, τ²'s agent 12; $0.80 for 18 conversations.
* **With figures from `calc` and the fixes read from conversations:** 15 of 18 (0233512), then 8 of 18 with later
  fixes (483654b).
  * One run of 18 tasks cannot tell versions apart: 11, 15 and 8 on the same tasks, a 63% mean.
  * In the 8-of-18 run, 12 of 13 holds were right and the failures were the agent's.
  * Fixing from the read tasks stopped there.

## 8. Open, in order

### 8.1 The product

1. **The owner's live test** (section 6), and what it finds.
2. **The refine step cannot use tools.** When the check fails because the answer read too little, refine answers again from the same evidence. This was Qwen3-1.7B's case.
   * The fix: return to the tool loop once, with the check's issues as the instruction, then check again.
   * Where: `agent/recursive.py`, `verify()` and the loop's caller.
   * Measure on τ²'s read tasks; it touches the loop.
3. **Reasoning models and the check.** With Qwen3-4B the verifier once returned `{}`: its thinking was cut by the output limit, and the result went unchecked without a word.
   * Say «not checked» when the verdict is empty.
   * Give reasoning roles a larger `max_tokens`.
   * On vLLM and SGLang, `roles.critic.extra = {"chat_template_kwargs": {"enable_thinking": false}}` turns the thinking off for checks. llama-cpp-python ignores it.
4. **Pictures:** the model cannot see photos (DeepSeek NG-905).
   * Telegram already saves them.
   * Send them as `image_url` content parts to a model that can see, and say so to one that cannot.
5. **Coding agents:**
   * Their progress in the status: Claude's `--output-format stream-json --verbose`, Codex's `--json`.
   * Continue the last session for a follow-up: `claude --resume <session_id>` from the JSON, or `codex exec resume`.
   * A run with a real login.
6. **Telegram:**
   * a message while a task runs goes into that task (NG-1111);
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

### 8.2 τ²

1. **The honest retail measure, once,** on the 19 test tasks none of whose conversations was read: 61, 62, 64, 65,
   68, 70, 71, 74, 77, 79, 86, 90, 94, 97, 100, 101, 102, 108, 111.
   * Run both arms with `V2=1 COMPUTE=1 JUDGE=gpt-5.4-mini`, optionally `WRITER=gpt-5.4-mini`.
   * `TRIALS=2` costs about $3; the owner said no to $6. It **waits for their yes**.
   * Report pass^k and cost per solved task for both arms.
   * Give the tasks with `TASKS`.
   * **Keep those 19 unread:** read only their totals, never a conversation. Find faults on the other 21 read tasks or on retail's train split (74 tasks).
2. Then plan items 4 to 6 of section 4, each measured on tasks it was not read from.

### 8.3 How to improve what we have: the method

* **Measure before you claim.** Every change to the loop, a prompt or the checks gets a run on tasks it was not read from.
  * A run of 18 tasks moves by ±3 on noise alone; use `TRIALS≥2` and pass^k.
  * Report cost per solved task beside accuracy. The owner weighs it: cheaper, or much better.
* **Real models over fakes for the request path.** Run the free real-model check of section 3 after a change to how requests are built.
* **Read failures whole, fix the cause, add a regression test that names the task.** Prompts name no domain.
* **Product changes are measured by the owner's use.** Ask them what failed, keep a list, and fix in order of how often it bites.

## 9. The DeepSeek Harness backlog: what to take

The owner's backlog of 79 items, NG-001 to NG-1112, about 165 person-days, read from DeepSeek Harness, is in [`neuronium/docs/BACKLOG-deepseek.md`](neuronium/docs/BACKLOG-deepseek.md) (in Russian), each item with what to do, when it is done and its status in the code (15 done, 3 in part, 61 not started on 2026-12-16). That harness is a coding agent's, MIT-licensed, in TypeScript, and has no quality measure on any benchmark. **Take ideas and write our own code, with tests; measure what touches the loop.**

**Done (in Neuronium's own code):**

| Item | What |
|---|---|
| NG-001 | `shell` and `python` see no keys |
| NG-002 | A process group per command; leftovers stopped |
| NG-003 | Only the same call turn after turn is a repeat |
| NG-004 | DeepSeek's cache counted (no `cache_ratio` in the event yet) |
| NG-006 / NG-301 | Atomic `fs_write` |
| NG-707 | An outside agent as a helper: `claude_code`, `codex` |
| NG-901 | Web search |
| NG-1101…1106, NG-1112 | The Telegram bot, its access, reliable intake, buttons, commands, safety |
| NG-1107 | Files both ways (pictures are not seen) |
| NG-1108 | Voice |
| NG-1110 | The live status (no `notify_chat` for runs started elsewhere yet) |

**Take next, in this order:**

1. **NG-005:** a retry's wait that `/stop` can interrupt. Small; `models/base.py` `post_json` sleeps without looking at the budget.
2. **NG-507:** a timeout on any tool. Small.
3. **NG-401…405, compaction:**
   * a fixed prompt prefix;
   * compaction that uses the cache;
   * the threshold from the model's window (today 24k tokens for every model);
   * a retry after a context overflow;
   * long output to a file, with its head, tail and path for the model.

   This matters for the owner's own models with small windows, and for cost. It touches the loop, so take it after the honest measure of 8.2, then measure again.
4. **NG-803:** a question to a person in loop mode, waiting, and taking a late answer. The bot needs it for long tasks.
5. **NG-501…506, resume after a crash:**
   * the run's journal as the source of the request;
   * write barriers before the request and before an action;
   * closing the tail;
   * a guard against endless crash loops;
   * a step retry;
   * a schema version for the database.

   This is the product's reliability.
6. **NG-302 and NG-303:** read before an edit, check it is not stale, and `fs_edit` for a targeted replacement. Cheaper and safer file work.
7. **NG-306:** a summary of what changed in the folder after any run. `tools/agents.py` already has one to reuse.
8. **NG-905:** pictures to the model (8.1 item 4).
9. **NG-201…205:** the sandbox (bwrap or Landlock on Linux, the macOS sandbox), before strangers get `shell`.
10. **NG-1111 and NG-1001:** a running task as a conversation that can be interrupted. **NG-1002:** schedules.

**Later:**

* hooks (NG-101, 102, 801);
* a reviewer for `auto` (NG-802);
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

## 10. The owner's own model: how to build it

**The aim:** the owner's Qwen drives Neuronium and does better than the API model it replaces, at lower cost.

* **nr-1-cortex** plans and judges: roles `planner`, `critic`, `guard`, `learner`.
* **nr-1-reflex** acts: roles `worker`, `extractor`, `summarizer`, the loop.

Neuronium already routes by role (`roles` in the config), so each model is one config entry.

### Step 0. Baseline, before any training

1. Serve the base model on vLLM:
   ```bash
   vllm serve <model> --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
   ```
2. Point Neuronium at it: `model.provider vllm`, `base_url`.
3. Run τ²'s retail read tasks and airline, with the same settings as GPT-4.1 mini's runs. This is the number to beat.
   * The driver's `--config` takes Neuronium's model section, so `provider vllm` with a `base_url` works for Neuronium's arm. `--agent-config` takes the standard arm's LiteLLM model, where an `api_base` points it at the same server.
   * The agent then costs only GPU time. τ²'s customer simulator (`--user-config`) and retail's judge still call an API model, which is paid (about $0.23 per 18 conversations): **ask the owner first.**
   * A cheaper simulator makes scores incomparable with the published ones.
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

* Train a LoRA adapter first: it learns less and forgets less. Use TRL's SFTTrainer, LLaMA-Factory or Unsloth.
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

**What this repository lacks for it:** a training loop, which Syntropy deliberately does not have; a rollout server; and an adapter plug-in that serves a `lora`. Write them as a new framework folder or in the owner's training repository. They must not be imported by Neuronium; integration goes through `contracts/`.

## 11. How paid runs happen (the owner's VM)

* **Every paid run is the owner's**, on their VM, after they say yes.
  * The cloud session has no OpenAI key.
  * Never ask for the key in chat, never call `request_credential` for `api.openai.com` (the owner declined), never write it anywhere.
  * The owner exports it in the same command line as the run; they have that command.
* On the VM:
  * the repository is `~/neurograd`;
  * τ² and its venv are in `~/tau2-ab`;
  * the host Python is 3.10;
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

* **A new setting gets a new `LABEL`.** The driver skips tasks a label already finished.
* Do not change `benchmarks/vm/tau2_ab.sh` on the VM while a run uses it: bash reads a script as it runs.
* Cost: about $0.8 for 18 retail conversations of Neuronium's arm. `BUDGET` stops a run before a task that could pass it.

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
* Run every suite before one batched push. CI is the gate, not the debugger.
