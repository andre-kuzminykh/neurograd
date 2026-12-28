# Contributing to Neuronium

This guide is for people and coding agents alike. Read it before changing anything; then read
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Neuronium is one framework of the Neurograd family: the
family-wide rules are in [the root AGENTS.md](../AGENTS.md), and they win where the two differ.

## Ground rules

1. **Standard library only** at runtime. A new dependency needs a strong reason and must be an optional extra
   (like `pdf`). The CLI and the whole test suite run with none.
2. **Offline and deterministic by default.** Tests never touch the network or a real model:
   * use `ScriptedModel` (answers per *purpose*) and the `make_engine` fixture;
   * `tests/conftest.py` strips the live environment variables, so a key on your machine cannot turn tests into
     API calls;
   * local servers in tests (HTTP API, MCP subprocess) bind to `127.0.0.1` only.
3. **Secrets live in environment variables only.** Never write a key into source, a config example, a test, a
   trace or a commit. Configs name the variable (`api_key_env`, `${NAME}`).
4. **Honest behaviour beats green output.**
   * A run that did not work fails and says why.
   * An offline stand-in says it is one.
   * A check that could not run is never counted as passed.
   * A document never claims more than the code does: if a feature is partial, write the gap down (see
     [docs/RESEARCH.md](docs/RESEARCH.md)).
5. **Every bug gets a regression test** whose docstring starts with `Regression:` and says what went wrong.
6. **Prompts live in `src/neuronium/prompts.py`.** Every model call names a purpose; a new purpose needs a role
   mapping in `models/router.py` if it is not a `worker` call.
7. **Learned changes go through proposals.** Nothing learnable (skills, playbook, evals, harness) is changed
   outside the learner's proposal → gate → versioned commit path, except by an explicit person-facing command.
   The learner must never edit eval cases or gate code.
8. **Neuronium imports no other framework.** Syntropy, Pygmalion and the frameworks to come plug in through the
   contracts in [`../contracts/`](../contracts/) and the protocols in `neuronium/plugins.py`; Neuronium must run,
   and its tests must pass, with none of them installed.
9. **A person's decision is a journal entry.** Accepting, rejecting, editing, redoing, approving or rolling
   back anything writes an append-only entry in the decision journal (`neuronium/journal.py`); nothing edits or
   deletes one, but for a person's own "forget me" in a company (`Journal.forget`): their words go, the decision
   stays. The journal is the one format every framework of the family reads.

## Layout

```
src/neuronium/
  engine.py        the facade every surface uses
  cli.py           the command line; cli_company.py: the company's part of it
  serve/           HTTP API (http.py; company_api.py: the company's routes) and MCP server (mcp_server.py)
  company/         AI employees, the people who use them, access, wishes and models of their own; access.py's one
                   pure function decides for every surface (table: tests/test_company_access.py)
  channels/        Telegram and Slack: office.py is the company in any messenger, telegram.py the owner's own agent
  agent/           recursive agent (plan mode) and tool loop
  skills/          IR, runtime, expressions, code ops, library, and rag.py: agentic GraphRAG over the skill
                   graph (search, typed io, composition check, calibration); flow.py, rows.py, programs.py, form.py:
                   the rows that pass between steps laid out by hand, and the operations on them (docs/BY-HAND.md)
  script/          the language of formulas and programs in steps: an interpreter that reaches only what it is given
  apps/            services as data (docs/APPS.md): catalog/*.json, one runner (__init__.py), signing in (sign.py), and the
                   functions for what a description cannot say; connect.py: `neuronium connect`, connections.py
  reason/          reasoning graphs inside llm ops
  data/            data graph, ingestion, search, agentic GraphRAG
  records/         typed records: schema (ER), bi-temporal store, alarms, records RAG as of a date
  learn/           feedback, playbook, cases, evals, backward pass, learner, self-harness
  models/          offline/scripted models, OpenAI-compatible and Anthropic adapters, router, embeddings
  tools/           registry, permission policy, built-ins, MCP client, HTTP API tools
  contracts/       the family contracts journal/1 and artifact/1, byte-identical copies of ../contracts/
  checklist.py     binary acceptance checklists (must/want, yes/no/unknown, one judge call per item)
  journal.py       the decision journal: append-only, the one format the family reads
  plugins.py       Adapter/Simulator protocols and admitting a plug-in's artifact through the gate
  gate.py          the gate's yardstick: paired comparison, no regression, holdout, noise floor
  stats.py         honest numbers from few runs: Wilson and exact bounds, sign test, bootstrap
  bench.py         the same cases under several harness variants, with intervals
  experiments.py   slow metrics from people's verdicts over days; a winner only when the interval says so
  processes.py     static processes: a pinned skill version, shadow runs, approval, rollback, drift, heal
  security.py      injection probes, the integrity scan, the yardstick guard
  progress.py      the state of every operation, written as it changes: what a run that stopped goes on from
  opgraph.py       a run's events as one graph of operations; files.py: the files and pages a call is about, the folder
  web/             the page of both graphs (docs/WATCH-UI.md), one file without a library; its words in two languages
  store.py events.py runctx.py workspace.py prompts.py util.py
tests/             one file per area; conftest.py has the fixtures, scripts.py shared scripted answers
  page/            the page with something on it: a scripted run as a file or live, pictures by a browser (not in the suite)
  suite.sh         the whole suite in parallel parts
  e2e/             user journeys through the real surfaces (CLI, HTTP API, MCP server) as subprocesses,
                   against fake_llm.py: an OpenAI- and Anthropic-compatible scripted model on 127.0.0.1
docs/              ARCHITECTURE, API, RESEARCH; BY-HAND (a process laid out step by step), APPS (the services it works with); COMPANY and OWN-MODELS (AI employees), TELEGRAM-UX
examples/          flows, an eval suite and a config (all checked by tests/test_cli.py); an invented company with its
                   handbook (tests/test_cli_company.py) and the Slack app's manifest (tests/test_slack.py)
```

## Before you push

```bash
cd neuronium                        # this framework's folder
pip install -e '.[dev]'
python -m pytest -q                 # the whole suite in well under a minute, fully offline
```

* **The e2e journeys** (`tests/e2e/`) run `python -m neuronium` as a user does, with the model behind a real
  socket. `fake_llm.py` recognizes each prompt by text quoted from `src/neuronium/prompts.py` and answers it
  deterministically; a prompt it does not recognize fails the test. So a change to a prompt's wording needs
  the matching marker in `fake_llm.py` changed with it.
* **A live run** puts a real answerer behind the same API: `tests/e2e/relay_llm.py` writes each model request
  to a folder and waits for the answer, which a person or a coding agent writes (see its docstring). It is slow
  and not for CI, but it is how to see what a real model does with the prompts, and it has found bugs the
  scripted journeys could not.

* Add tests for what you change, at the level that proves it: a unit test for the runtime, the IR or a parser;
  an engine-level test with `make_engine` and a scripted model for agent and learning behaviour; a CLI or HTTP
  test for anything a user or a UI sees.
* If you change an HTTP route or its shape, update [docs/API.md](docs/API.md) and `tests/test_http.py` in the
  same change. The commercial UI and third-party clients depend on that contract.
* If you change behaviour that a document describes, update the document in the same change.
* Add a line to [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.

## Commits and pull requests

Small, focused commits with messages that say *why*. One topic per pull request; the description says what
changed, how it was tested, and any gap you knowingly left.
