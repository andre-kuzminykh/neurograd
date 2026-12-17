# Pygmalion: handoff to the next agent

Last updated 2026-12-17. This file is for the agent (or person) who picks up the work on Pygmalion. It covers
what is done, what is left and in what order, how to work with the owner, and what went wrong before. Read it
whole before acting. Nothing here overrides the owner's own words in the conversation. It is not among the files
`MANIFEST.in` names for the package.

## 0. Start here

1. Read [the family's AGENTS.md](../AGENTS.md). Its rules hold here: no framework imports another; offline and
   deterministic by default; no personal data and no model identifiers in code, docs, commits or pull requests.
2. Read this file, then [README.md](README.md) (what Pygmalion is and does, and its "Not yet" list) and
   [CHANGELOG.md](CHANGELOG.md) (Unreleased: every part, with what was fixed).
3. For the research side, read [research/pygmalion/](../research/pygmalion/):
   * `notes.md`: everything discussed with the owner, every measurement with its file and commit;
   * `plan.md`: hypotheses, each done, ready, proposed or waiting;
   * `summary.ru.md`.
4. The figures are in [benchmarks/RESULTS.md](../benchmarks/RESULTS.md), section 8, and in
   `benchmarks/results/locomo-*.json` and `continuity-offline.json`. Sources are in
   [LITERATURE.md](LITERATURE.md), each checked.
5. **Before doing anything, check two things:**
   * whether PR #14 has merged (section 1);
   * whether the owner has answered the open question (section 3).

## 1. Where the work is

| PR | What | State on 2026-12-17 |
|---|---|---|
| #9 | persona = Human + Self + Social as of a date; Ryzhov's periodization; the persona-time prompt; the assistant's memory (pyramid of summaries, reflection, relations by id, scopes, forget); SQLite `Store`; the `neurograd.retrieval/1` contract; Neuronium's passages (pgvector optional); LoCoMo offline; the thirty-year bench | merged |
| #11 | rarity-weighted search; recency counts half when asked; current facts; defining moments; context speed; `examples/chat.py`; `benchmarks/locomo_qa.py` | merged (486b4ca on `main`) |
| #14 | Neuronium's BM25 and stemmer ported into Pygmalion; rank fusion; the host's ranking taken whole; three fixes; `research/pygmalion/`; this file | **open, draft**, branch `claude/optimistic-johnson-5na57g`, CI green (10 of 10), no reviews |

* **Only the owner merges.** Never merge, never mark ready unasked.
* **Each session pushes only to the branch it is given.** Open a draft PR for it, then subscribe to its activity.
* **If #14 has merged,** start the branch from the latest `main`.
* **If #14 is still open and you were given a different branch,** start from `origin/claude/optimistic-johnson-5na57g`
  so the work stacks on it, and say so in the new PR's description.
* **Commits:**
  * `git -c user.name="Claude" -c user.email="noreply@anthropic.com" commit`, with the session's
    `Co-Authored-By` and `Claude-Session` trailers;
  * no model identifier in commits, code or docs.
* **GitHub:** only through `gh api` (REST).

## 2. How to work with the owner

* **Language and tone.** Answer in Russian, formal «вы», short and plain. The owner writes briefly and
  informally; read for intent.
* **Do what is asked, then stop.**
  * Do not build the next step unasked.
  * End a turn that needs a decision with one short question.
* **The owner's decisions so far:**
  * Pygmalion is a "digital identity": a persona = Human (appearance, voice, style) + Self (a third-person
    biography cut by Ryzhov's epochs) + Social (relations by persona id).
  * The persona-time prompt is rebuilt for every moment: a pyramid of summaries, from today in full to the whole
    life.
  * Reflection is a new version of a past period's summary, never an overwrite.
  * The same structure is an AI assistant's memory of itself, its users and their relationships.
  * The name stays **Pygmalion**. The folder will move to its own repository; the owner does that.
  * "A Turing test that lasts thirty years" is **figurative**: one continuous personality, not passing for a
    person. The assistant's prompt says it is an assistant.
  * The measure that matters: **"personality consistency and a sort of Turing test over time"**. LoCoMo and
    LongMemEval are only a "not worse than the standard" check.
* **The paper.** The owner writes it. `research/pygmalion/` holds material, not the paper's text. Do not write
  the paper unasked. Keep the material current when something is measured.
* **Models.**
  * The owner runs them on their own GPU: an RTX 8000, 48 GB, Turing, so no bf16 and `--dtype half` in vLLM. The
    models are open-weight, quantized to about 4 bits, behind OpenAI-compatible servers.
  * **No paid API** spend without the owner's yes. The cloud session has no API key: never ask for one in chat,
    never write one anywhere.
  * Everything that needs a model is built so that the owner runs it, and is tested here with a made-up model.

## 3. Open question to the owner (unanswered)

> «Начинать тест постоянства личности с жизни, рассказанной разговорами?»
> (Start the personality-consistency test with a life told as conversations?)

* The button offered with it as the alternative was "LongMemEval first".
* If the owner says yes, start at section 5, step 1.
* If they choose LongMemEval, start at step 5.
* If they ask for something else, do that.

## 4. What is done

The code is in `src/pygmalion/`. Each part's full description is in the CHANGELOG.

| Module | What it does |
|---|---|
| `stages.py` | Ryzhov's systemic periodization (2012, Table 2): eight epochs in four eras, leading motivations, closing crises. His motivation test (СПМ) and curves are **not** encoded |
| `persona.py` | `Persona`, `Event` (third person; a first-person record is refused); `big5(as_of)` = baseline + mean-level age drift (directions of Roberts, Walton & Viechtbauer 2006; sizes chosen) + event shifts; current `facts`; `recall` (plain overlap relevance, because the simulator's `min_relevance` uses that scale); `Event.counted()` caches stems for BM25 |
| `human.py`, `social.py` | dated layers of appearance, voice and style; relations by persona id with dated history; consent for real people (`synthetic: false`) |
| `periods.py` | the calendar pyramid as of a moment: closed epochs, years, months, weeks, days, today |
| `summaries.py` | `consolidate`, `reflect` (versions with `written_at`), `Extractive` (offline: peak, most intense, end), `ModelSummarizer` (a hook; the host passes the model) |
| `prompt.py` | the persona-time prompt: core, Human, current facts, stated preferences, defining moments, the life by epochs, the pyramid, today, what bears on the question, people around; ru/en; parts pass on unused budget and the whole keeps to it |
| `selfhood.py` | the Self's search: BM25 over what the persona knew as of the date; an embedder's ranking fused by RRF (k = 60); an `offline` embedder only adds; a host's ranking taken whole, plus BM25 hits it missed; relevance = the BM25 score at the hit's place over the best; score = relevance × salience × (½ + ½·recency) when asked, × recency unasked |
| `_text.py` | a copy of Neuronium's tokenizer, stemmer (Russian cut to 5 letters, others to 6) and Okapi BM25 (k1 1.4, b 0.75). `integration/test_family_retrieval.py` fails if the copy drifts |
| `memory.py` | `Memory`: an assistant, its users, relations, scopes (`all`, `self`, `with:<id>`, `self+<id>`), `context(speaker, listener, as_of)`, `forget` (cascades to relations, the other side's records, summaries) |
| `store.py` | `Store`: the same in one SQLite file, one scope read at a time, consolidation as it falls due, forgetting by index; a differential test against `Memory` |
| `retrieval.py` | records as `neurograd.retrieval/1` passages for the host's search (`contracts/`) |
| `simulator.py` | `PersonaSimulator` for Neuronium |
| `examples/chat.py` | a chat that remembers, on any OpenAI-compatible server; the same model writes the records |

Benchmarks (in `benchmarks/`, not in this folder):
* `locomo.py`: offline evidence recall;
* `continuity.py`: thirty years in compressed time, with a `judge` hook;
* `locomo_qa.py`: answers by a model, scored as LoCoMo's authors score them; ready, never run on a real model;
* `embed_server.py`: an embedding model on the CPU.

Test counts on 52cbdd7 (`-o addopts=` shows the counts):

| Suite | Result |
|---|---|
| pygmalion | 174 passed |
| neuronium | 582 passed, 7 skipped |
| syntropy | 58 passed |
| integration and benchmarks/tests | 99 passed |

The headline numbers are in `research/pygmalion/notes.md` section 4; they do not need repeating here:
* LoCoMo evidence recall@10 is 0.599 (the host 0.600). With a small embedding model in the host, a prompt of
  8,000 characters holds 0.650.
* At years 1, 10 and 30 every continuity check holds; a context takes 63 ms at year 30.
* At a million interactions: 0.43 ms to record, 22 ms for a context, 4 ms to forget a user.

## 5. What is left, in order

Each step names where it runs: **here** means offline and free; **GPU** means the owner's run; **people**.
Nothing that calls a model runs here.

### Step 1. A life told as conversations (here; waits on the owner's yes)

This is the base of everything in `research/pygmalion/plan.md` part B. Today `benchmarks/continuity.py` writes the
life in Pygmalion's own format (a move arrives as a ready fact through `facts_b`), so the bench partly tests
itself.

1. A seeded generator of the same kind of life, told as ordinary conversations between the user and the
   assistant. Turns are in the first person, the way people talk: "we finally moved to Kazan", "I start at the new
   place on Monday". The truth is kept apart: the events, states, preferences and highlights, with their dates.
   No model.
2. An **offline intake baseline**: records from turns by a fixed rule, as `locomo.py` does, with no facts
   extracted. It will show the gap a model's intake must close.
3. **Probes** scored against the truth, at years 1, 10 and 30:
   * the checks of `continuity.py`;
   * **no knowledge from the future**: nothing in a context as of t dated after t;
   * the offline part of **contradictions**: what a context states about the past against the truth.
4. Several seeds. A results file `benchmarks/results/consistency-offline.json`. A row in RESULTS.md section 8
   and in `research/pygmalion/notes.md`.

Where: a new `benchmarks/consistency.py`, or an extension of `continuity.py`, with tests in `benchmarks/tests/`.
Keep `continuity.py`'s own results comparable.

### Step 2. The model's parts (GPU, the owner runs them)

A driver like `locomo_qa.py`:
* flags: `--base-url`, `--model`, `--judge-model`, `--judge-base-url`, `--key-env`, `--label`, `--workers`;
* answers saved under `benchmarks/.cache/`, scores in `results/`;
* tested here with a made-up model only.

Its parts:

1. **Intake by a model.** The model writes the records and facts from the conversations of step 1, as
   `examples/chat.py` does. Then the probes of step 1 run again: how much of the gap closes.
2. **Big Five test–retest and drift** (plan B3):
   * public-domain IPIP items, put to the persona through its prompt at chosen moments;
   * pairs a week apart should agree; across decades, follow `Persona.big5(as_of)`; an assistant should stay
     constant;
   * report the prompt with the scores.
3. **Contradictions about the past** (B4): the same questions at years 1, 10 and 30. The facts may not change;
   the appraisal may.
4. **Blind pairwise against an oracle witness** (B6):
   * The judge sees two answers to one question: Pygmalion's, from memory, and the oracle's, from the whole life
     up to that date.
   * The order is swapped in every pair.
   * Known-bad controls run in every batch: no memory, and years shuffled.
   * The judges come from model families other than the answerer's.
   * The pass is about 50%. The judge must reject the controls reliably, or it is useless.

Judge biases to design against are position, length and self-preference; the sources are in `notes.md`
section 7.4.

### Step 3. People calibrate the judge (people)

* Export a sample of step 2's pairs, blind, to a file a person can judge, and import their verdicts.
* Report Cohen's kappa against the judge.
* The owner's own chat over weeks (`examples/chat.py`) is the real-use check (B8).

### Step 4. LoCoMo answers (GPU, ready now)

`benchmarks/locomo_qa.py` with three contexts on the same model: `pygmalion`, `pygmalion+host` and `full`. The
commands are in `benchmarks/README.md` and `notes.md` section 10. The owner can run it any time; nothing is to be
built.

### Step 5. LongMemEval (here for evidence recall; GPU for answers)

* An offline driver like `locomo.py`: evidence recall of the answer sessions, and evidence in the prompt at a
  budget.
* Variants: S, and the long one, where the history does not fit a context and memory should beat it.
* Check the dataset's license and do not commit the data.
* Then answers through a `locomo_qa`-like driver on the owner's GPU.

### Step 6. Summaries written by a model (GPU)

The pyramid alone holds 0.3% of LoCoMo's evidence with `Extractive`. Measure `ModelSummarizer` the same way (plan
A5).

### Later, when asked

* **The free interview** (proposed, not built). A person tells their story; each statement gets:
  * when it was told;
  * when it happened, with its precision: a day, a year or an epoch;
  * a kind: about today, a fact about the past, or how they see the past now.

  Parse dates offline, or with the host's model. Ask the person to confirm a vague date. A record needs a "known
  since" field.
* **Gaps in README's "Not yet" list:**
  * a context reads every record of its scope (13,000 at year 30);
  * nothing reads a change of state out of plain text;
  * there is no influence between personas;
  * Ryzhov's motivation test is not encoded;
  * search by meaning is measured on English only.
* **Risks raised with the owner and not handled in code:**
  * a person named only in another user's free text is not found by `forget` (it follows relations and
    interactions, not mentions);
  * summaries written by a model go to its provider, and consent should cover that;
  * a user's text reaches the assistant's prompt, so records should pass Neuronium's security suite before they
    are trusted;
  * where real users' data is stored is a legal question to settle before real users.
* **The move to its own repository.** The owner does it. What has to come along:
  * the contract copies and the integration tests that check them;
  * `LICENSE` and `NOTICE`;
  * the CI job `pygmalion alone`;
  * the benchmarks that measure Pygmalion: `locomo*.py`, `continuity.py`, `embed_server.py`.

## 6. Rules that held, and what went wrong before

* **Before every push:**
  * Run every suite you touched, from its folder, and `python -m pytest -q integration` when a contract, the
    ported search or a plugin protocol changed. CI minutes are metered: CI is the gate, not the debugger.
  * Scan the diff for personal data and model identifiers.
* **Regression tests.** Every fix gets one; its docstring starts with "Regression:". It must fail on the old
  code: check that it does.
* **Docs and changelog.**
  * The docs never claim more than the code does.
  * An unreleased fix is folded into its Added or Changed entry.
  * A figure goes in only from a results file; a timing claim only if measured.
* **Tests never touch the network.**
* **Held-out discipline on LoCoMo.**
  * Choose anything on the first five conversations (`--limit 5`); report the other five (`--start 5`) as held
    out, and never tune on them.
  * Constants ported from Neuronium are not tuned at all.
* **LoCoMo is CC BY-NC.** It is downloaded at run time into `benchmarks/.cache/`, never committed. Answer files
  quote it, so they stay in the cache.
* **The ported search must stay a copy.** Change Neuronium's tokenizer or BM25, and Pygmalion's must change with
  it, or `integration/test_family_retrieval.py` fails.
* **`Persona.recall` keeps overlap relevance on purpose:** the simulator's `min_relevance` uses that scale. Do not
  switch it to BM25 without changing the simulator.
* **Pitfalls met:**
  * **The embedding run.** It needs `fastembed`, and the `tokenizers` package below 1.0: 1.0 changed its API.
    The model download from Hugging Face can hit a rate limit; retrying worked. On 4 CPUs LoCoMo takes about
    30 minutes. Stop the server you started when done.
  * **Warm-ups with half-edited code.** A background warm-up that imports the package picks up a half-edited
    tree: run it from a clean worktree of `main`, and remove the worktree after.
  * **Fusing equal rankings.** Two rankings that both count words, fused as equals, count words twice. That is
    why the host's ranking is taken whole.
  * **Rank-dependent relevance.** A relevance that depends on how many hits were asked for changes the order
    with `k`. It is the BM25 score at the hit's place now.
  * **Rounding at an epoch's end.** Rounded years in the prompt gave "in 0.0 years"; it now says months or days.
    In Russian, mind the abbreviation's dot ("мес."): the template has no trailing dot.
  * **A slow context.** At year 30 it was slow from re-checking and re-parsing records. Profile before claiming
    why something is fast.
* **Scratch checks.**
  * The `Store`-against-`Memory` fuzz (random operations on both, every answer compared) ran 200 seeds of 120
    operations with 0 mismatches on 52cbdd7.
  * The million-interaction load test and the fuzz were scratch scripts, not in the repository. A short
    differential run is in `tests/test_pygmalion_store.py`.
