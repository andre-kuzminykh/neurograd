# Pygmalion: material for a paper

Written 2026-12-16 from the conversation with the owner and the measurements on the branch
`claude/optimistic-johnson-5na57g` (draft PR #14, head 52cbdd7). This is material, not the paper. (On 2026-12-17 the
owner asked for the article itself: [article.md](article.md), [article.ru.md](article.ru.md).) Every figure below
comes from a file in this repository, named beside it; a figure that is not in a file is not here. A source marked
"verified" was checked on arXiv or Crossref on the date given; the rest of the sources are in
[pygmalion/LITERATURE.md](../../pygmalion/LITERATURE.md), each checked there.

## 1. The idea, as the owner put it

Short quotes are the owner's words (in Russian in the conversation); the rest paraphrases them.

* **A persona at a moment.** A persona-time prompt "summarizes a person at a moment in time, a quantum of time".
  It has three parts:
  * Human: the person rendered in several modalities (appearance, voice, image, style).
  * Self: a RAG over the person's own biography, kept in the third person, cut into the epochs of Ryzhov's
    periodization.
  * Social: the person's interactions, built the same way at every moment.

  "Every moment in time is a rebuild of the persona-time prompt": in effect a new personality at each moment. The
  owner calls the whole a digital identity.
* **A pyramid of summaries.** Events are recorded with the time they happened. The prompt is built from them as a
  hierarchy:
  * today in full;
  * yesterday summarized, then last week, then the month, and so on;
  * the whole life as the shortest summary.

  Relations go by persona id, so that "we can trace which persona-time each side had at a given moment, to define
  the relationship".
* **Reflection.** "The view of the past changes. That is the act of reflection."
* **An assistant's memory.** The same structure serves a personalized AI assistant: a memory of itself, of its
  users, and of its relationships with them.
* **A free interview.** A person tells their story freely. An agent places what they say either in today or in
  their biography, with a link to today, because that is how they feel about the past now.
* **Scale.** Millions of interactions. pgvector as in Neuronium, and Neuronium's RAG.
* **"A long Turing test."**
  * The owner's words: "a classic test just answers a person who cannot tell; this one could last thirty years,
    and there would be the feeling of a whole personality."
  * The image is figurative ("I mean it figuratively"). It is not a goal of passing for a person: the assistant's
    prompt says it is an assistant.
* **What to measure.** "I would measure the consistency of personality, and a sort of Turing test over time."
  The owner asked this after hearing that LoCoMo and LongMemEval measure recall of facts.
* **Constraints.**
  * Models run on the owner's own GPU, an RTX 8000 (48 GB, Turing: no bf16, hence `--dtype half`), with
    open-weight models quantized to about 4 bits behind OpenAI-compatible servers. No paid API.
  * The name stays Pygmalion. The folder `pygmalion/` will move to its own repository.

## 2. Design decisions, and what grounds each

| Decision | Where in the code | Grounds (all in LITERATURE.md unless marked) |
|---|---|---|
| Records in the third person; a first-person record is refused | `persona.py` (`Event`), CHANGELOG "Records in the third person" | old memories are seen from outside, the more so the more the person changed (Nigro & Neisser 1983; Libby & Eibach 2002); self-distanced reflection is calmer and wiser (Kross et al. 2014; Grossmann & Kross 2014) |
| Two times on everything: when it happened, and when it was written or learned | `summaries.py` (a summary's period and `written_at`) | the prompt as of t holds nothing learned after t, by construction |
| A calendar pyramid: closed epochs, years of this epoch, months of this year, weeks of this month, days of this week, today in full; at most 39 closed periods before 85 with the default epochs (reached), then about one more a year | `periods.py` | the self-memory system: lifetime periods, general events, specific episodes (Conway & Pleydell-Pearce 2000; Conway 2005); nested time windows and event segmentation (Hasson, Chen & Honey 2015; Baldassano et al. 2017; Zacks et al. 2007). The periods are calendar periods, not "the last 7 days", so that a closed period is summarized once and kept |
| The reference summarizer keeps a period's peak, its most intense moment and its end; a model writes summaries only through a function the host passes | `summaries.py` (`Extractive`) | peak–end (Fredrickson & Kahneman 1993); offline and deterministic by default (family rule 4) |
| Reflection writes a new version of a past period's summary; it never overwrites. The prompt as of t takes the latest version written by t | `summaries.py` (`reflect`) | people rewrite their past to fit who they are now (Ross 1989; Wilson & Ross 2003); recall makes a memory labile again (Nader, Schafe & LeDoux 2000); reflection over memories (Park et al. 2023) |
| Three levels of personality: traits (a Big Five baseline plus mean-level drift with age plus the shifts of past events), motives (the leading motivation of the Ryzhov epoch), the life story (the pyramid) | `persona.py` (`big5(as_of)`, `AGE_TRENDS`), `stages.py` | McAdams & Pals 2006. The drift follows the directions and timing of Roberts, Walton & Viechtbauer 2006 (*Psychological Bulletin* 132(1), as cited in `persona.py`); the sizes are chosen small, not fitted. Ryzhov 2012 (*Системная психология и социология* No. 5 (I), 5–24, Table 2) gives the eight epochs in four eras with their leading motivations and closing crises; only the leading motivations are encoded, not his motivation test (СПМ) or its curves |
| "A new personality at each moment" read as a state; traits as statistics over many states | the prompt is a state as of t | traits as density distributions of states (Fleeson 2001). This is also what grounds the consistency measure in section 7 |
| Relations link personas by id; closeness and role change with dated history; one interaction is written on both sides under one id | `social.py`, `memory.py` | closeness as one number over time (IOS; Aron, Aron & Smollan 1992); circle layers (Zhou et al. 2005); a shrinking time horizon narrows the circle (Carstensen et al. 1999) |
| An assistant is a persona with no Ryzhov epochs and no age drift; its stages are its own ("pilot", "general availability") | `persona.py` (`kind="assistant"`) | a dialogue agent plays a role (Shanahan, McDonell & Reynolds 2023); its prompt says it is an assistant |
| Scopes: a context for one user reads only the assistant's records, that user's, and theirs together; `forget` removes a user and everything that names them, summaries included | `memory.py`, `store.py` | privacy by construction; checked by tests in the suite and by a scratch run of 15,000 random prompts and 3,000 contexts (nothing from the future, nothing of another user) |
| Current facts and defining moments in every prompt | `persona.py` (`facts`), `prompt.py` | found by the thirty-year bench (section 4.2) |
| Scale: one SQLite file read one scope at a time; search through the family's `neurograd.retrieval/1` contract by Neuronium's passages (pgvector optional) | `store.py`, `retrieval.py`, `contracts/` | the family's rule that no framework imports another |
| Search: Neuronium's tokenizer, stemmer and Okapi BM25, ported; an embedder's ranking fused by reciprocal rank; the host's ranking taken whole | `_text.py`, `selfhood.py` | Robertson & Zaragoza 2009; Cormack, Clarke & Büttcher 2009 |

## 3. What is built

[pygmalion/CHANGELOG.md](../../pygmalion/CHANGELOG.md) (Unreleased) lists every part. Tests on 52cbdd7:

| Suite | Result |
|---|---|
| pygmalion | 174 passed |
| neuronium | 582 passed, 7 skipped |
| syntropy | 58 passed |
| integration and benchmarks/tests | 99 passed |

Store and Memory were checked against each other with the same random operations: 200 seeds of 120 operations
(seeds 9,000 to 9,199), with 0 mismatches. That was a scratch run; a short run is in the suite.

Not built:
* the free interview, which places told events in time and asks the person to confirm vague dates (proposed in
  the conversation);
* summaries written by a model, which exist only as a hook;
* LongMemEval;
* the consistency bench of section 7.

## 4. Measurements so far

All offline: no model answers anything. The machine has 4 CPUs.

### 4.1 LoCoMo: does the evidence reach the prompt?

**Protocol.** From `benchmarks/locomo.py`; the full text is in RESULTS.md section 8.
* **Data.** LoCoMo (Maharana et al. 2024): ten conversations, 5,882 turns.
* **Records.** Each turn becomes an interaction on both sides at its session's date. Its words are the quote. The
  record's text is the same words turned into the third person by a fixed rule, a stand-in for what a model would
  write at intake.
* **Questions.** Asked a day after the last session, from the first speaker's memory.
* **Measure.** The share of a question's evidence turns found in the top k (recall@k), or present in the
  persona-time prompt at a character budget.
* **Headline.** Categories 1–4: 1,535 questions. 95% intervals are in brackets.

**Progression, recall@k of Pygmalion's own search.** The rows are the three commits that changed it:

| Commit | Search | @5 | @10 | @25 | @50 |
|---|---|---|---|---|---|
| — | the most recent turns (baseline) | 0.002 | 0.010 | 0.034 | 0.078 |
| 1085af4 | words alike × recency × salience | 0.385 | 0.446 | 0.551 | 0.640 |
| 35f11cd | rare words weigh more; recency counts half when a question is asked | 0.474 | 0.560 | 0.664 | 0.729 |
| 52cbdd7 | Neuronium's BM25, ported | 0.528 [0.505, 0.552] | 0.599 [0.577, 0.623] | 0.695 | 0.750 |
| — | Neuronium's search of the passages (the host) | 0.525 [0.500, 0.549] | 0.600 [0.577, 0.625] | 0.696 | 0.753 |
| 1085af4 | Pygmalion with the host's ranking, first version | 0.413 | 0.562 | 0.685 | 0.751 |
| 52cbdd7 | Pygmalion with the host's ranking | 0.528 | 0.599 | 0.695 | 0.750 |
| 52cbdd7 | the host with a small English embedding model on the CPU (BM25 and vectors fused by rank) | 0.558 [0.536, 0.582] | 0.651 [0.629, 0.675] | 0.732 | 0.818 |
| 52cbdd7 | Pygmalion with that host's ranking | 0.558 [0.535, 0.582] | 0.650 [0.628, 0.673] | 0.750 | 0.833 |

**Evidence in the persona-time prompt** (characters of budget):

| Commit | Prompt | 4,000 | 8,000 | 16,000 |
|---|---|---|---|---|
| all | the pyramid of summaries alone | 0.003 | 0.003 | 0.003 |
| 1085af4 | with the question searched | 0.362 | 0.448 | 0.527 |
| 35f11cd | the same | 0.441 | 0.562 | 0.645 |
| 52cbdd7 | the same, BM25 ported | 0.495 | 0.599 [0.577, 0.624] | 0.675 [0.654, 0.698] |
| 52cbdd7 | through the host with the embedding model | 0.505 | 0.650 [0.628, 0.673] | 0.726 [0.705, 0.748] |

**Per category, recall@10**, Pygmalion with the host's ranking, offline and then with the embedding model:

| Category | Questions | Offline | With the embedding model |
|---|---|---|---|
| single-hop | 841 | 0.690 | 0.726 |
| temporal | 320 | 0.696 | 0.753 |
| multi-hop | 282 | 0.310 | 0.402 |
| open-domain | 92 | 0.323 | 0.365 |
| adversarial | 446 | 0.727 | 0.712 |

**Held out.** Nothing in the ported search was chosen on these data: its constants are Neuronium's (k1 = 1.4,
b = 0.75). One weight was chosen: recency counts half when a question is asked. It was chosen on the first five
conversations and the thirty-year bench. On the other five alone (775 questions, `--start 5`):
* own search 0.517 @5 and 0.584 @10;
* the host 0.514 and 0.584;
* the prompt of 8,000 characters 0.584;
* the first ranking, recomputed on the same five: 0.369 and 0.429.

**Files.** `benchmarks/results/locomo-offline.json`, `locomo-offline-held-out.json`, `locomo-bge-small.json`.
Earlier versions of these files are in git history at 1085af4 and 35f11cd.

**Not comparable with published LoCoMo scores.** Those are answer accuracy, with a model answering. This
measures only what an answering model would be shown.

### 4.2 Thirty years in compressed time

`benchmarks/continuity.py`, `results/continuity-offline.json`. The setup:
* One assistant and one user over thirty simulated years, from a seeded generator.
* Small talk on about three days in five: 6,528 interactions, each with a detail to look for.
* Eight highlights, four moves, three jobs, and seven statements of preference over three topics.
* Consolidated up to each probe, with a context of 9,000 characters built there.

| Probe | Year 1 | Year 10 | Year 30 |
|---|---|---|---|
| assistant's name and character in the context | yes | yes | yes |
| preferences: latest shown / stale shown | 3 of 3 / 0 | 3 of 3 / 0 | 3 of 3 / 0 |
| present city and work, without a question | yes | yes | yes |
| present city and work, first when asked | yes | yes | yes |
| highlights in the context without a question | 1 of 1 | 4 of 4 | 8 of 8 |
| small-talk details older than a year still shown | — | 13 of 1,957 | 10 of 6,315 |
| the last week's details shown | 4 of 5 | 3 of 4 | 4 of 4 |
| context: characters, time to build | 5,137, 5 ms | 8,923, 25 ms | 8,961, 63 ms |
| summaries written up to the probe | 1,212 | 10,516 | 23,193 |

Writing the thirty years took 2.5 s; the file is 31 MB with 34,921 summaries.

**Ablation** (`--no-facts`, every change of state written as an ordinary record):
* when asked, the present city and work are still first at every probe;
* without a question, they are in the context only at year 10, not at years 1 and 30.

**Caveat.** The life is written by the bench's own generator, in Pygmalion's own format: a move arrives as a
ready fact. Section 7.3 is about why that matters.

### 4.3 Scale

pygmalion/README.md, "Measured on 4 CPUs". One assistant; every user met once.

| | 2,000 users × 20 interactions | 50,000 users × 20 (1,000,000 interactions) |
|---|---|---|
| record an interaction (both sides) | p50 0.32 ms | p50 0.43 ms |
| a context for one user | p50 6 ms before consolidation, 5 ms after | p50 23 ms before, 22 ms after |
| forget a user and everything about them | p50 3 ms | p50 4 ms |
| consolidate the assistant's every relationship | — | 2,582,613 summaries in about 18 min |
| the file | — | 3 GB with every summary |

### 4.4 What each measurement found, and what changed

This is the trail a paper's "lessons" or "ablations" section could draw on. Every fix has a regression test.

1. **The summaries carry almost none of the details questions need.** Only 0.3% of LoCoMo's evidence is in the
   pyramid alone. A question has to be searched for: the pyramid gives the shape of a life, not its facts.
2. **Every word counted alike.** A speaker's name or "said" counted as much as a rare word. Weighing rarity took
   own recall@10 from 0.446 to 0.560. Porting Neuronium's BM25 whole took it to 0.599, the host's level.
3. **Recency in full pushed the evidence out when a question was asked.** With the host's ranking, Pygmalion fell
   below the host alone at 5 (0.413 against 0.525).
   * Ranking by relevance alone then broke the thirty-year bench: an old job came first.
   * Recency counting half when asked keeps both.
4. **Fused as equals, the words counted twice.** Own BM25 fused with the host's (words and vectors) gave 0.640 at
   10 against the host's 0.646, in a run outside the harness. Taking the host's ranking whole gives 0.650 and
   more further down (0.750 against 0.732 at 25).
5. **A host hit's relevance depended on how many hits were asked for** (1 − i/n). It is now the BM25 score at
   the hit's place.
6. **Moves and jobs fell out of the context after about a year; half the highlights were gone at thirty years.**
   Fixed by current facts and defining moments.
7. **A context at year 30 took 0.45 s.** It then took 0.18 s without re-checking the wording of records already
   checked, 0.07 s with records parsed once, and 63 ms in the last run.
8. **A context could run a few characters over its budget**, because its headings were not counted. The parts now
   pass on what they leave.
9. **Forgetting a user read every summary in the file** (1.1 s at a million interactions). It reads by index now
   (4 ms).
10. **Neuronium's passages counted a word repeated right after itself once.** Fixed in Neuronium.
11. **A prompt near an epoch's end said the crisis was "in 0.0 years".** It now says months or days.
12. **A meeting refused on its second side left its id taken on the first.** It now links both sides or neither.

## 5. What others report (for related work)

These are as reported in each paper, read in an earlier part of this session. Re-read the papers' tables before
quoting. The papers name the answering models; this repository does not.

**LoCoMo**, a model judge scoring answers, with the same small commercial model answering in every row (from the
Mem0 paper, Chhikara et al. 2025, arXiv 2504.19413, verified 2026-12-16):

| System | Accuracy |
|---|---|
| the whole conversation in context (about 26,000 tokens) | 72.9% |
| Mem0 with a graph | 68.4% |
| Mem0 | 66.9% |
| Zep | 66.0% |
| LangMem | 58.1% |
| a commercial assistant's memory | 52.9% |
| A-Mem | 48.4% |
| plain RAG over chunks, 14 configurations | 36.84–60.97% |

Tokens of memory per query (same table): Mem0 1,764, Mem0 with a graph 3,616, Zep 3,911, LangMem 127, the
commercial assistant's memory 4,437, A-Mem 2,520; the whole conversation 26,031. Corrected on 2026-12-17 from
the paper's Table 2 (this line first said 1,700–3,900 for all of them, and the RAG row said 48–61%).

**LongMemEval_S** (from the Zep paper, Rasmussen et al. 2025, arXiv 2501.13956, verified):

| System | small model answering | larger model answering |
|---|---|---|
| the whole history (about 115,000 tokens) | 55.4% | 60.2% |
| Zep (about 1,600 tokens) | 63.8% | 71.2% |

The LongMemEval authors (Wu et al. 2024, arXiv 2410.10813, verified) report:
* models lose 30–60% with the full history, against an oracle retrieval;
* indexing by single facts and time-aware search helped most.

**Caveats.**
* The numbers depend heavily on the answering model and the judge.
* A figure depends on who ran it: Zep's 65.99% on LoCoMo comes from the Mem0 team's runs; Zep's own paper reports
  other benchmarks (DMR, LongMemEval). No source for a dispute between the teams was read; corrected on 2026-12-17.
* Only a comparison with one's own runs of the baselines (whole conversation, plain RAG), on the same model and
  judge, is fair.

## 6. What the standard benchmarks measure, and what they do not

This is the critique from the conversation, for a paper's motivation or limitations.

* **LoCoMo fits in a context.**
  * A conversation is about 26,000 tokens, so "the whole conversation" is a strong baseline: for the same model
    it is close to a ceiling.
  * Memory systems often do not beat it there (72.9% above every memory system in the Mem0 paper's table).
  * Memory matters where the history does not fit: LongMemEval's long variant, or decades.
* **What this work has measured so far** is whether the evidence reaches the prompt. That is the part Pygmalion is
  responsible for, free to measure as often as needed. It is not the quality of an answer.
* **LoCoMo is small** (ten conversations), and its conversations cover months, not decades. Five were held out.
* **Our LoCoMo records are our own format.** Turns are rewritten into the third person by a rule.
* **They measure recall of facts, not personality.** Whether an assistant stays the same someone over years, and
  knows a person as an old acquaintance does, is the target. Nobody measures that.
* **Their role here:** LoCoMo and LongMemEval are a check that the memory is "not worse than the standard". The
  target is measured by the bench of section 7.

**The honest outlook given to the owner.**
* We are not winning now. The retrieval is at the level of BM25, the classic baseline. The systems on top search
  by embeddings, rerank with a second model, and have a model write the memories.
* With a local 4-bit model answering, Pygmalion is expected below the whole conversation on LoCoMo.
* The levers, in order:
  1. embeddings (measured: +0.05 evidence at 8,000 characters, most on multi-hop);
  2. records and facts written by a model at intake;
  3. reranking by a model;
  4. LongMemEval's long variant, where the history does not fit.
* Where there is a chance: what these benchmarks do not measure, namely memory as of a date, one personality over
  years, and users kept apart.

## 7. The proposed measure: personality consistency and "a Turing test over time"

This is the owner's direction; the design was proposed in the conversation. **Not built.** It awaits the owner's
answer to "Start the personality-consistency test with a life told as conversations?"

### 7.1 What it measures

Four properties of a persona (or an assistant) over years:

1. **Trait consistency.** States vary; traits are their statistics (Fleeson 2001). A persona's traits should hold
   steady over a week. Over decades they should move as its life says: the recorded mean-level drift and event
   shifts, not jumps. An assistant's character should be the same in any year.
2. **No contradiction about the past.** The same questions about the past, asked in years 1, 10 and 30. The
   appraisal may change: that is reflection. The facts may not.
3. **No knowledge from the future.** A persona as of a date does not know what happened after it.
4. **Indistinguishable from an ideal memory of the same life** (the "Turing test over time", figurative). The
   test is against an oracle witness who knows the whole life up to that date, not against a human.

### 7.2 Parts

**1. Big Five, test–retest and drift.**
* Public-domain IPIP items (Goldberg et al. 2006, *Journal of Research in Personality* 40(1), 84–96, verified)
  are put to the persona through its prompt at chosen moments.
* Pairs a week apart should agree almost fully.
* Across decades, compare the measured drift with `Persona.big5(as_of)`.
* An assistant should be constant.
* A human reference band for rank-order stability: Roberts & DelVecchio 2000, *Psychological Bulletin* 126(1),
  3–25 (verified).
* Related: InCharacter (Wang et al. 2023, arXiv 2310.17976, verified) measures personality fidelity of
  role-playing agents through psychological interviews; Serapio-García et al. 2023 (in LITERATURE.md).
* Cost: a model answers the items, on the owner's GPU.

**2. Contradictions about the past.**
* Fixed questions about the past at years 1, 10 and 30.
* A judge looks for contradictions between the answers.
* Contradiction as natural-language inference between a persona's statements is the framing of Dialogue NLI
  (Welleck et al. 2018, arXiv 1811.00671, verified), which could serve as a cheaper check before a judge.
* Part offline (the facts a context states can be compared with the generator's truth), part judge.

**3. No knowledge from the future.**
* Offline, at every step: the context as of t holds nothing dated after t.
* For a model's answer: a synthetic life gives the model no prior knowledge to leak; a famous person's would.
* Related: TimeChara (Ahn et al. 2024, arXiv 2405.18027, verified) evaluates point-in-time character
  hallucination of role-playing models.

**4. Blind pairwise against an oracle witness.**
* A judge sees two answers to one question, unlabelled:
  * Pygmalion's, from its memory;
  * the oracle's, from the whole life up to that date (known exactly in a synthetic life).
* The judge picks the one that "knows the person like an old acquaintance". About 50% means Pygmalion cannot be
  told from ideal memory.
* The order in each pair is swapped.
* Known-bad controls run in every batch: no memory, and years shuffled. The judge must tell them apart reliably;
  otherwise the judge is useless.

### 7.3 The trap: a test of its own format

Today the thirty-year life is written by our own generator, in the format Pygmalion was built for: a move arrives
as a ready fact (`facts_b`). The test then partly checks itself. For it to mean something:
* the life must be told as ordinary conversations;
* Pygmalion's intake (a local model writing the records and facts) must extract the events and facts itself;
* the oracle sees the raw conversations.

The first step proposed to the owner is a generator of a life told as conversations, with no model.

### 7.4 The judge's own errors

A model judge prefers:
* the first answer (position);
* the longer answer;
* an answer like its own.

Sources: Zheng et al. 2023, arXiv 2306.05685; Wang et al. 2023, "Large language models are not fair evaluators",
arXiv 2305.17926; Panickssery et al. 2024, arXiv 2404.13076; all verified.

Mitigations:
* swap the order in every pair;
* put known-bad answers in every run;
* use judges of different model families from the answerer;
* match or report lengths.

### 7.5 Three layers

1. **Offline, on every change.** Continuity, nothing from the future, no contradiction with the generator's truth.
   Free, here.
2. **A model judge on the owner's GPU**, with the controls of 7.2 and a life told as conversations.
3. **People.** The owner, or a few people, judge the same pairs blind from time to time. Their agreement with the
   judge says whether the judge can be trusted. Add to that real use: the owner's own chat (`examples/chat.py`)
   over weeks.

### 7.6 What to report

| Property | Measure |
|---|---|
| test–retest | a correlation or ICC per trait across pairs a week apart |
| drift | measured against `big5(as_of)` per decade |
| contradictions | rate per pair of probes |
| future leaks | rate (expected 0 by construction for the context) |
| pairwise | share against the oracle, with a binomial or bootstrap interval, and the controls' shares |
| the judge | agreement with people (Cohen's kappa) |

Several seeds (lives), not one.

### 7.7 Already in code to build on

* `benchmarks/continuity.py`:
  * the generator;
  * the probes;
  * a judge hook: `judge(probe, context_text, expected) -> float`, given `TRAITS` and the current facts.
* `Persona.big5(as_of)` and the as-of construction of every prompt.
* `benchmarks/locomo_qa.py`: answers from three contexts, scored as LoCoMo's authors score them; any
  OpenAI-compatible server.
* `pygmalion/examples/chat.py`: a chat that remembers, writing its records with the same model.

## 8. Threats to validity

* **The circularity of a synthetic life** in our own format (7.3).
* **Model judges' biases** (7.4), worse when judge and answerer share a family.
* **LoCoMo is small.** One weight was chosen on its first five conversations; the held-out five are reported. The
  ported constants were not tuned.
* **LoCoMo's turns are rewritten into the third person by a rule**, a stand-in for model-written intake.
* **One small English embedding model** was measured; Russian was not.
* **Local 4-bit models** may behave unlike the models in published tables.
* **Questionnaires put to language models.** Models have seen IPIP items; answers are sensitive to the prompt and
  to response biases. Report the prompt with the scores.
* **A model-written reflection is not the person's own view.** It is to be marked as model-written; the free
  interview is where a person's own reflection would come from.
* **The "Turing" in the name is figurative.** It means indistinguishable from an ideal memory of the same life,
  told to a user who knows it is an AI; not deception. Background: Turing 1950; Harnad 1991; Jones & Bergen 2025
  (five-minute tests are now passed, by a model given a persona); Shanahan et al. 2023.

## 9. Open questions for the owner

* Start the consistency bench with a life told as conversations (asked, no answer yet)?
* Which open models on the RTX 8000: the answerer, and judges from two other families?
* Human raters: who, and how many?
* LongMemEval: which variant (the long one is where memory is needed)?
* The free interview: build it (proposed, not built)?

## 10. Reproduce

From the repository root, on the commit of the results:

```bash
python -m benchmarks.locomo
```

```bash
python -m benchmarks.locomo --start 5 --label offline-held-out
```

```bash
python -m benchmarks.continuity
```

```bash
python -m benchmarks.continuity --no-facts
```

The embedding model's run (CPU, about 30 minutes). The config is in
[benchmarks/README.md](../../benchmarks/README.md):

```bash
python -m benchmarks.embed_server --model BAAI/bge-small-en-v1.5 --port 8089
```

```bash
python -m benchmarks.locomo --config bge.json --label bge-small
```

The owner's runs with a local model (vLLM on a Turing card needs `--dtype half`):

```bash
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --label pygmalion-8k
```

```bash
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --context pygmalion+host --label host-8k
```

```bash
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --context full --label full
```

The chat, with Pygmalion installed (`pip install -e ./pygmalion`), from `pygmalion/`:

```bash
python examples/chat.py --base-url http://127.0.0.1:8000/v1 --model <model> --user me --name Ada --born 1990 --lang ru
```

## 11. Sources added here (not in LITERATURE.md)

All verified on 2026-12-16 (arXiv API; Crossref for the journal articles).

* Ahn et al. 2024. TimeChara: Evaluating point-in-time character hallucination of role-playing large language
  models. arXiv 2405.18027.
* Wang et al. 2023. InCharacter: Evaluating personality fidelity in role-playing agents through psychological
  interviews. arXiv 2310.17976.
* Welleck, Weston, Szlam & Cho 2018. Dialogue natural language inference. arXiv 1811.00671.
* Zheng et al. 2023. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. arXiv 2306.05685.
* Wang et al. 2023. Large language models are not fair evaluators. arXiv 2305.17926.
* Panickssery, Bowman & Feng 2024. LLM evaluators recognize and favor their own generations. arXiv 2404.13076.
* Goldberg, Johnson, Eber, Hogan, Ashton, Cloninger & Gough 2006. The international personality item pool and the
  future of public-domain personality measures. *Journal of Research in Personality* 40(1), 84–96.
  doi:10.1016/j.jrp.2005.08.007.
* Roberts & DelVecchio 2000. The rank-order consistency of personality traits from childhood to old age: A
  quantitative review of longitudinal studies. *Psychological Bulletin* 126(1), 3–25.
  doi:10.1037/0033-2909.126.1.3.

Move them into LITERATURE.md, with how each is used, when the bench that uses them is built.
