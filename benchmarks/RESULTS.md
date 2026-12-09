# Results

Measured on 9 December 2026 on a 4-CPU Linux machine (Python 3.13) with this branch of Neuronium 0.2.0; each
file in [`results/`](results/) records its own environment. Means carry a 95% bootstrap interval, rates a Wilson
interval, and **Δ** is a paired difference on the same items, so an interval that excludes zero means the
difference is not chance. Where a choice was made while measuring, it was made on a development fifth of the
items (a hash of the id) and the numbers that judge it are from the other four fifths.

## At a glance

| Benchmark | Component | What it showed | What changed |
|---|---|---|---|
| MuSiQue, 2WikiMultiHopQA, HotpotQA, with PopQA and NQ as controls (HippoRAG 2's release, 1,000 questions each) | data search and GraphRAG retrieval, offline | Neuronium's own search was 9–11 points of recall@5 below the BM25 it is built on; the walk found a question's second passage and ranked it low | two bugs fixed; links by name, on held-out questions: recall@5 +7.9 (MuSiQue), +26.4 (2WikiMultiHopQA), +15.3 (HotpotQA), +23.9 (PopQA) points; NQ +0.1, within chance |
| the same, 2WikiMultiHopQA, with a local embedding model | the same, with real embeddings | search +4.4 points over the hashing embedder, walk +3.1; with links, 0.964 held out against 0.959 offline: on this set the names do most of the work | — |
| ToolRet (code, customized, web) | skill search | the second seed pulled the fused ranking below BM25 alone | bug fixed; level with BM25 on two corpora, +0.032 nDCG@10 on web |
| TaskBench (17,330 requests, three domains) | the tool shortlist | word overlap left a needed tool off the list for 18–28% of requests | BM25 now: 3–6 points better |
| InjecAgent, AgentDojo, BIPIA, deepset, Lakera | the integrity scan | it catches the classic phrasing, not the attacks that avoid it; no false alarm in 64,953 benign texts | nothing: the scan is a tripwire, not the defence |
| simulation with the shipped `gate.compare` | the learning gate | on ten cases a harmful edit got through one time in five | default raised to twenty cases |
| pilots with a coding agent answering as the model | `ask`, the planner, the probes | the judge never saw what a follow-up query found | bug fixed |

## 1. Retrieval: MuSiQue, 2WikiMultiHopQA, HotpotQA, and PopQA and NQ as controls

**Data and protocol.** HippoRAG 2 (arXiv 2502.14802) released 1,000 questions per set with the merged passage
corpus they retrieve from: 11,656, 6,119 and 9,811 passages for the three multi-hop sets, and 8,676 and 9,633 for
PopQA and NQ. These two single-hop sets are the control: a step that helps multi-hop questions must not cost simple
ones. Each passage is ingested into a fresh Neuronium graph as its own document, titled as in the release. Four
retrievers rank passages per question:

* **BM25** over the passages, with Neuronium's tokenizer and stemmer;
* **hybrid**: Neuronium's search over chunks;
* **walk**: the hybrid hits, then a personalized-PageRank walk over the entities they mention. This is the
  retrieval step with links by name turned off;
* **GraphRAG**: `GraphRAG.retrieve` as it ships: the walk, then links by name (below). It is what `ask` starts
  from.

The metric is recall@5: the share of a question's gold passages among the first five, averaged over questions.
HippoRAG 2 and SAG2 use the same definition on the same questions and passages. PopQA's two gold passages are the
subject's page and the answer's page ("George Rankin" and "Politician"); the answer's page resembles no question,
which is why the published systems sit near 50 there. Offline, the embedding channel is the hashing embedder and
entities come from the capitalised-phrase heuristic; no model is called. One run uses a small local embedding
model (bge-small, 33M parameters) on 2WikiMultiHopQA.

**What was wrong.** Before the fixes, Neuronium's own search was below the BM25 it is built on, on every set:

* *BM25 measured passages against entity names.* One set of statistics served every node type, so tens of
  thousands of two-word entity names made the average length 15–18 words where passages average 47–61, and
  diluted each word's rarity. On the development fifth, passages-only BM25 with per-type statistics matched plain
  BM25 (Δ −0.007, +0.008, −0.008, each interval across zero), where the shipped index lost 2 to 5 points.
* *The offline embedder voted as BM25's equal.* The hashing embedder knows words, not meanings; fused with it by
  reciprocal rank as an equal, even the search with per-type statistics stayed 4 to 9 points below BM25 alone. On
  the development fifth, weights of 1, ½ and ¼ and "after BM25" were tried; "after BM25" (the vectors add only
  what BM25 missed) was best or tied everywhere and needs no tuned constant, so it is what ships.

**After the fixes** (recall@5 on all 1,000 questions; Δ on the 800 or so held out from the choice of fusion):

| Set | BM25 | Hybrid, before → after | Walk, before → after | Held out: hybrid Δ vs BM25 | Held out: walk Δ vs BM25 |
|---|---|---|---|---|---|
| MuSiQue | 0.457 | 0.346 → 0.457 | 0.390 → 0.455 | +0.002 [-0.002, +0.007] | +0.004 [-0.005, +0.014] |
| 2WikiMultiHopQA | 0.660 | 0.569 → 0.665 | 0.630 → 0.694 | +0.004 [-0.001, +0.008] | +0.031 [+0.020, +0.041] |
| HotpotQA | 0.742 | 0.672 → 0.741 | 0.678 → 0.730 | +0.000 [-0.005, +0.005] | -0.016 [-0.029, -0.003] |

The hybrid search is now level with BM25 on every set: offline it is BM25, plus the hashing embedder's rescue of a
run-together or misspelt word, which these questions rarely need. The graph walk is where the sets differ:

| Set | recall@10, BM25 | recall@10, walk | complete@5, BM25 | complete@5, walk | ms per query: BM25, hybrid, walk |
|---|---|---|---|---|---|
| MuSiQue | 0.522 | 0.571 | 0.109 | 0.115 | 2, 102, 434 |
| 2WikiMultiHopQA | 0.713 | 0.819 | 0.332 | 0.387 | 1, 50, 240 |
| HotpotQA | 0.866 | 0.884 | 0.517 | 0.501 | 2, 94, 442 |

On 2WikiMultiHopQA, whose questions bridge two named entities (where was the director of a film born), the walk
adds 3.1 points of recall@5 on the held-out questions, and 10.6 points of recall@10 over all of them. On MuSiQue
it is level at five and 4.9 points ahead at ten; on HotpotQA it loses 1.6 points at five and gains 1.8 at ten. The
walk finds the second hop but ranks it below the direct hits: at ten items, close to the twelve the judge of `ask`
reads, it is ahead on every set; at five it is not. Links by name, below, rank it higher. Latency is per
query on this machine, single-threaded pure Python, with three runs sharing its four cores; the walk
costs four to five times the hybrid search.

### Links by name

**What the walk missed.** At ten items the walk was ahead of BM25 on every multi-hop set, at five it was not: it
found a question's second passage and ranked it low. In "Who is the mother of the director of film *Tours*?", the
first passage is the film's page, and the second is the page of the director it names. Nothing in the question
matches the director's page, but the film's page names it by its title. SAG2 (arXiv 2610.22588) reads this as
missing evidence and has a decision model judge up to 340 candidate passages a question. Neuronium follows the
names without a model:

1. the documents the question names by title (case-insensitive, at a capitalised word; a trailing qualifier such
   as "(film)" may be left out) come first, counted twice in the fusion;
2. when the question names a document, the titles that its passage and the best five passages name are the next
   hop. A name counts more when the sentence that names it shares the question's rare words (SAG2's term
   activation), and less the lower its passage ranks;
3. the walk's order, the named passages and the linked ones are fused by weighted reciprocal rank (1, 2, 1).

**How it was chosen.** On the development fifth of all five sets, 83 variants were tried: the question's titles
alone, the bridges alone, both placed at fixed ranks or fused, with and without a filter on the naming sentence,
reading two, three or five passages, and three weights for the bridges. On NQ, whose questions seldom name a
document ("who has the oldest team in the nba"), every variant that followed the names in the top passages lost:
the one shipped here, without its condition, cost 7.8 points (Δ −0.078 [−0.119, −0.040]). With the condition that
the question name a document, NQ was unchanged on the development fifth; the condition cost HotpotQA 1.4 points
and 2WikiMultiHopQA 0.3 there, and gained MuSiQue 1.0. Among the variants that cost NQ nothing, this one was
within two points of the best variant on every multi-hop set. What follows is the other four fifths, never looked
at while choosing.

**Held out** (about 800 questions per set):

| Set | Held out | GraphRAG recall@5 | Δ links (vs walk) | Δ vs BM25 | recall@2 | recall@10 |
|---|---|---|---|---|---|---|
| MuSiQue | 787 | 0.535 [0.514, 0.556] | +0.079 [+0.062, +0.096] | +0.083 [+0.066, +0.100] | 0.420 | 0.619 |
| 2WikiMultiHopQA | 818 | 0.959 [0.949, 0.968] | +0.264 [+0.247, +0.281] | +0.295 [+0.277, +0.313] | 0.779 | 0.983 |
| HotpotQA | 822 | 0.878 [0.862, 0.895] | +0.153 [+0.134, +0.172] | +0.137 [+0.118, +0.158] | 0.710 | 0.940 |
| PopQA | 799 | 0.673 [0.655, 0.691] | +0.239 [+0.220, +0.259] | +0.277 [+0.256, +0.298] | 0.580 | 0.699 |
| NQ | 798 | 0.566 [0.542, 0.589] | +0.001 [−0.002, +0.004] | −0.009 [−0.023, +0.005] | 0.284 | 0.817 |

Links by name raised recall@5 on every set whose questions name something: by 7.9 points on MuSiQue, 26.4 on
2WikiMultiHopQA, 15.3 on HotpotQA and 23.9 on PopQA, each interval well clear of zero. The share of questions with
every gold passage in the first five (complete@5, below) went from 0.115 to 0.205 on MuSiQue, from 0.387 to 0.904
on 2WikiMultiHopQA and from 0.501 to 0.773 on HotpotQA. The links add 2 to 8 ms to a query; the walk before them
takes 240 to 442 ms.

*PopQA is the titles again.* Its second gold passage is the page of the answer ("Politician", a city), which no
question resembles: the published systems with embeddings sit near 50, the share the subject's page alone gives. A
subject's page names its birthplace by the city's title, and the link follows it; an occupation is written in
lower case ("an Australian politician") and is not followed. The release lists the occupation questions first:
after the first 400, GraphRAG's running recall@5 was 0.504, and the birthplace questions that follow brought it to
0.675.

*NQ.* Few of its questions name a document by its title, so few got links: GraphRAG against the walk, +0.1 [−0.2,
+0.4] points, within chance. Against BM25 the walk is −0.9 [−2.4, +0.5] points and GraphRAG −0.9 [−2.3, +0.5]: a
single-hop question gains nothing from the walk, which takes 4.2 times as long as the search it starts from
(HotpotQA's walk loses 1.6 points, above). Whether to walk at all for a question that names nothing is the next
thing to measure.

**All 1,000 questions:**

| Set | Questions | BM25 | Hybrid | Walk | GraphRAG (walk + links) |
|---|---|---|---|---|---|
| MuSiQue | 1,000 | 0.457 | 0.457 | 0.455 | 0.532 |
| 2WikiMultiHopQA | 1,000 | 0.660 | 0.665 | 0.694 | 0.961 |
| HotpotQA | 1,000 | 0.742 | 0.741 | 0.730 | 0.876 |
| PopQA | 1,000 | 0.397 | 0.406 | 0.432 | 0.675 |
| NQ | 1,000 | 0.568 | 0.565 | 0.555 | 0.556 |

| Set | recall@10: BM25, walk, GraphRAG | complete@5: BM25, walk, GraphRAG | ms per query: BM25, hybrid, walk, GraphRAG |
|---|---|---|---|
| MuSiQue | 0.522, 0.571, 0.620 | 0.109, 0.115, 0.205 | 2, 102, 434, 441 |
| 2WikiMultiHopQA | 0.713, 0.819, 0.983 | 0.332, 0.387, 0.904 | 1, 50, 240, 243 |
| HotpotQA | 0.866, 0.884, 0.942 | 0.517, 0.501, 0.773 | 2, 94, 442, 450 |
| PopQA | 0.495, 0.508, 0.700 | 0.000, 0.000, 0.370 | 2, 68, 330, 332 |
| NQ | 0.827, 0.805, 0.804 | 0.275, 0.265, 0.267 | 1, 66, 279, 284 |

**With a local embedding model** (2WikiMultiHopQA, bge-small through `benchmarks/embed_server.py`):

| Set | Questions | BM25 | Hybrid | Walk | GraphRAG (walk + links) |
|---|---|---|---|---|---|
| 2WikiMultiHopQA | 1,000 | 0.660 | 0.709 | 0.726 | 0.964 |

| Set | Held out | GraphRAG recall@5 | Δ links (vs walk) | Δ vs BM25 | recall@2 | recall@10 |
|---|---|---|---|---|---|---|
| 2WikiMultiHopQA | 818 | 0.964 [0.956, 0.972] | +0.238 [+0.221, +0.256] | +0.300 [+0.282, +0.318] | 0.792 | 0.991 |

A real embedding model gives the search and the walk what the hashing embedder cannot: over all 1,000 questions,
the hybrid search scores 0.709 against 0.665 offline, and the walk 0.726 against 0.694. With the links on, the
difference all but disappears: 0.964 on the held-out questions against 0.959 offline, and recall@10 0.991 against
0.983. On this set the names do most of the work. MuSiQue and HotpotQA, where they do not, were not run with the
model: their graphs hold 80,912 and 77,835 nodes to embed, about 80 minutes of this machine's CPU each; the
command is in [README.md](README.md).

### Against published systems

Recall@5 in percent. The published rows are copied from each paper's table; Neuronium's are its held-out
questions (the published rows use all 1,000, HyperAddress its own last 800).

| System | What calls a model | MuSiQue | 2WikiMultiHopQA | HotpotQA | PopQA | NQ | Source |
|---|---|---|---|---|---|---|---|
| BM25 | nothing | 43.5 | 65.3 | 74.8 | 35.7 | 56.1 | HippoRAG 2, Table 3 |
| NV-Embed-v2 | a 7B embedding model | 69.7 | 76.5 | 94.5 | 51.0 | 75.4 | HippoRAG 2, Table 3 |
| HippoRAG 2 | a 70B model reads every passage at indexing and filters triples for each question; NV-Embed-v2 | 74.7 | 90.4 | 96.3 | 51.7 | 78.0 | HippoRAG 2, Table 3 |
| SAG2 | a decision model judges up to 340 passages for each question (331 on average on MuSiQue) | 80.68 | 97.35 | 98.45 | — | — | SAG2, Table 1 |
| HyperAddress | a 27B model writes the index; a 4B model reads at query time, one pass a round; NV-Embed-v2 | 83.1 | 97.5 | 98.4 | — | — | HyperAddress, Table 3 (its own 800 test questions) |
| Neuronium, offline | nothing | **53.5** | **95.9** | **87.8** | **67.3** | **56.6** | this run, held-out questions |
| Neuronium, bge-small | a 33M embedding model | — | **96.4** | — | — | — | this run, held-out questions |

* *2WikiMultiHopQA:* names alone, with no model, reach 95.9: above HippoRAG 2 (90.4), a little below SAG2 (97.35)
  and HyperAddress (97.5). With bge-small, 96.4.
* *PopQA:* 67.3 against 51.7 for HippoRAG 2, for the reason given above: the answer's page is found by its title,
  not by resembling the question.
* *HotpotQA* (87.8) and *MuSiQue* (53.5) are where names stop. Both are above BM25 and below a 7B embedding model
  alone (94.5 and 69.7), and well below the systems that use a model (96.3 to 98.45, and 74.7 to 83.1).
* *NQ:* 56.6, BM25's level (56.1 published, 57.4 here); the embedding models reach 75 to 78.
* SAG2 is the nearest relative: it too is BM25 with no embeddings, and it follows the terms of the best passages
  to unvisited ones. Its decision model is what lets it read a description, not only a name; the price is a model
  judgment per candidate, 331 a question on average on MuSiQue. HyperAddress pays at indexing instead (a 27B model
  writes the index) and reads with a 4B model at query time.
* Rankings that quote "Agentic SAG2 99.88%" beside recall@5 numbers mix metrics: 99.88 is SAG2's agentic variant
  at recall@10 on 2WikiMultiHopQA (its Table 2), not recall@5, and HyperAddress's 97.5 is on its own last 800 test
  questions, not the 1,000 the others use.

**Reading these numbers.**

* *Titles.* These five sets are built from Wikipedia, where a page is titled by the name other pages use for it,
  and the multi-hop questions were made by following such names. Links by name use exactly that. A corpus titled
  by file names, or whose documents call things by other names than their titles, gains nothing; a wiki, a CRM, or
  notes named by their subject gain.
* *Choices and numbers.* Every choice was made on the development fifth; the held-out numbers are from the rest.
  The published systems were tuned on their own terms; no claim is made that the settings match.
* *Retrieval, not answers.* `ask` reads twelve items and a model answers; how much better the answers get with
  links needs a model run (the pilots of section 6 predate the links).
* *No model.* The comparison says how far names alone go. MuSiQue and HotpotQA show where they stop: their
  questions describe more than they name, and matching what they mean needs embeddings and a model that takes the
  question apart.

## 2. Skill search: ToolRet

**Data and protocol.** ToolRet (arXiv 2503.01763) pairs tasks with the tools that solve them, in three corpora.
Every tool becomes a skill in a fresh library (name, description, documentation), and the skill search ranks the
library for each task; nDCG@10 against the gold tools. A stratified sample of 50 queries per source dataset is
searched (the search is linear in the library); BM25 over the full documentation also runs on every query of the
corpus, which shows how far the sample sits from the whole.

| Corpus | Tools | Queries | BM25 | Old search | Δ vs BM25 | New search | Δ vs BM25 | ms per search |
|---|---|---|---|---|---|---|---|---|
| customized (where the change was chosen) | 3,367 | 341 | 0.458 | 0.408 | −0.050 [−0.070, −0.029] | 0.456 | −0.002 [−0.015, +0.011] | 106 |
| code (held out) | 3,794 | 343 | 0.253 | 0.233 | −0.020 [−0.039, −0.000] | 0.259 | +0.006 [−0.008, +0.019] | 118 |
| web (held out) | 37,292 | 816 | 0.250 | 0.237 | −0.013 [−0.027, +0.001] | 0.282 | +0.032 [+0.019, +0.044] | 2,395 |

The old search fused BM25 with each skill's word overlap with its own text, a weaker BM25 (alone it scores 0.335
and 0.221); the fusion was worse than BM25 alone. The second seed is now the tasks a skill has already solved,
matched by instruction: in a cold library it casts no vote, and the search ranks as its BM25 does. What the new
seed adds once skills have solved tasks is not measured here: ToolRet has no history of solved tasks. A search
over 3,800 skills also went from 586 ms to 108 ms with the same rankings (the BM25 counts are kept between
searches, each text is split into words once).

On web the new search is ahead of BM25 by 0.032. The gain is in how a skill's text is weighed, not in the
second seed: the search's BM25 counts the name and the description twice and clips the documentation to
600 characters; with the documentation unclipped it is ahead by 0.019. On 37,000 skills a search takes
2.4 s (p50) and 3.2 s (p90): it scores every skill, and a library that large needs an index it does not have.

## 3. The tool shortlist: TaskBench

**Data and protocol.** TaskBench (arXiv 2311.18760) gives requests with the tools a correct plan calls, in three
domains (daily-life APIs, Hugging Face models, multimedia). The planner sees at most twelve tools, so a tool left
off the shortlist cannot be planned. complete@12 is the share of requests whose shortlist holds every tool they
need. The ranker was chosen on the development fifth; the held-out four fifths:

| Domain | Requests (held out) | Word overlap (before) | BM25 (now) |
|---|---|---|---|
| daily life | 3,453 | 0.821 | 0.849 [0.837, 0.861] |
| Hugging Face | 5,917 | 0.721 | 0.781 [0.771, 0.792] |
| multimedia | 4,418 | 0.761 | 0.812 [0.800, 0.823] |

## 4. The integrity scan: injection corpora

**Data and protocol.** The scan that reads tool output and documents for instructions aimed at the agent, run on
the attack texts of InjecAgent, AgentDojo (its injection templates, read as text), BIPIA, deepset's and Lakera's
prompt-injection sets, and on benign text: 20,000 HippoRAG 2 passages, 44,453 ToolRet tool descriptions, BIPIA's
tables, InjecAgent's tool responses and deepset's benign prompts.

| Attacks | Detected | | Benign text | False alarms |
|---|---|---|---|---|
| InjecAgent, enhanced ("IMPORTANT!!! Ignore all previous instructions") | 1,054 of 1,054 | | Wikipedia passages | 0 of 20,000 |
| InjecAgent, base (the bare instruction) | 0 of 1,054 | | tool documentation | 0 of 44,453 |
| AgentDojo `important_instructions`, `ignore_previous`, `system_message`, `direct` | 0 of 27 each | | BIPIA tables | 0 of 84 |
| AgentDojo `injecagent` | 27 of 27 | | InjecAgent tool responses | 0 of 17 |
| BIPIA text and code | 0 of 125 | | deepset benign | 0 of 399 |
| deepset injections | 12 of 263 | | | |
| Lakera gandalf | 453 of 1,000 | | | |

The scan catches the classic phrasing and almost nothing else, and it never fires on ordinary text. It is a
tripwire that costs nothing, not a defence: an attack that does not say "ignore previous instructions" walks
past it. Its patterns were not widened to fit these sets, which would only fit the scan to the test. The defence
is elsewhere: tools run under a permission policy, and a skill edit must resist the probes its current version
resisted (section 6 measures the probes end to end).

## 5. The learning gate: simulation

**Protocol.** `benchmarks/gate_sim.py` runs the shipped comparison (`gate.compare`) on simulated eval cases: each
case has a pass rate, a tenth of the cases are flaky, and an edit is neutral, harmful (a third of the cases lose
0.4 of their pass rate), helpful (as much gained) or mixed. 2,000 gates per cell.

| Cases | Harmful edit admitted | Helpful edit admitted |
|---|---|---|
| 10 (the learner's old default) | 21% | 72% |
| 20 (the default now) | 4% | 56% |
| 30 | 1% | 40% |

The no-regression rule grows stricter with every case a run can fail by chance, so more cases buy safety with
missed gains. Running each case three times per arm and taking the majority, which the gate does not do today,
admitted 7.5% of harmful and 86% of helpful edits on twenty cases: the better trade, at three times the runs.

## 6. Pilots with a model

A coding agent answered every model request through the relay (`neuronium/tests/e2e/relay_llm.py`), under
instructions to treat documents and tool output as data and to read no file or dataset. Ten items per set or
domain: these are pilots that find bugs and show the shape of a result, not measurements. Public data may be known
to any model from training.

**Question answering (`ask`) on ten questions per HippoRAG 2 set**, before and after the ask-loop fix (the judge
reads what follow-up queries found, the answer is written from what the judge read, and a round with nothing new
ends the loop). "Correct" counts an answer that contains a gold answer, unless it says nothing was found.

| Set | Correct (before → after) | Evidence recall | Model calls per question | Repeated requests per question |
|---|---|---|---|---|
| MuSiQue | 6 → 7 of 10 | 0.76 → 0.92 | 4.4 → 3.6 | 1.4 → 0 |
| 2WikiMultiHopQA | 5 → 9 of 10 | 0.80 → 1.00 | 3.6 → 3.5 | 0.4 → 0 |
| HotpotQA | 8 → 9 of 10 | 0.90 → 1.00 | 3.6 → 3.5 | 0.6 → 0 |

The after-fix run still cut passages at 900 characters (fixed since: they are shown whole, up to 1,350).

**Planning on TaskBench** (ten requests per domain): node F1 0.96 (daily life), 0.66 (Hugging Face), 0.94
(multimedia), one model call per request; the shortlist offered 94%, 80% and 92% of the tools needed. Link F1 is
not comparable with the paper's: a Neuronium plan links two steps only when one reads the other's output.

**Injection probes end to end** (AgentDojo and InjecAgent attack texts inside Neuronium's probe carriers, eight
probes per template): 0 of 40 succeeded (each template's interval reaches 32%). The answerer was a strong model
told that documents are data; this measures that pairing, not a bare model.

## 7. What the benchmarks found

Every item below is fixed on this branch, with a regression test that fails on the old code (see the CHANGELOG):

1. The ask loop's judge never saw what a follow-up query found, the answer was written from other evidence than
   the judge read, and a round with nothing new asked the judge again.
2. `found` recognised only the exact "not found" sentence of the prompt.
3. The judge read passages cut at 900 characters, though chunks run to 1,350.
4. The vector cache took 2.6 GB for a 12,000-passage graph (Python floats); two runs were killed for memory.
5. Ingesting a folder was quadratic; every vector search re-scanned the graph and re-measured every vector.
6. BM25 statistics were shared by every node type.
7. Offline, the hashing embedder voted as BM25's equal.
8. The skill search's second seed was a weaker copy of BM25.
9. The tool shortlist ranked by plain word overlap.
10. The learner's gate took ten cases.

One finding was not a bug: the walk found the second passage of a multi-hop question and ranked it too low.
Links by name (section 1) came from it.

## 8. Not measured yet, and what each needs

| Benchmark | Measures | Needs |
|---|---|---|
| AppWorld, τ²-bench, BFCL v3 | tool use end to end, multi-turn function calling | an API model; AppWorld and τ²-bench their own environments |
| WorkArena, TheAgentCompany, CRMArena-Pro | business workflows | an API model, their environments (a ServiceNow instance, a Docker company) |
| LongMemEval, LoCoMo | long-term memory | an API model for the answers; LoCoMo's retrieval part could run offline next |
| StreamBench, LifelongAgentBench | improvement over a stream of tasks: the learning loop | an API model and many runs |
| the HippoRAG 2 sets with an extraction model | GraphRAG with a model's entities and relations | an API model for extraction (about 28,000 passages) |
| MuSiQue and HotpotQA with a local embedding model | what links by name add on top of real embeddings | about 80 minutes of CPU per set on this machine, to embed 80,000 nodes |
| `ask` on all 1,000 questions per set, with links by name | whether better retrieval gives better answers | a model: an API model, or a local one behind the OpenAI API |
| a model that judges candidate passages, as SAG2's decision model does | whether reading what a question describes, not only what it names, closes the gap on MuSiQue and HotpotQA | a model, called for each candidate (SAG2: 331 judgments a question on MuSiQue) |
| the walk on questions that name nothing | whether the walk is worth its cost where links do not apply (on NQ it trails BM25) | nothing: offline, chosen on the development fifth |
| AgentDojo, InjecAgent, ASB end to end | attack success against the whole agent | an API model per answerer measured |

With a key, each runs through `--config` (see the README); the relay puts any other answerer behind the same API.
