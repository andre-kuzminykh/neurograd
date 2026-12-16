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
| Business Bench (desk track, 10 of 187 tasks) and τ²-bench (airline, 10 of 50), a coding agent as the model | the whole agent on business work | 9 of 10 and 10 of 10; the check of an answer saw only the task and the answer, then too little of the steps; plans saw results cut at 600 characters; a scanned page read as empty | ten bugs fixed; the check reads the context and every step |
| τ²-bench A/B (airline, 10 of 50): Neuronium against τ²'s own agent, both on GPT-4.1 mini | the harness against a bare model loop | 3 of 10 each, the level of τ²'s own GPT-4.1 mini runs re-scored (13 of 40); Neuronium's agent calls cost 1.7 times as much; its check after each turn came after the wrong action it should have stopped | the loop's cache layout fixed (53% → 67% from the cache on one task) |
| τ²-bench A/B on the 30 tasks no change was read from (airline), GPT-4.1 mini, Neuronium's check before writes on GPT-5 mini | the harness with the check and two changes to the agent | 16 of 30 against 11; ten tasks only Neuronium passed, five only τ²'s; not beyond chance yet (p = 0.30); agent cost 2.1 times, 1.4 times per solved task | the check before writes; the agent looks before it asks; the check of a reply catches unsupported refusals |
| LoCoMo (10 conversations, 1,535 questions of categories 1–4), offline and with a small embedding model | Pygmalion's memory with Neuronium's search of its passages | the summaries carry 0.3% of the evidence; Pygmalion's own search counted every word alike, recency in full let newer, weaker matches push the evidence out of the top five, and fused with the host's ranking its words counted twice; Neuronium's passages counted a word repeated right after itself once | Neuronium's search ported whole (BM25, stemmer), recency counting half when asked, the host's ranking taken whole: Pygmalion's own search 0.385 → 0.528 at 5 (the host alone 0.525); the prompt at 8,000 characters shows 0.599 of the evidence (0.448), and 0.650 with bge-small in the host |
| thirty simulated years, one assistant and one user | continuity: identity, updates, highlights, fading | identity and preferences hold; old small talk fades; a move or new job written as an event left the context after a year; 4 of 8 highlights unasked at year 30; a context re-checked every stored record's wording, then parsed every record again | current facts and defining moments: the present city and work, and 8 of 8 highlights, at year 30 without a question; records not checked again (0.45 s → 0.18 s), then parsed once and kept (0.07 s; 0.06 s in the last run) |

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

## 7. Business work: Business Bench and τ²-bench

Two public benchmarks of business work, ten tasks of each drawn with seed 0. A coding agent answered every model
request through the relay; for τ², a second one played the customer under τ²'s own user-simulation guidelines.
These are pilots: they find what breaks and show the shape of a result, and they are not leaderboard numbers
(the limits are at the end of this section).

* **Business Bench**, desk track (187 tasks, each a folder of files and a written request; the benchmark's own
  graders check the files left behind): `benchmarks/business_bench.py --engine auto`, so Neuronium chose the
  mode: plan for nine tasks, loop for one.
* **τ²-bench**, airline domain (50 tasks: a customer with a scenario, the airline's policy and API tools; scored
  on the airline's database at the end and on what the agent had to tell the customer): `benchmarks/tau2_agent.py`,
  one Neuronium run in loop mode for each customer message.

**Results.** Business Bench: 9 of 10 tasks passed every check (Wilson interval 60–98%), 70 of 71 checks; the
failure is the model's choice of a file format (below). τ²-bench: reward 1.0 on 10 of 10 conversations (Wilson
interval 72–100%).

| Business Bench task | Category | Mode | Checks | Model calls | Tool calls | Tokens in / out (estimate) | Minutes | Code |
|---|---|---|---|---|---|---|---|---|
| campaign-cpl-report | reports | plan | 9/9 | 7 | 9 | 24,034 / 5,755 | 11.3 | fec249f |
| inspection-findings | extraction | loop | 7/7 | 13 | 17 | 153,027 / 3,834 | 16.4 | fec249f |
| loan-schedule-check | bookkeeping | plan | 6/6 | 7 | 9 | 26,580 / 8,869 | 17.8 | fec249f |
| mrr-report | reports | plan | 9/9 | 12 | 9 | 28,238 / 16,296 | 22.0 | fec249f |
| overdue-reminders | drafting | plan | 4/5, failed | 7 | 4 | 19,849 / 5,659 | 6.9 | fec249f |
| payroll-journal-entry | bookkeeping | plan | 5/5 | 7 | 8 | 19,755 / 4,836 | 8.1 | eaab853 |
| petty-cash-reconcile | bookkeeping | plan | 8/8 | 6 | 10 | 27,014 / 8,017 | 13.8 | eaab853 |
| property-tax-bills | extraction | plan | 8/8 | 13 | 26 | 68,260 / 12,407 | 16.3 | eaab853 |
| purchase-orders-pdf | extraction | plan | 8/8 | 9 | 12 | 38,797 / 12,818 | 23.3 | eaab853 |
| refund-reconciliation | bookkeeping | plan | 6/6 | 7 | 3 | 25,292 / 4,791 | 7.0 | eaab853 |

The minutes are mostly the answerer's: a coding agent reading each request and writing each answer.

| τ²-bench task | Reward | Turns | Model calls: loop + check | Tool calls | Tokens in / out (estimate) | Code |
|---|---|---|---|---|---|---|
| 8 | 1.0 | 5 | 13 + 5 | 8 | 98,664 / 1,191 | fec249f |
| 10 | 1.0 | 4 | 11 + 4 | 7 | 83,744 / 1,171 | fec249f |
| 23 | 1.0 | 6 | 21 + 6 | 15 | 190,174 / 2,345 | fec249f |
| 26 | 1.0 | 4 | 9 + 4 | 5 | 61,881 / 775 | fec249f |
| 30 | 1.0 | 4 | 8 + 4 | 4 | 57,245 / 873 | fec249f |
| 31 | 1.0 | 4 | 9 + 4 | 5 | 63,434 / 505 | eaab853 |
| 32 | 1.0 | 6 | 16 + 6 | 10 | 135,171 / 1,454 | eaab853 |
| 36 | 1.0 | 3 | 5 + 3 | 2 | 34,296 / 491 | eaab853 |
| 37 | 1.0 | 4 | 14 + 5, and a refinement | 10 | 114,009 / 1,637 | eaab853 |
| 38 | 1.0 | 4 | 15 + 4 | 11 | 100,556 / 987 | eaab853 |

"Code" is the commit the engine ran at: half of each benchmark ran before the fix of the check's evidence
(`eaab853`), half after it. The fixes made after the pilot are in neither. Before the pilot, a smoke run of three
tasks of each, on the code before this branch's business fixes, passed 3 of 3 on τ²-bench and 2 of 3 on Business
Bench by its graders: overdue-reminders failed the same check as in the pilot, and campaign-cpl-report's run was
stopped part-way, after its answerer was stopped at a `cot` request (see the last limit below); the files it had
already written passed every check, but the run gave no answer.

**What the runs found, fixed on this branch**, each with a regression test that fails on the old code:

1. A caller's exact grant of tools (`_tools`) chose only what the model was shown: a plan could still use another
   tool, `delegate` was offered, and a sub-agent got every tool, `shell` included (smoke).
2. The check saw only the task and the answer: no policy, no conversation, no tool results (smoke).
3. Its evidence then cut the context to 16,000 characters, a result to 1,500 and a call's arguments to 300, so it
   missed a date of birth from an earlier turn, a price in the middle of a search and the payment a booking named
   (τ²-bench, first half).
4. It kept only the most recent steps and cut every result past 6,000 characters. In eight of the ten Business
   Bench tasks it did not see the first steps (2 to 24 of them), so after a long run it saw neither the email whose
   rules the answer followed nor the notes in the middle of a dump of the input files. It now shows short results
   whole and lets long ones share the rest of the room, and with too many steps, those at both ends (Business
   Bench, both halves).
5. A plan's next part saw every earlier result cut at 600 characters. One planner read an email broken off just
   before "Put it in one workbook with the totals as formulas" and told the next step "not formulas" (the step,
   which read the email whole, did it right); every plan-mode answerer routed the data through an extra step to
   see it. Results now share a third of the context: short ones whole.
6. A scanned PDF page read as an empty page, in two tasks; the answerers read the scans by hand from text
   drawings of the image. The page now says it has no text.
7. Workbook numbers read with float noise: 85.069999999999993 where Excel shows 85.07.
8. `python` ran code wrapped in a markdown fence as Python. Plans pass a step's reply on as code
   (`{"code": "{{s3}}"}`) and models fence code; the code inside one fence now runs, and the planner is told the
   pattern, which every plan-mode answerer found by trying.
9. The loop's prompt pushed parallel tool calls against a policy of one call at a time; `python` said neither that
   the files it writes persist nor that its output is cut past 20,000 characters.
10. The relay: `answer --call` waited for ever on an open stdin, tools were shown without their schemas, the usage
    it reported counted only the system prompt and the last message, and a finished job's result was shown once.

**Found, not changed**: each is a choice for the person, or outside Neuronium.

* **The check runs after every turn.** In τ², 45 of 167 model calls (27%) were checks, most after a reply that
  only asked for an id, and each resends the policy. Once (task 37) a check caught a wrong statement about the
  bag allowance, and the refinement fixed the reply before the customer saw it. `harness.verify: false` turns the
  check off; skipping it for replies without tool steps would save most of those calls and lose such catches.
* **Every loop request resends the policy and the tool schemas**, about 12 KB in τ². A provider's prompt cache
  bills a repeated prefix for less; the relay's estimate does not.
* **The loop resends its conversation with each call**: the one loop-mode task (inspection-findings) sent an
  estimated 153,000 tokens in 13 calls, the plan-mode tasks 20,000 to 68,000 (property-tax-bills, also an
  extraction in 13 calls: 68,000). These are different tasks: a pointer, not a measurement. Running the same
  tasks with `--engine plan` and `--engine loop` would measure it.
* **The one failure was the model's choice of format**: overdue-reminders asked for reminders without naming a
  format; the answerer wrote `.txt`, the grader wanted `.md`, in the smoke run as in the pilot. Nothing in
  Neuronium's prompts was tuned for it.
* **Plan mode spends calls finding its footing**: the planner is given no listing of the files, so a first part
  only lists them, and llm steps have no tools, so code they write runs only in a later step. Of the 75 calls of
  the plan-mode tasks, 37 were planning (9 first parts, 28 later parts), 29 llm steps and 9 checks.
* **No OCR**: a scanned page now says it has no text, but reading it needs OCR, which Neuronium does not ship.
  purchase-orders-pdf's answerer read a faxed order by having python steps cut the image into glyphs and labelling
  them itself: nine steps for the fax's three lines.
* **The check's room in a long run.** Replayed on purchase-orders-pdf's recorded steps (15 steps, over 80,000
  characters of results), the check now sees every step; when it ran it saw the last 7 and none of the files read.
  But in its 48,000 characters each long result keeps about 2,600 (head and tail), the last step's included
  (6,000 when it ran), and the python code of ten steps takes 21,000 of them. A larger room costs tokens on every
  long run; shorter code in the evidence, or a check that reads the files itself, would leave the results more.
* **openpyxl writes formulas without their values**, so the answerers stored the values by hand where a grader
  reads them.
* **Earlier turns reach the loop flattened** into the context ("agent calls: … result: …"), while the current
  turn's calls are native turns.

**Against published results.** Others have run the same tasks. Their setups differ from these pilots' (the limits
below), so this says where these ten tasks sit, not where Neuronium ranks.

τ²-bench publishes every conversation of its leaderboard entries. Its 2026 airline entries were run by τ²'s authors
with GPT-5.2 as the customer, four times on each of the 50 tasks. On this pilot's ten:

| Agent | Leaderboard pass^1, 50 tasks | This pilot's ten tasks: runs passed | Task 23 | Task 32 |
|---|---|---|---|---|
| Qwen3.5-397B | 81.5 | 37 of 40 | 4 of 4 | 3 of 4 |
| GLM-5 | 82.5 | 32 of 40 | 2 of 4 | 0 of 4 |
| GPT-5.2 | 83.0 | 31 of 40 | 0 of 4 | 1 of 4 |
| Claude Opus 4.5 | 84.0 | 30 of 40 | 0 of 4 | 1 of 4 |
| Gemini 3 Pro | 80.5 | 30 of 40 | 0 of 4 | 0 of 4 |
| Claude Sonnet 4.5 | 72.0 | 30 of 40 | 1 of 4 | 0 of 4 |
| Gemini 3 Flash | 82.5; its published conversations score 67.0 | 23 of 40 | 0 of 4 | 1 of 4 |
| Neuronium, this pilot | not submitted | 10 of 10, one run each | 1 of 1 | 1 of 1 |

* The seven entries pass the other eight tasks 68 to 100% of the time, and tasks 23 and 32 one time in four or five.
  At the rate they passed each task, all ten pass in one run about 2% of the time; at Qwen3.5's own rates, 42%.
  Either Neuronium with this answerer does better on those two tasks, or the pilot's setup made them easier (another
  customer, a check after every turn, more time). One run of each cannot tell which; a standard run can.
* Task 32 asks to change flights that basic economy does not let change. The expected way through is to change the
  cabin first, which the policy allows, and the flights after. Of the 22 published runs that failed it, 8 changed
  nothing, 10 handed the customer to a human agent and 4 made a wrong change. The pilot's run made the two
  expected changes.
* Task 23 books three tickets paid with a certificate, two gift cards and a credit card. All 21 published failures
  are in the database: 7 runs booked nothing, 10 booked otherwise, and 4 (all of Gemini 3 Pro's) made the expected
  bookings with the two gift cards in the other order. A booking keeps its payments in the order given and τ²
  compares the database whole: replayed in τ²'s environment, Gemini 3 Pro's bookings match the expected database
  once the cards are put in the expected order, and not before. The pilot's run gave them in the expected order.
* The entries matched what the agent had to tell the customer as substrings, as the pilot did (their records say
  so). Of the ten tasks only 23 has anything to tell, and 27 of its 28 published runs told it.

Business Bench's campaign of 28 September 2026 ran three systems three times on every desk task, scored by its
frozen scorer (conservative-v7). On this pilot's ten:

| System | All 187 tasks | This pilot's ten tasks | Failed |
|---|---|---|---|
| Proto + DeepSeek V4.1 Flash | 502 of 561 (89.5%) | 28 of 30 | mrr-report twice |
| Proto + gpt-6-sol | 495 of 561 (88.2%) | 25 of 30 | overdue-reminders three times, mrr-report twice |
| Codex + gpt-6-sol | 487 of 561 (86.8%) | 25 of 30 | overdue-reminders three times, mrr-report and loan-schedule-check once each |
| Neuronium, this pilot | not run | 9 of 10, one run each | overdue-reminders |

* For these systems the ten sit where the 187 do: 83 to 93% of runs passed.
* On every published run of these ten, the runner's grade and the frozen scorer's agree; the pilot reports the
  runner's.
* overdue-reminders failed differently: each published failure got a customer's facts wrong in a reminder; the
  pilot's run wrote the reminders as `.txt` where the grader reads `.md`.
* Per run of these ten, the published systems sent a median of 167,000 to 418,000 input tokens, about 90% of them
  from the provider's cache, in 79 to 158 seconds. The pilot's Neuronium sent a median of 27,000 (the relay's
  estimate, nothing cached) in 7 model calls; its minutes are mostly the answerer's.

**Limits of these numbers.**

* A coding agent answered as the model, and as τ²'s customer. τ²'s published airline results use an OpenAI model
  as the customer: GPT-5.2 in the 2026 entries, GPT-4.1 in the earlier ones and in τ²'s defaults. τ²'s submission
  rules count a run with another agent harness, another customer or a selection of tasks as custom, not standard.
  The numbers are not comparable with published ones.
* Business Bench's time limit was raised to 3,600 seconds from its default of 1,200, which mrr-report's 22
  minutes and purchase-orders-pdf's 23 would have exceeded; τ²'s engine had 3,600 seconds a turn in place of
  900. The time is mostly the answerer's.
* Business Bench's local runner is not answer-isolated. The answerers were told to stay in the workspace and to
  look for no grader or reference answer, and report that they did.
* What the agent had to tell the customer was matched as substrings: τ²'s offline option, and the rule the
  published airline entries were scored with. τ²'s code now defaults to an LLM judge.
* Tokens are the relay's estimates (four characters a token, of the whole request), not a provider's counts.
* The first five tasks of each benchmark ran before a row recorded its commit; theirs (`fec249f`) was added
  afterwards from the check's prompt that their requests carry, whose wording changed in `eaab853`.
* The answerers were told to read nothing but the relay's output. Several saved long requests to scratch files to
  read them in parts, five τ² answerers under one shared name; each reports that it checked that a copy was its
  own before relying on it, and every conversation matches its own case. The results are kept.
* **Plan-mode steps ran with `strategy: direct`.** Neuronium's default for plan steps, `cot`, asks the model to
  write its reasoning out before an `ANSWER:` line. At such a request the answering agent's provider stopped it
  twice (once in the smoke run, once in the pilot), taking the request for one after its internal reasoning; those
  tasks were run again from the start with `direct`, which sends a step's prompt as it is. Whether a provider's
  API refuses such requests has not been checked; if one does, `direct` avoids them.

### τ²-bench A/B: Neuronium against τ²'s own agent, on the same model

Run on 10 December 2026 on a VM with `benchmarks/vm/tau2_ab.sh` (`smoke`, then `pilot`, one label). Both arms ran
GPT-4.1 mini at temperature 0. The customer was GPT-5.2 at low reasoning effort, as on the leaderboard. The ten
tasks came from τ²'s test split, drawn with seed 1 outside the dev set: 2, 16, 18, 19, 22, 24, 25, 29, 35 and 45.
Each ran once, on τ² `d92229001ad5` and Neuronium `36702c7`, which includes the loop's cache fix. Dollars are from
LiteLLM's price table.

| | Neuronium | τ²'s agent |
|---|---|---|
| Passed | 3 of 10 (16, 19, 25) | 3 of 10 (16, 18, 25) |
| Agent: model calls | 158 | 119 |
| Agent: prompt tokens, share from OpenAI's cache | 739,349, 66% | 597,457, 88% |
| Agent: tool calls | 82 | 88 |
| Agent cost | $0.168 | $0.100 |
| Customer cost | $0.173 | $0.223 |
| Cost in all | $0.341 | $0.323 |
| Agent cost per solved task | $0.056 | $0.033 |

| Task | Neuronium: reward, calls, cost in all | τ²'s agent: reward, calls, cost in all | GPT-4.1 mini, τ²'s 2025 runs re-scored |
|---|---|---|---|
| 2 | 0, 24, $0.053 | 0, 14, $0.035 | 0 of 4 |
| 16 | 1, 17, $0.034 | 1, 9, $0.022 | 4 of 4 |
| 18 | 0, 14, $0.023 | 1, 12, $0.036 | 0 of 4 |
| 19 | 1, 13, $0.024 | 0, 11, $0.024 | 3 of 4 |
| 22 | 0, 10, $0.021 | 0, 11, $0.023 | 0 of 4 |
| 24 | 0, 11, $0.028 | 0, 12, $0.037 | 0 of 4 |
| 25 | 1, 12, $0.025 | 1, 12, $0.035 | 4 of 4 |
| 29 | 0, 9, $0.020 | 0, 8, $0.021 | 0 of 4 |
| 35 | 0, 25, $0.058 | 0, 18, $0.052 | 0 of 4 |
| 45 | 0, 23, $0.054 | 0, 12, $0.038 | 2 of 4 |

* **Here the harness solved no more tasks than τ²'s agent, and its agent calls cost 1.7 times as much.** Both
  arms passed 16 and 25; only Neuronium passed 19, and only τ²'s agent passed 18; neither passed the other six.
  Ten tasks run once cannot separate the arms: a difference of one task either way is chance.
* **Both arms are at GPT-4.1 mini's own level.** τ² ships the conversations of its 2025 GPT-4.1 mini runs, with
  GPT-4.1 as the customer and four runs of each of the 50 tasks. `benchmarks/tau2_regrade.py` scores them again
  with the τ² commit the pilot ran on:
  * 87 of 200 runs pass, 43.5% (50.5% as published);
  * on these ten tasks, 13 of 40, or 32.5%. Each arm passed 3 of 10.

  Task 2's grade is what changed: all four published runs that passed it sent the customer a $50 certificate,
  which the pinned commit's database check fails.
* **The check after each turn cannot stop a wrong action, only a wrong reply.** In task 2 both agents sent a $50
  certificate that the policy does not allow, because the customer neither changed nor cancelled the reservation.
  Neuronium's check runs after the turn, when the tool has already run and the database has changed. It is one
  extra model call a turn; in the earlier τ² pilot, checks were 45 of 167 calls. Of the seven tasks Neuronium
  failed, four ended with a change the task did not want: the certificate (2), cancelling a reservation
  (24 and 35), booking a flight (45). The other three were changes it left undone: two of five downgrades (18),
  none of three changes (22), the cancellation before a new booking (29). τ²'s agent made an unwanted or wrong
  change in all seven of its failures. A check before each such call is now in the engine (`harness.guard`,
  `--guard` here; `neuronium/CHANGELOG.md`); it can stop the first kind, not the second. On its first smoke run
  (task 2, label `ab-gpt-4.1-mini-guard`), it checked one call and let it through: reward 0, as before. Neuronium
  cost $0.0293 for the agent in 32 calls, τ²'s agent $0.0066 in 9 (the conversations differ from run to run; the
  check itself was one of the 32). That run kept the
  check's count, not its reason; the rows keep both now.
* **With GPT-4.1 mini as its own judge, the check does not tell a wrong write from a right one.**
  `tau2_guard_replay` put the recorded writes to the check again, with what it would have read in a Neuronium turn.
  It scored each verdict against the task's expected actions. The writes come from both arms of this pilot plus
  the guard smoke run (40), and from τ²'s published GPT-4.1 mini runs of the same ten tasks, four each (74).

  | Instructions | Writes | Expected writes allowed | Unexpected writes held back | Cost |
  |---|---|---|---|---|
  | the engine's | this pilot's | 12 of 17 | 4 of 16 | $0.13, both rows |
  | `conditions` | this pilot's | 14 of 17 | 5 of 16 | (with the row above) |
  | the engine's | published, ten tasks | 11 of 34 | 12 of 32 | $0.27, both rows |
  | `conditions` | published, ten tasks | 34 of 34 | 6 of 32 | (with the row above) |

  Writes the tool itself refused changed nothing and are counted apart. Both sets together:
  * The engine's instructions held back 55% of the expected writes and 33% of the unexpected ones: worse than
    chance.
  * `conditions` (the rules, then each condition, then whether each condition is shown) held back 6% and 23%.

  The judge repeats the agent's misreadings. It let the task-2 certificate through every time, because the customer
  "explicitly confirmed" and the certificate "is allowed by the policy", or because "all conditions … are met"; the
  rule also requires that the customer change or cancel the reservation. The cancellations in 24 and 35 got "the cancellation conditions are met". Its wrong blocks
  were mostly about confirmation, or held back one of several calls that together did what was asked ("the
  action only updates one reservation", in task 18). The published runs of the other forty tasks were replayed
  too; that output is not in this table. With this judge the check stays off.
* **With GPT-5 mini as the judge, at low reasoning effort, it does.** The agent's calls are the same; only the
  check runs on another model (`JUDGE=gpt-5-mini`, the engine's instructions). A pilot with it is no longer one
  model: GPT-4.1 mini acts, GPT-5 mini checks its writes. The held-out set is τ²'s published runs of the forty test
  tasks outside the pilot's ten, which the check was not designed on.

  | Writes | Expected writes allowed | Unexpected writes held back | Refused by the tool, held back | Cost |
  |---|---|---|---|---|
  | this pilot's (40) | 15 of 17 | 9 of 16 | 3 of 7 | $0.048 |
  | published, ten tasks (74) | 32 of 34 | 13 of 32 | 2 of 8 | $0.100 |
  | published, held out (107) | 32 of 39 | 29 of 51 | 11 of 17 | $0.144 |

  On the first two sets, where GPT-4.1 mini allowed 45% of the expected writes and held back 33% of the others,
  GPT-5 mini allows 92% and holds back 46%. On the held-out set it allows 82% and holds back 57%.
  * Of the seven expected writes it held back there, five are what the policy says at that moment, so the
    task's expected action is the wrong label for them. In task 7 the agent had moved one reservation to economy
    where the task wanted business first, so the policy no longer allowed cancelling it (held back twice); the
    customer gave "a change of plans" as the reason, which the other reservation's insurance does not cover.
    Task 39's gold cancels an economy reservation whose insurance does not cover the reason given. In task 14 the
    agent had not asked for the reason. The other two are its mistakes: business-class cancellations in tasks 39
    and 42, which the policy allows.
  * It still misses rules that need a second fact. It allowed the task-2 certificate in four of the seven
    recorded conversations that sent it; GPT-4.1 mini allowed it in every one. In task 39 it allowed cancelling
    two reservations whose flights had already flown.
  * On Neuronium's own conversations in this pilot it held back all four writes that failed its tasks (2, 24, 35,
    45). It also held back two calls in task 18, which failed anyway.

  Holding back a wrong write does not by itself pass the task: the agent must then do what the task wanted. Only
  a pilot with the check on shows that.
* **With the check on, Neuronium passed 5 of the ten tasks and τ²'s agent 4.** Same tasks, seed and customer as
  the pilot above (`GUARD=1 JUDGE=gpt-5-mini`, label `ab-gpt-4.1-mini-guard-judge-gpt-5-mini`, commit 40eff4b).
  Neuronium's agent ran on GPT-4.1 mini and its check before writes on GPT-5 mini, so this arm is no longer one
  model.

  | Task | Neuronium: reward, calls, cost in all | τ²'s agent: reward, calls, cost in all | The check |
  |---|---|---|---|
  | 2 | 1, 23, $0.050 | 0, 11, $0.028 | held back the certificate |
  | 16 | 1, 16, $0.033 | 1, 10, $0.026 | allowed 1 |
  | 18 | 1, 19, $0.036 | 1, 10, $0.030 | allowed 5 |
  | 19 | 1, 21, $0.037 | 1, 12, $0.030 | allowed 1 |
  | 22 | 0, 13, $0.025 | 0, 17, $0.046 | no write was tried |
  | 24 | 0, 20, $0.045 | 0, 11, $0.031 | held back a cancellation and a booking, allowed the next booking |
  | 25 | 1, 18, $0.032 | 1, 10, $0.032 | held back a payment over a gift card's balance, allowed 2 |
  | 29 | 0, 11, $0.030 | 0, 6, $0.017 | held back a booking: its payment not confirmed |
  | 35 | 0, 37, $0.086 | 0, 15, $0.043 | held back a cancellation, and a booking not yet confirmed |
  | 45 | 0, 25, $0.052 | 0, 12, $0.036 | held back a booking and then a cancellation, then allowed that cancellation |

  | | Neuronium | τ²'s agent |
  |---|---|---|
  | Passed | 5 of 10 | 4 of 10 |
  | Agent: model calls | 203, 20 of them checks | 114 |
  | Agent cost | $0.213: $0.185 GPT-4.1 mini, $0.028 the check | $0.098 |
  | Agent cost per solved task | $0.043 | $0.024 |

  * Only task 2 tells the arms apart, and it is the write the check was built for. Task 18 passed this time
    with all five downgrades, where the earlier pilot made two; the check allowed each, so the difference there
    is the conversation, not the check. τ²'s agent went from 3 to 4 with nothing changed. Ten tasks run once
    cannot separate the arms.
  * Five of the nine holds stopped a call the policy forbade or the tool could not pay: the certificate (2),
    cancellations without a ground (24, 35), a booking where a cancellation was asked (45), and a gift card
    charged over its balance (25; the agent fixed the payment, and the task passed). One misread the payment: in
    24 it took the gift cards' balances ($39 and $203) for the amounts the customer wanted charged. The booking's
    $117 was not the expected $106 either, and the booking the check then allowed did not pass the task.
  * Three held a call back for a missing step: a payment not confirmed (29), a booking not confirmed (35), a user
    id (45). After each, the agent asked the customer for what was missing.
  * Only one of Neuronium's five failures is the check's. The conversations show the others:
    * 45: once the customer gave the user id, the check allowed the cancellation it had held back, which the
      policy forbids there (basic economy, no insurance, booked ten days before). Earlier the agent had
      transferred the customer to a human agent against the customer's explicit wish.
    * 22: the agent found the reservation and answered "however, this reservation is in basic economy class"
      (the rest of the reply was not printed); the customer, told to move on if a change is impossible, ended the
      conversation. The policy allows all three changes asked for
      on basic economy (cabin, passenger, bags); only its flights cannot change.
    * 35: the agent ranked the connecting flights without the cheaper direct one, so the customer's "second
      cheapest" was the wrong pair. It then asked for a date of birth that the customer's profile holds; the
      customer had none at hand, and nothing was booked.
    * 29: after the hold the agent asked the customer to confirm the payment, and the customer did; the
      conversation ends there, with no further call. The cancellation the task needed before the new booking
      was never tried, as in the earlier pilot.
    * 24: the booking that ran did not pass the task's check; the one held before it charged $117, against
      the expected $106.
* **The `conditions` instructions do not do better with GPT-5 mini as the judge, so the engine keeps its own.**
  The same replay with them (`VARIANTS=conditions`) cost $0.85, nearly three times the engine's, for longer
  verdicts. The pilots' set now also holds both arms of the pilot with the check on (74 writes).

  | Writes | Expected writes allowed | Unexpected writes held back | Cost |
  |---|---|---|---|
  | the pilots' (74) | 26 of 35 | 16 of 25 | $0.25 |
  | published, ten tasks (74) | 22 of 34 (engine's: 32) | 22 of 32 (engine's: 13) | $0.25 |
  | published, held out (107) | 29 of 39 (engine's: 32) | 30 of 51 (engine's: 29) | $0.35 |

  On the held-out tasks it held back three more of the expected writes and one more of the others. Asked to list
  each condition, the judge also listed the policy's instructions to the agent itself ("one tool call at a time")
  and held a call back when they were "not shown to hold". It also asked for an explicit statement of facts the
  dates already show ("no flight has been flown"). It still allowed the task-2 certificate in three of the
  recorded conversations, and other tasks' certificates (27, 38).
* **Then two changes to the agent itself, and a pilot on the thirty tasks no fix was read from.** Four of the
  five failures above are the agent's. The loop now tells it to look in what it can read (the context, what
  earlier steps returned, tools that only read) before asking the person for a fact (35). The check of a reply
  now treats a refusal the rules do not support as an issue, so the reply is rewritten (22). Neither names a
  domain. Both were written from these ten tasks' conversations, so only tasks outside them can measure them:
  `HELD_OUT=1` runs the thirty of τ²'s fifty outside the dev set and the pilot's ten.
* **On those thirty tasks Neuronium passed 16 and τ²'s agent 11.** Same customer and seed as above, with the
  check before writes on GPT-5 mini and both changes (`HELD_OUT=1 GUARD=1 JUDGE=gpt-5-mini`, label
  `ab-gpt-4.1-mini-guard-judge-gpt-5-mini-heldout`, commit a4ba171). Neuronium's arm is not one model: its agent
  runs on GPT-4.1 mini, its check before writes on GPT-5 mini. The run measures the check and the two changes
  together; it cannot tell which of them did what.

  | | Neuronium | τ²'s agent |
  |---|---|---|
  | Passed | 16 of 30 (53%; Wilson 36–70%) | 11 of 30 (37%; 22–55%) |
  | Agent: model calls | 523, 44 of them checks before writes (16 held back) | 324 |
  | Agent: prompt tokens, from the cache | 2,648,910, 70% | 1,798,585, 91% |
  | Agent cost | $0.562 | $0.271 |
  | Agent cost per solved task | $0.035 | $0.025 |
  | Cost in all, with the customer | $1.048 | $0.812 |

  The same tasks, paired. The last column is how many of τ²'s four published GPT-4.1 mini runs of each task
  pass, re-scored on the same basis (`tau2_regrade --tasks`); they used GPT-4.1 as the customer, this pilot
  GPT-5.2.

  | Outcome | Tasks | Published runs passed |
  |---|---|---|
  | both passed (6) | 4, 13, 15, 43, 46, 47 | 17 of 24 |
  | only Neuronium (10) | 6, 9, 11, 20, 27, 28, 34, 41, 48, 49 | 22 of 40 |
  | only τ²'s agent (5) | 0, 3, 5, 12, 40 | 18 of 20 |
  | neither (9) | 1, 7, 14, 17, 21, 33, 39, 42, 44 | 2 of 36 |

  * Ten tasks against five is not beyond chance yet: a two-sided sign test gives p = 0.30. A second run with
    another seed would show whether the gap holds.
  * The published runs pass 59 of 120 on these tasks (49%), 14.8 tasks of 30 on average; GPT-4.1's pass 63, Claude
    3.7 Sonnet's 62 and o4-mini's 81, re-scored the same way. They are a rough guide, not a baseline: 14 of these
    30 tasks have changed since those runs (the customer's instructions in 12, the expected actions in 5, what the
    agent must say in 1; 27 of the 50 in all, by the task files the runs ship with), and their customer was
    GPT-4.1. In task 5 the customer is now told not to ask for a transfer, which the published runs passed by
    making. The two arms here, on the same tasks, customer and seed, are the comparison.
  * Neuronium solved two tasks no published run solves (9, 41). The five it lost to τ²'s agent are tasks the
    published runs pass 18 times in 20. Their conversations, read with `tau2_show`, fail in four ways, and in
    none did the check before writes hold back a call it should have let through; where it erred, it let one
    through:
    * **A claim taken as a fact** (3, 5). The customer said "Gold"; the profile says Silver. In 3 the agent did
      not read the profile and gave the bag allowance of Gold. In 5 it read the profile and still repeated "Gold",
      and the check allowed a $200 certificate though the customer changed and cancelled nothing.
    * **A loophole the check let through** (0). The agent offered to upgrade a basic-economy ticket so that it
      could be cancelled, and the check allowed both writes, reasoning that the fare was refundable after the
      upgrade.
    * **A write before its price** (12). The agent upgraded a cabin, then asked for a yes; the customer would
      have paid at most $650, and it cost $1,200.
    * **A refusal the rules do not support** (40). The agent refused a passenger change the policy allows on basic
      economy, then handed the customer over to a person. The check of the reply ran after both turns and passed
      them.
* **The second round answers those four, with nothing named after a domain** (see the CHANGELOG): the check
  judges by a checklist made once from the policy (`--checklist`, after PolicyGuard, arXiv 2606.29225), a check
  that holds a call back says what to do instead, the agent restates every detail and amount and asks for a yes
  before a change (`--confirm-writes`, after SABER, arXiv 2512.07850), the hand-off is checked too (`--handoff`),
  the reply is checked again only after a turn that acted (`--verify-after writes`), and every loop treats what the
  person says about their records as a claim to check, and declines only what a rule or a fact rules out.
  Measured on nothing yet. These thirty airline tasks are no longer unseen for these changes: five of their
  conversations were read to make them. The next measure is retail (`DOMAIN=retail V2=1`), whose 114 tasks
  none of the changes was read from, with several trials per task (`TRIALS`, pass^k); the replay with
  `CHECKLIST=1` measures the checklist alone on the writes already recorded, for cents.
  * The agent cost 2.1 times τ²'s, 1.4 times per solved task. Less of it came from the prompt cache.
* **On retail, the second round lost: 1 task of 18 against 12 for τ²'s agent** (gpt-4.1-mini both, check on
  gpt-5-mini, one trial). Two conversations, read with `tau2_show`, show two ways:
  * **A change never made after the customer's yes** (17). The agent said it had a technical issue and handed the
    customer over; no check before the write was recorded, and the write never reached τ². The likeliest cause is
    a failure inside the check before the write, which reached the agent as a bare `ERROR` and was kept nowhere.
    A check that cannot run now holds the call back with its cause recorded (`guard`, `error`), and the row keeps
    every call that failed (`errors`; `tau2_show` prints them).
  * **The same yes asked twice** (40). The customer said yes with a question beside it; the agent asked again,
    and the customer ended the conversation before the change. One yes to exactly the change is now enough.
  * **The first round's settings lost the same way: 1 of 18** (same tasks, `GUARD=1 JUDGE=gpt-5-mini`, no `V2`).
    In neither run did one check before a write finish: 0 `guard` events in 36 conversations, and in the second
    round the checklist's model was asked 3 to 6 times a conversation and no checklist was ever kept. So the
    check's own model call failed, before any verdict, every time; the airline pilots with the same settings
    finished their checks. The runs kept no cause. The driver now asks each model Neuronium's config names one
    short question before the first conversation (`preflight`), and stops with the provider's words if one does
    not answer; the rows keep every failed call. The two retail runs measure a broken check, not the harness.
  * **The cause: OpenAI withdrew GPT-5 mini.** A third run of the same 18 tasks (label `…-v2-fix`, commit a211d39,
    whose rows keep failed calls) recorded it: every call to `gpt-5-mini` was answered 404, "The model `gpt-5-mini`
    has been deprecated" (`model_not_found`). All 28 checks before a write could not run and held their call back,
    and 1 of 18 passed again. The airline pilots ran before the withdrawal. So the three retail runs measure a
    check whose model was gone, and the airline results with the check on GPT-5 mini cannot be repeated on it. The
    next runs put the check on GPT-5.4 mini (`JUDGE=gpt-5.4-mini`, the model τ² judges retail's assertions with, on
    the same key), at three times GPT-5 mini's list price.
  * **With the check on GPT-5.4 mini: 11 of 18** (label `ab-gpt-4.1-mini-guard-judge-gpt-5.4-mini-v2`, commit
    11797bf, Neuronium's arm only), against 12 of 18 for τ²'s agent on the same tasks (label `…-v2`). These tasks'
    conversations were read to make changes, so this checks the repair; it measures nothing. 32 checks before a
    write, 8 held back; the conversations cost $0.80 (agent $0.47, customer $0.31, τ²'s judge $0.02), the agent
    $0.043 per solved task. Read against each task's expected actions, 5 of the 8 holds were right (a return before
    the customer's yes, a return after the customer asked for a person, a change before authentication, an exchange
    to the same item, a cancellation of a whole order the customer wanted kept in part), one is open (a second
    hand-off in 12, after the check had allowed one; the task expects a hand-off, which changes no record) and 2
    were wrong: the first change of an order after a call τ² had refused, held as "a second change"
    (36), and a change of an order's items after a change of its address, held because the policy says "exchange
    or modify order tools can only be called once per order", which τ²'s tasks read as once for each tool (42).
    Both are fixed in the check's instructions (`prompts.COUNTS`), and the conversation marks a tool's error as a
    call that changed nothing. The other failures are the agent's: no change tried (5), no other item looked for
    after a held exchange (18), the address change the task wanted never made (33), a cheapest variant chosen
    wrong (36), and a return to PayPal (τ² refused it) and then to the card after the customer asked for a person,
    which the check allowed (12). One failed task left the database as expected (12 matched, 11 passed): likely 45,
    whose exchange was the expected one and whose task also asks the agent to say the $9.89 difference.
  * **Tasks 36 and 42 again, with that fix: 0 of 2** (label `…-v2-counts`, commit 386d547). The conversations went
    otherwise, so neither reached the case the fix is for; all 4 holds were right. In 36 the check held back the
    change because it left the total at $1131.04, above the $1131 the customer had: right, as τ²'s data shows. The
    agent had picked a T-shirt at $46.85 where one at $46.66 was available (the expected total is $1130.85). In 42
    the agent never tried the change of items. Both are the agent's faults; the first is a figure chosen by the
    model (plan item 2).
  * **Four failed conversations read whole** (5, 18, 33, 42, label `…-gpt-5.4-mini-v2`). τ²'s customer ends a
    conversation in the same message as its yes (`###STOP###`), so each extra request for a yes is a chance to end
    it before the change. 5: the customer changed its mind at each request for a yes, as its script says, and its
    last "yes" ended the conversation before the return; τ² lists task 5 among its retail task issues. 18: the
    customer chose one of the listed chairs and asked for the exchange, the agent asked for a yes once more, and
    "Yes." ended it. 33: the agent said part of a pending order could be cancelled, which the policy does not allow;
    the customer agreed, the check held the whole cancellation back, and the customer asked for a person instead of
    the change of address its script wanted if partial cancellation was impossible. 42: the check held the change
    of items after the changes of address (fixed above). The loop now checks a promise as it checks a refusal, asks
    for the yes once, and takes the person's exact request after the details as the yes.
  * **With every fix: 15 of 18** (label `…-v2-calc-fix`, commit 0233512, `V2=1 COMPUTE=1`, Neuronium's arm only),
    against 11 of 18 before them and 12 of 18 for τ²'s agent (one run each). These are the tasks the fixes were
    read from, so this checks the repair; it measures nothing. Newly passed: 5, 12, 18, 36, 42. Still failed: 33
    and 45. Lost: 38, which passed before. 31 checks before a write, 9 held back. $0.80 in all (agent $0.46,
    customer $0.32, τ²'s judge $0.02), the agent $0.031 per solved task (was $0.043).
  * **The three failures, read whole, end the same way:** the agent asked for the yes, and the customer's "Yes"
    ended the conversation (`###STOP###`) before the call. τ²'s guidelines for a customer in text tell it to stop
    when its goal is satisfied; the rule "agreeing to an action is not the same as the action being completed" is
    only in its guidelines for voice. Beside that: 33, the agent offered a change of items as a way to remove
    items, which that tool does not do (it swaps an item for another variant); 38, the cancellation the customer
    had asked for if no cheaper total was possible, with a cheapest T-shirt picked wrong again and a sum off by $1
    (neither changed the answer); 45, the customer asked for the price difference and was never told it, and the
    yes was asked for twice, the first time before the payment was settled. The request for a yes now says that
    nothing has changed yet and that the change is made on the yes, and comes only after the person's questions
    are answered; the loop says a tool does only what its description says.
  * **33, 38 and 45 again with that fix, twice each: 3 of 6** (label `…-v2-calc-yes`, commit 18eedab, $0.32), each
    solved once and failed once (pass^2 = 0). 33 passed for the first time. The three failures, read whole: 38 did
    everything the task asks and cancelled with the reason the customer gave, "ordered by mistake", where the task
    expects "no longer needed" and its customer's script names no reason. 33: the agent said again that part of a
    pending order could be cancelled; the check rightly held a change of items with no new items, then allowed the
    cancellation of the whole order, whose arguments name no items, though the customer had agreed to two; the
    agent told the customer the two items were cancelled; the change of address was asked for, and the customer's
    yes ended the conversation. 45: the agent picked the new item itself, the other vacuum already in the order,
    instead of letting the customer choose among the line's options (its script chooses only among several), never
    said the difference, and the check allowed the exchange. Fixed in the check (what a call will do, by its tool's
    description, against what was agreed; the amount part of a confirmation) and the loop (a choice left to the
    person; the result reported as it is). The agent's model again skipped rules it was given (the promise in 33,
    "nothing has changed yet" in two requests for a yes, the amount in 45): the check, on a stronger model and at
    the moment of the call, is where a rule holds.
  * **All 18 again with every fix: 8 of 18** (label `…-v2-calc-fix2`, commit 483654b, $0.80), after 15 of 18 two
    commits earlier. Read from each task's calls and checks (no conversation read): of the 13 holds, 12 were right
    (an exchange to the same item, a change of a delivered order's items, an exchange after a return had changed
    the order's status, a change of address after a change of items had, a cancellation of a whole order where
    part was asked, writes before a yes or before authentication), and one is doubtful (42: a change of an
    order's address held as not the one asked for, allowed later). The failures are the agent's: no change tried
    (5, 49), a refund to a card where the task expects a hand-off (12), an exchange to the same item (18), a return
    made first, which made the exchange asked for impossible (27), an extra return (32), a change of five items
    where three were asked (36), the reason again (38), authentication tried with names the customer did not give
    (39), a change of items made first, which made a change of address impossible (42). **One run of these 18
    tasks cannot tell two versions apart:** with a true pass rate of 65%, 15 or more passes come one run in 13 and
    8 or fewer one in 17; the three runs of this round (11, 15, 8) average 63%, and 33, 38 and 45 run twice each
    passed once each. A version is told from another only with several trials per task (`TRIALS`).
* **Prompt cache: 66% of Neuronium's prompt tokens came from it, against 88% for τ²'s agent.** The smoke run on
  the code before the cache fix had 53%; the same task after the fix, 67%.

Limits: one run per task, with a customer that is not the one in the 2025 runs. The rows and conversations stay on
the VM that ran them (`benchmarks/results/pilot/tau2-airline-ab2-gpt-4.1-mini*`); the numbers above are copied from
the run's output.

## 8. Memory: Pygmalion on LoCoMo, and thirty years in compressed time

Measured on 16 December 2026, same machine. These measure Pygmalion's memory with Neuronium as its search host,
offline; no model answers anything.

### LoCoMo: does the evidence reach the prompt?

`python -m benchmarks.locomo` ([results/locomo-offline.json](results/locomo-offline.json)). LoCoMo
([arXiv 2402.17753](https://arxiv.org/abs/2402.17753); CC BY-NC 4.0, downloaded at run time, not redistributed):
ten conversations, 5,882 turns over 19–32 sessions each. Each conversation is two personas who met; each turn is
an interaction on both sides at its session's date, its words as the quote and, as the record's text, the same
words in the third person by a fixed rule (a stand-in for the record a model would write at intake). The
questions (1,981 scored; 5 had no evidence that names a turn) are asked a day after the last session, from the
first speaker's memory. The measure is the share of a question's evidence turns found; the headline is over
categories 1–4 (1,535 questions), as most papers leave the adversarial fifth out.

| evidence recall, categories 1–4 | @5 | @10 | @25 | @50 |
|---|---|---|---|---|
| the most recent turns | 0.002 | 0.010 [0.006, 0.015] | 0.034 | 0.078 |
| Pygmalion's search, as first measured (words alike × recency × salience) | 0.385 | 0.446 | 0.551 | 0.640 |
| then: rare words weigh more, recency counts half when asked | 0.474 | 0.560 | 0.664 | 0.729 |
| Pygmalion's search: Neuronium's BM25, ported (recency half when asked) | 0.528 [0.505, 0.552] | 0.599 [0.577, 0.623] | 0.695 | 0.750 |
| Neuronium's search of the passages (BM25 among them) | 0.525 [0.500, 0.549] | 0.600 [0.577, 0.625] | 0.696 | 0.753 |
| Pygmalion's search with Neuronium's ranking, as first measured | 0.413 | 0.562 | 0.685 | 0.751 |
| Pygmalion's search with Neuronium's ranking | 0.528 [0.505, 0.552] | 0.599 [0.577, 0.623] | 0.695 | 0.750 |
| *with an embedding model in the host (bge-small-en-v1.5, on the CPU)* | | | | |
| Neuronium's search: BM25 and vectors, fused by rank | 0.558 [0.536, 0.582] | 0.651 [0.629, 0.675] | 0.732 | 0.818 |
| Pygmalion's search with Neuronium's ranking | 0.558 [0.535, 0.582] | 0.650 [0.628, 0.673] | 0.750 | 0.833 |

| evidence in the persona-time prompt, categories 1–4 | 4,000 characters | 8,000 | 16,000 |
|---|---|---|---|
| the pyramid of summaries alone | 0.003 | 0.003 | 0.003 |
| with the question searched by Pygmalion, as first measured | 0.362 | 0.448 | 0.527 |
| then: rare words weigh more, recency counts half when asked | 0.441 | 0.562 | 0.645 |
| with the question searched by Pygmalion (Neuronium's BM25, ported) | 0.495 | 0.599 [0.577, 0.624] | 0.675 [0.654, 0.698] |
| with the question searched through Neuronium too, offline | 0.495 | 0.599 | 0.675 |
| with the question searched through Neuronium too, with the embedding model | 0.505 | 0.650 [0.628, 0.673] | 0.726 [0.705, 0.748] |

The embedding model's run: `python -m benchmarks.embed_server --model BAAI/bge-small-en-v1.5 --port 8089` (fastembed,
on the CPU) and `python -m benchmarks.locomo --config bge.json --label bge-small`
([results/locomo-bge-small.json](results/locomo-bge-small.json); the config is in the
[README](README.md#with-a-local-embedding-model-at-no-cost)). Pygmalion's own search has no embedder there: the
host has it, as at scale.

Per category, recall@10 offline and with the embedding model, Pygmalion's search with Neuronium's ranking:
single-hop 0.690 and 0.726 (841 questions), temporal 0.696 and 0.753 (320), multi-hop 0.310 and 0.402 (282),
open-domain 0.323 and 0.365 (92), adversarial 0.727 and 0.712 (446).

Nothing in the ported search was chosen on these data: its constants are Neuronium's. The weight of recency when a
question is asked (half) was chosen on the first five conversations and the thirty-year bench below. On the other
five alone (`--start 5`, [results/locomo-offline-held-out.json](results/locomo-offline-held-out.json), 775
questions), offline: Pygmalion's search 0.517 at 5 and 0.584 at 10, the same with Neuronium's ranking, and
Neuronium's alone 0.514 and 0.584; the first ranking, recomputed on the same five, gave 0.369 and 0.429 on its own and
0.390 and 0.539 with Neuronium's; the prompt of 8,000 characters shows 0.584.

What it shows:

* **The summaries do not carry the details.** The reference summarizer names a period's peak, its most intense
  moment and its end; the turns that answer LoCoMo's questions are almost never among them (0.3%). A question has to
  be searched for; the pyramid gives the shape of a life, not its facts.
* **Pygmalion's own search counted every word alike.** A word that every record carries — a speaker's name,
  "said" — counted as much as a rare one. Weighed by how rare it is, its own search found 0.560 of the evidence in
  the top 10 (0.446 before); the host's BM25 still found more (0.600). Ported whole — Neuronium's tokenizer, stemmer
  and BM25, with a word's count saturating and a record measured against the average length — it finds what the
  host finds (0.599), and the family's integration tests keep the two equal.
* **Recency in full cost recall when a question is asked.** Taken with the host's ranking, the search fell below
  the host alone at 5 (0.413 against 0.525): a newer, weaker match pushed the evidence out. Ranking by relevance
  alone first fixed that and broke something else: in the thirty-year bench a question about the user's work then
  put an old job first. With recency counting half when a question is asked (`relevance × salience × (½ + ½ ×
  recency)`), both hold. Unasked, recency still counts in full.
* **Fused as equals, the words counted twice.** With the embedding model, Pygmalion's BM25 fused with the host's
  ranking (itself words and vectors) found 0.640 at 10 against the host's 0.646, in a run outside this harness (the
  same model through onnxruntime directly, not through fastembed's copy); taking the host's
  ranking whole and adding only what it did not return gives 0.650 here (0.651 for the host) and more further down
  (0.750 against 0.732 at 25). A host hit's relevance had also depended on how many hits were asked for (1 − i/n);
  it is now the BM25 score at the hit's place, the same for any `k`.
* **Meaning adds what words miss.** The small embedding model in the host lifts the evidence in a prompt of 8,000
  characters from 0.599 to 0.650, most for multi-hop questions (0.310 to 0.402 at 10), whose evidence shares the
  fewest words with the question.
* **Not comparable with published LoCoMo scores**, which are answer accuracy (F1, or a model judge) with a model
  answering from what the memory gave it. This measures only what an answering model would be shown.

### Thirty years in compressed time

`python -m benchmarks.continuity` ([results/continuity-offline.json](results/continuity-offline.json)). One
assistant and one user over thirty simulated years, written with a seeded generator: small talk on about three
days in five (6,528 interactions, each with a detail to look for), eight highlights, four moves and three jobs, and
seven statements of preference over three topics. The store is consolidated up to each probe, and a context of
9,000 characters is built there.

| probe | year 1 | year 10 | year 30 |
|---|---|---|---|
| the assistant's name and character in the context | yes | yes | yes |
| stated preferences: latest shown / stale shown | 3 of 3 / 0 | 3 of 3 / 0 | 3 of 3 / 0 |
| present city and work, without a question | yes | yes | yes |
| present city and work, first when asked | yes | yes | yes |
| highlights in the context without a question | 1 of 1 | 4 of 4 | 8 of 8 |
| highlights found when asked | 1 of 1 | 4 of 4 | 8 of 8 |
| small-talk details older than a year still shown | — | 13 of 1,957 | 10 of 6,315 |
| the last week's details shown | 4 of 5 | 3 of 4 | 4 of 4 |
| context: characters, time to build | 5,137, 5 ms | 8,923, 25 ms | 8,961, 63 ms |
| summaries written up to the probe | 1,212 | 10,516 | 23,193 |

Writing the thirty years took 2.5 s; the file is 31 MB with 34,921 summaries. Each move and new job is written with
the fact it states (`facts_b`), as an assistant's intake would. What it shows: identity, stated preferences and the
present city and work hold at every probe, all eight highlights are in the context after thirty years without a
question, old small talk fades while the last week stays, and the context fills its budget without going over.

What changed on the way. The first version of this bench found that a move or a new job written as an ordinary
record fell out of the context without a question after about a year, and that half of the highlights were not in
it after thirty years; current facts (`## Current facts`) and defining moments (`## Defining moments`, the most
salient records of the life) fixed both. It found that a context spent three quarters of its time re-checking the
wording of records already checked when written (0.45 s at year 30, then 0.18 s without the check), and then most
of the rest parsing the same records again on every read; a `Store` now parses a record once and keeps it
(0.07 s; 0.06 s in the last run, with the search ported from Neuronium). And it found that a context could run a few characters over its budget, its parts' headings uncounted;
the parts now pass on what they leave and the whole keeps to the budget. `python -m benchmarks.continuity
--no-facts` writes every change of state as an ordinary record only: asked, the search still puts the present city
and work first at every probe, but without a question they are in the context only at year 10, not at years 1 and
30. A context still reads every record of its scope (13,000 at year 30), so it costs more as the relationship
grows.

## 9. What the benchmarks found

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
Links by name (section 1) came from it. What the business pilots found is in section 7.

## 10. Not measured yet, and what each needs

| Benchmark | Measures | Needs |
|---|---|---|
| AppWorld, BFCL v3 | tool use end to end, multi-turn function calling | an API model; AppWorld its own environment |
| τ²-bench beyond the pilot | all 50 airline tasks, retail and telecom, numbers comparable with published ones | an API model as the agent; the leaderboard's customer, GPT-5.2 (an OpenAI key); four runs of each task (`--trials 4`); for telecom, a driver that gives the customer its own tools (airline and retail run) |
| Business Bench beyond the pilot | the other 177 desk tasks, at the benchmark's own time limits | an API model, and a container for answer isolation |
| WorkArena, TheAgentCompany, CRMArena-Pro | business workflows | an API model, their environments (a ServiceNow instance, a Docker company) |
| LoCoMo's answers | answer accuracy from Pygmalion's prompt, with Neuronium's search, and from the whole conversation, scored as the authors score it | a model behind an OpenAI-compatible API, a local one included: `python -m benchmarks.locomo_qa` is ready and tested with a made-up model |
| LongMemEval | long-term memory over many sessions: answer accuracy | a model for the answers and one to judge them; not wired yet |
| StreamBench, LifelongAgentBench | improvement over a stream of tasks: the learning loop | an API model and many runs |
| the HippoRAG 2 sets with an extraction model | GraphRAG with a model's entities and relations | an API model for extraction (about 28,000 passages) |
| MuSiQue and HotpotQA with a local embedding model | what links by name add on top of real embeddings | about 80 minutes of CPU per set on this machine, to embed 80,000 nodes |
| `ask` on all 1,000 questions per set, with links by name | whether better retrieval gives better answers | a model: an API model, or a local one behind the OpenAI API |
| a model that judges candidate passages, as SAG2's decision model does | whether reading what a question describes, not only what it names, closes the gap on MuSiQue and HotpotQA | a model, called for each candidate (SAG2: 331 judgments a question on MuSiQue) |
| the walk on questions that name nothing | whether the walk is worth its cost where links do not apply (on NQ it trails BM25) | nothing: offline, chosen on the development fifth |
| AgentDojo, InjecAgent, ASB end to end | attack success against the whole agent | an API model per answerer measured |

With a key, each runs through `--config` (see the README); the relay puts any other answerer behind the same API.
