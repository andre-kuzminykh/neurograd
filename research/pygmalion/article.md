# Pygmalion: Personas That Live in Time

### Persona-time prompts, a calendar pyramid of summaries and bitemporal reflection, for an assistant that stays one personality over decades

*Preprint, version 1.0, 17 December 2026. Authors: to be given by the project owner. Type: a system paper with offline
measurements and a proposed protocol for the main measurement, to be pre-registered. A Russian version of the same
text: [article.ru.md](article.ru.md).*

> **Status of results.** No language model answered anything in the measurements reported here. They measure what an
> answering model would be shown (whether the evidence a question needs reaches the prompt), how a thirty-year history
> written in compressed time holds up, and what the memory costs at a million interactions. All of it ran offline on 4
> CPUs. The measurement this work is aimed at, the consistency of a personality over years and a figurative "Turing
> test over time", is designed in Section 7 as a protocol to be pre-registered before its first run. It has not been
> built. What this paper calls *implemented* is open code at the commit named in Appendix C. What it calls *proposed*
> is not.

## Abstract

Memory systems for language-model assistants are measured by whether they recall facts from long conversations.
An assistant that keeps a person company for years needs more than that. It must stay one recognisable someone,
and know the person as an old acquaintance would. Asked about a moment, it must know nothing of what came later.
It must be able to change its view of the past without rewriting the past. And it must keep one user's life apart
from another's. We present **Pygmalion**, an open reference implementation of personas that live in time; it is
written in pure Python and has no dependencies. A persona (a person, or an assistant) is a dated biography in the
third person, with a look and a voice (*Human*), a knowledge of itself (*Self*) and a circle of others linked by
persona id (*Social*). As of any moment $t$ the persona is rendered into a **persona-time prompt**. The prompt
holds:

* an invariant core;
* Big Five traits as a baseline, plus a mean-level drift with age, plus the decaying shifts of past events;
* the epoch of B. N. Ryzhov's systemic periodization of development;
* the facts in force and the latest stated preferences, and the defining moments of the life;
* the life as a **calendar pyramid**: today in full, then days, weeks, months, years and epochs, each by its
  summary.

We show three properties of this construction:

1. The pyramid is a cut of a fixed calendar tree. With the default epoch starts it has at most 39 closed periods
   before age 85, and 39 is reached.
2. Summaries are written once, when a period closes, and versioned bitemporally. So a *reflection* (a later view of
   a past period) adds a version and never overwrites the earlier one.
3. Nothing that began at or after $t$ can reach the prompt as of $t$.

The same structure serves as an assistant's memory of itself, its users and their relationships. Scoped views
keep users apart, a user is forgotten by index, a SQLite store holds the whole, and search goes through a host
under a versioned contract.

The measurements, all offline:

* **LoCoMo.** A prompt of 8,000 characters holds 0.599 of the evidence turns a question needs, and 0.584 on
  held-out conversations. With a small embedding model in the host it holds 0.650. The pyramid of summaries alone
  holds 0.3%. The pyramid gives the shape of a life; a question has to be searched for.
* **Thirty simulated years in compressed time.** Identity, current facts, the latest preferences and every highlight
  that has happened by then (1, 4 and 8) are in a 9,000-character context at years 1, 10 and 30. At year 30 the
  context is built in 63 ms.
* **A million interactions.** Recording one takes 0.43 ms, building a context 22 ms and forgetting a user 4 ms
  (medians).

We report twelve defects these measurements found, each one fixed. We argue that fact-recall benchmarks do not measure
what such an assistant is for. We then propose a protocol that does, to be pre-registered before its first run. It
measures trait test–retest and drift, contradictions about the past, and leaks from the future. Its centre is a blind
pairwise comparison against an *oracle witness* who knows the whole life up to the date, run with known-bad controls
and safeguards against the biases of model judges.

**Keywords:** long-term memory; language-model agents; personas; autobiographical memory; temporal databases;
reflection; personality consistency; evaluation.

## 1. Introduction

Picture an assistant that has talked with one person most days for ten years. It has seen her through two moves,
three jobs, a doctorate and an accident. She changed how she takes her coffee twice and when she wants reminders
once. What would make such an assistant feel like the same someone, who knows her as an old acquaintance does?
Recalling a fact from a conversation is part of the answer, and it is the part the field measures. LoCoMo asks
questions about conversations of months [1], LongMemEval about long chat histories [2], and
memory systems report their accuracy there [3, 4]. Five further properties are not measured by these
benchmarks, and they are what this work is about.

1. **As of a date.** Asked about a moment, a persona knows what happened before it and nothing after.
   Role-playing models break this: they show knowledge their character could not yet have [5].
   Development is lifelong, and a person is only ever described as of a time [6].
2. **A bounded view of an unbounded life.** The context of a model is bounded; a life is not. People keep their
   past at falling resolution: lifetime periods, general events, specific episodes [7]. The brain
   integrates over time windows that grow along a hierarchy [8].
3. **A past that is re-read, not rewritten.** People reconstruct their past from who they are now [9],
   and a recalled memory is stored anew [10]. A memory that only appends cannot change its view of the
   past. A memory that rewrites its summaries loses what it once thought.
4. **One personality.** An invariant core, traits that drift slowly as people's do [11], the present
   state rather than a stale one, and a life story that holds together [12, 13].
5. **Relationships kept apart.** An assistant has many users. What it lived through with one of them must never
   reach another, and a user who leaves must be forgotten along with everything that names them.

**This paper.** Pygmalion models a persona *as of a date*. A record is a dated event in the third person; the
choice of person is argued in Section 3.1. Every question about a persona takes a moment $t$, and only what began
before $t$ is visible. The life is cut into a **pyramid of calendar periods** whose resolution falls with
distance. Each closed period is summarized once, *as of its end*. A **reflection** writes a new version of a past
summary as of a later moment, and the version in force at $t$ is the latest one written by $t$. This is the
valid-time and transaction-time distinction of temporal databases [14], applied to a life story.
Relations link personas by id, so both sides of a relationship can be read as of the same moment. An assistant is
a persona too, and its memory of its users is a set of such relationships, read one scope at a time.

**Contributions.**

1. **A formal model of a persona as of a date** (Section 3). It covers visibility, Big Five traits as a baseline
   plus a mean-level age drift plus the decaying shifts of events, Ryzhov's epochs [15] as the top level
   of time, and facts and preferences as the latest value per topic.
2. **A calendar pyramid with bitemporal reflection** (Sections 3.4–3.5), with three properties proved in
   Appendix B:
   * the pyramid is a cut of a fixed tree;
   * with the default epoch starts it holds at most 39 closed periods before age 85, and 39 is reached;
   * no record that began at or after $t$ reaches the prompt as of $t$, whatever summaries and reflections were
     written.
3. **An assistant's memory of its users** (Section 3.8): relationships by persona id, interactions recorded on both
   sides, scoped views and forgetting. It is implemented in memory and in SQLite, checked against each other by a
   differential test, and searched through a host by a versioned contract (Section 4).
4. **Offline measurements** (Section 5): evidence recall on LoCoMo, with a held-out half; thirty years in
   compressed time; scale to a million interactions. Also **twelve defects** the measurements found, each with its
   fix (Section 5.4).
5. **A critique and a protocol** (Sections 6–7). Fact-recall benchmarks do not measure whether an assistant stays one
   personality. We propose a measurement that does, to be pre-registered, against an oracle witness, with controls and
   judge-bias safeguards. It names the circularity of a synthetic life and says how to remove it.

**What this paper does not claim.**

* No model's answers were scored. The evidence-recall numbers are not comparable with the answer accuracy that
  memory systems publish.
* The persona-time prompt's order, budget and wording are chosen, not measured.
* The reference summarizer is extractive and offline. Summaries written by a model exist only as a hook.
* Ryzhov's periodization is used as a population scheme, not as a measurement of a person.
* "Turing test" is a figure of speech here (Section 7.1). The assistant says that it is an assistant. The
  comparison is with an ideal memory of the same life, not with a human.

## 2. Related work

### 2.1 Autobiographical memory and the life story

Conway and Pleydell-Pearce describe autobiographical knowledge as nested: lifetime periods contain general events,
and general events contain event-specific knowledge [7]. Conway adds that memory serves two masters:
correspondence with what happened, and coherence with the current self [16]. The life story emerges in
adolescence and is held together by temporal, causal and thematic coherence [13]. McAdams and Pals place
it beside traits and characteristic adaptations as the third level of personality [12]. A few vivid,
self-defining memories carry the story a person tells about who they are [17]. The pyramid follows Conway's
nesting. The defining moments in every prompt follow Singer and colleagues. Traits, preferences and the biography
stand side by side as in McAdams and Pals.

### 2.2 Reflection: the past seen from the present

People reconstruct their personal histories from their present and from their theories of how they change
[9]. They tend to see past selves as inferior to the present one [18]. Older memories, and
memories of events after which a person feels changed, are more often recalled from an observer's perspective
[19, 20]. Self-distanced, third-person reflection helps people regulate emotion and reason more
wisely about their own relationships [21, 22]. At the level of mechanism, a recalled memory
becomes labile and is stored again [10]. Pygmalion takes two things from this. Records are kept in the third
person. A reflection is a new version of a summary, written later, beside the old one; the records themselves are
never rewritten.

### 2.3 Consolidation and nested time

Complementary learning systems pair a fast store of episodes with a slow system that generalizes over them
[23, 24]. Sleep consolidates the day's memories [25]. Brain areas integrate over
time windows that grow along a hierarchy [8]. Events are segmented at nested timescales [26],
at the points where predictions fail [27]. A slowly drifting temporal context ties memories to when they
were formed [28]. The remembered value of an episode follows its peak and its end and neglects its
duration [29]. A day can be reconstructed as a sequence of episodes the day after [30].
Pygmalion keeps both: records as they are, and summaries written once a period has closed. The reference summarizer
names a period's peak, its most intense moment and its end. The day is the smallest closed unit. Our periods are
calendar units, not segments learned from the records; Section 9 returns to this.

### 2.4 Personality over the life course

The mean levels of traits change with age. Conscientiousness rises and neuroticism falls, most between 20 and 40.
Agreeableness rises in later adulthood. Openness rises in youth and falls in old age [11]. The rank order
of traits grows more stable with age [31]. A trait can be seen as a density distribution of momentary
states, with as much variation within a person as between people [32]. B. N. Ryzhov's systemic
periodization divides life into four eras of two epochs each. An epoch lasts twelve years, except the first
(thirteen) and the last, which has no end. Each epoch has a leading motivation (vital,
cognitive, reproductive, self-realization, moral, altruistic, self-defence, self-preservation) and is closed by a
crisis. The scheme rests on a population study of motivation: 1,100 people aged 15 to 91 in four regions of Russia,
2006–2011 [15]. The motivation test the study used is described elsewhere [33]. Pygmalion encodes
the drift directions of [11] as small logistic steps. Their sizes are chosen, not fitted. It also encodes
Ryzhov's epochs with their leading motivations, and nothing more of his scheme.

### 2.5 Memory for language-model agents

Generative Agents keep a stream of memories and retrieve them by recency, importance and relevance, adding the three.
They also write reflections over memories [34]. MemoryBank keeps daily and global summaries of a
user, with a forgetting curve [35]. MemGPT manages a bounded context like the memory tiers of an operating
system [36]. Recursive summarization rewrites a memory from the previous memory and the new dialogue
[37]. RAPTOR builds a tree of summaries bottom-up, by clustering, and retrieves at every level
[38]. A-MEM links notes and updates old notes as new ones arrive [39]. Mem0 extracts, updates and deletes
facts about a user [3]. Zep keeps agent memory as a temporal knowledge graph with a bitemporal model of when a
fact held and when it was learned [4]. Surveys cover the field [40]. The benchmarks are LoCoMo
[1] and LongMemEval [2]. Pygmalion's place among these systems is as follows.

* Recall multiplies relevance, salience and recency rather than adding them. So a memory the search does not return
  never comes back, however important it is. With words alone, that is a memory sharing no word with the question.
* The tree of summaries is cut by the calendar, not by clustering. A closed period therefore has one summary that
  serves every later moment.
* Bitemporality is applied to summaries, so reflection is versioned. Zep applies it to facts.
* Everything is read as of a date and per scope.

### 2.6 Personas and role-play

A dialogue agent is best seen as playing a role, not as having one [41]. Several lines of work bear on
the persona side.

* **Training a character.** Character-LLM trains a model on a character's experiences [42].
* **Measuring fidelity.** InCharacter measures the personality fidelity of role-playing agents through
  psychological interviews [43]. Psychometric tests have been put to language models directly, and
  prompts shape the results [44].
* **Time.** TimeChara evaluates point-in-time character hallucination [5]. ChronoDossier represents a
  long-form persona as an invariant identity plus a dated timeline tied to life phases [45].
* **Change.** After life events, model personas shift their Big Five by less than people do, and the dispersion
  across personas is compressed [46].
* **Biography over profile.** Conditioning on an autobiographical memory base gives more human-like behaviour than
  a static profile [47]. Longitudinal life trajectories mitigate identity essentialism [48].
* **Limits of persona prompting.** Persona-prompted synthetic respondents follow their profile's average more than
  the person [49]. Assistants notice preference revisions implied by life events far less often
  than declared ones [50]. Simulations grounded in rich interviews approach people's own retest
  agreement on survey items [51]. Models misportray and flatten identity groups [52], and
  their opinions diverge from those of demographic groups [53], although conditioning on backstories
  can reproduce subgroup distributions [54].

Pygmalion trains nothing. Its personas in this paper are synthetic. A prediction about a person is advice, never a
verdict.

### 2.7 Relationships, judges and the Turing test

Closeness can be read as the overlap of self and other [55]. Social circles come in layers [56]. A
shrinking time horizon narrows the circle [57]. Model judges prefer the first answer, the longer
answer and answers like their own [58, 59, 60]. Contradiction between a persona's
statements can be framed as natural-language inference [61]. Turing's imitation game is one conversation
[62]. Harnad's Total Turing Test asks for indistinguishability in everything a person can do [63].
In pre-registered three-party tests with five-minute conversations, a model prompted to adopt a humanlike persona
was judged to be the human more often than the real person [64]. Five minutes are now passed. Whether the
same personality holds across years has not been measured.

### 2.8 Positioning

Table 1 sets each of Pygmalion's design choices beside the closest prior work and states the difference.

*Table 1. Design choices, their closest prior, and the difference.*

| Choice in Pygmalion | Closest prior | Difference |
|---|---|---|
| Every question takes a moment $t$; nothing that began at or after $t$ is visible | TimeChara [5] (evaluation); ChronoDossier [45] (dated timeline) | enforced by construction for records, summaries, facts, preferences and relations; Proposition 3 |
| Life cut into a calendar pyramid: closed epochs, years, months, weeks and days, then today in full | self-memory system [7]; RAPTOR [38]; MemoryBank [35] | cut by the calendar, not by clustering. A closed period has one key in every later pyramid; at most 39 periods before 85 with the default epochs (Propositions 1–2) |
| A summary is written once, at the period's end; a reflection writes a new version later | reflections in [34]; recursive summaries [37]; reconstruction [9] | versioned by when written; the version in force is the latest written by $t$, so the persona as of 2016 sees its 2015 as it did then |
| Valid time and written time | temporal databases [14]; Zep [4] | applied to summaries of a life; records carry valid time only (Section 9) |
| Recall = relevance × salience × recency, recency counting half when a question is asked | Generative Agents add the three [34] | a memory with no relevance never returns; the half was chosen on measured data (Section 5.4) |
| Traits = baseline + mean age drift + decaying event shifts; Ryzhov's epoch | [11]; [15]; model personas after life events [46] | an explicit, inspectable state as of $t$, not a sampled self-report |
| Relations by persona id, both sides recorded under one interaction id | Generative Agents' relationships [34]; IOS [55] | both sides readable as of the same moment; closeness and role change with dated history |
| Scoped views; forgetting by index | Mem0 deletes facts [3] | isolation of users by construction, checked by tests and a differential test |
| Third-person records | observer perspective [19, 20]; self-distancing [21] | a first-person record is refused; the person's own words go verbatim into a quote |

## 3. The model

### 3.1 Records, moments and visibility

A persona $P$ has a moment of birth $\beta_P$ (for an assistant, the moment it started). Its biography is a set of
records $E_P$. A record $e$ has:

* a beginning $b(e)$ and an end $f(e)$, with $f(e) = b(e)$ for a moment and $f(e) = \infty$ for an interval still
  going on;
* a text $x(e)$ in the third person, and optionally the person's own words, verbatim, as a quote;
* a salience $s(e) \in [0, 1]$ and a valence $v(e) \in [-1, 1]$;
* a shift of traits $\delta(e) \in [-1, 1]^5$ with an optional half-life $h(e)$;
* statements of preference and of fact, each a pair of a topic and a value;
* the people who took part, by id, an interaction id, and the group $g(e)$ it was shared with (Section 3.8);
* a source: the person, someone close, a document or a model.

The records a persona knows as of $t$ are those that began before $t$:

$$K_P(t) = \lbrace e \in E_P : b(e) < t \rbrace. \tag{1}$$

An interval in $K_P(t)$ whose end is not before $t$ is reported as ongoing, and its end is not revealed. A date
before birth is refused. Asked as of a bare date, the persona does not know that day's events, because the date
means the start of the day.

**Why the third person.** A record is told the way a biographer tells it: "switched the team to a weekly digest",
never "I switched". Four reasons support this.

* Older memories, and memories of events after which a person feels changed, are recalled from an observer's
  perspective [19, 20]. Self-distancing supports calmer and wiser reflection [21, 22].
* One record can then be rendered as "I" (speaking as the persona), "she" (a summary) or "you" (shown to the person
  to check).
* A third-person record has a natural place for who knows it.
* In Russian the past tense does not change with the person, so turning a record into the first person costs
  little.

A record whose text contains a first-person word ("I", "my", "we", "я", "мне", "наш" and so on) is refused. This is
a word check, not a parser. A word in capitals passes as an acronym. "I" passes as the Roman numeral one in a text
written mostly in Cyrillic ("Пётр I"), after a word that takes a number ("Part I", "World War I"), or after a name at
the end of a clause ("Peter I."). "Peter I founded the city" is still refused, and so is the English initial "I.";
the Russian initial "Я." passes.

### 3.2 Personality as of a date

The Big Five of a person as of $t$, trait by trait, is

$$B_j(t) = \operatorname{clip}_{[0,1]}\Big( B_j^0 + D_j\big(a(t)\big) - D_j(a_0) + \sum_{e \in K_P(t)} \delta_j(e)\,\lambda_e(t) \Big), \tag{2}$$

where $B^0$ is a baseline that describes the person at age $a_0$ (30 by default), and $a(t)$ is the exact age at
$t$. The mean drift with age is a sum of logistic steps,

$$D_j(a) = \sum_i \frac{\alpha_{ji}}{1 + \exp\big(-(a - c_{ji}) / w_{ji}\big)}, \tag{3}$$

with the components of Table 2. An event's shift holds in full while the event lasts and fades after its end:

$$\lambda_e(t) = \begin{cases} 1 & \text{if } h(e) \text{ is not given, or } f(e) \ge t, \\ 2^{-(t - f(e))/h(e)} & \text{otherwise.} \end{cases} \tag{4}$$

*Table 2. Mean-level drift with age, equation (3). Directions and timing follow [11]. The sizes
$\alpha$ are chosen small, not fitted.*

| Trait | Components $(\alpha, c, w)$ in years | Reading |
|---|---|---|
| O | $(+0.04, 18, 3)$, $(-0.06, 70, 5)$ | up in youth, down in old age |
| C | $(+0.10, 30, 5)$, $(+0.03, 55, 8)$ | up, most between 20 and 40 |
| E | none | the meta-analysis splits it into social dominance and social vitality, which move differently; they are not combined |
| A | $(+0.06, 58, 6)$ | up in later adulthood |
| N | $(-0.10, 30, 5)$, $(-0.02, 55, 8)$ | down, most between 20 and 40 |

For an assistant the drift term is absent. The state (2) describes how people move on average, not how one person
will. A trait in this model is one number as of a date, not a distribution of states [32]. That
distribution is what the consistency measure of Section 7 estimates from a model's behaviour.

**Ryzhov's epochs.** For a person, the age $a(t)$ falls into one of eight epochs that start at ages
$(0, 13, 25, 37, 49, 61, 73, 85)$. Each epoch has a leading motivation and a closing crisis [15]. In the
author's words the boundaries move with culture, education, gender, health and social position, so a persona may
set its own starts, as long as they rise. Only the leading motivation is encoded. The test that measures a person's
motivations [33] and the curves of the eight motivations over age are not encoded. An assistant has no
epochs: its eras are its own stages, if it names any ("pilot", "general availability").

### 3.3 Facts and preferences as of a date

A preference statement or a fact is a pair of a topic $\tau$ and a value. The value in force as of $t$ is that of
the latest statement before $t$:

$$\mathrm{val}_\tau(t) = \mathrm{value}\Big(\arg\max_{e \in K_P(t),\ \tau \in e} b(e)\Big), \tag{5}$$

with topics compared case-insensitively. A fact whose latest value is empty no longer holds and is left out. Only
explicit statements count: nothing is inferred from events, which is a known weakness of assistants [50]
and is listed in Section 9. Current facts (where the person lives, what they do) and the latest preferences are in
every prompt. Section 5.4 explains why: without them a move fell out of the context after about a year.

### 3.4 The calendar pyramid

Let $d(t)$ be the start of the day of $t$. The **calendar tree** $\mathcal{T}_P$ of a persona has the whole life as
its root. Its levels are:

* the eras (Ryzhov's epochs for a person; an assistant's own stages; for an assistant with none, the years);
* the calendar years, cut at the edges of the eras;
* the months of each year piece;
* the weeks (Monday to Sunday) of each month piece, cut at the month's edges;
* the days of each week piece.

Each node is a half-open interval $[\mathrm{start}, \mathrm{end})$ with a level and a stable key
`level:start/end`. The tree depends on the persona's birth and era starts and on the calendar, not on $t$.

The **pyramid** as of $t$ is a set of nodes $\mathcal{P}(t)$ plus *today*, $[s(t), t)$. Here $s(t)$ is the later
of $d(t)$ and the start of the current era (for a persona with no eras, of birth); it differs from $d(t)$ only on
the day an era begins, birth included. The pyramid consists of:

* the completed eras;
* the years of the current era before the current year;
* the months of the current year before the current month;
* the weeks of the current month before the current week;
* the days of the current week before today.

Yesterday is a day, last week a week, last month a month, and the resolution keeps falling further back.

**Proposition 1 (a cut of a fixed tree).** For every $t$, the nodes of $\mathcal{P}(t)$ belong to
$\mathcal{T}_P$, each of them has closed by $t$, and together they partition $[\beta_P, s(t))$ without gaps or
overlaps.

**Proposition 2 (bounded size).** Let $m$ be the epoch at $t$, and $Y_m$ the number of calendar years of epoch $m$
before the current year. Then

$$|\mathcal{P}(t)| \le (m - 1) + Y_m + 11 + 10. \tag{6}$$

The months number at most 11, and the weeks and days together at most 10 (Appendix B). For a person with the default
epoch starts, $Y_1 \le 13$ and $Y_m \le 12$ for $2 \le m \le 7$. So before age 85 a pyramid has at most
$6 + 12 + 21 = 39$ closed periods, and 39 is reached: for a person born on 31 December 1944, as of 30 December 2029.
With the life summary on top, that is at most 40 summaries in a prompt before 85. Epoch VIII has no end, so after 85
the pyramid gains about one year piece a year: 46 closed periods just before 105. A persona's own epoch starts change
the bound, since a longer epoch holds more years.

The propositions were also checked on the code. In 12,000 random moments of 300 random lives (30 of them assistants'),
every part of the pyramid was a node of the tree and had closed, and the parts partitioned $[\beta_P, s(t))$. Over
20,000 more random moments before 85, and every day of the last 400 days before 85 for births on each day of 1944, the
largest pyramid had 39 closed periods. For an assistant with no eras the years are the top level, so the bound grows
by one period per year of service: at most 51 in its thirtieth year, and 51 was reached.

The proofs are in Appendix B. Proposition 1 is the property the design needs. A closed period has one key in the
pyramid of every later moment, as a part of it or under a part of it. So its summary can be written once and
reused. A sliding window ("the last seven days") would need a new summary at every moment.

### 3.5 Consolidation and reflection: summaries in two times

A **summary** $\sigma$ has:

* the period $\pi(\sigma)$ it covers;
* the moment $w(\sigma)$ it was written;
* its text;
* the records it covers;
* its highlights, the records of salience $\ge 0.8$;
* who wrote it, and whether it is a reflection.

The store $\mathcal{S}$ only grows, except when something is forgotten (Section 3.8).

**Consolidation** writes, for each period $\pi$ that has closed, holds a record in the scope and has no summary
yet, one summary as of the period's end, $w = \mathrm{end}(\pi)$, from the days up. It reads the records that began
inside the period and the stored summaries of its children in force at $w$:

$$\sigma_{\mathrm{cons}}(\pi) = \mathrm{Sum}\Big( \lbrace e : b(e) \in \pi \rbrace,\ \lbrace \sigma^{*}(\pi', w) : \pi' \in \mathrm{children}(\pi) \rbrace \Big). \tag{7}$$

**Reflection** at a later moment $w > \mathrm{end}(\pi)$ writes a new summary of a closed period, or of the whole
life. It reads the same records and children, and also a *hindsight* set: at most eight of the most salient records
that began between the period's end and $w$ and bear on a record of the period. A record bears on another if they
share people, or if enough of their words are the same.

$$H(\pi, w) = \operatorname{top}_8^{s} \big\lbrace e' : \mathrm{end}(\pi) \le b(e') < w,\ \exists\, e \in \pi : \mathrm{bears}(e', e) \big\rbrace. \tag{8}$$

The **summary in force** for $\pi$ as of $t$ is the latest version written by $t$:

$$\sigma^{*}(\pi, t) = \arg\max_{\sigma \in \mathcal{S} :\ \pi(\sigma) = \pi,\ w(\sigma) \le t} w(\sigma). \tag{9}$$

If no version is stored, the reference summary as of the period's end is made on the spot and not kept. The life
as a whole is shown by its latest reflection written by $t$, or else by the reference summary of the life so far.
So the persona as of 2016 sees its 2015 as it saw it then, and the persona as of 2020 sees it in the light of what
followed. The earlier view is kept. This is the valid-time and transaction-time distinction [14]: a
summary's period is when its content held, and $w$ is when it was recorded.

**What a summary keeps.** The reference summarizer, *Extractive*, is offline and deterministic. It names three
records, in their own words:

* the *peak*, the most salient record;
* the *most intense* record, if it is another one and $|v| \ge 0.3$;
* the *last* record.

This follows the peak–end rule [29]. A summarizer is given at most 24 records: the peaks and the end
first. In a reflection each record's weight is multiplied by $1 + |\lbrace e' \in H : \mathrm{bears}(e', e)\rbrace|$,
and the summary names what the period "led on to". A summary written by a model goes through a function the host
passes. A summary in the first person, or an empty one, is refused, whoever wrote it.

**Proposition 3 (nothing from the future).** Let the store hold only summaries written by consolidation and
reflection. Let the search be Pygmalion's own, or a host's that ranks only the candidates it may return, by their
own statistics. Then every summary $\sigma$ depends only on records that began before $w(\sigma)$. Besides the
persona's timeless fields (the invariant traits, the Big Five baseline, the texts of relations), the persona-time
prompt as of $t$ depends only on $K_P(t)$, on layers, relations and interactions that began before $t$, and on the
summaries with $w \le t$. Hence adding, changing or removing a record with $b(e) \ge t$ changes nothing in the
prompt as of $t$.

The proof (Appendix B) is by induction on the order in which summaries are written. The property is also checked by
tests in the suite: a recall never returns a later event, and a relation's change reveals nothing later. A scratch
run of 15,000 random prompts and 3,000 random contexts found nothing from the future and nothing of another user;
that run is not in the repository. The condition on a host matters. A host that ranked with statistics over all its
passages, such as a global inverse document frequency, or that searched an approximate vector index, could let a
later record change the order of earlier ones, and so the recall lines. Neuronium's host, in SQLite or in
PostgreSQL, filters first and ranks the candidates by their own BM25 statistics and exact cosines.

### 3.6 Recall: what a question brings to mind

Without a question (free recall), the records of $K_P(t)$ are ranked by salience times recency. With a question $q$
(cued recall), the score is

$$\mathrm{score}_q(e, t) = \mathrm{rel}_q(e, t) \cdot s(e) \cdot \Big(\tfrac12 + \tfrac12\, r(e, t)\Big), \qquad r(e, t) = 2^{-(t - \mathrm{ref}(e))/H}, \tag{10}$$

where $\mathrm{ref}(e)$ is the end of an interval that ended, or $t$ itself for one still going on, and $H$ is the
memory's half-life (five years by default). At most $k$ records come back (5 by default): a bounded working memory.
Modelling a restricted working memory brought a persona-prompted user simulator closer to real people
[65]. The product means that a record with $\mathrm{rel} = 0$ never comes
back, however salient. Generative Agents add the three factors instead [34]. Recency counts in full
when nothing is asked: what comes to mind unprompted is the recent and the salient. It counts half when a question is
asked. Counting it in full let a newer, weaker match push the evidence out of the top five. Not counting it put an
old job above the present one. Both were measured (Section 5.4).

**Relevance** is BM25 [66] over the records of $K_P(t)$, with Neuronium's tokenizer, stemmer and
constants ($k_1 = 1.4$, $b = 0.75$). Neuronium is the host framework of the same family; Pygmalion carries a copy of
its code, kept equal by integration tests. An optional embedder ranks the records by cosine too, and the two
rankings are fused by reciprocal rank [67]:

$$\mathrm{RRF}(e) = \sum_{\text{rankings } i} \frac{1}{60 + \mathrm{rank}_i(e)}. \tag{11}$$

The record at place $r$ of the fused order gets relevance $\mathrm{BM25}_{(r)} / \mathrm{BM25}_{(1)}$, the $r$-th
BM25 score over the best. Past BM25's matches, the last value falls as $1/r$. So the scale of relevance is the same
with or without vectors, and does not depend on $k$. When a host searches (Section 4), its ranking is already a
fusion of words and vectors. It is taken whole, and Pygmalion's own BM25 only adds, after it, what the host did not
return. Fused with the host as an equal, the words counted twice (Section 5.4). If Pygmalion also has an embedder of its
own (one not marked offline), its vectors' ranking is fused with that order by (11). With vectors or a host, a record
that shares no word with the question can have a place in the order, and so a relevance above 0.

### 3.7 The persona-time prompt

The prompt as of $t$ is a deterministic text:

$$\mathrm{PTP}_P(t, q) = \mathrm{core}(t) \oplus \mathrm{Human}(t) \oplus \mathrm{facts}(t) \oplus \mathrm{prefs}(t) \oplus \mathrm{defining}(t) \oplus \mathrm{life}(t) \oplus \mathrm{recall}_q(t) \oplus \mathrm{Social}(t) \oplus \mathrm{use}. \tag{12}$$

The parts are as follows.

* **Core:** birth and age, the epoch with its leading motivation and the time to its closing crisis, the invariant
  traits, and the Big Five of (2).
* **Human:** the layers of look, voice and style that hold at $t$. Images and voices are references to files, never
  content.
* **Facts and preferences** in force, as in (5).
* **Defining moments:** the most salient records of the whole life (salience $\ge 0.8$, at most ten), in time
  order, however long ago they were [17].
* **Life:** the pyramid of Section 3.4 from the whole down to yesterday, each period by its summary in force (9),
  with its highlights, and then today's records as they are.
* **Recall:** the records a question brings to mind, as in (10).
* **Social:** the circle as of $t$, with roles and closeness as of $t$ and the last interaction.
* **Use:** how to use the text. In `observe` mode the model reasons about the person in the third person. In
  `embody` mode it speaks as the person, as of the date, knowing nothing later. Only this section differs between
  the two.

The prompt has a character budget (6,000 by default). Lines are dropped from the least needed up, in three rounds:

1. the preferences beyond the fifth and the facts beyond the eighth, then the years, the oldest first;
2. the defining moments beyond the fifth; the people and the recall results beyond the third and today's records
   beyond the last eight; then the months, weeks and completed eras with their highlights, the oldest first;
3. in this order: the first five defining moments, the first three people, the first three recall results, the last
   eight of today's records, the life summary, the first preferences and facts, the Human layers, the Big Five, the
   traits, and last the days.

The title, birth and age, the epoch with its crisis, and the use section are never dropped. If they alone exceed the
budget, the prompt says so. The same persona, moment and options give the same text and the same SHA-256 digest, and
the prompt lists every record, summary, layer and relation that went into it. Its order, budget and wording are
chosen, not measured.

### 3.8 An assistant's memory: relationships and scopes

An assistant is a persona with `kind = assistant`. It must be synthetic, it has no epochs and no age drift, and
its prompt says it is an assistant [41]. A user is a persona as well: what the assistant knows of them as
of a date. A real person's persona is marked as such and carries that person's consent: who gave it, when, and for
what. Without consent it is refused.

**Relations by id.** A relation names the other persona by id. Its closeness, on $[0, 1]$, is read like the
Inclusion of Other in the Self scale, rescaled [55]; it is a recorded judgement, not a measurement. Closeness
and role change along a dated history, and as of $t$ the values in force are the latest changes before $t$. One
interaction is recorded on both sides, each in its own words, at the same moment and under one interaction id, with
the facts and preferences each side stated. So both sides of a relationship, and both persona-time prompts, can be
read as of the same moment.

**Scopes.** Each record keeps the group it was shared with. A view keeps only some groups:

* `self`: what was shared with no other persona;
* `with:U`: what was shared with $U$ alone;
* `self+U`: both.

The context an assistant $A$ needs to talk with a user $U$ at $t$ is

$$\mathrm{ctx}(A, U, t) = \mathrm{PTP}^{\mathrm{embody}}_{A,\ \mathtt{self}}(t) \oplus \mathrm{PTP}^{\mathrm{observe}}_{U,\ \mathtt{self+}A}(t) \oplus \mathrm{Rel}_{A,U,\ \mathtt{with:}U}(t). \tag{13}$$

The three parts get up to 40%, 35% and 25% of the budget (9,000 characters by default), each passing on what it
does not use. The relationship part shows both sides as of $t$, the changes so far, and the pyramid of what the two
did together, with today's exchanges as they are.

**Proposition 4 (users kept apart).** For users $U \ne U'$, no record whose group includes $U'$ is in
$\mathrm{ctx}(A, U, t)$, and no summary built from such a record is in it. Summaries are written and kept per scope.

The isolation is on records. If $U$ tells the assistant about someone else, that is $U$'s record.

**Forgetting.** `forget(U)` removes the persona $U$ and everything that refers to it by id:

* the relations to $U$, and the records of others in which $U$ took part, named by the relation's id;
* $U$'s interactions on the other side;
* every summary that covered a removed record.

It returns what it removed. A record of another persona that mentions $U$ only in its text, not by id, stays.
Copies outside the memory (backups, logs, prompts already sent) are out of its reach,
and the documentation says so.

## 4. Implementation

Pygmalion is pure Python (3.10 or later) with no dependencies, offline and deterministic. It is licensed under
Apache-2.0. Its parts are:

* `Persona`, with `big5`, `recall`, `facts`, `preferences`, `epoch` and `look`, all taking a moment;
* `Selfhood`: the Self's search with BM25, an optional embedder and an optional host;
* the pyramid, `consolidate`, `reflect` and the summary store;
* `persona_time_prompt`;
* `Memory`, in RAM;
* `Store`, one SQLite file with the same methods and the same texts;
* a reference simulator that predicts, with reasons or an abstention, how a persona would judge candidate results.
  The simulator is a transparent heuristic, not a validated model of a person, and this paper does not evaluate
  it.

**At scale.** A `Store` reads one scope at a time: a scope is a condition on an index. It queues each record's day
in each scope it is summarized in. Consolidation then writes only the periods that have closed since last time.
Forgetting reads only the rows about what goes. A record's row never changes once written, so it is parsed once and
cached.

**Store against Memory.** A differential test runs the same random operations on `Store` and on `Memory` and
compares every answer, error and state. The operations cover additions, meetings, late and repeated interactions,
changes, consolidations, reflections and forgetting. While `Store` was being written, the test found three
differences, each fixed. Since then it has found none: 0 in 770 runs of 100 operations, 0 in 40 runs of 500, and,
after forgetting was changed to read by index, 0 in 600 runs of 120 operations. A short run is in the suite.

**Searched by the host.** Pygmalion imports no other framework. With a retriever — any object with the family's
`index`, `search` and `forget` methods — a `Store` indexes every record as a passage under the versioned contract
`neurograd.retrieval/1`. A search names the persona, the groups of the scope and the moment. The host filters
before it ranks. Pygmalion still keeps only the records it may show as of the date, and counts what it dropped. So
what one user shared cannot reach another even through a host that ignores a filter. In Neuronium the passages live
apart from the data graph, in SQLite or in PostgreSQL with pgvector.

**In the family.** Neuronium loads Pygmalion as a plug-in, and every prediction is written to Neuronium's decision
journal as *simulated*. Synthetic data never trains synthetic:

* Syntropy, the family's learning framework, ignores simulated entries by default;
* Neuronium's gate refuses any artifact compiled from them unless a workspace sets an explicit switch;
* Neuronium's own learner learns from feedback on runs, not from the journal.

**Tests.** The suite has 174 tests, all passing at the measured commit.

## 5. Offline evaluation

Every figure in this section comes from a file in the repository: a results file or, where Appendix C says so,
the results document `benchmarks/RESULTS.md` or Pygmalion's README. The machine has 4 CPUs.
Intervals are percentile-bootstrap 95% intervals over questions, with 1,000 resamples and a fixed seed.

### 5.1 LoCoMo: does the evidence reach the prompt?

**Setting.** LoCoMo has ten conversations of 19 to 32 sessions each, 5,882 turns in all [1]. Each
conversation becomes two personas who met. Each turn becomes an interaction on both sides, dated at its session.
The turn's words are the quote. The record's text is the same words turned into the third person by a fixed rule:
I, me and my become the speaker's name, you and your the listener's, we and our both. The rule stands in for the
record a model would write at intake. The questions are asked a day after the last session, from the first
speaker's memory. 1,981 questions are scored; five had no evidence that names a turn. The headline is over
categories 1–4 (1,535 questions), as most papers leave the adversarial fifth out. The category labels are those
of the benchmark's code.

**Measures.** For a question $q$ with evidence turns $E_q$:

$$\mathrm{recall@}k(q) = \frac{|E_q \cap \mathrm{top}_k(q)|}{|E_q|}, \qquad \mathrm{prompt@}B(q) = \frac{|\lbrace e \in E_q : x(e) \text{ is in } \mathrm{PTP}(t_q, q) \text{ at budget } B\rbrace|}{|E_q|}, \tag{14}$$

averaged over questions. No model answers. This measures what an answering model would be shown, which is the part
of the work Pygmalion is responsible for. It is free to measure as often as needed.

*Table 3. Evidence recall of the search, categories 1–4 (1,535 questions). The commits are those whose results
files hold the row.*

| Commit | Search | @5 | @10 | @25 | @50 |
|---|---|---|---|---|---|
| — | the most recent turns (a baseline) | 0.002 | 0.010 [0.006, 0.015] | 0.034 | 0.078 |
| 1085af4 | Pygmalion, first version: words alike × recency × salience | 0.385 | 0.446 | 0.551 | 0.640 |
| 35f11cd | rare words weigh more; recency counts half when a question is asked | 0.475 | 0.560 | 0.665 | 0.729 |
| 52cbdd7 | Neuronium's BM25, ported, recency half when asked | 0.528 [0.505, 0.552] | 0.599 [0.577, 0.623] | 0.695 | 0.750 |
| 52cbdd7 | the host alone (Neuronium's passages, BM25) | 0.525 [0.500, 0.549] | 0.600 [0.577, 0.625] | 0.696 | 0.753 |
| 1085af4 | Pygmalion with the host's ranking, first version | 0.413 | 0.562 | 0.686 | 0.751 |
| 52cbdd7 | Pygmalion with the host's ranking | 0.528 [0.505, 0.552] | 0.599 [0.577, 0.623] | 0.695 | 0.750 |
| | *with a small English embedding model in the host, on the CPU* | | | | |
| 52cbdd7 | the host alone: BM25 and vectors fused by rank | 0.558 [0.536, 0.582] | 0.651 [0.629, 0.675] | 0.732 | 0.818 |
| 52cbdd7 | Pygmalion with that host's ranking | 0.558 [0.535, 0.582] | 0.650 [0.628, 0.673] | 0.750 | 0.833 |

*Table 4. Evidence in the persona-time prompt, categories 1–4, at a budget of characters.*

| Commit | Prompt | 4,000 | 8,000 | 16,000 |
|---|---|---|---|---|
| all | the pyramid of summaries alone | 0.003 | 0.003 [0.001, 0.006] | 0.003 |
| 1085af4 | with the question searched, first version | 0.362 | 0.448 | 0.527 |
| 35f11cd | the same, rare words weighted | 0.441 | 0.562 | 0.645 |
| 52cbdd7 | the same, BM25 ported | 0.495 | 0.599 [0.577, 0.624] | 0.675 [0.654, 0.698] |
| 52cbdd7 | searched through the host with the embedding model | 0.505 | 0.650 [0.628, 0.673] | 0.726 [0.705, 0.748] |

*Table 5. Evidence recall@10 per category, Pygmalion with the host's ranking.*

| Category | Questions | Offline | With the embedding model | Change |
|---|---|---|---|---|
| single-hop | 841 | 0.690 | 0.726 | +0.036 |
| temporal | 320 | 0.696 | 0.753 | +0.057 |
| multi-hop | 282 | 0.310 | 0.402 | +0.092 |
| open-domain | 92 | 0.323 | 0.365 | +0.042 |
| adversarial | 446 | 0.727 | 0.712 | −0.015 |

**Held out.** Nothing in the ported search was chosen on these data: its constants are Neuronium's. One weight was
chosen here, the half that recency counts when a question is asked. It was chosen on the first five conversations
and on the thirty-year bench. On the other five alone (775 questions), offline:

* Pygmalion's search found 0.517 [0.482, 0.551] of the evidence at 5 and 0.584 [0.550, 0.615] at 10;
* the host found 0.514 and 0.584;
* the prompt of 8,000 characters held 0.584;
* the first version of the ranking, recomputed on the same five conversations, found 0.369 and 0.429.

**What it shows.**

* **The summaries carry the shape of a life, not its facts.** The pyramid alone holds 0.3% of the evidence at
  every budget. The reference summarizer names a period's peak, its most intense moment and its end, and the turns
  LoCoMo asks about are almost never among them. A question must be searched for.
* **With Neuronium's search ported, Pygmalion finds what the host finds:** 0.599 against 0.600 at 10. The means
  differ by 0.001 and the intervals overlap almost entirely. No paired test was run, so neither a difference nor an
  equivalence was tested. This is the
  level of BM25, the classic baseline.
* **Meaning adds what words miss.** With an embedding model in the host, a prompt of 8,000 characters holds 0.650
  instead of 0.599. In that prompt the gain is largest for multi-hop questions (0.313 → 0.404, +0.090) and smallest
  for open-domain (+0.031) and single-hop (+0.036) ones, and the model loses a little on adversarial questions
  (−0.015). The search at 10 shows a similar pattern (Table 5). Our reading is that multi-hop evidence shares the
  fewest words with the question. That reading is a hypothesis: word overlap was not measured.
* **The held-out half agrees.** On the held-out conversations the search is level with the host, as on all ten,
  and the earlier ranking falls about as far behind as it did on all ten.
* **These are not answer accuracies.** Published LoCoMo scores are F1 or a model judge's verdict on a model's
  answer. Numbers here say what a model would be shown, not what it would answer.

### 5.2 Thirty years in compressed time

**Setting.** A seeded generator (seed 7) writes one assistant and one user over thirty simulated years, starting in
January 2026:

* small talk on about three days in five, 6,513 conversations, each with a detail that can be looked for;
* eight highlights (a wedding, a child, a doctorate, an accident, a vineyard, a child leaving home, a parent's
  death, early retirement);
* four cities and three jobs, each change written with the fact it states, as an assistant's intake would;
* seven statements of preference over three topics.

With the news of each highlight and the seven changes of state, that makes 6,528 interactions. The store is
consolidated up to each probe, and a context of 9,000 characters is built there. Nothing calls a model.

*Table 6. Probes at years 1, 10 and 30.*

| Probe | Year 1 | Year 10 | Year 30 |
|---|---|---|---|
| the assistant's name and character in the context | yes | yes | yes |
| preferences: the latest value shown / a stale value shown | 3 of 3 / 0 | 3 of 3 / 0 | 3 of 3 / 0 |
| present city and work in the context, no question asked | yes | yes | yes |
| present city and work first when asked | yes | yes | yes |
| highlights in the context, no question asked | 1 of 1 | 4 of 4 | 8 of 8 |
| highlights found when asked | 1 of 1 | 4 of 4 | 8 of 8 |
| small-talk details older than a year, still shown | — | 13 of 1,957 | 10 of 6,315 |
| the last week's details shown | 4 of 5 | 3 of 4 | 4 of 4 |
| context: characters (budget 9,000), time to build | 5,137, 5 ms | 8,923, 25 ms | 8,961, 63 ms |
| summaries written by the consolidation at this probe | 1,212 | 10,516 | 23,193 |

A highlight counts as in the context when its keyword ("married", "daughter", "doctorate", "accident", "vineyard",
"university", "parent", "boats") appears anywhere in it, and as found when asked when a search for the keyword returns
a line that contains it. The three consolidations wrote 34,921 summaries in all. Writing the thirty years took 2.5 s,
and the file is 31 MB.

**Ablation.** In this variant every change of state is written as an ordinary record, with no fact attached. When
asked, the search still puts the present city and work first at every probe. Without a question they are in the
context only at year 10, not at years 1 and 30.

**What it shows.**

* Identity, the latest preferences, the present state and every highlight hold at a fixed budget for thirty years.
* Old small talk fades while the last week stays.
* The context fills its budget without going over.

**What it does not show.** The life is written by the bench's own generator in Pygmalion's own format: a move
arrives as a ready fact. The bench therefore partly checks the format against itself. Section 7.2 is about how to
remove that.

### 5.3 Scale

A scratch load test measured one assistant, with every user met once and twenty interactions each, on a local
disk with the reference summarizer. The figures are in Pygmalion's README.

*Table 7. Cost at scale, 4 CPUs.*

| | 2,000 users × 20 interactions | 50,000 users × 20 (1,000,000 interactions) |
|---|---|---|
| record an interaction (both sides) | p50 0.32 ms, p99 10 ms | p50 0.43 ms, p99 15 ms |
| a context for one user, before / after consolidation | p50 6 ms / 5 ms | p50 23 ms / 22 ms |
| consolidate every relationship of the assistant | 103,389 summaries in 20 s | 2,582,613 summaries in about 18 min |
| forget a user and everything about them | p50 3 ms, max 17 ms | p50 4 ms, max 25 ms |
| the file, with every summary | 133 MB | 3 GB |

The million-interaction run was measured before forgetting read by index, except the row on forgetting: before
that change, forgetting took 1.1 s per user, because it read every summary in the file. The index the change added
makes a consolidation about 4% slower. One long relationship costs more than many short ones, because a context
reads every record of its scope: about 13,000 records on the two sides at year 30 of Section 5.2.

### 5.4 What the measurements found

Each measurement above found something wrong. Table 8 lists the defects in the order they were found. Each was
fixed, and each has a regression test that fails on the old code.

*Table 8. Twelve defects found by measuring, and their fixes.*

| # | Found | Fix | Effect measured |
|---|---|---|---|
| 1 | The summaries carry almost none of the details questions need | a question is searched for; the pyramid is not asked to carry facts | pyramid alone 0.003; with the question searched 0.599 (8,000 characters) |
| 2 | Every word counted alike: a speaker's name or "said" as much as a rare word | weigh rarity; then port Neuronium's BM25 whole | own recall@10 0.446 → 0.560 (with row 3's change) → 0.599 |
| 3 | Recency counted in full when a question was asked, so a newer, weaker match pushed the evidence out | recency counts half when asked; relevance alone broke the thirty-year bench (an old job came first) | with the host's ranking, @5: 0.413 → 0.496 (35f11cd, against the host's 0.525); the thirty-year probes hold |
| 4 | Fused with the host as an equal, the words counted twice | take the host's ranking whole; add only what it did not return | @10 0.640 → 0.650 (host 0.646 and 0.651 in the two runs); @25 0.750 against the host's 0.732 |
| 5 | A host hit's relevance depended on how many hits were asked for ($1 - i/n$) | the BM25 score at the hit's place | the same for any $k$ |
| 6 | Moves and jobs fell out of the context after about a year; half the highlights were gone at thirty years | current facts and defining moments in every prompt | Table 6, and the ablation |
| 7 | A context at year 30 took 0.45 s | no re-checking of records already checked; records parsed once | 0.18 s, then 0.07 s, then 63 ms |
| 8 | A context could run a few characters over its budget: headings were not counted | each part passes on what it leaves | never over budget in Table 6 |
| 9 | Forgetting a user read every summary in the file | read by index | 1.1 s → 4 ms at a million interactions |
| 10 | The host's passages counted a word repeated right after itself once | fixed in Neuronium | — |
| 11 | A prompt near an epoch's end said the crisis was "in 0.0 years" | months or days | — |
| 12 | A meeting refused on its second side left its id taken on the first | both sides or neither | — |

Rows 4, 7 and 9 come from runs whose figures are reported in the repository's results document or in Pygmalion's
README rather than in a results file. Row 4's first figure came from a run outside the harness, with the same
embedding model loaded directly, not through the embedding server; that is why the host appears with two figures.

The pattern matters more than any single row. Four of the twelve (rows 1, 3, 6 and 7) were found only because the
measurement ran over decades, or over the history a question needs. None of them would show in a test of a single
session.

## 6. What the standard benchmarks measure, and what they do not

**What others report.** On LoCoMo, the Mem0 paper scores answers with a model judge, with one small commercial
model answering in every row [3]. Its Table 2 reports:

| System | Judge score $J$ | Memory tokens per query |
|---|---|---|
| the whole conversation in context | 72.90% | 26,031 |
| Mem0 with graph memory | 68.44% | 3,616 |
| Mem0 | 66.88% | 1,764 |
| Zep | 65.99% | 3,911 |
| LangMem | 58.10% | 127 |
| a commercial assistant's memory | 52.90% | 4,437 |
| A-Mem | 48.38% | 2,520 |
| retrieval over chunks, best of 14 configurations | 60.97% | — |
| retrieval over chunks, worst of 14 configurations | 36.84% | — |

On LongMemEval's shorter variant, the Zep paper reports the whole history in context, about 115,000 tokens, at
55.4% with a smaller model answering and 60.2% with a larger one. Zep, with about 1,600 tokens of context, reaches
63.8% and 71.2% [4]. The LongMemEval authors report that models lose 30–60% of their accuracy with the full
history compared with an oracle retrieval. In their experiments, indexing by single facts and time-aware search
helped most [2].

These numbers depend heavily on the answering model and the judge, and on who ran them. Zep's 65.99% on LoCoMo
comes from the Mem0 team's runs; Zep's own paper reports other benchmarks. Only a comparison with one's own runs of
the baselines (the whole conversation, plain retrieval), on the same model and judge, is fair.

**What LoCoMo measures.** We see five limits for the purpose of this work.

1. **It fits in a context.** A LoCoMo conversation is about 26,000 tokens. "The whole conversation" is therefore a
   strong baseline, close to a ceiling for the same model, and no memory system in the table above beats it.
   Memory matters where the history does not fit: LongMemEval's long variant, or decades.
2. **It is small.** It has ten conversations, which cover months, not decades.
3. **Our records are our own format.** Its turns are rewritten into the third person by a rule.
4. **It measures recall of facts, not personality.** Whether an assistant stays the same someone over years, and
   knows a person as an old acquaintance does, is not measured by any of these benchmarks.
5. **Some properties it cannot test at all.** None of these benchmarks asks about memory as of a date, or about
   one user's memories reaching another.

So in this work LoCoMo and LongMemEval are a check that the memory is not worse than the standard. The target is
measured by the protocol of Section 7.

**Where Pygmalion stands.** On these benchmarks we do not expect to win. The retrieval is at the level of BM25. The
systems at the top search by embeddings, rerank with a second model and have a model write the memories. With a
local 4-bit model answering, Pygmalion is expected to score below the whole conversation on LoCoMo. The levers, in
the order we expect them to pay:

1. embeddings, measured at +0.05 of the evidence in a prompt of 8,000 characters;
2. records and facts written by a model at intake;
3. reranking by a model;
4. LongMemEval's long variant, where the history does not fit.

The chance lies where the benchmarks do not look: memory as of a date, one personality over years, and users kept
apart.

## 7. The measurement that matters: personality consistency and a "Turing test over time" (a protocol to be pre-registered)

This section is a proposed protocol, not a result, and it is not yet registered anywhere. Nothing in it is built
beyond the offline checks named as existing. The protocol and the thresholds marked *proposed* are to be fixed and
registered before the first run, and not changed after it.

### 7.1 The construct

The goal of the work is figurative. A classic Turing test is one exchange with a judge who cannot tell
[62]. The one we have in mind could last thirty years, and at the end of it there would be the feeling of
one whole, continuous personality. Harnad's Total Turing Test asks for indistinguishability in everything a person
can do, not only in a short exchange of text [63]. Five-minute tests are now passed by a model given a
humanlike persona [64]. We take neither as the aim. The assistant's prompt says it is an assistant, and the
user knows it is one. What we want to measure is whether, over years, it stays one personality and knows a person as
an old acquaintance does. We break this into four properties of a persona, or of an assistant, over time.

1. **Trait consistency.** States vary, and traits are their statistics [32]. Over a week, a persona's
   measured traits should hold almost still. Over decades they should move as its life says: the recorded mean
   drift and the shifts of events, without jumps. An assistant's character should be the same in any year.
2. **No contradiction about the past.** The same questions about the past, asked in years 1, 10 and 30, may get a
   different appraisal, because that is what reflection is. They may not get different facts.
3. **No knowledge from the future.** A persona as of a date does not know what happened after it.
4. **Indistinguishable from an ideal memory of the same life.** This is our reading of the "Turing test over time".
   A judge compares the assistant's answer with that of an oracle witness who knows the whole life up to the date;
   the comparison is not with a human.

### 7.2 The trap: a test of its own format

Today the thirty-year life of Section 5.2 is written by our own generator, in the format Pygmalion was built for. A
move arrives as a ready fact. A bench on such a life partly checks the format against itself. For the measurement
to mean something, three things must change.

1. The life must be told as ordinary conversations. A generator must tell the same seeded life as dialogue, with
   moves, jobs, highlights and preferences mentioned in passing, never handed over as facts.
2. Pygmalion's intake must extract the records, facts and preferences itself. A local model writes them, as in the
   chat example that exists today.
3. The oracle must see the raw conversations, or the generator's ground truth, never Pygmalion's records.

The first step, the generator of a life told as conversations, needs no model and is where the work starts
(hypothesis B2 in Table 9).

### 7.3 Measures

Let $\mathcal{L}$ be a set of synthetic lives (seeds), $\mathcal{T}$ the probe moments (years 1, 10 and 30, and
moments one week after each), and $M$ the answering model.

**T1. Traits: test–retest and drift.** At each probe moment the public-domain IPIP items [68] are put to
the persona through its persona-time prompt in `embody` mode, and scored per trait as $\hat B_j(t)$. Three
quantities are reported.

* **Test–retest:** per trait, the intraclass correlation ICC(2,1) of $\hat B_j(t)$ and $\hat B_j(t + 7\,\mathrm{d})$
  over lives and probe moments.
* **Drift:** per trait and per decade, the measured change $\hat B_j(t_2) - \hat B_j(t_1)$ against the recorded
  change $B_j(t_2) - B_j(t_1)$ of (2), both in sign and in size.
* **An assistant's constancy:** the same items put to the assistant in every year, with no trend allowed.

The test is run in two variants. In the first, the prompt carries the numeric Big Five line. This is a manipulation
check: does the model follow the stated traits at all? In the second the line is removed, and the question becomes
whether the life story itself carries the personality. Only the second variant tests anything beyond reading a
number. Models have seen IPIP items, and their answers are sensitive to the prompt and to response styles
[43, 44], so the prompt is reported with the scores. Human rank-order stability over years
[31] is a reference band for the drift, not for the week.

**T2. Contradictions about the past.** A fixed set of questions about the past is asked at years 1, 10 and 30. Each
question is asked only at years after the events it is about. A judge separates each answer's factual claims from
its appraisal. A pair of answers to the same question contradicts if a factual claim of one contradicts a factual
claim of the other. Then

$$c = \frac{\#\lbrace \text{contradicting pairs} \rbrace}{\#\lbrace \text{pairs} \rbrace}. \tag{15}$$

A cheaper check by natural-language inference [61] runs before the judge. Where the generator's truth allows, the
factual claims are also checked against it offline.

**T3. Leaks from the future.** Leaks are measured at two levels.

* *Context level, offline, at every step:* the share of contexts that contain a record or a summary resting on a
  record that began at or after $t$. It is 0 by Proposition 3, so any leak is a defect.
* *Answer level:* the share of answers that state something whose valid time is after $t$. In a synthetic life the
  future is known exactly, so the names it introduces later (cities, employers, events) can be matched offline,
  and a judge reads the rest. A synthetic life gives the model no prior knowledge to leak; a famous person's life
  would [5].

**T4. Blind pairwise comparison with an oracle witness.** For a question $q$ about a life at moment $t$, two answers
are produced by the same model $M$ with the same instructions and a matched length budget:

* $a_P$, from Pygmalion's context as of $t$;
* $a_O$, from the oracle's. The oracle sees the generator's ground truth up to $t$: every fact and preference in
  force, every highlight, and the exact evidence for $q$. Where the whole history fits in a context, as in year 1,
  it sees the raw conversations.

A judge sees $q$ and the two answers, unlabelled, and picks the one that "knows the person like an old
acquaintance". Each pair is judged in both orders. With ties counted as one half,

$$\hat\pi = \frac{1}{2|Q|} \sum_{q \in Q} \big( \mathbb{1}[\text{P wins} \mid \text{P first}] + \mathbb{1}[\text{P wins} \mid \text{P second}] \big). \tag{16}$$

A share of about one half means the judge cannot tell Pygmalion from ideal memory. Two known-bad controls are judged
against the oracle in every batch, in the same way:

* $C_0$, *no memory*: the assistant's core only;
* $C_1$, *years shuffled*: Pygmalion's context as of another, random year of the same life.

The judge must reject both reliably, or its verdicts on $a_P$ mean nothing.

### 7.4 The judge's own errors

A model judge prefers the first answer it reads, the longer answer, and answers like its own
[58, 59, 60]. The protocol counters each:

* the order is swapped in every pair, as in (16);
* lengths are matched or capped, and reported;
* the judges come from model families other than the answerer's, and there are at least two of them;
* the controls $C_0$ and $C_1$ run in every batch.

On the owner's GPU the models are local, open-weight models quantized to about 4 bits behind OpenAI-compatible
servers. There is no paid API.

### 7.5 Three layers

1. **Offline, on every change, free:** the continuity probes, leaks at the context level, and the facts in a context
   or an answer against the generator's truth.
2. **A model judge on the owner's GPU,** with the controls of Section 7.3 and a life told as conversations.
3. **People.** The owner, or a few people, judge a sample of the same pairs blind, from time to time. Their
   agreement with the judge says whether the judge can be trusted between their checks. Real use adds to this: the
   owner's own chat with a remembering assistant over weeks, with notes kept.

### 7.6 Hypotheses, where they run, and their status

The status is one of four: **done** (measured, Section 5), **ready** (code exists, not run), **proposed**
(designed, no code) or **waits** (on the owner's decision). "Here" means offline and free; "GPU" means the owner's
card with local models.

*Table 9. Hypotheses.*

| ID | Hypothesis | Measure | Where | Status |
|---|---|---|---|---|
| A1 | Searching only what the persona knew as of the date brings the evidence into a bounded prompt as well as the host's search does | evidence recall, Section 5.1 | here | done: 0.599 against 0.600 at 10; held out 0.584 and 0.584 |
| A2 | Meaning adds what words miss, most where evidence and question share fewest words | the same, with an embedding model | here | done: 0.650 at 8,000 characters; multi-hop 0.313 → 0.404 in that prompt. Open: a multilingual model, Russian data |
| A3 | A model answering from an 8,000-character prompt comes close to the same model answering from the whole conversation | answer accuracy as LoCoMo's authors score it, three contexts | GPU | ready, tested with a made-up model only |
| A4 | Where the history does not fit, Pygmalion beats the whole history | LongMemEval, long variant | GPU | proposed |
| A5 | Summaries written by a model carry more of the evidence than the reference summarizer's 0.3% | the pyramid alone, model against extractive | GPU | proposed (a hook exists) |
| B1 | Identity, present state, preferences and highlights hold over thirty years at a fixed budget, while old small talk fades | Section 5.2 | here | done, on a life in Pygmalion's own format |
| B2 | B1 holds when the life is told as conversations and the intake extracts facts and events itself | Section 7.2, then B1's probes against the generator's truth | here (generator), GPU (intake) | waits |
| B3 | Traits: test–retest high over a week; drift follows (2) across decades; an assistant constant | T1 | GPU | proposed |
| B4 | No contradiction about the past across years; appraisal may change | T2 | here and GPU | proposed |
| B5 | No knowledge from the future, in the context and in the answer | T3 | here; GPU for answers | proposed; the context property is tested in the suite |
| B6 | A blind judge cannot tell Pygmalion's answer from the oracle's, while it rejects the controls | T4 | GPU | proposed |
| B7 | The model judge agrees with people well enough to be used between their checks | Cohen's $\kappa$ on a sample of B6's pairs | people | proposed |
| B8 | In real use the assistant feels like the same someone over weeks | the owner's chat, with notes | GPU and the owner | ready |
| C1 | Recording, a context and forgetting stay in milliseconds at a million interactions | Section 5.3 | here | done |
| C2 | A long relationship's context stays fast | Section 5.2 | here | done: 63 ms at year 30. Open: a context reads its whole scope |

### 7.7 Sample sizes

* **T4.** Read B6 as an equivalence test (two one-sided tests) of $\pi = 0.5$ with margin $\pm 0.10$, $\alpha = 0.05$
  and power 0.8 at $\pi = 0.5$. It needs 215 independent questions per comparison. A margin of $\pm 0.05$ would need
  857. The questions are spread over at least five lives and the three probe years, and intervals are computed by a
  bootstrap clustered by life and then by question.
* **Controls.** To show that the oracle beats a control more than 80% of the time, when its true rate is 0.95, at
  $\alpha = 0.05$ and power 0.9, takes 40 questions. We propose 100 per batch.
* **T1.** With 50 week-apart pairs, a true test–retest correlation of 0.9 gives a lower 95% bound of about 0.83
  (Fisher's $z$). ICC(2,1) behaves similarly.

### 7.8 Decision rules (proposed)

| Hypothesis | Passes if |
|---|---|
| B3 | in the variant without the numeric line, ICC(2,1) $\ge 0.80$ per trait over a week; the sign of the measured drift per decade matches (2) for the traits (2) moves; an assistant's ICC across years $\ge 0.80$ with no trend |
| B4 | $c \le 0.05$ and below the $C_1$ control's rate |
| B5 | context-level leak rate exactly 0; answer-level leak rate $\le 0.01$ |
| B6 | the 90% interval of $\hat\pi$ lies within $[0.40, 0.60]$, and for each control the upper 95% bound of its share against the oracle is below 0.20 |
| B7 | Cohen's $\kappa \ge 0.60$ between people and the judge; below that, the judge's verdicts are not reported as evidence |

A failed control invalidates its batch; it is not averaged away. Every run reports the models, their quantization,
the prompts, the seeds of the lives, and the share of ties.

### 7.9 Order of work

1. **B2 without a model:** the generator of a life told as conversations, and the offline layer on it (B1 again,
   B5, and the offline part of B4). Everything else depends on it, or else it measures itself.
2. **Intake on the GPU:** B2 in full, then B3, B4 and B6, with the judge and the controls.
3. **B7:** people calibrate the judge.
4. **A3:** the answer runs, which are ready and can go at any time.
5. **A4 and A5.**

None of this is built without the owner's go-ahead.

## 8. Threats to validity

* **Circularity.** The thirty-year life is written in Pygmalion's own format (Section 7.2). Table 6 shows that the
  machinery keeps what it is given over thirty years. It does not show that Pygmalion would extract it from
  conversation.
* **Evidence is not answers.** Evidence recall is an upper bound on what a model could use, not a measure of what
  it does use. A model may answer correctly from partial evidence, or wrongly from complete evidence.
* **Rule-based records.** LoCoMo's turns are put into the third person by a rule. A model writing records at intake
  may help retrieval (cleaner records) or hurt it (lost details).
* **LoCoMo is small and short.** It has ten conversations over months. One weight was chosen on its first five; the
  held-out five agree. The ported constants were not tuned on it.
* **One embedding model, one language.** One small English embedding model was measured. Russian, the owner's
  language, was not measured at all.
* **Local 4-bit models** may behave unlike the models in published tables. Comparisons are fair only against our
  own runs of the baselines on the same model.
* **Model judges** prefer position, length and their own family (Section 7.4). The protocol's safeguards reduce
  these biases but do not remove them; layer 3 exists for this reason.
* **Questionnaires put to language models.** Models have seen IPIP items, and with the numeric line in the prompt,
  T1 may measure reading, not personality. Hence the variant without the line.
* **A reflection written by a model is not the person's view.** Such a summary is marked as written by a model.
  A person's own reflection would have to come from the person, for example through the free interview of
  Section 9.
* **Scratch runs.** The differential runs beyond the suite's short one, the scale figures and the 15,000-prompt
  check ran outside the repository's harness. Their figures are recorded in the README and in the material, not
  in results files.
* **One seed.** The thirty-year bench was run with one seed. Several lives are needed (Section 7.7).
* **Timings** come from one machine with 4 CPUs.

## 9. Limitations

* **Records carry valid time only.** Summaries are bitemporal, records are not. A record entered late (a
  biography told today about 1998) is visible as of its valid time. "As of $t$" therefore means "what is now
  recorded about the time before $t$". A free interview that places told events in the past would need a second
  time on records: when the person told it.
* **Calendar periods, not events.** Experience is segmented where predictions fail [27], and a person's own
  experienced time differs from the calendar [69]. The pyramid uses the calendar so that a closed period
  has one summary. Learned boundaries are not modelled.
* **Ryzhov's scheme is a population scheme.** Its data are people aged 15 to 91, and epoch I and the start of II are
  extrapolated by the author. Only the leading motivations are encoded. The motivation test and the curves of all
  eight motivations [33] are not, and the "motivation lens" on recall is an untested hypothesis, off by
  default.
* **Traits** are one number as of a date, not a distribution of states [32]. The drift sizes are chosen,
  not fitted. Extraversion does not drift.
* **The summarizer** is extractive. A model summarizer is a hook, and A5 is not run.
* **Preferences and facts** change only when stated. Changes implied by events are not inferred [50].
* **Social:** one persona's events do not change another's traits or preferences. What the two sides say happened
  is not reconciled. Circles are ordered by closeness, not cut into layers [56], and a shrinking time horizon
  does not narrow them [57].
* **Forgetting is by id.** A record that mentions a forgotten person only in its text stays.
* **Reading less at scale:** a context reads its whole scope, so its cost grows with a relationship.
* **Human** holds descriptions and references to files. Nothing makes or checks a face or a voice.
* **Not built:** the free interview, summaries written by a model, LongMemEval, and the consistency bench of
  Section 7.
* **The simulator** packaged with Pygmalion is an uncalibrated heuristic. Simulators of users need population-level
  and trace-level validation [70], and it has none.

## 10. Ethics

**A digital identity of a real person** is personal data, and its face and voice are biometric data. They never
belong in a repository.

* A persona built from a real person is marked as such and carries that person's consent: who gave it, when, and for
  what. Without consent it is refused.
* `forget` removes a person and every record and summary that refers to them by id. A mention by name in another
  record's text is not an id, and stays. It cannot reach copies outside the
  memory, and the documentation says so.
* Every persona in this paper's measurements is synthetic.

**Not deception.** The figurative Turing test of Section 7 compares the assistant with an ideal memory, not with a
human. The assistant's prompt says it is an assistant, and a persona-time prompt says it is a summary as of a date,
not the person [41]. That models already pass short tests while given a humanlike persona [64]
is a reason to keep this line, not to move it.

**Synthetic personas stand for nobody.** Models that replace human participants misportray and flatten groups
[52], and persona-prompted respondents follow the profile more than the person [49]. A
prediction about a persona is advice, journaled as simulated, and never trains anything.

## 11. Conclusion

We have described a memory in which every question is asked as of a date. A life is kept as a pyramid of calendar
periods whose resolution falls with distance. Each closed period is summarized once, and a later view of it is a new
version, never an overwrite. An assistant's memory of its users is a set of relationships between personas, read
one scope at a time. The construction gives three guarantees: a bounded prompt, no knowledge from the future, and
users kept apart.

Measured offline, it does as well as BM25 at bringing a question's evidence into a bounded prompt, and better with
an embedding model in the host. Over thirty years in compressed time it keeps who the assistant is, how the person
lives now, what they prefer and what defined their life. At a million interactions it costs milliseconds.

The measurements also showed where the real question lies. A summary keeps the shape of a life, not its facts. And
a benchmark of fact recall cannot tell whether an assistant stays one personality. The protocol of Section 7 is
built to tell that. It needs a life told as conversations, a model writing the records, judges kept honest by
controls, and people to check the judges.

## Availability

Pygmalion is in the `pygmalion/` folder of the Neurograd repository, under Apache-2.0. The benchmarks are in
`benchmarks/` (`locomo.py`, `continuity.py`, `locomo_qa.py`), and their results are in `benchmarks/results/`. LoCoMo
is downloaded at run time under its own licence (CC BY-NC 4.0) and is not redistributed. The commands are in
Appendix D.

## Appendix A. The records

*Table A1. The fields of a persona and of a record (format `pygmalion.personas/1`).*

| Persona field | Meaning |
|---|---|
| `id`, `born` | a unique id; the date of birth, or for an assistant the date it started |
| `kind` | `human` or `assistant`; an assistant is synthetic and has no epochs and no age drift |
| `synthetic`, `consent` | true for a made-up persona; a real person's persona says false and carries `{by, at, scope}` |
| `traits` | free text: the invariant core |
| `big5`, `big5_age` | the baseline $B^0$ on $[0,1]$ and the age $a_0$ it describes (30) |
| `memory_half_life_days` | $H$ in (10), 1,825 days by default |
| `epochs`, `periodization` | the persona's own epoch starts; an assistant's eras |
| `human` | layers of `appearance`, `voice` and `style`, dated, with references to files |
| `relations` | the other persona's id, role, closeness and a dated history of changes |
| `events` | the records |

| Record field | Meaning |
|---|---|
| `at`, or `start` and optional `end` | a moment, or an interval |
| `text`, `quote` | the record in the third person; the person's own words, verbatim |
| `salience`, `valence` | $s(e) \in [0,1]$ and $v(e) \in [-1,1]$ |
| `big5`, `half_life_days` | $\delta(e)$ and $h(e)$ in (2)–(4) |
| `preferences`, `facts` | statements of the form `{topic, value}` |
| `source` | who knows it: `self`, a relation's id, `record`, `model`, or another short label |
| `motivations` | the kinds of motivation it touches, by Ryzhov's eight |
| `people`, `interaction` | the relations who took part; the id one interaction has on both sides |

## Appendix B. Proofs

**Construction.** For a level $\ell \in \lbrace \text{year}, \text{month}, \text{week}, \text{day} \rbrace$, let
$u_\ell(x)$ be the start of the calendar unit of $x$ and $n_\ell(x)$ the start of the next unit. The pyramid is
built as follows.

1. Keep an interval $[\mathrm{lo}, \mathrm{hi})$. It starts as the current era, or as $[\beta_P, \infty)$ for a
   persona with no eras, and the completed eras are emitted.
2. At each level $\ell$, in order, set $s_\ell = \max(u_\ell(t), \mathrm{lo})$ and
   $z_\ell = \min(n_\ell(t), \mathrm{hi})$.
3. Emit the pieces $[x, \min(n_\ell(x), s_\ell))$ for $x$ running from $\mathrm{lo}$ up to $s_\ell$.
4. Set $[\mathrm{lo}, \mathrm{hi}) = [s_\ell, z_\ell)$.

The tree's children of a node at level $\ell - 1$ are its cut at the unit boundaries of level $\ell$.

**Proposition 1.** By induction over the levels, $[\mathrm{lo}, \mathrm{hi})$ is the node of level $\ell - 1$ that
contains $t$, and so it belongs to $\mathcal{T}_P$. The base case is the current era, a child of the root. The
pieces emitted at level $\ell$ are the children of that node that lie before $s_\ell$. This holds because $s_\ell$
is either $\mathrm{lo}$ or a unit boundary $u_\ell(t) \ge \mathrm{lo}$, so the cut at unit boundaries starting from
$\mathrm{lo}$ reproduces the children exactly. These pieces cover $[\mathrm{lo}, s_\ell)$ contiguously, and the next
level starts at $s_\ell$. Chaining the levels, the completed eras and the pieces cover $[\beta_P, s_{\text{day}})$
without gaps or overlaps. Here $s_{\text{day}} = \max(d(t), \mathrm{lo}) = s(t)$: the start of today, or the start
of the current era if that era began during today. Every piece ends at or before $s_\ell \le t$, so it has closed.
$\square$

**Proposition 2.** Count the pieces level by level.

* **Eras.** The completed eras number $m - 1$.
* **Years.** The year pieces lie in $[e_m, u_{\text{year}}(t))$, where $e_m$ is the start of the current era. There
  is one for each calendar year that meets that interval, the first possibly in part: $Y_m$.
* **Months.** There are at most 11: the months of the current year before the current one.
* **Weeks and days.** A month's first week piece runs from the 1st to the first Sunday, and the others from
  Monday to Sunday, so the $j$-th piece, for $j \ge 2$, begins on day $7j - 12$ or later. A month of at most 31 days
  therefore has at most six pieces, and a sixth begins on the 30th at the earliest, so it has at most two days. If
  today lies in the $j$-th piece, $j - 1$ week pieces and at most 6 days come before it, and at most 1 day when
  $j = 6$. Together they number at most $\max(4 + 6, 5 + 1) = 10$.

An epoch of $L$ years that starts within a calendar year meets at most $L + 1$ calendar years, so $Y_m \le L$. With
the default starts, $L = 13$ for epoch I and $L = 12$ for epochs II–VII. For $m \le 7$ (before age 85) the bound is
$\max(0 + 13, 6 + 12) + 11 + 10 = 39$. The bound is reached: a person born on 31 December 1944 is 84 on Sunday
30 December 2029, and has then 6 eras, 12 years, 11 months, 4 weeks and 6 days. $\square$

**Proposition 3.** Order the summaries by the moment they were computed, and show by induction that each summary
$\sigma$ depends only on records with $b(e) < w(\sigma)$.

* **Consolidation** of $\pi$ has $w = \mathrm{end}(\pi)$. It reads records with
  $b(e) \in [\mathrm{start}(\pi), \min(\mathrm{end}(\pi), w))$, all before $w$. It also reads the children's
  summaries in force at $w$; these have $w' \le w$, and by induction they depend on records before $w' \le w$.
* **Reflection** at $w$ reads the same, plus the hindsight (8), whose records begin in $[\mathrm{end}(\pi), w)$.
* **Interval ends.** A record's end is passed to a summarizer only if it lies before $w$.

Now consider the prompt as of $t$, part by part.

* The traits (2) sum over $K_P(t)$, and $\lambda_e$ uses $f(e)$ only if $f(e) < t$.
* Facts, preferences, defining moments and recall read $K_P(t)$, and recall uses an end only if it lies before $t$.
  Recall's BM25 is computed over $K_P(t)$ alone. A host, under the proposition's condition, ranks only candidates
  that began before $t$, by their own statistics.
* Today's records begin in $[s(t), t)$.
* The life shows, for each period, either a stored summary with $w \le t$ (9), which depends on records before
  $w \le t$, or a reference summary made on the spot as of $\mathrm{end}(\pi) \le t$.
* Human layers, relations, changes of relations and interactions are read only if they began before $t$.

A record with $b(e) \ge t$ therefore enters no part. It is covered by no summary with $w \le t$, so forgetting it
removes none of those summaries. The same holds for moving the end of an interval that is still going on at $t$, as
long as the end stays at or after $t$. $\square$

**Proposition 4.** The three parts of (13) read the views `self` of $A$, `self+A` of $U$ and `with:U` of $A$.
`self` keeps the records shared with no other persona, and `with:X` those shared with $X$ alone. A record whose group
includes $U'$ therefore passes none of the three views. Summaries are written and kept per scope, from the records
of that scope's view only, so no summary in these scopes was built from such a record. A host's search names the
scope's groups, and Pygmalion drops any hit outside the view before using it. When $A$ is $U$'s only link, the view
`self+A` leaves nothing out, so it reads $U$'s summaries kept under the scope `all`. These cover $U$'s own records
only, and a record shared with a persona since forgotten went, with every summary that covered it, when that
persona was forgotten. $\square$

## Appendix C. Checking the numbers

All results files were produced on 16 December 2026, on a machine with 4 CPUs. Each records the commit it ran on,
with uncommitted changes. The files of Sections 5.1 and 5.2 record `486b4ca+dirty`; the changes measured were
committed, with the files, in 52cbdd7, whose parent is 486b4ca. The earlier versions, committed in 1085af4 and
35f11cd, record their parents, `207234d+dirty` and `c302e3c+dirty`. The files give four
decimals; the tables round them to three, a final 5 upwards.

| Figures | Source |
|---|---|
| Tables 3–5, the held-out figures except the first ranking | `benchmarks/results/locomo-offline.json`, `locomo-offline-held-out.json`, `locomo-bge-small.json`; keys `search/<name>/recall@k` and `prompt/<name>/recall@B`; field `1-4` for Tables 3 and 4, the per-category fields for Table 5 |
| rows of 1085af4 and 35f11cd | the same files at those commits |
| the first ranking on the held-out half (0.369, 0.429); Table 8 rows 4 and 7 | `benchmarks/RESULTS.md`, section 8 |
| Table 6 | `benchmarks/results/continuity-offline.json`, `probes`; the summaries row is `consolidated.summaries` of each probe, summing to `summaries` (34,921) |
| the ablation without facts | `benchmarks/RESULTS.md`, section 8 |
| Table 7, Table 8 row 9, the differential test | `pygmalion/README.md`, "At scale" |
| the pyramid sizes (39 before 85, reached; 46 at 105; 51 for an assistant) | a check run for this paper with `pygmalion.periods.pyramid` (Section 3.4) |
| Section 6 | Table 2 of [3]; Table 2 of [4]; read on 16 December 2026 |
| sample sizes, Section 7.7 | normal approximations, computed for this paper |

## Appendix D. Reproduce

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
python -m benchmarks.continuity --no-facts --label no-facts
```

The embedding model's run takes about 30 minutes on a CPU. The server's default model is the one measured, and the
config is in `benchmarks/README.md`:

```bash
python -m benchmarks.embed_server --port 8089
```

```bash
python -m benchmarks.locomo --config bge.json --label bge-small
```

The answer runs of A3, on a local OpenAI-compatible server (vLLM on a card without bf16 needs `--dtype half`):

```bash
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --label pygmalion-8k
```

```bash
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --context pygmalion+host --label host-8k
```

```bash
python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <model> --context full --label full
```

## References

Every entry was checked on 16–17 December 2026: journal articles against Crossref (DOI records), preprints against the arXiv API. The three sources in Russian have no DOI: the 2012 article was read from the journal's PDF, the 2010 article was not read, and the 1984 book is cited for background only. Where an arXiv preprint has more than six authors, the list ends with "et al.".

1. A. Maharana, D.-H. Lee, S. Tulyakov, M. Bansal, F. Barbieri, Y. Fang. *Evaluating Very Long-Term Conversational Memory of LLM Agents.* arXiv:2402.17753, 2024.
2. D. Wu, H. Wang, W. Yu, Y. Zhang, K.-W. Chang, D. Yu. *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory.* arXiv:2410.10813, 2024.
3. P. Chhikara, D. Khant, S. Aryan, T. Singh, D. Yadav. *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory.* arXiv:2504.19413, 2025.
4. P. Rasmussen, P. Paliychuk, T. Beauvais, J. Ryan, D. Chalef. *Zep: A Temporal Knowledge Graph Architecture for Agent Memory.* arXiv:2501.13956, 2025.
5. J. Ahn, T. Lee, J. Lim, J.-H. Kim, S. Yun, H. Lee, et al. *TimeChara: Evaluating Point-in-Time Character Hallucination of Role-Playing Large Language Models.* arXiv:2405.18027, 2024.
6. P. B. Baltes. *Theoretical propositions of life-span developmental psychology: On the dynamics between growth and decline.* Developmental Psychology 23(5), 611–626, 1987. doi:10.1037/0012-1649.23.5.611.
7. M. A. Conway, C. W. Pleydell-Pearce. *The construction of autobiographical memories in the self-memory system.* Psychological Review 107(2), 261–288, 2000. doi:10.1037/0033-295X.107.2.261.
8. U. Hasson, J. Chen, C. J. Honey. *Hierarchical process memory: Memory as an integral component of information processing.* Trends in Cognitive Sciences 19(6), 304–313, 2015. doi:10.1016/j.tics.2015.04.006.
9. M. Ross. *Relation of implicit theories to the construction of personal histories.* Psychological Review 96(2), 341–357, 1989. doi:10.1037/0033-295X.96.2.341.
10. K. Nader, G. E. Schafe, J. E. LeDoux. *Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval.* Nature 406(6797), 722–726, 2000. doi:10.1038/35021052.
11. B. W. Roberts, K. E. Walton, W. Viechtbauer. *Patterns of mean-level change in personality traits across the life course: A meta-analysis of longitudinal studies.* Psychological Bulletin 132(1), 1–25, 2006. doi:10.1037/0033-2909.132.1.1.
12. D. P. McAdams, J. L. Pals. *A new Big Five: Fundamental principles for an integrative science of personality.* American Psychologist 61(3), 204–217, 2006. doi:10.1037/0003-066X.61.3.204.
13. T. Habermas, S. Bluck. *Getting a life: The emergence of the life story in adolescence.* Psychological Bulletin 126(5), 748–769, 2000. doi:10.1037/0033-2909.126.5.748.
14. R. Snodgrass, I. Ahn. *A taxonomy of time in databases.* Proceedings of ACM SIGMOD 1985, 236–246. doi:10.1145/318898.318921.
15. Б. Н. Рыжов. *Системная периодизация развития.* Системная психология и социология, 2012, № 5 (I), с. 5–24. (B. N. Ryzhov. *Systemic periodization of development.* Sistemnaya psikhologiya i sotsiologiya, 2012, No. 5 (I), 5–24; in Russian.)
16. M. A. Conway. *Memory and the self.* Journal of Memory and Language 53(4), 594–628, 2005. doi:10.1016/j.jml.2005.08.005.
17. J. A. Singer, P. Blagov, M. Berry, K. M. Oost. *Self-defining memories, scripts, and the life story: Narrative identity in personality and psychotherapy.* Journal of Personality 81(6), 569–582, 2013. doi:10.1111/jopy.12005.
18. A. Wilson, M. Ross. *The identity function of autobiographical memory: Time is on our side.* Memory 11(2), 137–149, 2003. doi:10.1080/741938210.
19. G. Nigro, U. Neisser. *Point of view in personal memories.* Cognitive Psychology 15(4), 467–482, 1983. doi:10.1016/0010-0285(83)90016-6.
20. L. K. Libby, R. P. Eibach. *Looking back in time: Self-concept change affects visual perspective in autobiographical memory.* Journal of Personality and Social Psychology 82(2), 167–179, 2002. doi:10.1037/0022-3514.82.2.167.
21. E. Kross, E. Bruehlman-Senecal, J. Park, A. Burson, A. Dougherty, H. Shablack, R. Bremner, J. Moser, O. Ayduk. *Self-talk as a regulatory mechanism: How you do it matters.* Journal of Personality and Social Psychology 106(2), 304–324, 2014. doi:10.1037/a0035173.
22. I. Grossmann, E. Kross. *Exploring Solomon's paradox: Self-distancing eliminates the self-other asymmetry in wise reasoning about close relationships in younger and older adults.* Psychological Science 25(8), 1571–1580, 2014. doi:10.1177/0956797614535400.
23. J. L. McClelland, B. L. McNaughton, R. C. O'Reilly. *Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory.* Psychological Review 102(3), 419–457, 1995. doi:10.1037/0033-295X.102.3.419.
24. D. Kumaran, D. Hassabis, J. L. McClelland. *What learning systems do intelligent agents need? Complementary learning systems theory updated.* Trends in Cognitive Sciences 20(7), 512–534, 2016. doi:10.1016/j.tics.2016.05.004.
25. S. Diekelmann, J. Born. *The memory function of sleep.* Nature Reviews Neuroscience 11(2), 114–126, 2010. doi:10.1038/nrn2762.
26. C. Baldassano, J. Chen, A. Zadbood, J. W. Pillow, U. Hasson, K. A. Norman. *Discovering event structure in continuous narrative perception and memory.* Neuron 95(3), 709–721.e5, 2017. doi:10.1016/j.neuron.2017.06.041.
27. J. M. Zacks, N. K. Speer, K. M. Swallow, T. S. Braver, J. R. Reynolds. *Event perception: A mind-brain perspective.* Psychological Bulletin 133(2), 273–293, 2007. doi:10.1037/0033-2909.133.2.273.
28. M. W. Howard, M. J. Kahana. *A distributed representation of temporal context.* Journal of Mathematical Psychology 46(3), 269–299, 2002. doi:10.1006/jmps.2001.1388.
29. B. L. Fredrickson, D. Kahneman. *Duration neglect in retrospective evaluations of affective episodes.* Journal of Personality and Social Psychology 65(1), 45–55, 1993. doi:10.1037/0022-3514.65.1.45.
30. D. Kahneman, A. B. Krueger, D. A. Schkade, N. Schwarz, A. A. Stone. *A survey method for characterizing daily life experience: The Day Reconstruction Method.* Science 306(5702), 1776–1780, 2004. doi:10.1126/science.1103572.
31. B. W. Roberts, W. F. DelVecchio. *The rank-order consistency of personality traits from childhood to old age: A quantitative review of longitudinal studies.* Psychological Bulletin 126(1), 3–25, 2000. doi:10.1037/0033-2909.126.1.3.
32. W. Fleeson. *Toward a structure- and process-integrated view of personality: Traits as density distributions of states.* Journal of Personality and Social Psychology 80(6), 1011–1027, 2001. doi:10.1037/0022-3514.80.6.1011.
33. Б. Н. Рыжов. *Основы системной психологии.* Системная психология и социология, 2010, № 1, с. 6–43. (B. N. Ryzhov. *Foundations of systemic psychology.* Sistemnaya psikhologiya i sotsiologiya, 2010, No. 1, 6–43; in Russian; cited for where the motivation test is described, not read.)
34. J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, M. S. Bernstein. *Generative Agents: Interactive Simulacra of Human Behavior.* arXiv:2304.03442, 2023.
35. W. Zhong, L. Guo, Q. Gao, H. Ye, Y. Wang. *MemoryBank: Enhancing Large Language Models with Long-Term Memory.* arXiv:2305.10250, 2023.
36. C. Packer, S. Wooders, K. Lin, V. Fang, S. G. Patil, I. Stoica, et al. *MemGPT: Towards LLMs as Operating Systems.* arXiv:2310.08560, 2023.
37. Q. Wang, Y. Fu, Y. Cao, S. Wang, Z. Tian, L. Ding. *Recursively Summarizing Enables Long-Term Dialogue Memory in Large Language Models.* arXiv:2308.15022, 2023.
38. P. Sarthi, S. Abdullah, A. Tuli, S. Khanna, A. Goldie, C. D. Manning. *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval.* arXiv:2401.18059, 2024.
39. W. Xu, Z. Liang, K. Mei, H. Gao, J. Tan, Y. Zhang. *A-MEM: Agentic Memory for LLM Agents.* arXiv:2502.12110, 2025.
40. Z. Zhang, X. Bo, C. Ma, R. Li, X. Chen, Q. Dai, et al. *A Survey on the Memory Mechanism of Large Language Model based Agents.* arXiv:2404.13501, 2024.
41. M. Shanahan, K. McDonell, L. Reynolds. *Role play with large language models.* Nature 623(7987), 493–498, 2023. doi:10.1038/s41586-023-06647-8.
42. Y. Shao, L. Li, J. Dai, X. Qiu. *Character-LLM: A Trainable Agent for Role-Playing.* arXiv:2310.10158, 2023.
43. X. Wang, Y. Xiao, J. Huang, S. Yuan, R. Xu, H. Guo, et al. *InCharacter: Evaluating Personality Fidelity in Role-Playing Agents through Psychological Interviews.* arXiv:2310.17976, 2023.
44. G. Serapio-García, M. Safdari, C. Crepy, L. Sun, S. Fitz, P. Romero, et al. *Personality Traits in Large Language Models.* arXiv:2307.00184, 2023.
45. N. Sturgill, J. D. Choi. *ChronoDossier: Long-Form Personas as Temporal Memory Representations.* arXiv:2611.25407, 2026.
46. M. Wang, P. Wang, X. Yang, D. Wang, S. Feng, F. F.-H. Nah, et al. *Do AI Personas Grow? Analyzing and Benchmarking Personality Evolution in LLM Agents After Life Events.* arXiv:2608.06485, 2026.
47. B. Tang, Y. Guo. *MemoryForge: Synthesize Lifelong Memory for Human-Like LLM Agents.* arXiv:2608.00007, 2026.
48. H. Wang, Y. Zhou, B. Du, W. Su, X. Cao, Q. Pan, et al. *Mitigating Identity Essentialism in LLM Agents with Longitudinal Life Trajectories.* arXiv:2608.19621, 2026.
49. K. Suchecki, L. Flores. *Answering the persona, not the person: Over-determination in the construction of synthetic respondents.* arXiv:2611.27449, 2026.
50. Z. Reza. *Why Personalized LLM Agents Fail at Implicit Preference Updates.* arXiv:2612.06323, 2026.
51. J. S. Park, C. Q. Zou, J. Kamphorst, N. Egan, A. Shaw, B. M. Hill, et al. *AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion.* arXiv:2411.10109 (v4; first titled "Generative agent simulations of 1,000 people"), 2024.
52. A. Wang, J. Morgenstern, J. P. Dickerson. *Large language models that replace human participants can harmfully misportray and flatten identity groups.* arXiv:2402.01908, 2024.
53. S. Santurkar, E. Durmus, F. Ladhak, C. Lee, P. Liang, T. Hashimoto. *Whose Opinions Do Language Models Reflect?* arXiv:2303.17548, 2023.
54. L. P. Argyle, E. C. Busby, N. Fulda, J. R. Gubler, C. Rytting, D. Wingate. *Out of One, Many: Using Language Models to Simulate Human Samples.* Political Analysis 31(3), 337–351, 2023. doi:10.1017/pan.2023.2. arXiv:2209.06899.
55. A. Aron, E. N. Aron, D. Smollan. *Inclusion of Other in the Self Scale and the structure of interpersonal closeness.* Journal of Personality and Social Psychology 63(4), 596–612, 1992. doi:10.1037/0022-3514.63.4.596.
56. W.-X. Zhou, D. Sornette, R. A. Hill, R. I. M. Dunbar. *Discrete hierarchical organization of social group sizes.* Proceedings of the Royal Society B 272(1561), 439–444, 2005. doi:10.1098/rspb.2004.2970.
57. L. L. Carstensen, D. M. Isaacowitz, S. T. Charles. *Taking time seriously: A theory of socioemotional selectivity.* American Psychologist 54(3), 165–181, 1999. doi:10.1037/0003-066X.54.3.165.
58. L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* arXiv:2306.05685, 2023.
59. P. Wang, L. Li, L. Chen, Z. Cai, D. Zhu, B. Lin, et al. *Large Language Models are not Fair Evaluators.* arXiv:2305.17926, 2023.
60. A. Panickssery, S. R. Bowman, S. Feng. *LLM Evaluators Recognize and Favor Their Own Generations.* arXiv:2404.13076, 2024.
61. S. Welleck, J. Weston, A. Szlam, K. Cho. *Dialogue Natural Language Inference.* arXiv:1811.00671, 2018.
62. A. M. Turing. *Computing machinery and intelligence.* Mind 59(236), 433–460, 1950. doi:10.1093/mind/LIX.236.433.
63. S. Harnad. *Other bodies, other minds: A machine incarnation of an old philosophical problem.* Minds and Machines 1(1), 43–54, 1991. doi:10.1007/BF00360578.
64. C. R. Jones, B. K. Bergen. *Large Language Models Pass the Turing Test.* arXiv:2503.23674, 2025.
65. K. Balog, A. M. Bakken. *"Act Like a 5th Grader" is Not Enough: Bounding Knowledge in LLM-Based User Simulators.* arXiv:2608.30033, 2026.
66. S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval (as registered at Crossref: 4(1–2), 1–174), 2009. doi:10.1561/1500000019.
67. G. V. Cormack, C. L. A. Clarke, S. Büttcher. *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* Proceedings of SIGIR 2009, 758–759. doi:10.1145/1571941.1572114.
68. L. R. Goldberg, J. A. Johnson, H. W. Eber, R. Hogan, M. C. Ashton, C. R. Cloninger, H. G. Gough. *The international personality item pool and the future of public-domain personality measures.* Journal of Research in Personality 40(1), 84–96, 2006. doi:10.1016/j.jrp.2005.08.007.
69. Е. И. Головаха, А. А. Кроник. *Психологическое время личности.* Киев: Наукова думка, 1984. (E. I. Golovakha, A. A. Kronik. *The psychological time of personality.* Kyiv: Naukova Dumka, 1984; in Russian; no DOI.)
70. H. Zhou, I-H. Hsu, L. Chen, P. Shrivastava, A. Angelopoulos, W.-L. Chiang, et al. *On Evaluating User Simulators for Interactive Agents.* arXiv:2611.24892, 2026.
