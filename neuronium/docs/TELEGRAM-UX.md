# The Telegram bot's interface

**State:** built, all four steps of the order below (the last three on 18.12, after "check it and do it all"). The
owner's ask (18.12): a button at the bottom to reset the context, a button to make a
skill that appears once there is work worth keeping, a conversation that keeps and compresses its context the way
a chat platform does, a choice of several models, and every function reachable with buttons: "the functions work,
and we put the interface on top".

The rule: **every button calls a function the engine already has**. The interface adds no behaviour of its own; a
command typed and a button pressed do the same, and both never reach a model.

## Where buttons live

Telegram gives a bot three places, each for one kind of action:

| Place | What it is in Telegram | What goes there |
|---|---|---|
| The keyboard at the bottom | a reply keyboard, `is_persistent` | what concerns the chat: a new conversation, the settings |
| Buttons under a message | an inline keyboard | what concerns that message: its answer, its run, its question |
| A menu | an inline keyboard, redrawn in place | the chat's settings, one screen at a time, with ⬅️ Back |

A message carries one kind of keyboard only, so a button about one answer (make a skill of it, rate it) is under
that answer, and the bottom keeps what is true of the whole chat.

## 1. The keyboard at the bottom

```
[ 🆕 New conversation ] [ ⚙️ Settings ]
```

* **🆕 New conversation** (and `/new`): the conversation's turns and summary are forgotten, and so are the files
  waiting for a task; the chat's settings (model, tools, skills, folder, mode) stay. The answer says what the next
  conversation starts with: "New conversation. Model: Fast. Folder: docs/clients."
* **⚙️ Settings** (and `/settings`): the settings menu (section 4).

The keyboard is sent with the answer to `/start` and to a new conversation; Telegram keeps it. A chat that has not
got it (one from before, a group) gets it once, in a line of its own before its next task: a message carries one
kind of keyboard, and an answer's are the buttons under it. A press sends the button's text, which the bot takes as
the command when it is exactly that text.

## 2. While a task runs

* **The status message** (built): the task's graph of operations in lines (`channels/common.py`, `Progress`, over the
  same `opgraph.py` the page draws), under the timer:

  ```
  ⠋ 0:42

  Plan
  ✅ 1. Find the shops
  ▶️ 2. Ask each shop · 2/3
     ↳ ✅ the first shop
     ↳ 🔍 the second shop: Searching the web: opening hours
  ▫️ 3. Compare
  🔁 A step was added: one shop has two addresses (+1)
  ```

  Without a plan the calls made are listed instead, those that go on at the same time each on its own line. Sub-agents
  stand under their step, each at what it does (of more than four, how many are done and those that work). A rebuild
  says what changed and why. It has one button, **⏹ Stop** (`/stop`); every redraw sends the button again, since an
  edit without it takes it away. A task continued with ▶️ starts with the steps it had.
* **A yes** (built): Allow · Always · Deny under the action's message.
* **A question the run asks** (built): the chat's next message answers it. When the question offers choices, they
  are buttons too; the first answer wins.

## 3. Under an answer

```
[ 👍 ] [ 👎 ] [ 🔁 Another model ]
[ 🧩 Make a skill ] [ 🕸 Graph ]
```

On the answer's last part. They act on that answer's run, so an older answer's buttons still work.

* **👍** rates the run +1 (`Engine.feedback`): the engine's own learning follows, as for a rating from the command
  line. The buttons become "👍 noted".
* **👎** asks "What is wrong? Write what to change: I will learn from it", with **Skip**. The next message is a
  comment, not a new task: `Engine.feedback(run, -1, comment=text)`, kept in the decision journal with the rating.
  It is a comment, not a `correction`: a correction is the right answer, which learning may train on, and a
  complaint is not one. Under the thanks, **🔁 Redo with this** asks the task again with the comment.
* **🔀 Try other ways** comes after 👎 (beside 🔁, and after *Skip*) and under a failure: the task is done again up to
  three times, each time with one change drawn from what the run did, and the best answer is kept
  ([Other ways](ARCHITECTURE.md#other-ways)). Pressing it says so, and that it costs more. The status names each way
  as it is tried ("🔀 Another way: it asks a second shop too"); the answer ends with what helped, or says that nothing
  was better. It is not under every answer, because it costs several runs, and not under a task that acted: doing
  that again could send the letter twice.
* **🧩 Make a skill** appears only under an answer worth repeating: its run was a plan or the tool loop, passed its
  check, took at least two steps or tool calls, and did not just run a skill. It calls `Engine.skill_from_run`:
  "Skill «name» saved on trial: similar tasks will use it. /skills lists the skills." When the answer came after
  turns of a conversation, the task the skill is for is restated from the whole exchange (one call, purpose
  `distill.task`), so the skill does what the person asked for in the end; a skill that near is there already is
  named instead. An admin's. When the engine already learned a
  skill from the run, the answer's last line says "🧩 Learned the skill «name»" and the button is **🗑 Not
  needed** (retires it).
* **🕸 Graph** sends the run as a graph of operations (`web.recorded`): one HTML file that plays the work again in any
  browser, with no server; under it the graph in numbers and in lines ("7 steps · 3 sub-agents · 2 rebuilds · 1:12"). It
  is under every answer that took more than one call of a model, and under a failure, where it shows the step that
  failed. Secrets are hidden in the file as in the chat, and a run's graph goes only to the chat it ran in.
* A failed task's message gets **🔁 Try again**.
* **🔁 Another model** (when the config lists `models`): the list, the default first; the same question is asked
  of the one chosen, for that answer alone.

## 4. Settings

```
Settings of this chat
[ 🤖 Model: Fast ]
[ 🛠 Tools: 9 of 11 ]
[ 🧩 Skills: 3 of 4 ]
[ 📁 Folder: docs/clients ]
[ 🔐 Actions: ask first ]
[ 🧠 Memory: 120 documents ]
[ Done ]
```

Each line opens its screen in the same message; each screen has **⬅️ Back** to this one. The settings are an
admin's (`channels.telegram.admins`, or everyone the bot allows when it is empty). Each screen is also its own
command.

* **🤖 Model** (`/model`): one of the models the config lists, as radio buttons:

  ```
  Model of this chat
  ( ) Default: <the config's model>
  (•) Fast: <its note>
  ( ) Strong: <its note>
  ( ) Reasoning: <its note>
  [ ⬅️ Back ]
  ```

  The list is the config's `models` section, a name for each with a model section of its own (`provider`, `name`,
  `base_url`, `api_key_env`, `vision`, and a `note` shown here). Names and models are the owner's: the code names none.
  The engine: a run's `_model` names the entry, which takes the place of the `model` section for the run's roles
  that have no section of their own in `roles` (a check kept on a cheaper model stays there); the router keeps a
  model a preset and role. `/status` and a new conversation's line name the chat's model.
* **🛠 Tools**, **🧩 Skills**, **📁 Folder** (`/tools`, `/skills`, `/folder`; built, 65c8da0): checkboxes eight a
  page with ◀️ n/m ▶️; folders entered and left, one chosen; 📚 reads it into memory. The run is held to the choice
  (`_tools_off`, `_skills_off`, `_within`).
* **▶️ Use a skill** (the owner's ask, 18.12: "choose one skill and just use it"): beside each skill in 🧩 Skills.
  Its card says what it does: the chat's next message is run by that skill (and given to any other input it
  reads), or **▶️ Run as it is** runs it on its own description; **✖️ Cancel**. Once: the message after is a task
  again.
* **🔐 Actions** (`/mode`): ask first · do it · read only, as radio buttons.
* **🧠 Memory**: how many documents and notes memory has, and the chat's folder's; **📚 Read the folder**.

## 5. The conversation, as on a chat platform

* A conversation is every exchange since 🆕, not the last three. A run is given **a summary of the older part and
  the latest turns word for word**, within `channels.telegram.context_tokens` (6,000 by default).
* When the older turns no longer fit, they are **compacted once** into the chat's summary by the summarizer role
  (purpose `compact`); the next compaction extends the summary with the turns that left since. The status says
  "Compressing the conversation". One model call each time, never one a message: the turns wait, word for word,
  until four have left the window or a quarter of its room. `history` (20) caps the turns kept word for word.
* **A reply to an earlier message** gives that exchange whole, marked as what the person refers to.
* **Files**: a turn keeps the paths of the files given with it, and the summary names them, so "that file" is found.
* A turn keeps the question, the whole answer, the run and the files; what the model is given is cut to the
  budget, never what is kept.

## 6. A message while a task runs

The owner's ask (19.12): what should happen to a message written while the agent works, an afterthought or a
change of mind, and how the graph should change. Researched first; what the work found:

* **Products deliver it in one of two ways.** *Steer*: into the running turn, at the next boundary between steps,
  never cutting off a call in flight (the Codex CLI on Enter; GitHub Copilot SDK's `immediate`, "injected before the
  next LLM call in the current turn"; Claude Code's CLI, at the next tool-call boundary; OpenClaw's default `steer`,
  which batches the messages that arrive until the next model boundary). *Queue*: a turn of its own after the
  current one (Copilot's and LangGraph's default `enqueue`; OpenClaw's `followup` and `collect`). A steer that
  arrives too late, after the run stopped reading, becomes a queued message (Copilot moves it to the front of the
  queue; OpenClaw falls back to `followup`). For a real change of course, LangGraph adds `interrupt` (stop, keep
  the progress, go on from it with the new input) and `rollback` (forget the run, start over with both).
* **Additions are the hard case.** InterruptBench (WebArena-Lite) sorts what a person says mid-task into
  *addition*, *revision* and *retraction*, and finds that strong models handle them poorly and slowly.
  InterventionBench (AppWorld, WebArena; EMNLP 2026 Findings): the best of 12 models keeps 71% and 56% of what it
  solves without one; a swap or a drop keeps about 80%, an **add only 20%**: a requirement added mid-task is the
  one most often lost. So an addition is said plainly, with the whole task as it now stands, and the answer is
  checked against that whole task.
* **Keep finished work; redo only what the change touches.** *Revisable by Design* (a theory of streaming agent
  execution): an injection is an event of the run's stream; rolling back only to the earliest step the revision
  conflicts with matches a full restart in quality while wasting an order of magnitude fewer finished steps, and an
  action's reversibility caps what can be changed. REVISE (online revisions of agent workflows): stop invalid work,
  keep the progress beyond the earliest conflict, recompute only the region the change affects. Classical
  planning says the same: repairing a plan gives more stable plans, at less cost, than planning again (Fox,
  Gerevini, Long, Serina, *Plan stability: replanning versus plan repair*, ICAPS 2006).
* **The person stays in charge with little asking.** Magentic-UI: a person may interrupt the agent to steer it at
  any time, and the agent interrupts the person as little as possible. CowPilot: pause, override, hand back.

What the bot does with it:

* **By default it is added to the running task** (steer), at the next boundary: a call in flight finishes first.
  The bot answers at once: "➕ I will take this into account in the current task", with **⏭ Separately** (a task of
  its own after this one; if the task already read it, it is told to set it aside: a retraction) and **🔄 Start
  over with this** (stop, and run the task again with everything added: LangGraph's rollback). A voice message or
  a file is heard or kept first, then added. The status shows "➕ Taking into account: …" when the task reads it.
  A message that came too late (the task had ended, or had no reading left: its answer was being checked) runs as
  a task of its own, and the bot says so in place of the ➕. Only the person who asked the task adds to it: in a
  group, someone else's message waits its turn; so do an album and a message for a skill chosen with ▶️.
  `channels.telegram.steer: false` turns it off: every message then waits its turn.
* **The tool loop** reads it before its next request: "The person added, while you were working: … The task as
  it stands now: …". The run's graph gets a `human` node at that point, after the last step done; the steps that
  follow come after it. A final answer the model was giving when it arrived is not the end: the loop goes on
  with the addition. A sub-agent's loop reads it too, for its own part.
* **The one-call answer** (the fast path) cannot read it: when something was added while it answered, the task goes
  to a plan or the tool loop, with the addition.
* **A plan** (and a skill, which is a plan) is repaired, not planned again: at the boundary between its steps,
  the steps done keep their results; the steps not started are dropped and the rest is planned with the addition
  (the same planner call that plans a plan's next part, purpose `plan.revise`), reading the finished steps'
  results rather than running them again. The graph's `edits` record it: what the person said, after which steps,
  which steps were dropped and which were added. A plan whose steps are all done is not planned again. A plan made
  after something was added (the planner was still thinking) is made for the task with it.
* **The check and learning** take the task as it stands: the original with every addition the run read. The answer
  is checked against it (an answer that forgot the addition fails the check), the run is recorded with it, and a
  skill made of it is for it (named for the original task). The turn in the chat keeps the additions, as it keeps
  the answers to a run's questions. 🔄 leaves no turn of its own: the task asked again carries everything.
* **⏹ Stop keeps the progress**: "⏹ Stopped. Done so far: …" (the steps the status listed), with **▶️ Continue**,
  which goes on with the same run from where it was (`Engine.resume`: a plan or a skill from the step it had come to, the
  tool loop from its conversation), and 🔁 Try again. Where nothing had been done yet there is only 🔁: to go on would be
  to begin again. The status of the continued task begins with the steps it had, done or not. An action that was cut
  short is asked about before anything else is done: was it done? What was added and not yet read when it stopped goes on
  with ▶️; a message written after ⏹ is a task of its own. The continued answer takes the stopped one's place in the
  conversation.

## 7. Commands in Telegram's menu

`/new`, `/settings`, `/model`, `/tools`, `/skills`, `/folder`, `/mode`, `/files`, `/status`, `/stop`, `/help`.

With a company (section 8) each person's menu has what is theirs. Whoever may use the workspace's own agent keeps the
list above and gets `/employees`, `/hire`, `/invite`, `/preferences`, `/forget_me`. A manager who may not: the employees'
words and `/hire`, `/invite`. Everybody else: `/employees`, `/new`, `/stop`, `/status`, `/preferences`, `/forget_me`,
`/help`.

## 8. The employees of a company

Built 25.12 ([COMPANY.md](COMPANY.md)). One bot serves the owner's own agent, as all the sections above say, and the
company's employees. The rule stays: a button calls a function that exists, and each press is judged anew, by who pressed.
Slack shows the same screens in its own marks; there the words are written without `/`.

* **The door.** Somebody nobody knows gets one line with their own id, once a day, and nothing they write is kept. An
  invitation's code, or its link, lets them in; it works in a private chat only, since in a group others would read it.
* **Who answers.** With one employee open to a person, it answers. With several, "Who should answer?" comes with a button
  for each, and the message waits for the press. A name chooses too: "Suppliers: where is order 17?", or the name alone.
  The one chosen goes on answering here; `/employees` shows who that is. In a group a choice is each person's own.
* **An answer** begins with the employee's name when there are several, and has 👍 and 👎. After 👎 the next message is what was
  wrong, or, after **✍️ Give the right answer**, the whole answer as it should have been; **Skip** leaves a bare 👎. The same
  remark a second time is offered as a lasting wish (Yes · No).
* **While it works**: the same status, ➕, ⏭, 🔄 and ⏹ as in sections 2 and 6.
* **A yes** is asked of whoever may give it: "✋ Suppliers asks for a yes: work with files", who asks, and exactly what it
  wants to do, with ✅ Allow · ✖️ Don't allow, and ✅ Always allow this for somebody who manages employees. When that is
  somebody else, the person who asked reads whom it waits for. The first answer counts, and every copy of the question then
  says how it ended.
* **A wish** ("always give me prices with VAT") gets a line of its own, "📌 From now on, in every answer to you: …", with
  ↩️ Undo. `/preferences` lists them, each with a button that removes it. `/forget_me` asks once more, then deletes what is
  kept of the person.
* **Hiring** (who may manage, in a private chat): `/hire someone who …`, or the wish in other words, "I need someone who
  answers suppliers", which is offered a draft first (✅ Yes · No, just answer). The draft is a card: what it does, what it
  can do, whether it asks, what it knows, who may talk to it and who allows its actions; ✅ Create · ✏️ Change · ✖️ No.
  **Change** takes the change in words and shows the card again. The same card, with ⏸ Switch off · ✏️ Change · 🗑 Remove,
  opens from the ⚙️ beside each name in a manager's `/employees`.
* **Letting in**: `/invite` asks for the role with buttons and answers with a code and a link for one person.

## Order of work

1. The keyboard at the bottom, the settings menu with ⬅️ Back, the model list and the engine's `_model`, ▶️ to
   use a skill (built, 2d132d6).
2. Under an answer: 👍, 👎 with a comment, 🧩 Make a skill, 🗑, 🔁 Try again; ⏹ Stop on the status (built).
3. The conversation: the summary, the budget, a reply to an earlier message (built).
4. 🔁 Another model; a question's choices as buttons (built).
5. A message while a task runs (section 6): added to the task by default, ⏭ and 🔄 under the notice, the loop's
   `human` node, a plan repaired, the check against the whole task; ⏹ with what was done and ▶️ Continue (built).
6. 🔀 Try other ways after 👎 and under a failure (built).
7. The employees of a company beside the owner's own agent (section 8, built).

Each step: offline tests against the fake Bot API, every suite, then a push the owner installs by its commit.
