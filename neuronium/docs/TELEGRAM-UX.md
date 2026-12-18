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

* **The status message** (built): the timer and the plan's steps, ✅ done, ▶️ running. It has one button,
  **⏹ Stop** (`/stop`); every redraw sends the button again, since an edit without it takes it away.
* **A yes** (built): Allow · Always · Deny under the action's message.
* **A question the run asks** (built): the chat's next message answers it. When the question offers choices, they
  are buttons too; the first answer wins.

## 3. Under an answer

```
[ 👍 ] [ 👎 ] [ 🔁 Another model ]
[ 🧩 Make a skill ]
```

On the answer's last part. They act on that answer's run, so an older answer's buttons still work.

* **👍** rates the run +1 (`Engine.feedback`): the engine's own learning follows, as for a rating from the command
  line. The buttons become "👍 noted".
* **👎** asks "What is wrong? Write what to change: I will learn from it", with **Skip**. The next message is a
  comment, not a new task: `Engine.feedback(run, -1, comment=text)`, kept in the decision journal with the rating.
  It is a comment, not a `correction`: a correction is the right answer, which learning may train on, and a
  complaint is not one. Under the thanks, **🔁 Redo with this** asks the task again with the comment.
* **🧩 Make a skill** appears only under an answer worth repeating: its run was a plan or the tool loop, passed its
  check, took at least two steps or tool calls, and did not just run a skill. It calls `Engine.skill_from_run`:
  "Skill «name» saved on trial: similar tasks will use it. /skills lists the skills." When the answer came after
  turns of a conversation, the task the skill is for is restated from the whole exchange (one call, purpose
  `distill.task`), so the skill does what the person asked for in the end; a skill that near is there already is
  named instead. An admin's. When the engine already learned a
  skill from the run, the answer's last line says "🧩 Learned the skill «name»" and the button is **🗑 Not
  needed** (retires it).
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
  `base_url`, `key_env`, `vision`, and a `note` shown here). Names and models are the owner's: the code names none.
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

## 6. Commands in Telegram's menu

`/new`, `/settings`, `/model`, `/tools`, `/skills`, `/folder`, `/mode`, `/files`, `/status`, `/stop`, `/help`.

## Order of work

1. The keyboard at the bottom, the settings menu with ⬅️ Back, the model list and the engine's `_model`, ▶️ to
   use a skill (built, 2d132d6).
2. Under an answer: 👍, 👎 with a comment, 🧩 Make a skill, 🗑, 🔁 Try again; ⏹ Stop on the status (built).
3. The conversation: the summary, the budget, a reply to an earlier message (built).
4. 🔁 Another model; a question's choices as buttons (built).

Each step: offline tests against the fake Bot API, every suite, then a push the owner installs by its commit.
