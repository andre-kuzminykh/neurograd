# A company of AI employees

An **AI employee** is an agent with a job: a name, what it does, its own instructions, model, tools, folder and
memory. Your colleagues write to it in **Telegram** or **Slack**, from a terminal, or through your own product over
the HTTP API. You decide who may talk to it, what it may do, and who says yes before it acts.

```mermaid
flowchart LR
    tg([Telegram]) --> door
    sl([Slack]) --> door
    api([your product<br/>HTTP API]) --> door
    cli([terminal]) --> door
    door{who is this?<br/>closed by default} -->|nobody we know| id[a polite line<br/>with their own id]
    door -->|a person| rules{{may they?<br/>one rule for every door}}
    rules -->|no| audit[(record of access)]
    rules -->|yes| staff
    subgraph staff[employees, apart from each other]
        a[Helpdesk<br/>its model · tools · folder · memory]
        b[Suppliers<br/>its model · tools · folder · memory]
    end
    staff -->|wants to act| ask{{ask a person?}}
    ask -->|yes, by a button| act[the action is done]
    ask -->|no| said[it says what it did not do]
    staff --> answer[an answer in the form<br/>this person likes]
```

What is on this page: [five minutes](#the-five-minute-path) · [an employee](#an-employee) ·
[people, roles and limits](#people-roles-and-limits) · [how it is decided](#how-it-is-decided) ·
[an action that needs a yes](#an-action-that-needs-a-yes) · [the record of access](#the-record-of-access) ·
[how a person likes answers](#how-a-person-likes-answers) · [forget me](#forget-me) · [in a chat](#in-a-chat) ·
[Telegram](#telegram) · [Slack](#slack) · [the API](#over-the-http-api) ·
[the company in a file](#the-company-in-a-file) · [where things are](#where-things-are) ·
[what it does not do](#what-it-does-not-do). An employee on your own open model, tuned on its work:
[OWN-MODELS.md](OWN-MODELS.md).

## The five-minute path

Install Neuronium and connect a model as the [README](../README.md#install) says. Then:

**1. Two employees.** In the folder you work in:

```bash
neuronium init
neuronium employee add Reports --does "writes our weekly status report" --tools files --approvers role:owner
neuronium employee add Suppliers --does "answers suppliers about their orders"
neuronium employee run reports "Write a status report about this week into report.txt"   # asks you before it writes
```

**2. A bot.** In Telegram, write to [@BotFather](https://t.me/BotFather): `/newbot`. It gives you a token. Then

```bash
neuronium setup telegram        # asks for the token and lets you in; for Slack: neuronium setup slack
neuronium telegram run
```

**3. A colleague.** `neuronium people invite --role member --name Anna` prints a code. Anna sends it to the bot and is
in. She writes "Reports: write the status report"; the button **Allow** comes to you, not to her.

**4. What happened.** `neuronium audit` shows who was let in, who asked, and what was refused.

Or load a whole invented company, with documents, records, people and three employees:

```bash
cp -r neuronium/examples lumen && cd lumen
neuronium init
neuronium ingest handbook                                    # its documents
neuronium records schema --use demo && neuronium records import records-demo.jsonl
neuronium company load company.json                          # its roles, people and employees
neuronium employee run helpdesk "How much is a seat from 20 seats?"
neuronium people can Boris suppliers fs_write letters/a.md   # asks: Olga, Sasha, local (this computer)
neuronium people can Kim suppliers                           # no: This employee is not open to you.
neuronium people invite --for Boris                          # a code that gives Boris a place in your messenger
```

## An employee

```bash
neuronium employee add Suppliers --does "answers suppliers about their orders" \
    --instructions @suppliers.txt --tools files,company,memory --reads company:handbook/purchasing \
    --talk group:purchasing --approvers role:owner,role:admin --second-person yes
neuronium employee draft "I need someone who answers suppliers"   # the model drafts, you say yes
neuronium employee set suppliers --mode ask --model qwen
neuronium employee off suppliers                                  # and on; remove puts its memory aside
```

In a chat, somebody who may manage writes "I need someone who answers suppliers", reads the draft and presses
**Create** or **Change**. A draft never gets commands, programs or coding agents: those are given by hand. The company's
documents or records are shared with it when an owner says so ("it may look into our records") and presses **Create**.

| Field (option, or key of a file and of the API) | What it says |
|---|---|
| `id` | a short Latin name; made from the name when you give none. It names the folder and never changes |
| `name`, `does`, `instructions` | who it is, its job in one line, and how it works, in your words. `--instructions @file` reads a file |
| `model` | an entry of the config's `models`; none: the workspace's own model |
| `tools` | what it has: kits (below), tools by name, or patterns (`mcp__crm__*`). `http_get:https://prices.example/*` gives a tool for some addresses only |
| `deny` | what it never does, whatever `tools` says. A denial always wins |
| `skills` | the workspace's learned skills it is given, by name (`*`: all) |
| `mode` | `ask`: a person allows each action (default). `auto`: its tools act without asking. `read-only`: it changes nothing |
| `no_ask` | in the mode `ask`, what needs no yes: `fs_write:reports/*` |
| `folder` | its folder in the workspace, `staff/<id>` when you name none. Its file tools do not leave it |
| `reads` | what is shared with it on purpose: `company` (the documents of the workspace), `company:<folder>` (some of them), `records`, `employee:<id>` (another employee's documents) |
| `talk`, `not_talk` | who may use it: `team` (everyone you let in but guests: so it is when you say nothing), `everyone` (guests too), `role:member`, `group:sales`, `person:p_1a2b…`. `not_talk` wins |
| `approvers` | who may allow its actions: the same words, and `asker`, the person who asked. None: whoever has the right |
| `second_person` | what a person asked for is allowed by somebody else, never by them |
| `learns` | it learns for everybody from people who have the right `teach`. Off (the default): an answer you put right is remembered for you alone |
| `on` | off: it answers nobody |
| `telegram_token_env`, `slack_token_env`, `slack_app_token_env` | a bot of its own: the *names* of the environment variables with its tokens |

The kits of tools. Without `--tools` an employee gets those in **bold**:

| Kit | Gives |
|---|---|
| **`files.read`** · `files` | read and search the files of its folder · write and change them too |
| **`memory`** | remember what a person told it, and find it again for that person |
| **`company`** | search the documents that `reads` shares with it |
| **`calc`** · **`send`** · **`skills`** | exact arithmetic · send a file into the chat · use what it learned |
| `web` | search the web and open public pages. Addresses inside your network are refused |
| `records` | read the typed business records, when `reads` has `records` |
| `exec` · `agents` | commands and programs · coding agents. **Not sandboxed**: they can read and change whatever the user of the computer can. Only a person with the right `code` can cause them |

**Apart from each other.** Each employee has a memory of its own (`.neuronium/staff/<id>/`), its own conversations and
its own folder. It sees nothing of another employee, nor of the workspace's own agent, except what `reads` names. And
what one person tells it, or sends it, is not there when another person asks: people are apart too. When a person puts an
answer right, the right one is shown to the employee the next time they ask for something similar.

**What it knows.** Put files into its folder and run `neuronium employee read suppliers`: they become documents it finds
for everybody who may talk to it. What people send in a chat is not read this way.

**A change counts from the next message.** Every change is a new version and a line in the record of access.

## People, roles and limits

Nobody is known by default. A stranger who writes to the bot gets one line with their own id and nothing else.

```bash
neuronium people invite --role member --name Anna            # a code for one person, once, for 7 days
neuronium people add Boris --role member --groups purchasing --telegram 123456789 --slack T01ABC:U02DEF
neuronium people set Boris --role guest --runs-per-day 20
neuronium people off Boris                                   # at once, in every channel; on, remove
neuronium people can Boris suppliers fs_write letters/a.md   # what would be decided, and why
```

A person may have an id in several channels: Telegram, Slack (`TEAM:USER`), an e-mail address (kept, though no channel
writes e-mail yet). `people invite --for Boris` gives somebody already here a code for one more channel.

| Role | May |
|---|---|
| **owner** | everything. You, at this computer's terminal, are an owner |
| **admin** | manage employees, people, tokens; read the record and everybody's work; allow others' actions. Not the workspace's own agent and settings, nor commands on the computer |
| **member** | talk, cause actions, allow the ones they asked for themselves |
| **guest** | ask the employees you opened to guests (`--talk everyone`, or `role:guest` among others). Causes no action |

Your own: `neuronium roles set buyer --rights talk,act,approve_own --runs-per-day 60 --tokens-per-day 600000`. The rights
are `talk`, `act` (change a file, a record; open a web page), `code` (run a command or a program), `approve_own`,
`approve` (what somebody else asked for), `teach`, `employees`, `people`, `tokens`, `audit`, `runs` (read everybody's
work), `export`, `workspace` (the workspace's own agent, memory and settings). `neuronium roles list` explains each.
Nobody gives a right they do not have, nor changes a person who has more, nor an employee that does without asking what
they may not do themselves (such an employee they can only switch off or remove).

Two of the rights are for people you trust with the rules themselves. Who has `employees` decides who may talk to an
employee, who must say yes to its actions, and whether a second person has to. Who has `people` decides who is in which
group. Each of these changes is a line in the record.

**Limits for a day**, for a role or for one person: `runs_per_day`, `tokens_per_day`. A run that reaches the limit of
tokens ends with an answer from what it has. The day is the computer's.

## How it is decided

One pure function answers every question of access: `decide(who, employee, action)` in
[`company/access.py`](../src/neuronium/company/access.py). Telegram, Slack, the API and the terminal all ask it, and
nothing else. It says *allow*, *ask* (and whom) or *deny* (and why), in this order:

1. Somebody unknown or switched off gets nothing.
2. A denial wins, wherever it is written.
3. The person's role says what they may cause at all.
4. The employee says who may talk to it, and which tools it has.
5. The limits of the day.
6. What is left is allowed, or asked of a person who may say yes. Nobody there to ask means no.

So an employee never does more than its own tools allow, **nor more than the person who asks it may cause**. A guest
who asks an employee to write a file gets no file, and nobody is troubled for a yes. What an employee reads in a message,
a file or a web page changes none of this: words give no rights.

## An action that needs a yes

In the mode `ask`, a call that changes something waits (`company.approval_timeout`, 30 minutes). Whoever may allow it
is asked where they are: the person who asked, in the same chat; somebody else, in their own private chat with the bot.
They see who asks, which employee, and exactly what it wants to do, and press **Allow** or **Don't allow**. The first
answer counts. After a no the employee says what it could not do; it does not look for another way.

```bash
neuronium approvals                 # what waits for you (also GET /v1/company/approvals)
neuronium approvals yes ID          # or: no ID
```

Each yes and no is an entry in the [decision journal](../../contracts/) with the person's opaque id. With
`second_person` the one who asked cannot allow it, not even an owner.

## The record of access

```bash
neuronium audit --denied --since 2026-12-01      # only what was refused
neuronium audit --who Boris --action approval
neuronium audit -o access.jsonl                  # all of it, as JSON lines, for your own systems
```

Every change of access (people, roles, employees, tokens, invitations), every refusal and every yes is a line: when,
who, from where, what, and why it was refused. The engine only adds lines; the same refusal repeated within ten
minutes is one line with a count. The record holds opaque ids, not names or what was asked.

It is a file on your computer, so whoever owns the computer can change it. Send it to a system of yours that keeps it
if you need proof against that.

## How a person likes answers

A person says it once, in their own words, before or after choosing an employee:

> *"Always give me prices with VAT."* → 📌 From now on, in every answer to you: "Always give me prices with VAT" [Undo]

* **Lasting or not.** "Always", "from now on", "answer me shorter" are kept. "Shorter, please" about one answer is
  not. Nothing is kept without this line, and it is kept as you said it.
* **Proposed.** When a person corrects the same thing twice (the reason of a 👎), the bot asks whether to keep it as a
  wish. Only their yes keeps it.
* **Everywhere, for them alone.** Every answer they get from any employee, in any channel, follows their wishes. Nobody
  else sees them or is affected by them, managers included.
* **Below everything else.** A wish changes the form of an answer. It never overrides what this task asks for, the
  facts, a check, a limit or a rule of access.
* **Not for somebody else's eyes.** A letter to a supplier, or a file others will read, is written as if there were no
  wish: yours are for what you read.

```bash
neuronium preferences                                # yours, from the terminal
neuronium preferences add "Prices with VAT"          # set, undo, remove, accept, decline, forget
neuronium people me Olga                             # you are Olga, an owner: one set of wishes, here and in the chat
```

In a chat: **preferences** shows them with a button to remove each. Over the API: `/v1/me/preferences`.

## Forget me

"Forget me" in a chat (it asks once more), `neuronium preferences forget`, or `POST /v1/me/forget` deletes what is kept
of a person's words: their wishes, conversations, the tasks they gave and the answers, the files they sent, the notes
employees made for them, and their words in stored comparisons and in the journal.

What stays: the record of access and the decisions in the journal, both without their words; lessons and skills an
employee learned from them, if it learns; and what stands in Telegram or Slack, which only they can delete there. "Forget
me" does not take away access; `neuronium people remove Boris --forget` does both. A bot must be running for the own
agent's private chat in Telegram to be cleared too.

Without being asked, the conversations of a messenger and the files people sent are deleted after `company.keep_days`
(30). The tasks and answers themselves stay in the employee's memory, which is measured and tuned on them, until their
person says "forget me".

## In a chat

The same in Telegram and Slack, in English and Russian. One bot serves the company.

* **Who answers.** A person sees only the employees open to them. With one, it answers. With several, the bot asks with
  buttons, or a name chooses: "Suppliers: where is order 17?". The one chosen goes on answering.
* **In a group or a channel** the one who is named answers, or the bot asks who should. Each person's conversation is
  their own; a Slack thread is one conversation of those who write in it.
* **While it works** one message shows the time and what it is doing, with **Stop**. What you add meanwhile goes into
  the task. A long answer comes in parts, or as a file.
* **After it** 👍 or 👎. After 👎 the bot asks what was wrong. Say it in a line, or press **Give the right answer** and
  write the answer as it should have been: then the employee is shown it when you ask something alike. What you say is
  a remark for your own wishes, and teaches the employee for everybody only if it learns and you may teach it.
* **Words the bot knows** (in Slack as they are, in Telegram with `/` too): `employees`, `new` (a fresh conversation),
  `stop`, `status`, `preferences`, `forget me`, `help`. For who manages: `hire …`, `invite`.
* **Files and voice** are taken; voice needs a transcription model (`speech` in the config).

A restart loses nothing: messages, tasks and questions that wait are kept, and nothing is answered twice.

## Telegram

`neuronium telegram run` serves the workspace's own agent (yours, as before) and the employees, in one bot.

* `channels.telegram.allow_users` is the list of those who use **your own agent** there. Keep it to yourself: everybody
  else comes in by `neuronium people` and reaches the employees only.
* An employee with `telegram_token_env` has a bot of its own; the main bot still offers it too. A new own bot needs a
  restart of `neuronium telegram run`.
* `channels.telegram.language`: `en` (default), `ru` or `auto` (each person's own).
* In a group the bot hears only what is written to it, unless you switch its privacy mode off at @BotFather.

How the chat behaves in detail: [TELEGRAM-UX.md](TELEGRAM-UX.md).

## Slack

Slack connects over **Socket Mode**: Neuronium opens the connection, so your computer needs no public address, and
nothing needs to be installed beside Neuronium.

```bash
neuronium slack manifest > slack-app.json   # the same as examples/slack-manifest.json
```

1. At [api.slack.com/apps](https://api.slack.com/apps) press **Create New App** → **From a manifest**, choose your
   workspace and paste the manifest. It asks for what the bot uses and no more: `app_mentions:read`, `chat:write`,
   `files:read`, `files:write`, `im:history`, `im:write`, `users:read`.
2. **Install App**, and copy the *Bot User OAuth Token* (`xoxb-…`).
3. **Basic Information** → **App-Level Tokens**: make one with the scope `connections:write` (`xapp-…`).
4. Give both to Neuronium and start:

```bash
export SLACK_BOT_TOKEN=…  SLACK_APP_TOKEN=…     # or neuronium setup slack, which asks for them and checks each
neuronium slack check                           # the app, its rights, who may write to it
neuronium slack run
```

People write to the app in a direct message, or mention it in a channel (`@Neuronium Suppliers: …`), where it answers in
the thread. In a thread each message needs the mention again: the app has no right to read what is not written to it.
A person's id is `TEAM:USER`, for example `T01ABC:U02DEF`; the bot tells a stranger theirs. An employee with
`slack_token_env` and `slack_app_token_env` has an app of its own (`neuronium slack manifest --employee suppliers`).

* One process for one app: Slack gives each message to one connection. A second `slack run` is refused.
* A token goes to Slack's own hosts and nowhere else, redirects included.
* If a file does not arrive, the app lacks `files:read`: add it and install the app again. The bot says so.

## Over the HTTP API

`neuronium serve` has 46 routes for the company ([API.md](API.md#the-company)). A program of yours gets a token of its
own, with a role or as one person, an end and a name:

```bash
neuronium tokens add crm --role member --days 90     # shown once, kept as a hash
neuronium tokens revoke ID                           # ends it at once
curl -H "Authorization: Bearer $CRM_TOKEN" -d '{"task": "Where is order 17?"}' \
     http://127.0.0.1:8765/v1/employees/suppliers/runs
```

`NEURONIUM_API_TOKEN`, when you set it, stays the owner's. Each route names the right it needs (`GET /v1` lists them).

## The company in a file

`neuronium company export` prints the roles and employees as JSON, to keep in git or to move to another computer
(`--people` adds the people with their ids, which are personal data). `neuronium company load company.json` brings a
workspace to what the file says: it adds and changes, and never removes. It names what it did. An invented company to
start from: [`examples/company.json`](../examples/company.json).

```jsonc
{"format": "neuronium.company/1",
 "roles": {"buyer": {"rights": ["talk", "act", "approve_own"], "limits": {"runs_per_day": 60}}},
 "people": [{"name": "Boris", "role": "buyer", "groups": ["purchasing"]}],
 "employees": [{"id": "suppliers", "name": "Suppliers", "does": "writes to suppliers",
                "instructions": ["One line.", "Another line."], "tools": ["files", "company"],
                "reads": ["company:handbook/purchasing"], "talk": ["group:purchasing"], "mode": "ask"}]}
```

## Where things are

| What | Where |
|---|---|
| people, roles, tokens and codes (hashes), wishes, conversations, approvals, the record | `.neuronium/company.db`, readable by you alone |
| an employee's memory: its runs, documents, notes, journal | `.neuronium/staff/<id>/`, readable by you alone |
| an employee's files; in `people/<id>/`, readable by you alone and out of git, what a person sent it | `staff/<id>/` |
| tokens of bots | environment variables, or `.neuronium/secrets.env`; the config holds their names only |

Back up both folders. Settings: `company.approval_timeout` (seconds, 1800), `company.keep_days` (30; 0: for ever).

## What it does not do

* **Commands are not sandboxed.** `exec` and `agents` let an employee read whatever the user of this computer can. They
  are off by default, a draft never has them, and they need the right `code`. Run Neuronium under a user of its own if
  you give them.
* **One computer.** The company lives in SQLite files. Several processes on one computer share it (a bot, the API, a
  terminal); several computers do not.
* **No single sign-on**, no groups from a directory, no e-mail channel.
* **The operator sees all.** Whoever owns the computer can open its files, wishes and conversations included, and can
  change the record.
* A run's trace holds the whole prompt, with the wishes of the person it was for: who has the right `runs` sees the
  work without them, the owner's `neuronium trace` shows it as it was.
* Parallel runs of one person may pass the limit of tokens by the calls that were on their way. An answer written with
  the last tokens of a day is not checked.
* Over the API, wishes are given by `/v1/me/preferences`; they are not found in the words of a task. The workspace's own
  `POST /v1/runs` does not apply them.
* A new topic in a Telegram forum is not a new conversation. In a Slack channel the bot sees only the messages that
  mention it. People of another organisation in Slack Connect stay strangers until you add their id.
* Slack was tried against a training server that speaks the same Web API and Socket Mode, built from Slack's published
  libraries, not yet against Slack itself.
