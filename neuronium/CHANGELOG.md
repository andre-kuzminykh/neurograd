# Changelog

All notable changes to Neuronium are listed here. The project follows [semantic versioning](https://semver.org/);
until 1.0, minor versions may change the HTTP API and the storage schema, and every such change is listed here.

## Unreleased

### Added

* **39 services have steps of their own, and are connected by one command** (`apps/`, `connect.py`, `docs/APPS.md`; NG-1608).
  Google Sheets, Gmail, Drive, Docs and Calendar, Outlook, any mailbox, Telegram, WhatsApp, Slack, Discord, Notion, Airtable,
  Supabase, PostgreSQL, MySQL, SQLite, Redis, HubSpot, Jira, GitHub and others: a process could only send them raw requests.
  Each is a file of JSON that says what can be done there, field by field, in two languages; one of your own goes into
  `.neuronium/apps/`. `neuronium connect NAME` asks what the service needs, a sign-in through a browser included, keeps the
  secrets apart and checks them; `neuronium apps [NAME]` lists what there is; `GET /v1/apps`, `GET /v1/connections` too.
  The workspace has tables of its own (`tables`), with no service at all. Databases were tried on real servers, the rest on
  doubles: no action has been asked of a live account yet.
* **`{{$input}}` in a field of a step is all the rows that came to it**: ten rows go to a sheet in one request.
* **A workflow made in n8n becomes a process here** (`n8n/`, `docs/N8N.md`; NG-1703). `process new NAME --from FILE`, `flow show
  FILE` and `POST /v1/processes` take the file that n8n exports: its nodes become steps, its lines their order, what goes
  round becomes a group, its expressions and programs work as they are written; agents come with their memory, tools and the
  form of their answer. A report says of every node whether it is ready, needs a connection, is to be finished by hand or was
  left out, and in what it works otherwise than there; a node there is no step for stands in its place and stops the run when
  it is reached. Services by their names (mail, tables, messengers) have no steps yet. `POST /v1/processes/check` says what
  a plan or a workflow would be, and keeps nothing; `plan` makes a process, or its next version, over HTTP.
* **One bad row no longer fails an operation over all of them** (`skills/rows.py`, `papers.py`, `programs.py`; NG-1702).
  `on_error: "pass"` and a line `error` worked for steps made once for each row only. Now an operation that works on rows one
  by one lets the bad one go its own way, and a step that takes them all at once gives one row with the reason. What a step
  gives its tool is checked when the process is laid out; a process begun without a word begins with its sample and not with
  its own name; the form of an answer may be counted for the row; an agent's tools may be named by a pattern (`mcp__crm__*`);
  the tool `listen` writes down a recording. `process run --json` ends with 1 when the run failed, as `flow run` does.
* **A step of a process laid out by hand asks a model with your words, and an agent in it uses your steps as tools**
  (`agent/by_hand.py`, `skills/ir.py`, `skills/remembered.py`, `prompts.py`; NG-1703). Such a step was told what the engine
  tells its own agent: that the request was the name of the process and is to be answered in its language, what else the
  engine can do, lessons and similar tasks of earlier runs, with the words of other customers among them; and an agent's
  answer was judged by one or two more model calls. Now it is told what its person wrote (`system`, `prompt` or `task`), and
  costs the calls it makes. An agent works in the tool loop with exactly the `tools` it is given: names of tools, and steps:
  a request with all but the number filled in, a program, a group, a question to a person, another agent; the model fills in
  what stands there as `$fromAI('number', 'what it is')`. `talk` goes on with a conversation from run to run, by a key;
  `pictures` shows the pictures a row carries; `turns`, `check`, `mode` and `role` say how it works. After a stop an agent
  goes on inside the tool it was in. What asks whether a graph acts or reads the world now sees the steps inside its steps:
  a skill proposed by an agent could hide a tool that writes in a group.
* **Files pass between the steps of a process** (`attached.py`, `markup.py`, `skills/papers.py`, `tools/files.py`; NG-1703).
  A row could hold a text or a number, so a bill, a table or a picture stopped at the step that got it. Now a row carries a
  file as a card, formulas and programs read it (`$binary.bill`), `file.read` gives the rows of a table or the text of a
  document, `file.make` makes a CSV, a workbook, a page or a letter, `fs_open` and `fs_save` take files of the project and
  put them back. `html.pick` takes parts of a page by selectors, `convert` turns pages into Markdown, XML into records and
  back. Old files with Russian letters are read as they were written. A card made up by a text from outside opens nothing.
* **A process answers whoever began it, and remembers what it had** (`skills/rows.py`, `skills/remembered.py`; NG-1703).
  The step `answer` says what the run gives, while the steps after it go on: one row or all, JSON, a text, a page, a file, an
  address. `rows.new` lets through the rows that no earlier run had, or only what is newer than all before, so that a process
  run every hour does each thing once; programs keep notes from run to run (`$getWorkflowStaticData`). A step may begin its
  items at a pace (`pace`), put its result into a field inside another (`"gives": "message.content"`), handle the failures of
  several steps and let its own pass; a graph keeps what a person wrote beside the steps (`notes`).
* **One step for any service, and connections that sign it** (`tools/http.py`, `connections.py`; NG-1608, a part).
  `http_request` sends what a person laid out (a query, JSON, a form, parts with files), reads a list page after page, gives
  JSON as data and anything else as a file, and waits when the service asks for it. A connection stands in the settings under
  a name, its secrets in the environment: they go to its own hosts only, and are in no step, no trace and no error. A
  tool's risk may now depend on its arguments (`Tool.risk_for`): a request that reads is not asked about as one that writes.
  New event: `tool.waits`.
* **Steps inside a step** (`skills/flow.py`, `skills/runtime.py`, `agent/recursive.py`; NG-1703). A graph has no way back, so
  several steps could be repeated only as a skill of their own, which read nothing of the graph around it. A step may now
  hold a graph (`"graph": {"steps": [...]}`): it is run for every row or for so many at a time (`foreach`, `batch`), or the
  rows that leave it by one exit go round again until they are done (`again`, `max_iter`). The steps inside read those
  around them by their names, a row keeps where it is from through the walls of the group, and after a stop the run goes on
  from the part, or the time round, it was at. `rows.leave` gives a group several exits. A step can be switched off
  (`off`), take only the first row (`once`), or never give nothing (`never_empty`). A step laid out in a file with
  `"on_error": "pass"` was refused; a list from a branch that was not taken was the text "{{step}}"; both are mended.
* **A process can be put together by hand from operations** (`skills/flow.py`, `rows.py`, `programs.py`, `form.py`,
  `docs/BY-HAND.md`; NG-1702). A graph passed one value from step to step, so a list had to be taken apart and put together
  by every step. Now what passes is read as rows: a step runs for each (`"foreach": "$input"`), a condition sorts them into
  exits (`"after": "sort.big"`), and seventeen operations set, keep, split, sort, join and count them with no model call. A
  row knows which row of an earlier step it came from, after a stop too. A row that fails goes by the edge `error` or on with
  its reason, a step is tried again after a growing `pause`, takes rows in batches, and a list longer than a step may take is
  an error and no longer cut in silence. A step that asks a model may name the form of its answer: code reads, mends and
  checks it, and asks once more. `process new NAME --from FILE` and `process propose NAME --from FILE` take such steps; a
  run has limits of its own (`processes.max_…`) and costs the model calls its steps make, no more: nothing plans it, and
  no model judges it without a checklist. The database is schema 5. New events: `output.reformed`; `op.end` has a `note`.
* **Formulas and programs in the steps of a process** (`script/`; NG-1701): `{{= $json.price * $json.count }}` in any text,
  `= $json.total > 100` as a condition, and the operation `script` over all rows. It is the everyday part of JavaScript with
  its dates, patterns and helper functions, read and run by an interpreter of our own that reaches nothing but what it is
  given: no file, no network, no Python. It is held to a number of steps, to time and to memory; a program, and a pattern
  that may search for ever, run in a process of their own. Its results were compared with a widely used JavaScript engine
  and evaluator: 11,794 of 11,813 formulas give the same; the tests keep 268 cases of our own.
* **A run whose process died goes on from the step it had come to, whichever way it worked** (`progress.py`,
  `skills/runtime.py`, `engine.py`, `agent/recursive.py`, `store.py`; NG-1501). Only the tool loop could be gone on with;
  a plan, a skill or a process began again and did twice what it had done. Now the state of every operation, and of every
  item of a list, is written as it changes, and the graph's shape with every rebuild. `neuronium resume`,
  `POST /v1/runs/{id}/resume` and ▶️ in a chat go on with any run that stopped: what was done stays done and is read by
  what comes after, a list goes on from its item, sub-agents, skills and processes inside a step go on as the runs they
  were, a step repeated until it is right keeps its count, and what is left of the time and the calls is what was left.
  A call that only reads is made again. **An action that began and never answered** is neither repeated nor called done:
  a person is asked whether it was done, in a plan, in a process and in the tool loop alike; where nobody answers, a
  graph stops there, and the loop is told that nobody knows. The page draws one graph that goes on, says how long it had
  stood and does not count that as work. The database is schema 4: an older one is backed up and migrated when it is
  opened. New events: `graph.resumed`, `op.unfinished`; `run.resumed` says what the run goes on from (`kept`).
* **The tool loop works by a list of steps, and what is ahead is seen before it begins** (`agent/steps.py`,
  `agent/loop.py`, `opgraph.py`, `web/`, `channels/common.py`; NG-704). A plan shows its steps; the tool loop decided one
  turn at a time, so only what it had done was seen, and in a long task its model lost parts of it. With the `steps` call
  its model keeps the list: what is done, what it does now, what is ahead, and why the list changed. The page draws every
  step as a chapter with what was done for it, "Step 2 of 5", with those ahead after it; a changed list is a rebuild with
  its reason, and a dropped step stays where it stood, struck through. The status in Telegram and Slack says "Step 3 of
  7" and lists the steps, the terminal names the one it is at, `GET /v1/runs/{id}` has the list. The list outlives a
  summary of the history and a crash. It is read as it was meant (JSON as text, plain lines, other words for the
  states), a step that was done stays done, and two worked on at once are refused. Sent with a tool's call, it costs no
  request. It is offered where a list can help: to a long task from the start, to any other from its third turn. Offered
  always, it made a small local model write a needless list before 3 of 12 short tasks, a request each; by this rule
  before none, as with the list off. `harness.steps` false leaves it out.
* **The page of the graphs in a new look, with a second view: files** (`web/`, `docs/WATCH-UI.md`; NG-1405). The graph of
  operations is read as a text: chapters for the preparation, the work, the check and every rebuild, named by its reason;
  a light runs round what works and along the way it came. *Files* shows the project's folder as a living map: what the
  task reads lights up as it is read, a trail joins it, what it writes gets a ring; beside it the tree with a search, and
  a press opens a file as a paper (Markdown, tables, code, pictures). A question to the person opens by itself, answers
  are drawn as Markdown, a step names what it takes and its files. Everything the page did before stays: live and as one
  file, the time line, approvals, words added on the way, sub-agents inside their steps, two languages, a phone.
* **The files and pages a task goes through** (`files.py`, `opgraph.py`, `tools/base.py`; NG-1404). Every call now says
  which files of the project and which pages of the web it reads, writes, sends or found: a file tool by its arguments,
  a search (in files, in memory, in the company's knowledge, on the web) by what it came to, a command by what it
  changed. The graph of operations keeps them (`file` patches): what is being read at a moment, by which step, how
  often, what was not there. `GET /v1/files` gives the project's folder as a graph (its files and the links between
  them: a name in a text, a Markdown or wiki link, an import), and `GET /v1/files/content` reads one: a text, a
  picture, or what the file is. Both are the owner's only; what begins with a dot, folders of dependencies and
  anything outside the project are never shown, and secrets in a text are masked.
* **The work as a live graph of operations** (`opgraph.py`, `web/`, `cli_watch.py`; NG-1402, NG-1403). Everything the
  engine does for a task is an operation of one graph, whichever way the task is done: what it recalled, the plan and
  its steps, each turn of the tool loop and its calls, sub-agents with graphs of their own inside their steps, the check,
  a question to a person, the answer, the lesson kept. The graph is rebuilt as the work goes, and each rebuild says why,
  what it added and what it dropped: a repair, the next part of a long plan, a person's words, a check that found
  something missing, a skill that failed. `neuronium watch` opens it as a page: live, with a time line to any moment,
  approvals and questions answered in the node that waits, words added to the work, the answer rated.
  `neuronium watch RUN --html FILE` makes one file that plays the work again with no server; `--text` prints the graph as
  lines. Runs of other processes (the bot, a terminal) are live there too. The page is one file with no libraries and no
  request to another host; the server gives it at `GET /watch`, and the graph itself at `GET /v1/runs/{id}/operations`
  and `…/operations/stream`, as patches any interface can draw. The events say more for it: `graph.start`,
  `plan.extended`, `plan.revised` and `repair` carry the graph's shape, `op.items` and `op.item` a step over a list,
  `loop.turn`, `loop.call` and `loop.called` the calls of a turn.
* **The graph of operations in Telegram and Slack** (`channels/common.py`, `channels/telegram.py`; NG-1402, NG-1403). The
  message that says what a task is doing is now drawn from the same graph as the page: a plan's steps done, working and
  to come, a step over a list with its count ("2/3"), each sub-agent under its step with what it is at, calls that go
  on at the same time each on its own line, the other ways being tried, and every rebuild with its reason. It used to
  know one "current step" at a time. A task continued with ▶️ starts with the steps it had. Under an answer that took
  more than one call, and under a failure, 🕸 **Graph** sends the run as one HTML file that plays the work again in a
  browser, with the graph in numbers and in lines as its caption.
* **A plan goes back to work after a failed check** (`agent/recursive.py`, `skills/runtime.py`; NG-1401). An answer that
  fails its check was only reworded, with no tool to call, unless the tool loop had written it: asked for a figure that
  no step had looked up, the rewording made one up. Now the planner reads the plan that ran, its results and what the
  check found wanting (`plan.amend`), and adds the steps that are missing; they join the same graph, and the new answer
  is checked anew. `harness.check_rounds` is 1 by default (it was 0) and counts for plans and for the tool loop; with 0
  a failed answer is reworded, as before. A step that wrote a file or sent something is not done again, and a skill made
  of such a run keeps the steps that acted.
* **Other ways: the same task done again, each time differently, and the best answer kept** (`learn/ways.py`,
  `Engine.ways`; after Harness², [arXiv 2610.14224](https://arxiv.org/abs/2610.14224)). From the record of a finished
  run: one change of the method and one of the knowledge, each citing a step of the record (`ways.propose`); each
  tried alone as a sub-run (`kind: try`); what each did, `helped`, `hurt`, `no effect` or `confounded`, and adopt,
  merge (one more try) or keep (`ways.compose`); the answers left compared blind, by the critic (`ways.choose`). The
  result is a run of its own; the first is not changed. A try only reads (the new shadow mode `_shadow: "look"`, which
  reads the network within the permissions); a run that acted, runs still, is a sub-run or had no model is refused.
  It costs up to three more runs and starts only when asked: `neuronium ways [RUN]`, `/ways` in `neuronium chat`,
  `POST /v1/runs/{id}/ways`, 🔀 *Try other ways* in Telegram after 👎 and under a failure. Its lesson, and the
  settings that won as a harness arm (with `learn.explore`), are learned only when a person rates the answer good.
* **AI employees for a company, and the people who use them** (`docs/COMPANY.md`; NG-1301…1345). An employee is a
  name, what it does, its instructions, one of the config's `models`, its tools and skills, a folder, what it may read,
  how its actions are allowed, who may talk to it and who approves. It works in a memory of its own; what one person
  tells it is not there for another. People have an id in each channel, a role (owner, admin, member, guest or your
  own), groups and limits for a day; nobody is known by default, and a guest reaches only the employees opened to guests
  (`talk`: `team`, everybody but guests, when nothing else is said). One pure function, `access.decide`, says allow, ask
  (whom) or no (why) for every surface; every change of access and every refusal is a line of a record that is only
  added to. Nobody hands out a right they do not hold, nor steers an employee that does alone what they may not do.
  Invitations and API tokens are kept as hashes. A manager describes an employee in words and accepts the draft. Each
  person's wishes about answers ("prices with VAT") are kept with an undo, proposed from their repeated corrections,
  applied to every answer they get, never to a letter written for somebody else, and shown to nobody else; "forget me"
  removes what is kept of them. A letter to somebody outside is signed as the company, not with the employee's name.
  `neuronium employee | people | roles | tokens | audit | approvals | preferences | company`.
* **The company over the HTTP API, and named tokens** (`docs/API.md`, "The company"; NG-1315, NG-1318). 46 routes:
  employees and work with them (`/v1/employees/{id}/runs`, its stream, say, cancel, feedback), approvals, one's own
  preferences, people, invitations, roles, tokens, the record. A token has a name, a role or a person, a day it ends and
  can be revoked; it is shown once and kept as a hash, and `NEURONIUM_API_TOKEN` stays the owner's. Every route names
  the right it needs (`GET /v1` lists them under `rights`); one that names none needs `workspace`.
* **The company in Telegram** (`docs/COMPANY.md`, `docs/TELEGRAM-UX.md`; NG-1335, NG-1341…1345). `neuronium telegram
  run` serves the employees beside the owner's own agent: everybody sees the employees they may talk to, picks one with
  a button or by its name ("Suppliers: where is order 17?"), and in a group the one who is named answers. An action
  that needs a yes is asked in the chats of those who may give it. A manager hires in words ("I need someone who answers
  suppliers" → a draft → Create), invites with a link, changes and switches employees off from their cards. Wishes about
  answers are kept with an undo, in the owner's own agent too. A person whose role does not allow the workspace never
  reaches the own agent, its settings or its buttons. An employee may have a bot of its own (`telegram_token_env`).
* **The company in Slack** (`docs/COMPANY.md`, "Slack"; NG-1320…1330). `neuronium slack run` brings the employees, and
  the workspace's own agent, into Slack over Socket Mode: the computer needs no public address, and nothing is installed
  (the WebSocket is Neuronium's own, on the standard library, through an HTTPS proxy too). Direct messages, and mentions
  in channels answered in the thread, where a thread is one conversation; a live status with Stop, approvals by buttons,
  files both ways, voice clips, long answers in parts or as a file, 👍 and 👎, and the employee chosen with a button only
  the asker sees. `neuronium slack manifest` prints the app to paste at api.slack.com, with the rights it uses and no
  more; `slack check` says what is missing; `neuronium setup slack` does it by questions. An employee may have an app of
  its own (`slack_token_env`, `slack_app_token_env`). A token goes to Slack's own hosts and nowhere else.
* **Your wishes in the terminal** (NG-1340…1345). `neuronium run` and `neuronium chat` answer by the preferences of the
  person at this computer, once there is a company here; a lasting wish said in the chat ("always give me prices with
  VAT") is kept with a line that says so and the command that takes it back.
* **An employee on your own open model** (`docs/OWN-MODELS.md`; NG-1350…1353). `neuronium employee export` writes one
  employee's accepted work and corrections as training data (secrets and the workspace's place out, personal data
  masked, kept or left out by your choice), `compare` gives the old and the new model the same accepted work and your own
  cases, `model` switches only when the new one did not do worse (or by force, with a reason, in the journal), `rollback`
  takes it back. A model knows the answers it was trained on, so an export keeps a fifth of the questions back
  (`--hold-out`), and a comparison takes only what never went out. In a chat, 👎 takes the right answer too (**Give the
  right answer**), which teaches a model more than a remark. `examples/letters.py` is invented work to try the whole path
  with; the page says what a Qwen3-0.6B made of it on a CPU.
* **A model says how work is done on it** (NG-1304). An entry of the config's `models` may have `harness` settings and
  `roles` of its own, for the runs on it: a small model can do the work without judging its own answers
  (`"harness": {"verify": false}`), or have them judged by another (`"roles": {"critic": {…}}`). And a run that is
  offered no tools is not told how to use them: the tool loop's instructions are a tenth as long, and the folder and the
  system it runs on are left out.
* **What belongs to one person, and a gate beside the permissions** (the engine's side of AI employees; NG-1307, 1311,
  1312, 1345). A run may carry whose it is (`harness._person`): its notes, episodes and cases are found only in that
  person's runs, another person's files in `people/<id>/` and another run's spilled outputs are not there for its file
  tools, and its feedback stands in the journal under their opaque id (`feedback(actor=)`). `ToolRegistry.gate` is
  asked about every call before the permissions: it may deny a call or turn it into a question to named people, never
  loosen the permissions. `harness.max_total_tokens` ends a run at a number of tokens, with an answer from what it
  has. `Journal.forget` blanks a forgotten person's words in the journal and keeps the decision.
* **A run may work with its caller's tools, instructions and model** (`docs/API.md`, "Your tools and your model";
  NG-1201…1206). A product that embeds the engine gives `POST /v1/runs` (or `engine.run`) the descriptions of its own
  `tools`, and answers their calls while the run goes on: `tool.request` and `model.request` on the stream, `GET` and
  `POST /v1/runs/{id}/calls/{call}`. `toolset: "caller"` leaves nothing of the engine's own in the run (no files,
  commands, skills, memory or project files); `instructions` go into the system message of every kind of call and to
  its sub-agents; `model` names one of the config's `models` or is the caller's own (`{"by": "caller"}`), so the engine
  needs no model key and no way out to the network. The engine asks nobody about a caller's tool: its caller does, and
  the time its people take is not the run's. `record: false` learns nothing from a run. New routes: `…/say` (what the
  person adds while it runs, `Engine.steer`) and `…/forget` (`Engine.forget`: a run deleted with everything kept of
  it). A continued run's stream no longer ends at the end of its first attempt.
* **An answer that fails its check goes back to work with the tools** (`harness.check_rounds`, NG-1207; 0 by default,
  so nothing changes unless it is set). In the tool loop the check used to be followed by one rewrite of the text,
  with no tool to call: a figure nobody had looked up or a file not written stayed missing. With `check_rounds: 2`
  what the check found goes into the same conversation and the loop works on, twice at most (`loop.sent_back`); the
  verdict on the answer it ends with is the run's own, so no answer is checked twice.
* **A person's no is final** (NG-1209). The check of an answer is told which calls a person did not allow, so an
  answer that says plainly what was not done passes, and nothing goes back to work over it: with `check_rounds` the
  person was asked about the same letter again. A caller says it with `"refused": true` in its tool's answer; the
  engine's own approvals count the same.
* **The check reads the whole answer** (NG-1210). The verifier and a checklist's judge were shown the first 12,000
  characters of a result with an ellipsis after them and not told of the cut, so a longer document that did all the
  task asked was judged unfinished. They now read it whole where their model has room (a third of its
  `context_window`; 48,000 characters when it is not said); a longer one loses its middle, not its end, and the judge
  is told.
* **A call cut at the output limit is asked for again smaller** (`loop.cut`, NG-1211). A turn that reached the limit
  in the middle of a call was run as it came, half a file written, or asked again five times unchanged. Now none of
  its calls is made, the model is told the limit and to send less at once, and after three such turns the loop answers
  from what it has. A caller's model says it with `"cut": true`.
* **What a tool returned stays whole while there is room** (NG-1212). Old results were cut to 600 characters four at
  a time however much of the window was free, so an agent could not see a document it had read six calls before.
  They are shortened only past 0.6 of the transcript's limit (60,000 tokens at most), and keep up to 5,000
  characters. A provider's count that covers only the uncached part of a prompt no longer hides its size.
* **Neighbouring reads run together beside a call that acts** (NG-1213): one write in a turn made every read of it
  wait its turn.
* **A sub-agent reports to the agent above it** (NG-1214): each fact with where it is from, what was not found, what
  is uncertain, and no account of its steps.
* **Sub-agents that only look things up work at the same time** (`delegate` with `read_only: true`, NG-1208). Such a
  sub-agent is granted only the tools that read, so several of them in one turn run side by side instead of one
  after another; `child.start` says `read_only`.
* **A message written while a task runs goes into it** (`docs/TELEGRAM-UX.md`, section 6, after a look at how
  agent products and papers handle it: steer at the next boundary, an addition said with the whole task, plan
  repair rather than replanning). `Engine.steer` adds what the person says to a running run tree (`Budget.said`,
  `person.said`): each tool loop reads it before its next request (a `human` node in its graph; a final answer
  given as it came is not the end), the top plan at the boundary between its steps, where the steps not started
  are dropped and the rest is planned with it (purpose `plan.revise`, `plan.revised`, the graph's `edits`); a plan
  made after it is made for the task with it, and the one-call fast path hands the task on
  (`fast.escalated`, `person_added`). The answer is checked, the run recorded and a skill made for the task with
  every addition some part read (`task.amended`). `Engine.unsay` takes one back, `Engine.heard` says which were
  read, `Engine.resumable` whether a stopped run can go on. In Telegram: "➕ I will take this into account" with
  ⏭ *Separately* and 🔄 *Start over with this*; what the run did not read becomes a task of its own; ⏹ answers
  with what was done and ▶️ *Continue* (`Engine.resume`), which takes what was added and not yet read with it.
  `channels.telegram.steer` (true) turns it off; `telegram.db`'s updates gain the status `steered`.
* **The Telegram bot's interface, steps two to four** (`docs/TELEGRAM-UX.md`). Under an answer: 👍 and 👎 (the
  next message is a comment on the run, kept with the rating, and 🔁 redoes the task with it; *Skip* rates
  alone), 🔁 *Another model* when the config lists `models`, 🧩 *Make a skill* under a run worth repeating (two
  steps or more in a plan or the tool loop, passed), 🗑 under an answer whose run the engine learned a skill from,
  🔁 *Try again* under a failure. The status has ⏹ *Stop*. A chat is one conversation until 🆕: the latest
  exchanges word for word and a summary of the older ones, made a few turns at a time, within
  `channels.telegram.context_tokens` (6,000); `history` is now 20 by default (was 3). A reply to an earlier
  message gives the run that message; a question asked with choices shows them as buttons; a chat without the
  bottom keyboard gets it once in a line of its own. `Engine.skill_from_run` makes a provisional skill of a past
  run, for the task a conversation asked for (purpose `distill.task`); `Engine.summarize_chat` summarizes a
  conversation (purpose `compact`); `Agent.crystallize_run` takes `task`. `telegram.db` gains
  `history.files` and `outbox.buttons`, added to an old file when it opens.
* **The Telegram bot's interface, first step** (`docs/TELEGRAM-UX.md`). Two buttons stay at the bottom of the chat,
  🆕 New conversation and ⚙️ Settings; the settings are one menu (model, tools, skills, folder, actions, memory),
  each screen with ⬅️ Back; `/settings`, `/model` and `/mode` with no word open them too. A chat's mode is kept
  across a restart. ▶️ beside a skill in `/skills` uses it: its card says what it does, the next message runs it,
  or it runs as it is. `/new` also forgets the files waiting for a task.
* **Several models to choose from.** The config's `models` names models a run may take instead of `model`, each with
  a `note`; a run's `_model` names one, which stands in for `model` under the roles' own sections (inherited by
  sub-agents, kept with a continuation). `Router.for_role`, `settings`, `params`, `vision` and `for_purpose` take
  the name; `Engine.model_name` too. No model is named in the code: the owner lists theirs.
* **A chat's tools, skills and folder, with buttons.** In Telegram, `/tools` and `/skills` list checkboxes, eight
  a page with ◀️ ▶️, and `/folder` walks the project's folders, into subfolders and up, to choose the one the chat
  works in (`/folder <path>` and `/folder off` in words); only an admin changes them. The engine holds a run to the
  choice: `_tools_off` and `_skills_off` take tools and skills out of the fast path's listing, the plan, the tool
  loop and every sub-agent (a call named all the same is refused, "the person switched it off for this chat"), and
  memory switched off is not read unasked; `_within` keeps memory's documents to the folder's files in
  `memory_search`, `memory_ask` (GraphRAG's hits, walk and names alike) and the snippets a run sees, while notes
  stay. The run is told what is off and which folder it works in; a file sent to the chat is saved in that folder,
  and 📚 reads the folder into memory in the background. `Search.hybrid` and `GraphRAG.retrieve` take `within`;
  `DataGraph.count_in` counts a folder's documents.
* **Pictures reach a model that sees them** (NG-905). With `vision: true` in the loop's model or role section,
  `fs_read` of a PNG, JPEG, WebP or GIF shows the picture to the tool loop's model: an `image_url` part with a
  `data:` URL for OpenAI-compatible servers (in a user message after the tool's answers, since the chat API takes a
  tool's answer as text only), an `image` block inside the `tool_result` for Anthropic. A model without `vision` is
  refused with what the file is, as before; a plan's step is told that pictures are shown in the loop only; a
  picture over 3.75 MB is refused with a hint to make a smaller copy. A request for a role without `vision` (a
  check, a cascade) carries the picture's name instead of the picture. A picture counts in the transcript's size;
  those of old turns give way to a line that names them, with the old outputs, and a compaction asks the model to
  describe the pictures it takes out. The trace names a picture and its size, never its bytes. A Telegram photo
  for a model that sees goes to the tool loop, and the task says to read it. **Storage:** schema version 3 keeps a
  message's pictures in the transcript (`transcript.images`), so a continued run shows them again; an older file
  is backed up and migrated when opened.
* **The project's instructions reach the tool loop.** The files `harness.instructions` names (`AGENTS.md` and
  `NEURONIUM.md`) in each folder from the repository's root down to the project's folder end the loop's system
  prompt, the root's first and the nearest last, which wins where two differ; read once a run, the same for every
  task of a project, so the prompt cache keeps serving them. `harness.instructions_chars` (32,000) bounds them, the
  nearest kept whole first; `context.instructions` names the files. Plan mode does not read them yet.
* **The loop knows the date and where it works.** Its first user turn states today's date, the day of the week and
  the time zone, the working folder, the system and the permission mode, after the context and before the task, so
  the system prompt stays the same from day to day. A run that goes on for an hour is told the date and the time in
  a message at the end, at most once an hour. A Telegram chat passes its own mode. `harness.environment` false
  leaves the lines out; the τ²-bench driver does, since its policy names a date of its own.
* **Subscriptions to the agent's events** (`loop_hooks` in the config, `engine.loop_hooks` in code). Code between
  the model and the tools may refuse a call with a reason the model reads, ask a person even where the permissions
  allow it, rewrite the arguments, change what the model reads of a result, send the loop on for another turn
  (`hook_continues`, 3), add a reminder to one request without touching the cached prefix, and look at the
  transcript before it is compacted; in the tool loop and in a plan's tool steps alike. The first refusal wins; a
  subscription that fails is passed over unless it is required, and then the safe answer holds (`hook.*` events).
* **The store names its shape and migrates.** `meta.schema_version` says which version of the schema a workspace's
  database has. An older file is copied first (`neuronium.db.v<n>.bak`) and brought up step by step, each step in
  a transaction; a file written by a newer Neuronium is refused with a sentence instead of being written into.
* **The loop can ask the person, and goes on while it waits.** `ask_person(question, options?, wait_seconds?)` asks
  through the approver. With the API's queue or a Telegram chat the run waits up to `wait_seconds` (else
  `harness.ask_wait`, 120), then goes on with an assumption it names, and an answer that comes later reaches the
  loop's next request as the person's message. Questions still open when the loop ends are withdrawn (the API marks
  them `withdrawn`; the chat's next message is a task again); the terminal is asked and waited for, as before. A
  shadow run asks nobody. Offered to a run's top loop when someone can answer; `harness.ask_person` false turns it
  off. A plan's `human` step asks the same way and fails, its question withdrawn, when nobody answers in the wait.
* **A run says what it changed in the working folder.** The run's answer (`changes`), the `workspace.changes`
  event, `GET /v1/runs/{id}/changes` and a line of the CLI list the files added, modified and deleted by any tool of
  the run's tree, `shell` included, with the lines `fs_write` and `fs_edit` added and removed; a failed run's too.
  The folder is walked just before the first call that may change it and at the end, so a run that only reads
  never walks it; `.git`, `.neuronium`, `node_modules`, virtual environments, caches and build output are skipped,
  and a walk stops at 20,000 files (`complete: false`). The coding-agent tools now list their changes with the same
  walk. `harness.changes` false turns it off.
* **A loop step survives a passing failure.** When a request's own retries are spent on the network, a rate limit or
  a server's error, the tool loop asks its step again, up to `harness.step_retries` times (5), with a growing pause
  a cancel ends (`step.retry`); a refused key or request is not asked again. `ModelError` now carries the
  provider's `status` and whether it is `transient`.
* **`fs_edit`: change an exact piece of a file**, not the whole file. `old` must occur once (or `replace_all`);
  the answer is the changed lines with three around them; the file keeps its encoding and its line endings (CR LF
  stays CR LF though the model writes LF).
* **A run goes on after its process died.** The tool loop writes its conversation before every request to its
  model (`transcript`, on the disk before the request leaves: what the model saw is what is written), and each call
  that may act before it runs and after it returns (`tool_calls`); a root run names its process and the time by
  which its budget ends. When `neuronium serve` starts, a run whose process is gone is marked `interrupted`.
  `neuronium resume [run]` and `POST /v1/runs/{id}/resume` go on with it, or with a failed or cancelled run of the
  loop, under the same run id: every call of the last turn gets its answer (the result written; a read made again;
  `TOOL_OUTCOME_UNKNOWN` for a call that acts and started but did not finish; `TOOL_NOT_STARTED` for one never
  begun), and the run keeps its settings and its caller's grant of tools, with a new budget. `resume.auto`
  continues interrupted runs when the server starts, and a continuation that dies before it finishes a turn is not
  continued by itself again (`resume.max_auto`, 3). What a screen shows is kept in the transcript as its status
  line only. A subscription's reminder is now recorded with its text (`hook.reminded`).
* **Read before you change.** In the tool loop, `fs_write` over a file that exists and `fs_edit` are refused when
  the run has not read the file, or when it changed after the read (a command, a person); the check comes before
  anyone is asked to allow the call (`tool.refused`). New files, appending, plans and shadow runs are as before;
  `harness.read_before_edit` false turns it off.

* **Computer Use, off by default** (`desktop` in the config; [docs/COMPUTER-USE.md](docs/COMPUTER-USE.md)). The
  agent works in the desktop applications a workspace names, through eleven `desktop_*` tools of the registry
  (contract `neuronium.desktop/1`). Code checks each operation twice, by the workspace's policy and again by the
  local runtime: the session the person allowed on that computer, the latest observation of the window and its
  freshness, the person's own input first, the person's yes for an action that sends (bound to that exact action),
  limits, and a stop that is final. It acts once, observes again and verifies the effect; an effect that may have
  happened is never repeated blind. Each command and outcome is an event of the run, each answer of the person a
  journal entry. `neuronium desktop status | stop | reset | demo`: the kill switch from any terminal, and a demo on
  a mock desktop. No real desktop backend ships yet. The person's questions are asked at the computer's terminal,
  opened once to read and once to write (one text-mode handle to do both is refused by any terminal, which made
  every answer a no nobody was asked for); tests type the answers into a pseudo-terminal.
* **What a screen shows is not kept.** A tool marked sensitive (the desktop's) is read whole by the model, while
  the trace, the realized graph, the evidence a check reads and a compacted loop's summary keep only the status it
  wrote; such output is never spilled to a file, and a fault of such a tool keeps only its kind (`KeyError`), not
  its message.

### Security

* **A web page could call the API of this computer.** Without a token the API answers whoever reaches it from the
  computer itself, and a page of any site, open in its browser, does: it could start a run or change the config with a
  plain form or `fetch`, also under a host name of its own that points to 127.0.0.1. Without a token, a request with an
  `Origin` that `--cors` does not name, or with a `Host` that is not this computer's, now gets 403.
* **A pattern or a link no longer leads the file tools out of the workspace's folder.** `fs_read` kept to the folder,
  but `fs_list` and `fs_grep` with `..` in the pattern, or through a link inside it, listed and read the files of the
  folder beside it.
* **A permission rule about a subject reads the argument the tool has.** `http_get:https://docs.example/*` is matched
  against the call's address, but any argument of the right name decided it: a call with an allowed address in `path`,
  which `http_get` does not have, opened any `url`. Arguments a tool does not declare no longer count (a tool that
  declares none, as some MCP servers' do, keeps them all).
* **Tools no longer read or change Neuronium's own folder.** `fs_read` read `.neuronium/secrets.env`, and
  `fs_write` could rewrite the config's permissions: a prompt injection had the keys and a way to allow itself
  anything. The file tools and a coding agent's `folder` now refuse `.neuronium`, but for the run's spilled
  outputs. `shell` and `python` can still read it until the sandbox is in. `fs_grep` skipped every file when the
  workspace itself sat under a folder named like `build` or `dist`; it now looks only at the path under the search.
* **`shell` and `python` no longer see the process's secrets.** `shell` passed its whole environment and
  `python` inherited it (`-I` drops only PYTHON* variables), so code a model wrote could read and print the
  provider's API key. They now get a short list of harmless variables, `NEURONIUM=1` and those
  `harness.shell_env` names; a name that looks like a secret never passes, even named there (`tool.env_refused`).
* **What a command leaves behind is stopped.** A command that left a process in the background held the output
  pipe open: the call waited for its timeout, said it timed out, and the process lived on; at a timeout, what the
  command had started lived on too. Each command now runs in a process group of its own with its output in files,
  returns when it ends, and the group is stopped after it or at the timeout.

### Changed

* **A lesson and an edit name what showed them.** Reflection returns `when`, `text` and `evidence`; a lesson without
  evidence is dropped (`learn.lesson_dropped`), `when` leads its text in the playbook, and no lesson at all is a good
  answer. The optimizer may keep an instruction as it is and say why (`learn.kept`).
* **A model is told whose no it was** (NG-1317). After a person's no, a tool's answer said "change permissions or approve
  it", and an employee told somebody who can allow nothing that "it needs your approval". The answer now says that a
  person was asked and said no, that nobody answered in time, or that the rules changed meanwhile, and whether whoever
  gave the task could allow it at all. It names nobody.
* A learned skill's name comes from the task without what was added to it while it ran.
* ⏹ and `/stop` in Telegram answer "⏹ Stopped. Done so far: …" (or "Stopped before anything was done") in place of
  "The task failed: cancelled …".
* **From the owner's test of the buttons in Telegram (19.12).** Asked "which phone?" while it ran, the person said
  "iPhone 9"; after 👎 and 🔁 Redo the task ran again without it and the bot chose another phone. A turn now keeps
  the answers its run was given, so Redo, Try again, Another model, the conversation and a skill made of it read
  them. The same answer, prices from three shops found by a skill learned from the tool loop, had no link at all:
  the linker looked at the top run's own web calls only, and now reads the pages its sub-runs read too
  (`Agent.web_reads`). The status said "Step: procedure" for such a skill; it now says which skill is used.
* **A question about something current is looked up, not refused.** Asked for today's weather in Telegram, with
  web search set up, the fast path's responder answered that it had no access to current information, and the
  planner with its search was never asked. The responder is now told the names of the agent's tools and that
  anything that changes over time is a lookup, so it hands such a task to the planner; an answer that says it has no
  access, in English or Russian, goes to the planner whatever the model wrote (`fast.escalated`, `no_access`).
  Asked what it can do, it answers from those tools.
* **A plan answers in the person's language.** A Russian question about the weather was planned, and the last step,
  whose instructions the planner wrote in English, answered in English. Each step of a plan is now given the
  person's request, for its language only, and writes in it.
* **The Telegram status lists the plan's steps.** In place of "Planned 3 steps", the steps themselves by number,
  each marked done (✅), running (▶️), failed (⚠️) or to come (▫️), and under them what is being done now, with
  a mark for its kind (🔎 a search, 🌐 a page, 📄 a file…); without a plan, the actions taken are numbered. A
  sub-agent's own plan stays one step of its parent's.
* **An answer reads well in Telegram.** The task's context asks for the main point first in one bold line, short
  paragraphs and lists, and no tables; a Markdown list's marks become "•", a table one line a row with its header
  bold, and a rule line goes.
* **A plan knows today's date.** Asked for today's weather in Cyprus on 18 December, a plan took summer's +32°C
  from the search results: only the tool loop was told the date. The planner, the fast path's responder and each
  step of a plan are now told it too (`harness.environment` false: none, as the τ² driver sets).
* **A file sent with a short question is answered in the person's language.** A PDF sent with "что тут" was
  summarized in English: the bot's own English note about the file outweighed the two Russian words. A channel
  now gives the run the person's own words (`_request`, private) for the language of everything it writes, and a
  wide table in an answer becomes a card a row in Telegram (its first cell bold, each other cell after its
  column's name).
* **A request to find something goes to the planner, and the responder no longer copies its earlier answers.**
  "Find everything about" a company was answered "there is no information in the data given; search LinkedIn",
  with `web_search` among the tools: a task that asks to find, search or look something up (English or Russian)
  now skips the fast path (`fast.skipped` reason `lookup`), and an answer that there is no information goes to the
  planner (`fast.escalated` reason `no_info`). Asked what it can do, the bot gave the same general answer each
  time, copied from its first one: the responder no longer sees similar past tasks or the agent's own episodes.
* **A plan that found nothing searches the web after all.** "Find everything about" a company could be planned as a
  look in memory, which held nothing, and the answer was that there was no information. A plan whose answer is
  that nothing was found (or that it has no access), where `web_search` or `http_get` may be used and no step used
  them, now goes on in the tool loop, which searches, reads and searches again (`solve.retried` reason
  `found_nothing`; `harness.search_after_all` false: off). Telegram's status then lists the loop's actions.
* **An answer from the web links each fact to its page.** An answer about a company listed eight facts and named
  its two sources only at the end. The chat style, the research rule and the tool loop told to search ask for a
  link right after each fact; an answer drawn from `web_search` or `http_get` that still links too few of its facts
  (fewer than three lines, or half of a short answer) gets its links in one call from the pages the run read, kept
  only if every address is one of them and no text was lost (`answer.linked`; `harness.link_sources` false: off).
* **A plan the planner could not write goes to the tool loop, and a tool written as a kind of step is mended.**
  The owner's trace: the planner wrote `"kind": "web_search"` twice, both plans were refused, and the task ran as
  one step with no tools, which made the company up. A step whose kind is a tool's or a skill's name is now that
  tool or skill step (`plan.mended`); a plan still unusable twice sends a run that may use tools to the tool loop
  (`plan.invalid` `fallback` `loop`), and the tool loop told to search checks key facts in a second, official
  source.
* **A strategy the self-tuning harness tries no longer keeps a task from the fast path.** It tried a tree of thoughts
  for a task type on the owner's bot, and every task of that type, "what can you do" among them, was planned. Only
  a strategy or engine the person chose skips the fast path; one the bandit tries applies to a plan's steps.
* **Asked what it can do, the agent says what its tools let it do.** The question could reach a plan's step, which
  knew nothing of the tools, and the answer was what a language model does in general ("texts, ideas,
  explanations"). The responder and each reasoning step of a plan are now told, in plain words, what the agent's
  tools let it do (`prompts.abilities`: search the web, files, commands, memory, connected services, the screen),
  and the Telegram bot adds what the chat lets it do (voice messages, files in and out, photos where the model sees
  them).
* **A plan's steps see the conversation; research is planned in parts.** "Search the web, then", after a question
  about a company, reached a step that saw those words alone and asked what to search for: a plan's reasoning step
  now reads the context given with the task (up to 12,000 characters). A message that is only a name is answered in
  the language of what the person said before. The planner plans research in parts: it sees what the first searches
  found, searches again when that is thin, checks key facts (a date, a figure, an owner) in a second source,
  official ones first, and gives both values where sources disagree; Telegram's status lists each next part's
  steps. The status's head is now the time alone, without "Working" and the count of actions.
* **The store's schema is version 2** (`transcript`, `tool_calls`; `runs` gains `owner`, `lease_until`, `resumes`,
  `settled`, `carried`). A workspace's file is copied (`neuronium.db.v1.bak`) and migrated when it is first opened;
  an older Neuronium then refuses the file. A run's `status` may now also be `interrupted`. The CLI's run list
  leaves room for the longer status.
* **HTTP API: a question can be withdrawn.** A question the run no longer waits for (it went on, and ended, or a
  plan's `human` step stopped waiting) becomes `withdrawn` in `GET /v1/approvals` (`approval.withdrawn`), and an
  answer to it gets 409. `approval.request` carries `options` for a question with choices. The queue decides an
  answer, an expiry and a withdrawal under one lock: an answer that came just as the wait ended was marked
  `expired` although the run had taken it.
* **With the desktop on, `auto` works in the loop**: a desktop step acts on the observation the step before it
  returned, which a plan made in advance cannot name.
* **The engine is Neuronium**, the first framework of the Neurograd family, in its own folder with its own
  package, tests and release. What users already have keeps working: a `.neurograd/` workspace and its
  `neurograd.db` are still found, a `NEUROGRAD_*` variable is read when its `NEURONIUM_*` name is unset, and
  SKILL.md files exported with the old graph fence still import. The CLI is `neuronium` (short: `nrn`); the
  distribution is `neuronium`, because `neurograd` is taken on PyPI.
* **The agent judges a result by its checklist** when there is one (the caller's, or the skill's acceptance
  criteria), one yes/no question per item, instead of one holistic grade.
* **Skills are found through the skill graph** (see Added), and the planner sees a budgeted bundle of skills,
  each with the inputs it takes and the skills it needs.
* **The HTTP API has 156 routes** (41 in 0.1.0); none was removed. They are listed in [docs/API.md](docs/API.md).
* **A task that needs no tools is answered in one call** (`harness.fast_path`, on). Where the planner would have
  been asked, a responder answers the task, or replies `NEEDS_PLAN` and the planner takes over. The answer is
  judged like any other, and one that still scores below 0.5 after its refinement is planned after all. The fast
  path is skipped when tools are granted, when the task brings inputs besides its text, names a file, a path or a
  link, or names a type of the loaded records; offline; for a reasoning strategy other than `cot`; and when the
  caller asks for `plan` or `loop`. A direct answer never becomes a skill. On the fixed journey of the cost
  report, a one-line question went from 3 model calls and 7,802 prompt characters to 2 calls and 1,707.
* **Prompts put what does not change first**, so a provider's prompt cache can serve it (see Added). The
  planner's system prompt holds the rules, the step format and the code ops, the same for every task; the tools,
  the context and the task follow in the user turn, the task last. The tool loop's system prompt no longer carries
  the task's context, and tools are offered in name order, so the same set gives the same bytes.
* **The planner sees the records schema only for the types a task names.** A task that names none gets one line
  listing the types (the records tools read the rest), instead of up to 1,600 characters of schema.
* **A skill edit is probed for injections only after its eval cases accept it.** The cheap scan of the new
  instruction still runs first; the probe pass, which costs a run per probe, is skipped for an edit the cases
  reject, and the gate's `security` says so ("not probed").
* **The learner's gate takes up to 20 eval cases** (`learn.gate_cases`; it took 10). With a tenth of the cases
  flaky, a harmful skill edit got through about one time in five on ten cases, and one in twenty-five on twenty
  (`benchmarks/gate_sim.py`); the plug-in gate already took twenty.
* **A skill search over 3,800 skills takes 108 ms instead of 586**, with the same rankings: the BM25 counts are kept
  between searches and rebuilt only when a skill's text changes, and each text is split into words once.
* **A vector search over a model's embeddings is 3.6 times faster** on Python 3.12 and later (a dot product in C;
  0.3 s instead of 1.1 s over 80,000 vectors of 384 dimensions). The offline embedder's sparse vectors keep their
  own loop.
* **The tool loop shortens old tool outputs four at a time**, or all at once when the transcript is over
  `harness.context_tokens`: every rewrite of earlier text costs the prompt cache from that point on.

### Added

* **A playbook moves between workspaces.** `Playbook.export()` gives every lesson with its counters and status, and
  `Playbook.load(items, source=...)` takes them into another workspace, ids kept and an id already there left
  alone. A loaded lesson has no run of that workspace to be similar to, so it reaches every task, as a person's
  rule does, ranked by the trust its counters give it; a retired one stays retired. The τ² driver's `--learn` and
  `--lessons` use it to learn on τ²'s train split and measure on its test split.
* **The loop's context follows the model** (DeepSeek Harness backlog NG-401…406). The transcript's limit comes from
  the model's window (`context_window` in the model or role section: `min(0.8·W, W − max_tokens −
  min(65536, 0.1·W))`) when `harness.context_tokens` is not set, which is now the default (0; 24,000 for
  everything else, as before); a 16k local server was refused requests before the loop compacted at 24,000. The
  size is the provider's count of the last prompt plus an estimate of what came after it. The summary is asked of
  the loop's own model with the same messages and tools, so the prompt cache serves it and it sees every detail
  (`loop.compacted` says `how`, sizes and the limit). A request the provider refuses as over its window
  (`ContextOverflow`, from an HTTP 400, 413 or 422 that says so) is compacted hard once and asked again
  (`loop.overflow`); refused again, the run stops with `context_overflow`. `llm.call` carries `prefix_hash`, so a
  prefix that changes from call to call shows. Output a tool cuts goes whole to `.neuronium/spill/<run>/`, and the
  model gets its head, its tail and the path to read or search; the files go when the run ends.
* **Plug-ins' own data in the search** (`data/passages.py`, `engine.passages`): the Retriever of the family's new
  contract `neurograd.retrieval/1`. Passages live under a plug-in's namespace, apart from the data graph; a search
  names an owner, and may name groups and a moment, and only the passages that pass are ranked (BM25 among them,
  and an embedding model's vectors, fused by reciprocal rank). SQLite by default; PostgreSQL with pgvector as the
  optional extra `pgvector` (psycopg), its connection string read from an environment variable
  (`passages.dsn_env`, default `NEURONIUM_PG_DSN`). A plug-in whose constructor names `retriever` is given it.
  `contracts.RETRIEVAL`; the schema's copy in the package.
* **Claude Code and Codex as tools.** The config's `agents` section (or `neuronium setup`, when they are installed)
  adds `claude_code` and `codex`: a programming task in a folder of the workspace goes to the program, which works
  with the person's own login to it, and the answer is its last message and the files it created, changed or
  deleted. The level (`read`, `edit`, `full`) is the person's setting, never the model's; the risk is `exec`, so a
  person is asked before each task. `/stop`, a time limit and the run's own time stop the program and every process
  it started. The Telegram status says "Claude Code is working on the code". The program's own login variable
  (`CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`, `CODEX_API_KEY`) is passed to it; Neuronium's provider
  keys are not. The flags were checked against Claude Code 2.1 and Codex 0.177.
* **A model of your own on any server.** Tool calls a server left in the text (vLLM without its tool-call parser,
  llama.cpp without `--jinja`) are read from there: the `<tool_call>` JSON of Qwen, Hermes and many open models,
  Qwen3-Coder's `<function=…>` form, or an answer that is only such a call; only the request's tools are taken.
  Reasoning before a lone `</think>` (Qwen3's template opens it in the prompt) and reasoning cut off before it
  closed are dropped from the answer. `sglang` and `llamacpp` are providers with their usual local addresses, and
  the setup lists "your own model server". `neuronium export trajectories` now gives each call the tools it was
  offered and each trajectory those tools' descriptions, for training a model to call them.
* **Install and set up in one command.** `install.sh` (`curl … | sh`, Linux and macOS) installs Neuronium in its
  own virtual environment and runs `neuronium setup`: a model by questions (OpenAI, Anthropic, OpenRouter,
  DeepSeek, Gemini, any OpenAI-compatible service, or Ollama and LM Studio on the computer), picked from the
  service's own list and checked by one request; web search; voice; the Telegram bot, checked with Telegram, and
  on Linux a user service that starts it at boot. Keys are asked without echo and kept in the workspace's
  `secrets.env` (mode 600, ignored by git), which the engine reads as environment variables; never in the config.
  A `Dockerfile` and `docker-compose.yml` run the bot in a container, as a user other than root.
* **Web search** (`web_search`; `search.provider` `tavily`, `brave` or `searxng`): the top results with their
  addresses and snippets, for research that a page address cannot start. Off until a provider is set; its risk is
  `network`.
* **Telegram: what a task is doing, voice and files.** A task's status message is edited as it works (what it is
  doing now, what it did, the time, the actions) and goes when the answer comes. Voice messages are turned into
  text by an OpenAI-compatible speech model (`speech`) and run. Documents, photos and albums are kept in the
  agent's folder under `telegram-files/` for 30 days and named in the task; `send_file` sends the files the agent
  makes back to the chat; `/files` lists them. *Always* is saved in the config.
* **Your agent in Telegram** (`neuronium telegram check | pair | run`). A bot of your own, created with
  @BotFather, runs the engine from a chat: a message is a task, the answer comes back as formatted text, and an
  action that changes something waits for a person's *Allow* pressed under it. It reads its messages by long
  polling, so it runs on a computer with no public address, with no dependency beyond Python. Only the Telegram
  ids the config allows reach the engine (`neuronium telegram pair` prints a one-time code that adds one); the
  token stays in `TELEGRAM_BOT_TOKEN`, and the values of secrets never leave in what the bot sends. Messages and
  answers are kept in `telegram.db` before they move on, so a crash loses none and sends none twice. `/new`,
  `/stop`, `/status` and `/mode` never reach a model. Settings: `channels.telegram`; see
  [Channels](docs/ARCHITECTURE.md#channels-telegram).
* **The rules as code** (`harness.guard_code`, off, with `harness.rules`). The conditions of the rules' checklist
  are written once by a model as tests over a call's arguments and what the run's tools returned (`read`,
  `reads`, `called`), kept beside the checklist, and evaluated by the engine with no model
  (`agent/rulecode.py`: a small part of Python walked node by node, never `eval`; three-valued, so a value the
  records lack decides nothing). A test the records show false holds the call back with no model call; one that
  holds or is undecided leaves the call to the check by a model. Code can stop a call, never let one through.
  On τ²-bench airline the tools check none of the policy's conditions for a cancellation, a certificate or a
  change of flights, and the check by a model let such calls through one run in several.
* **Cheap first, a stronger model on a fault** (`harness.cascade`, off, with a `cascade` entry in `roles`). The
  loop's model answers every turn; code with no model checks the form of its answer (`faults` in
  `agent/loop.py`), and a turn with a fault is asked again of the cascade's model, whose answer is the turn. A
  fault is an empty answer, a call written as text (the tags a local server's tool parser leaves, or the whole
  answer one JSON call of an offered tool; one the OpenAI-compatible adapter reads from the text is made with no
  second call), a tool not offered, or arguments that are not an object, missing, of
  a type the schema does not allow or outside its `enum`. `loop.cascade` names the faults, the stronger model's
  calls and the faults left (`still`); one that fails, or a run with no model calls to spare, keeps the first
  answer and says why (`error`, `skipped`), and a run with the setting but no `cascade` entry says so (`off`).
  With `harness.write_model`, a call that acts stays the writer's. Without it, a call a local server's parser
  missed is taken for the final answer, and the person gets the tool call in its place.
* **A stronger model for the turns that change something** (`harness.write_model`, off, with a `writer` entry in
  `roles`). A loop turn whose calls include one that acts is asked again of the writer's model, with the same
  messages and tools, and its answer is the turn; the turns that only read or talk stay on the cheaper model, and
  the check before the action judges the writer's calls. A writer that cannot be reached leaves the first answer
  (`loop.escalated`, `error`). In one τ²-bench retail run, most failures were the agent model's own mistakes in
  the turn that changed records: an exchange to the item it replaced, five items changed where three were asked,
  a return or an item change made first that then barred the exchange or the address change asked for.
* **Figures from a tool, not the model.** When `calc` is among a loop's tools, its instructions tell the agent to
  work out every figure it gives the person or puts in a call (a total, a difference, an amount to charge or
  refund, the lowest or the highest of several) with `calc` and to use what it returns. `calc` names `min`, `max`
  and `round` in its description. Asked for the cheapest option of each item to bring a total to $1131 at most, a
  τ²-bench retail agent picked a $46.85 variant where one at $46.66 was in what it had read, and the total came to
  $1131.04 (task 36). The τ² driver offers `calc` beside the domain's tools with `--compute` (`COMPUTE=1`).
* **The check before an action judges by a checklist of the rules** (`harness.rules`). Given the rules as text, a
  model in the check's role reads them once into conditions, general ones and each checked tool's own; each check
  then judges its call by those conditions one by one, and a fact the person only states holds only if the records
  show it. The list is kept as a file named after the rules, the checked tools and the check's model
  (`harness.checklist_dir`, default the workspace's `checklists/`), so every run under the same rules reads the same
  list; one that cannot be read is not kept, and the check judges by the rules alone. Taken from PolicyGuard
  (arXiv 2606.29225): on τ²-airline its checks of conditions made from the policy raised pass^4 by 6 to 16
  points on four models, where a judge given the raw policy gained 2. Found in τ²-bench tasks 0 and 5, where Neuronium's check allowed a cancellation and a $200
  certificate that a two-part condition of the policy forbade. Not yet measured on τ²: the driver's `--checklist`
  and the replay's `--checklist` measure it.
* **A check that holds a call back says what to do instead** (`instead`): the agent reads it after the reason
  ("What to do instead: …"), and the `guard` event keeps it. A small model that is only told no tends to try the
  same call again or give up.
* **The agent can be told to ask for the person's yes before a change** (`harness.confirm_writes`, off; true for
  the checked tools, or a list). The loop's instructions then name those tools and tell the agent to say every
  detail the call will change, every amount, and the conditions the rules set for it, and to call it only after an
  explicit yes. In τ²-bench task 12 the agent upgraded a cabin after a yes to a summary with no price; the customer
  would have paid at most $650, and it cost $1,200.
* **The check of a result can skip a turn that changed nothing** (`harness.verify_after`: `any`, the default;
  `tools`; `writes`). A skipped run emits `verify.skipped` and has no score; a checklist the person gave is still
  judged. In the first τ²-bench pilot the checks after turns were 45 of 167 model calls, most after a reply that
  asked for an id; once (task 37) such a check corrected a wrong statement of a rule, a catch `writes` gives up on
  a turn that only read. `loosens()` reports the change.
* **Every loop says that a person's claim is checked where it can be, and that a refusal needs a reason.** What
  the person says about themselves or their records is a claim to check where a tool can read the records, and the
  agent finds the rule or the fact before it tells them something cannot be done. In τ²-bench tasks 3 and 5 the
  agent repeated a customer's "Gold" status that the profile it read says is Silver; in task 40 it refused a
  passenger change the policy allows on basic economy, then handed the customer over.

* **The agent looks in what it can read before asking.** The tool loop's instructions now tell it to look for a
  fact in the context, in what earlier steps returned and in tools that only read before asking the person, and to
  ask only for what is not there or for a choice or confirmation that is theirs. In a τ²-bench conversation it had
  asked a customer for a date of birth that the profile it had read holds, and nothing was booked.

* **The check of a reply catches a refusal the rules do not support.** A reply that declines something, says it
  cannot be done, or leaves the person thinking so, where the rules allow it, is now an issue, and the reply is
  rewritten. A τ²-bench customer ended a conversation after the agent's reply about a basic-economy ticket, though
  the policy allowed all three changes asked for.

* **A purpose can have a model of its own.** A `roles` entry named after a purpose (such as `guard`) serves that
  purpose alone, in place of its role's entry. The check before an action can then run on a reasoning model while the
  check of the answer, also in the critic's role, stays on the default model.

* **The check before an action** (`harness.guard`, off by default). The check of a result runs after the run, when a
  tool that changes records has already run. With `guard` on, each call of such a tool is first judged in one model
  call (the critic role, purpose `guard`): by the rules in the context given with the task, what the person asked for
  and confirmed, and what the run's steps returned. A call the check does not allow is not run, and the agent reads
  the reason in its place; a check whose answer cannot be read holds the call back. `true` checks every tool whose
  risk is not `read`; a list checks the tools it names. Each check is a `guard` event with the call it judged
  (`action`). A verdict that lists the conditions it checked (`conditions`) and shows one not to hold holds the
  call back even if it says allow. Found by the τ²-bench A/B: in one task both agents sent a $50 certificate the
  airline's rules did not allow, and Neuronium's check came after the certificate was sent. The τ² driver passes
  the tools τ² marks as changing its database (`--guard`). On the first smoke run with it, the check allowed that
  certificate. Measured on 114 recorded writes (`benchmarks/tau2_guard_replay.py`), GPT-4.1 mini as the judge held
  back 55% of the writes the tasks expected and 33% of the others: it does not tell them apart. Leave the check off
  with a judge that weak. On the same writes GPT-5 mini as the judge (`roles.guard`) allowed 88% of the expected
  writes and held back 52% of the others. In a τ²-bench pilot with it, Neuronium passed 5 of ten tasks and τ²'s own
  agent 4; the one task between them was the one the check was built for. On the thirty tasks no change was read
  from, with the two changes above, Neuronium passed 16 and τ²'s agent 11, not yet beyond chance (sign test,
  p = 0.30). Instructions that make the judge list each condition did not do better on tasks the check was not
  designed on, so the engine's stay.

* **The decision journal** (`neurograd.journal/1`): every accept, reject, edit, rating, redo, approval, promotion
  and rollback is an append-only entry saying who decided, about what, why, by which checklist and among which
  candidates. A changed verdict supersedes the earlier one; every entry says whether its judgement was a
  person's, an agent's or simulated. CLI `journal`; `GET /v1/journal`.
* **Contracts and plug-ins.** The family's `journal/1` and `artifact/1` schemas with a stdlib validator
  (`neuronium.contracts`). An Adapter (Syntropy) and a Simulator (Pygmalion) are structural protocols Neuronium
  never imports. An artifact goes live only through the gate: the contract, the provenance rule (simulated
  verdicts never train, recomputed from the journal ids the manifest names), the yardstick guard, the eval
  comparison a learned skill edit passes, and the security probes. Adapters change the worker's requests only;
  the critic and the learner always see prompts as written. CLI `plugins`; `/v1/plugins`, `/v1/artifacts`.
* **Binary acceptance checklists.** Items are must or want, verdicts yes, no or unknown; rule checks first, then
  one judge call per item. Unknown is never yes: an undecided must blocks. An item that cannot fail is dropped,
  and a checklist of prohibitions gets a must that an empty answer fails. Checklists are versioned by their items
  and never come from eval cases. A person can **redo** with a note, **improve to a target** (`auto`: stops on a
  plateau, a regression or the budget) or **accept**. CLI `checklist`, `redo`, `auto`, `accept`; chat `/redo`,
  `/auto`, `/accept`, `/check`.
* **Agentic GraphRAG over the skill graph.** Three rankers (BM25 over a skill's name, doc, solved tasks and
  acceptance; the instruction-aware fit; dense similarity with an embedding model) fused by reciprocal rank,
  expanded by personalized PageRank over `uses`, `requires` and co-use. Skills declare typed inputs and outputs; a
  plan that calls a skill without an input it needs goes back to the planner. The selection threshold can be
  calibrated by the Wilson lower bound. The agent gets `skill_search`, `skill_inspect` and `skill_propose`.
  CLI `skills search|map|accept|io|calibrate`.
* **Honest statistics.** Wilson and exact one-sided bounds, trust labels (untested, unproven, proven, failing),
  the exact sign test, bootstrap intervals, Newcombe's interval for two rates. Skills can be promoted by the
  lower bound (`learn.promote_by = "bound"`). The gate compares paired cases with a sign test, can measure the
  baseline's noise (`learn.noise_runs`), keeps a held-out set (`learn.holdout`) and a regression set carried from
  version to version. The harness bandit can forget old pulls (`learn.window`) and pay for tokens
  (`learn.cost_weight`).
* **Bench** (`bench`, `/v1/bench`): harness variants over a suite, repeated, with intervals, a paired verdict,
  case classes (solid, tuning, flaky, capability, unscored), pinned models and a response cache.
* **Experiments** (`experiment`, `/v1/experiments`) for slow metrics such as people's accept rate: variants
  alternate over matching runs, and a winner is declared only when the interval of the difference excludes zero.
* **Typed business records** over a pluggable ER schema (`neuronium.er/1`; a fictional demo schema ships with the
  package), kept on two time axes: when a fact held and when it was known. The audit derives checks from the
  schema; every problem is an alarm a person settles, and each check's precision is measured. The records RAG
  answers as of a date with citations and an evidence gate (grounded, fresh, agrees with the records). Agent
  tools `records_ask`, `records_find`, `records_get`, `records_history`, `records_put` and `records_link` (writes
  need approval). CLI `records`; `/v1/records`.
* **Static processes** (`process`, `/v1/processes`): a business process runs one pinned skill version, without
  run-time repairs. A new version runs in shadow on the same inputs (tools that change anything are dry-run);
  approval needs enough shadow pairs and no more losses than wins; rollback follows what each version replaced.
  `drift` compares recent runs with earlier ones; `heal` proposes a newer skill version or says which verdict is
  needed.
* **Security** (`security`, `/v1/security`). Eight prompt-injection probes, each with a canary, measure the attack
  success rate with an interval; a change that newly breaks a probe is refused at the plug-in gate and in the
  learner's gate for skill edits. The context and tool outputs are scanned for instructions addressed to the
  agent: a run that read them is flagged, and only a person's eval case is learned from it. The yardstick guard
  refuses an artifact aimed at the critic's or the learner's calls, offline too, and an experiment measured by
  the critic does not apply a winner that loosens the critic.
* **Per-role models and parameters.** A role in `roles` (planner, worker, critic, learner, extractor, summarizer)
  can name its own provider and model, set its own `temperature`, `max_tokens`, `top_p`, `seed`, `stop`,
  `reasoning_effort` and `extra` (provider-specific body fields), and its own `timeout`, `retries` and `cache`. A
  value the code passes for a call (a reasoning strategy samples at 0.7) wins over the role's.
  `"temperature": null` says the model takes no sampling parameters, and `token_param: "max_completion_tokens"`
  serves OpenAI's reasoning models. Each `llm.call` event lists the parameters it carried, and `GET /v1/info`
  shows what serves each role (`model.role_models`), never a key.
* **Prompt caching.** The Anthropic adapter marks the end of the system prompt (the tools render before it) and,
  in a conversation that goes on, the end of the latest turn as cache breakpoints (`cache`: `true`, `{"ttl":
  "1h"}` or `false`). OpenAI-compatible endpoints cache long prefixes by themselves. Both adapters read the cache
  counts back: `llm.result` reports the call's `role` and its `input`, `output`, `cached` and `cache_write`
  tokens, and `input` counts every prompt token, read from the cache or not.
* **Gate baselines are reused** (`learn.baseline_cache`, on, for `learn.baseline_cache_hours`, 24). A skill
  version's results on the gate's cases serve its later edits while nothing they depend on changes: its graph and
  documentation, the skills it calls, the models and roles, the harness, the active plug-ins, the code ops and the
  engine's version. A graph with a tool, a sub-agent or a human step is never reused, nor a run that failed, and
  noise runs always measure afresh. The gate reports how many cases it reused (`baseline_cached`). The plug-in
  gate keeps its probe pass of the active set the same way (`baseline_cached` in its security check). A reused
  sample is one draw: its chance errors are shared by every gate that reuses it.
* Events `fast.answered`, `fast.escalated` (`needs_plan`, `failed_check` or `empty`) and `fast.skipped` (with the
  reason), and the command line's "answered in one call" and "handed to the planner: …".
* **Plans made in parts** (`harness.max_windows`, 10). A long task no longer has to fit one plan of
  `harness.max_ops` steps: the planner plans the first part and says what is left (`more`, `remaining`). When that
  part's result is done, it plans the next from one line per finished step and the ids it may read, so a later step
  can use any earlier one. The run's budget (`max_total_ops`, `max_llm_calls`, `max_seconds`) still bounds the
  whole run; raise it for long work. A run that ends with the plan still open fails, and says what was left.
  Events `plan.extended`, `plan.extend_failed` and `plan.unfinished`; the command line prints each part.
* **Answers cut off at the output limit are finished or reported.** A text answer is continued where it stopped
  (`harness.max_continues`, 2). A JSON answer is asked again at twice the limit, up to `harness.max_tokens_cap`
  (8192); a plan still cut off is asked for in parts. Events `output.continued`, `output.retried` and
  `output.truncated`.
* **A result says what did not go as asked** (`notes`, in the API's result and on the command line): a plan that
  fell back to one step, a task planned in parts, answers cut off at the output limit (naming the role whose
  `max_tokens` to raise), and inputs that were shortened.
* **Large inputs are shortened, visibly** (`harness.input_chars`, 48,000). A step result read whole into a prompt
  or into a sub-agent's task keeps its head and its tail, with a marker between them. Tool and code arguments are
  passed whole. Event `input.clipped`.
* **Links by name in retrieval** (`memory.links`, on; `memory.link_seeds`, 5). After the walk, the retrieval step
  adds the documents the question names by title, and, when it names one, the documents the best passages name,
  ranked by how much of the question's wording the naming sentence shares. No model is called. On the held-out
  questions of HippoRAG 2's sets, recall@5 rose by 7.9 points (MuSiQue), 26.4 (2WikiMultiHopQA), 15.3 (HotpotQA)
  and 23.9 (PopQA); NQ, whose questions rarely name a document, moved by +0.1 points, within chance. Evidence
  found this way says so in its `via` (`title`, `link`). See "Links by name" in
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
* `Search.idf(terms)`, and weights for `rrf`.

### Fixed

* **The last places of a budget go to the calls that were named first** (`agent/loop.py`). Of two files read side by side with
  room for one, which was read was up to chance.
* **An action whose answer was lost is not made twice** (`skills/runtime.py`, `tools/base.py`, `tools/http.py`). A step with
  `retries` sent an order again when the service had not answered in time, though it may have taken the first one. Now
  such a call is a question to a person, and the steps after it wait for the word.
* **A step that failed beside the way to the result fails the process** (`skills/runtime.py`). The letters were not sent, and
  the process said that all was well, for the step it ends with was done. A step that takes the failures of several others
  now waits for all of them: it ran at the first one, and the rows of the others were lost without a word.
* **The key of a declared API goes to its own service only** (`tools/http_api.py`). When the service sent the request on to
  another host, the header with the key went there too.
* **A process whose steps cost nothing stops when a person stops it** (`skills/runtime.py`): only counted steps looked.
* **On the page, work after a person's words stands in the frame named after them** (`web/graph.js`): the tool loop's
  turns went back into the frame *Work* above it. And a summary of the history made in the middle of the work stood in
  *Preparation*, at the beginning; now it stands where the work was.
* **The runs of a process are in the page's list** (`web/graph.js`): one could be opened by its id only.
* **The check knows which files the work saw and did not open** (`agent/recursive.py`, `prompts.py`; NG-1406). Asked to
  read all the notes, a small model listed three, read two and made up what the third says, and the check passed it with
  1.00: it saw only the steps that were taken. The run's events say which files were listed and which were opened, so the
  check is told, and the work goes on with the file that was missed. Nothing is said once a command or a tool of another
  program ran, which may have read any of them. Files a listing shows now light up on the map of files too.
* **A model of one's own is waited for up to 10 minutes, and is not asked the same twice** (`models/router.py`,
  `models/base.py`). Every model had 2 minutes. On a busy processor a plan can take longer: the second question then stood in
  the queue behind the first, and the run could not end its plan. Now the wait goes by where the model runs (a local provider, an
  address of this computer or network), `timeout` still changes it, and the error says what to change.
* **A list written out in a step is gone over item by item** (`skills/ir.py`, `skills/runtime.py`). `"foreach": ["A", "B"]`
  used to become one item, so one sub-agent got the whole list and did a part of it. JSON, Python's quotes and references
  inside the list all work, and a prompt written as a list of lines stays lines.
* **A secret cut in the middle is hidden too** (`tools/builtin.py`, `without`). A key a tool had printed was looked for
  whole in what a bot sends, so where a text had been cut inside it, the status showed how the key begins ("sk-ver…").
  What is left of a secret beside the mark of a cut, or at an end of the text, is `[hidden]` now, in Telegram, in Slack
  and on approval cards; the owner's bot also hides keys by their shape, as the employees' did.
* **A plan whose steps a small model wrote beside the list keeps them** (`skills/ir.py`). Asked for `{"steps": […]}`, an
  open model of 4 billion parameters returned one step in the list and five beside it; the plan ran as one step and
  nobody was told. The steps are gathered in the order they were written, and what still looks wrong with a plan (a
  reference to a step it lacks, an output nothing makes) is given to the planner once to correct (`SkillGraph.doubts`).
* **An empty object is asked for once more** (`runctx.py`). Held to JSON by its server, a small model closed the object
  at once (`{}`) for the plan, for the corrected plan and for a skill's name. The call is made once more without the
  provider's JSON mode (`output.empty`).
* **A task in another script is answered in its own language** (`prompts.loop_task`). A task in Russian was answered in
  English by a small model in the tool loop: what the prompt says of the language stood far before the task. For a task
  that is not in Latin letters the line now stands right after it.
* **`neuronium config set model.max_tokens 1500` works** (`cli.py`). The word "tokens" in the key was taken for a secret,
  and the command refused to write it.
* **An answer written with the run's last tokens is kept** (`agent/recursive.py`). When its check found the budget
  spent, the run failed and the answer was lost. It is returned unchecked, and the notes say so.
* **A shadow run's sub-agents and skills do not act either.** A process's shadow version and an injection probe
  promise not to act, but `_shadow` was not passed on to sub-runs: a shadow run's sub-agent wrote the file it was
  asked for. It is now among the settings a sub-run inherits.
* A command whose output is closed before its end (`neuronium approvals | head -1`) ends quietly, not with a traceback.
* The stream of a run (`GET /v1/runs/{id}/stream`) that was opened just as the run ended could close without `run.end`:
  the run's row is written a moment before its last event. The stream waits for it now.
* A `rating` that is neither text nor a number is refused in words (`400`), not an internal error.
* `neuronium serve` on a port that is taken says so and what to do, not a traceback; and the line it starts with says
  "token required" also when only named tokens were given out. Stopped in the middle of a background run, it no longer
  ends with that run's traceback; the next start says what became of the run.
* **An answer you refused is not shown as one that worked.** A task is shown what was done on similar ones. Where
  nothing was learned from your verdict (`learn: false`, `learn.on_feedback: manual`, an AI employee that does not
  learn), a wrong answer stayed there marked ✓, and a small model copied it; where you had given the right one, it
  stood after the wrong one and was often cut off. Your verdict now has the last word in the run's case and episode:
  the right answer stands in place of the wrong one, once it is learned or where the run was for one person alone.
* **An evaluation asks as if for the first time.** A case made of your correction, and a question two models are
  compared on, found their own answer among the "similar past tasks", so they passed whatever was being measured.
* **A request the provider's safeguard declines is said to be one, and changed.** A refusal of Anthropic's (a 200 with
  `stop_reason: "refusal"`) or an OpenAI-compatible server's `content_filter` was taken for an empty answer. Now it is
  an error with the provider's reason, and the same request is not sent again. A step that has the model write out its
  reasoning (`strategy: cot`, the default, and the richer ones) is one that current Claude models may decline
  (`reasoning_extraction`): it is asked for the answer alone, from then on (`thought.declined`).
* **What a provider says went wrong is told in its words**, not as raw JSON, and a chat does not show the step's number
  and `ModelError` before it.
* **An MCP server that has ended is not waited for.** One that stopped as it started (a wrong argument, a missing package)
  or in the middle of a call held whoever asked for its whole timeout, 30 seconds for each server. The error comes at once
  now, with the exit code; a line that a server prints beside the protocol no longer ends the reading.
* **An answer full of "[" does not hold the Telegram bot up.** Looking for links in 40,000 of them took 13 seconds, in
  which the bot answered nobody.
* **An answer cut off on the way is asked for again.** A connection that ended in the middle of an answer was neither
  tried again nor told as a lost connection: a model's call failed at once, and `neuronium telegram run` ended with a
  traceback when it was Telegram's.
* **A cancel ends the pause before a model's retry.** A provider's `Retry-After` (up to a minute, three times in
  a row) or the backoff after a failed call was slept through: a cancelled run went on waiting, and then sent the
  request again. The pause now waits on the run's cancel event (`Budget.stopped`, carried by every request as
  `ModelRequest.cancel`), so a cancel ends it at once, sends nothing more, and the run stops as cancelled. A
  request already sent still runs to its answer or its timeout.
* **Every tool has a time limit.** Only `shell`, `python`, `http_get`, web search, HTTP APIs, MCP servers, Claude
  Code and Codex had one (and keep it); any other tool that hung held the run until the run's own time ran out. `harness.tool_timeouts` gives each
  tool without a limit of its own 300 seconds by default (`{"default": 300, "<tool>": seconds}`; 0: none). A call
  past it is an error the model reads, with a `tool.timeout` event: no answer came, and for a tool that changes
  something, the change may still happen, so the agent looks before calling it again. Python cannot stop a
  thread: the call is left to finish on its own, its result dropped, and the tool's `ToolCtx.cancel` is set.
* **The share of the prompt the cache served is in the trace.** `llm.result` adds `cache_ratio` (cached tokens
  over prompt tokens) whenever the provider reported its cache, so a prefix that changes from turn to turn shows.
* **A tool call's turn reaches a model of your own.** The assistant's turn that called a tool was sent with a null
  content, as OpenAI allows; llama-cpp-python's server refuses it and Qwen's chat template fails on it, so with a
  real Qwen on llama.cpp every task that used a tool failed at its second turn. It is now an empty string. Found by
  running Qwen3-1.7B and Qwen3-4B on llama.cpp.
* **The Telegram bot says when its own check did not pass.** An answer the check scored below the bar was sent as if
  it had passed (the CLI said "the check did not pass"); it now ends with the check's reason.
* **`neuronium setup` keeps a key set in the shell.** A key set with `export` and kept with Enter was used
  for the check but not saved, so the bot's service, which does not see the shell's variables, started without
  it. It now goes to `.neuronium/secrets.env` too.
* **Reading a file again after changing it is not a repeat.** The tool loop counted each call's every use in the
  run, so "read, write, read the same file again" was taken for a loop on the third read, and the agent was told
  to stop repeating itself; three identical calls in one batch were too. Only the same call made turn after turn,
  with no other call between, counts now.
* **`fs_write` is atomic.** It emptied the file before writing, so a process stopped in between left it cut; it
  now writes a synced temporary file and renames it over the old one, keeping the file's permissions.
* **DeepSeek's prompt-cache hits are counted.** Only OpenAI's `prompt_tokens_details.cached_tokens` was read;
  DeepSeek reports `prompt_cache_hit_tokens`, so its cache share read 0 and its cost too high.
* **The check judges what a call will do, and the amount the person was told.** A customer agreed to cancel two
  items of a pending order, and the check before the action allowed the cancellation of the whole order: its
  arguments named no items, but the tool cancels all of it (τ²-bench retail, task 33). The check now holds back a
  call that will do more than or other than what the person agreed to, as its tool's description says, and counts
  a confirmation only with the call's details, including any amount it will charge or refund (task 45: an exchange
  allowed whose price difference was never said). In the loop, a request that fits more than one option is the
  person's to choose (task 45: the agent picked an item itself), and after a call that changes something the agent
  says what its result shows (task 33: a whole order cancelled, reported as two items).
* **A request for a yes says that nothing has changed yet.** In each of three failed τ²-bench retail
  conversations of one run (tasks 33, 38, 45), the customer's "Yes" ended the conversation before the call: it
  took the change it had agreed to as made. With `confirm_writes`, the agent now says, when it asks, that nothing
  has been changed yet and that it will make the change on the yes and then say it is done; it asks only once it
  has answered each question the person asked, with every figure they asked for (task 45: a price difference asked
  for and never given). The loop also says a tool does only what its description says (task 33: a swap of items
  offered as a way to remove them).
* **A promise is checked as a refusal is, and an exact request is the yes.** The loop told the agent to find the
  rule or fact before saying something cannot be done, but not before saying it can: a τ²-bench retail agent told a
  customer part of a pending purchase could be cancelled, which no rule allows and no tool does, and the
  conversation ended in a transfer instead of the change the customer wanted if it could not be done (task 33).
  It now finds the rule that allows it and the tool that does it first. With `confirm_writes`, the agent asks for
  the yes once, when every detail is known, and a message of the person's that asks for exactly the change it
  described, with the details and amounts it stated, is that yes: a customer chose a listed option and asked for
  the exchange, the agent asked for a yes again, and the customer's "Yes" ended the conversation before the
  change (task 18). The check before an action reads such a request as the confirmation too.
* **The check before an action counts only calls that worked, and each action on its own.** With its model
  working again (GPT-5.4 mini), it held back two changes a τ²-bench retail task expected: the first change of
  a record that would have worked, as "a second change", after a call the tool had refused (task 36); and a change
  of one kind after a change of another kind on the same record, reading "these actions may run once" as once
  between them (task 42). The check's instructions and the reader that makes its checklist now say that a call
  that failed changed nothing and counts toward no limit, and that a limit counts each action it names on its own
  unless the rules count them together in so many words (`prompts.COUNTS`). Read from those two tasks; measured
  only on tasks no change was read from.
* **A check before an action whose model call fails holds the call back and says why.** Such a failure reached
  the agent as a bare `ERROR`, and no event kept it. That is the likeliest cause of a τ²-bench retail agent telling
  a customer, after her yes, that it had a technical issue and could not make the change (task 17); the run kept
  nothing that could confirm it. The `guard` event now keeps the cause (`error`), and the agent reads that the
  check could not run. A rules checklist whose model call fails is recorded the same way (`guard.checklist`, `error`) and the
  check judges by the rules alone. In loop mode a call that fails outside the tool itself is a `tool.error` event.
* **One yes is enough before a change** (`harness.confirm_writes`). After a customer's yes with a question beside
  it, the agent asked for the same yes again, and the customer left before the change was made (τ²-bench retail,
  task 40). The loop's instructions now say to make the call after one yes to exactly that, and to ask again only
  if the call changed.
* **The loop broke the provider's prompt cache on every turn of a conversation.** Its first user message put the
  task before the context, so the context a conversation shares from one turn to the next sat behind the part
  that changes. In a τ²-bench airline run on the same model, 53% of Neuronium's prompt tokens came from OpenAI's
  cache, against 91% for τ²'s own agent. The context now leads and the task closes the message ("Task:" and the
  task), as the responder's and the verifier's requests are already laid out. On a scripted four-turn τ²
  conversation replayed offline, the prompt tokens that repeat the start of an earlier request, counted by
  OpenAI's caching rule, rose from 64% to 74% (in the loop's own requests, from 66% to 79%). No live run has
  measured it yet.
* **Breaking the judge raised the eval score.** A check that could not run was left out of the denominator. It now
  counts against the score, the share of checks that ran is reported as coverage, and the gate rejects a
  candidate whose coverage fell.
* **The learning lines of the trace said "null" and "None".** `feedback` printed "diagnosis: step s1 — null" and
  "None textual gradient(s)": the printer read fields the backward pass never wrote. It now names the step with
  the diagnosis's reason and counts the gradients.
* **`skills import` of the skills folder failed.** `skills export` writes each skill into its own folder
  (`<dir>/<name>/SKILL.md`), but importing that `<dir>` stopped at "No such file …/SKILL.md". A folder without a
  `SKILL.md` of its own now imports every skill folder directly under it.

Found by a live run of the new subsystems, with a coding agent answering every model request:

* **A redo threw away the change a person asked for.** "Give each use as one short line with a concrete example"
  produced exactly that, but the checklist does not judge the note, both versions passed the same items, and the
  redo kept the old result as "no better". After a note, an attempt that ties is now taken; one that loses a must
  or scores lower is still discarded.
* **A skill from a flow file said it took only the task.** `digest` reads `{{notes}}`, yet its card read "in: task",
  the planner's composition check saw nothing missing, and running it without notes ended `ok` with the literal
  `{{notes}}` sent to the model. A graph now takes every name its templates read that no step produces (and a flow
  file's own `inputs` are kept). Run by name, by a flow or as a step without them, it fails before any model is
  asked; a task that does not give them is planned instead (`skill.skipped`), and the skill's record is not
  charged. A process called without them is refused before either version runs (HTTP 400), so neither version is
  charged with the caller's mistake, and `skills run` now prints why a run failed.
* **The plug-in gate admitted an artifact it never saw work.** A few-shot pack whose one example was too far from
  both gate cases to be shown changed no request, so both sides ran alike and it was admitted on "1.00 → 1.00". The
  gate now counts the cases the artifact changed (`applied`), and an adapter that changed none stays pending.
* **The command line called a rejected result "ok".** A task that gave no meeting notes finished with the verifier
  rejecting the answer twice (score 0.30). The engine filed the case as a failure, but the headline read a green
  "✔ ok". A finished run scored below 0.5 now reads "! done, the check did not pass" and lists the verifier's
  issues; the exit code is still 0, because the run itself finished. One bar (`PASS_SCORE`) serves case memory,
  processes and the command line.

Seen in the same live run and fixed after it:

* **Praise made the learner invent a problem.** "Perfect, exactly what I needed" still asked the model which op
  caused the problem, and its gradients would have edited a skill nobody asked to change. A verdict of 0.8 or
  better that carries no correction and names no step now skips the backward pass (`learn.backward_skipped`);
  reflection still keeps what worked.
* **A lesson reached every task.** A playbook bullet learned from a list of uses was shown to the planner of an
  unrelated question. A bullet learned from a run is now shown only to tasks similar to the one it came from, or
  to tasks its own text matches (`learn.lesson_min_relevance`, 0.15). Bullets added by hand reach every task.
* **GraphRAG dropped the passage it was asked about.** With a dozen described entities, the evidence was cut to
  the six best-ranked items and the document passage lost its place to entity descriptions, so the answer cited
  no source. Document passages now come first, and at most two entity descriptions fill the remaining places.
* **"At most 200 characters" went to a judge.** The model counted characters by eye and passed an answer of 240.
  An item that is only a length limit in characters ("at most N characters", "не длиннее N символов") is now a
  `max_len` or `min_len` rule, checked by code; a limit in words still goes to the judge.
* **The planner did not see the criteria.** The person's checklist judged the result, but the planner was never
  told what it said. Its items are now the first block of the context, each marked must or want.
* **Every probe measurement hid the same canary.** A model that had seen one report could recognise the codes.
  Each measurement now draws fresh canaries, and each probe result says which one it hid (`canary`).
* **`skills run NAME --input …` asked for a task text.** A skill given its inputs has its work already named; the
  skill's description now stands in for the task.

Found while cutting what a task costs:

* **The skill-edit gate compared two different procedures.** The baseline ran as a full solve, with lessons, the
  verifier and a refinement; the candidate ran as a bare graph. The comparison measured the harness as much as the
  edit. Both arms now run as graphs with the documentation their version carries, with no lessons, verifier or
  refinement on either side. A candidate whose proposal carried no documentation also ran without the one its
  version would get (the current version's); it now runs with it.
* **The Anthropic adapter always sent `temperature`**, which current Claude models reject. It now sends sampling
  parameters only when the model's config sets a temperature.
* **A role on another provider inherited the default model's settings**: an Anthropic critic under an OpenAI
  default took its `base_url`, its key variable and its parameters. A role on another provider now inherits
  nothing.

Found by the end-to-end journeys and by live runs with a real model answering:

* **Learned skills are reused.**
  * Selection was gated on the rank (relevance × status × reliability). A fresh provisional skill needed a
    near-verbatim repeat of its task, so it could never earn its promotion.
  * The threshold is now on relevance, and the rank only orders the skills that qualify. Deduplication uses
    relevance too.
* **Tasks that carry their input inline are matched on their instruction.** `Summarize these notes: <notes>` was
  matched on the notes, so a learned skill scored 0.18 against the next set of notes.
* **One-step methods are learned.** A plan of one model call whose instruction says more than the task becomes a
  skill, so feedback can edit it through the gate. Real models often plan a summary as one step.
* **Plans that do not read their input are not learned.** A plan that wrote the task's particulars into its steps
  ("Who founded Acme Corp?") became a skill that gave every later task the same answer.
* **A plan that succeeds where a skill failed becomes that skill's next version** (`skill.refined`), not a second
  skill.
* **An edited skill version documents its edit, and the gate judges it as it will run.**
  * The documentation shown with a skill still described the old method after a feedback edit. It now records
    the change, and the step's own instruction is marked as the newer one.
  * The gate ran the baseline with its documentation but the candidate without, unlike production. Both now run
    with the documentation their version carries.
  * A refined version documents its own graph instead of the failed method's.
* **A new skill version keeps the skill's example tasks.** Before, an edit could leave the skill unmatched, and the
  next similar task created a duplicate.
* **Narrower sub-tasks get a sub-agent.** Comparing stemmed word sets treated "the founding year of X" as the same
  task as "the founder and the founding year of X". The comparison now uses word sequences.
* **Relation names keep every word.** `founded_by` was stored as `foundedby`, and "Founded By" as `founded`, which
  inverted the edge's meaning.
* **Graph nodes keep their names as written.** "industrial robots" was stored as its matching key,
  "indust robot".
* **Skill names proposed by the model keep their words** (`count-file-lines-and-calc`).
* **`doctor` calls the model and the embedder.** It sends one tiny request to each distinct role model and to the
  embedder, instead of reporting a configuration it never tried. `--no-call` checks only the configuration.

Found by measuring against public benchmarks (the repository's `benchmarks/`, where the numbers are kept):

* **The judge never saw what a follow-up query found.** Each round showed the judge the items gathered first, so
  what the next round's queries found reached neither the judge nor the answer, and a round that added nothing
  asked the judge the same question again: in a pilot of 30 questions, 24 requests repeated an earlier one word
  for word. The judge now reads at most 12 items: those it said bear on the answer (a new `relevant` field in its
  reply), then the new hits, with half the places kept for items it has not read. A round that brings nothing it
  has not read ends the loop, and the answer is written from what the judge read. In the same pilot (ten
  questions from each HippoRAG 2 set, a coding agent answering as the model), correct answers went from 6, 5 and 8
  to 7, 9 and 9 of ten (MuSiQue, 2WikiMultiHopQA, HotpotQA), and no request repeated. Ten questions a set is a
  pilot, not a measurement.
* **An answer that found nothing could be reported as found.** `found` was false only for the exact sentence the
  prompt suggests; a model that said in its own words that the memory holds nothing counted as an answer. Now an
  answer whose first sentence says so, and cites nothing, is not found.
* **The judge read passages cut at 900 characters.** Chunks run to 1,350 (1,200 and a 150-character overlap), so
  an eighth of 2WikiMultiHopQA's passages lost their tail before anyone read them. A passage is now shown whole, up
  to `ingest.chunk_chars` + `ingest.overlap` characters.
* **Vectors took eight times the memory they need.** The cache held each vector as a list of Python floats: the
  81,000 vectors of a 12,000-passage graph took 2.6 GB, and two benchmark runs were killed for lack of memory. They
  are float32 arrays now; the 2WikiMultiHopQA run peaked at 432 MB instead of 2,075, and a vector search took
  147 ms instead of 335.
* **BM25 measured passages against entity names.** One set of statistics served every node type, so thousands of
  two-word entity names made the average length 18 words where passages average 54, and diluted each word's
  rarity. Searching passages scored 2 to 5 points of recall@5 below plain BM25 on the HippoRAG 2 question sets.
  Each node type is now scored against its own statistics, which brings it level with plain BM25.
* **Offline, the embedding channel voted as BM25's equal.** The hashing embedder knows words, not meanings, so a
  passage that shared the question's common words could pass the only passage naming its rare one; fused as an
  equal it cost 4 to 9 points of recall@5 against BM25 alone on the HippoRAG 2 question sets. Offline, its hits
  now follow BM25's, adding only what BM25 missed (a run-together or misspelt word). With an embedding model the
  two are still fused by reciprocal rank.
* **The skill search's second seed was a weaker copy of the first.** It ranked every skill by word overlap with
  the skill's own text, and fusing it with BM25 pulled the ranking below BM25's alone on ToolRet (nDCG@10 0.408
  against 0.458 on its `customized` tasks). The second seed is now the tasks a skill has already solved, matched by
  instruction as the selector matches them; a skill that has solved nothing gets no vote there. nDCG@10 is 0.456
  on `customized`, where the change was chosen, and 0.259 instead of 0.233 on `code`, held out.
* **The tool shortlist ranked by plain word overlap**, divided by the square root of a description's length, so a
  long description naming the request's rare words lost to a short one sharing a common word. It is BM25 now. On
  TaskBench's held-out requests, the twelve tools offered include every tool a request needs for 85%, 78% and 81%
  of them (daily life, Hugging Face, multimedia), against 82%, 72% and 76%.
* **Ingesting a folder took time quadratic in its size**: after each file, a pass looked for nodes without a
  vector across the whole graph. The folder is embedded once, at the end.
* **Every vector search looked for missing vectors and measured every stored vector again**, even when nothing
  had been written since the last search: a hybrid search on 2WikiMultiHopQA's passages took 0.225 s instead of
  0.059 s. Both are now done once per graph version.

Found while making room for long work:

* **A plan cut off at the output limit made the task run as one step, unannounced.** Its JSON did not parse, the
  second attempt was cut off the same way, and the fallback showed only as an event. It is now asked again at
  twice the limit, then in parts, and a fallback is in the result's `notes`.
* **A text answer cut off at the output limit was returned half-written.** It is continued where it stopped, and
  one still cut off is reported in `notes`.
* **A plan longer than `harness.max_ops` was sent back once and then dropped**: the task ran as one step. The
  planner is asked to plan it in parts.

Found while running business benchmarks (Business Bench and τ²-bench):

* **`fs_read` returned a workbook or a PDF as its bytes**: a 9 KB spreadsheet came back as 8,896 characters of zip
  archive. It now returns the text of a workbook (each sheet as CSV, dates as dates, formulas as their last
  calculated values), a Word document, a slide deck or a PDF (through pdfplumber or pypdf when one is installed;
  without them it says so), and refuses any other binary file, naming what it is. A text file in a legacy encoding
  is read as cp1252 instead of with replacement characters, and `fs_grep` skips binary files.
* **The tool loop stopped after 12 turns, whatever budget was left**, so work that needed more steps was answered
  half done. It now runs until the model answers or the run's budget is nearly spent, keeping three model calls
  for the answer and its check; `harness.max_turns` caps it when set (0, the default, sets no cap of its own). A
  loop that keeps repeating one call is stopped on its third such turn.
* **A tool loop that reached the run's operation budget failed the run with no answer.** A call the budget has no
  room for is refused in words, the loop answers from what it has, and `notes` says why it stopped.
* **The context given with a task (`run(context=…)`) kept only its first 12,000 characters**, so a conversation
  lost its latest turns, the ones to answer. It may now fill two thirds of `harness.context_tokens` (48,000
  characters by default); a longer one loses its middle, and `notes` says so.
* **The tool loop was shown only the twelve tools whose words best matched the message.** A short message ("yes, go
  ahead") matches none, so the tool the next step needed could be left out. A registry of up to
  `harness.tool_show_all` tools (24) is shown whole; a larger one is still ranked.
* **A caller's exact grant of tools (`harness={"_tools": [...]}`) only chose what the model was shown.** A call
  naming another registered tool ran, a plan could use one, `delegate` was offered, and a sub-agent it started was
  offered every tool, `shell` included. The grant now holds for the whole run: a tool outside it is refused (in
  the loop, in words the model reads; in a plan, at validation and when the step runs), `delegate` is offered only
  when the grant names it, learned skills are not offered, and sub-agents and skill runs keep the grant (an agent
  step's own tool list can narrow it, never widen it).
* **The check of an answer saw only the task and the answer**: no policy, no conversation, no tool results. It
  could not tell a figure a tool returned from an invented one, and it could fail a right answer that asks the
  customer to confirm first, which a refinement then rewrote without the facts. The verifier and the refinement
  now read what the answer rests on: the context given with the task, as the run read it, and each step the run
  took with its arguments and what it returned, in as much room as the context has (short results whole, long ones
  sharing what is left; with too many steps, those at both ends: the first and the most recent). A stated fact or
  action the evidence does not support is an issue; asking for a confirmation the context's rules require is not,
  and neither is declining what they forbid. A check now costs the tokens of that evidence too. (A first version
  cut the context to 16,000 characters, a result to 1,500 and a call's arguments to 300; the τ²-bench pilot showed
  checks missing the very facts they were there for: a date of birth from an earlier turn, a price in the middle of
  a search, the payment a booking named. A second kept only the most recent steps and cut each result past 6,000
  characters; in the Business Bench pilot a check saw neither the email whose rules the answer followed, read in
  an early step, nor the notes in the middle of a dump of the input files.)
* **A plan's next part saw every earlier result cut at 600 characters**, so the planner read a 1,151-character
  email broken off mid-sentence and could not plan from the data: it handed the files to a step that wrote code it
  could not run. Results now share a third of `context_tokens`: short ones whole, long ones what is left.
* **A scanned PDF page read as an empty page**: `fs_read` gave its heading alone. A page without a text layer now
  says so, and that only OCR can read an image's text.
* **Workbook numbers read with their float noise**: a sum stored as 85.069999999999993 came back as that, where
  Excel and openpyxl show 85.07. Numbers now read to Excel's 15 significant digits; whole numbers stay as stored.
* **`python` ran code wrapped in a markdown fence as Python, a syntax error.** Models fence code, and a plan passes
  a step's reply on as code (`{"code": "{{s3}}"}`). Text that does not compile but holds one fenced block now runs
  from inside the fence, and the output says so. The planner is told the pattern (an llm step writes the code,
  python runs `{{sN}}`), which the pilots' answerers each found by trying. `python` and `shell` say that their
  output is cut past 20,000 characters, which the model learned only by seeing a cut.
* **The loop's prompt told the model to call several read-only tools at once**, which contradicted a policy saying
  one call at a time; it now yields to the instructions given. The `python` tool said it ran in an "isolated"
  interpreter, which left unclear whether the files it writes persist; it says they do.
* `tests/e2e/relay_llm.py`: `answer --call` waited for ever on a shell's open stdin; with calls, the text is read
  only when stdin has something within a second. Tools are shown with their whole parameter schema (fields,
  allowed values, what is required), as a model is sent them, not only their top-level names and types. The usage
  the fake model and the relay report counts the whole request and answer (about four characters a token), not
  only the system prompt and the last message, which made a long tool loop look as cheap as its first turn. Once
  nothing is left to answer, `next` shows a finished job's exit code and the end of its output again: an answerer
  that cut the first report short lost the result with it.

### Added

* `tests/e2e/`: user journeys through the CLI, the HTTP API and the MCP server, run as subprocesses against a
  scripted OpenAI- and Anthropic-compatible model server. MCP servers and HTTP APIs run as real processes and
  endpoints.
* `tests/e2e/relay_llm.py`: live runs, in which a person or a coding agent answers each model request.
* `docs/RESEARCH.md`: what reading the rest of the dataist.ai digest suggests next. None of it is implemented yet.

## 0.1.0 — 2026-12-08

The first open-source release of the engine, rewritten from scratch as a standard-library Python package with a
command line, an HTTP API and an MCP server.

### Engine

* **Data graph.**
  * Ingests text, Markdown, HTML, DOCX, PDF (optional extra) and code into documents, chunks and entities.
  * Entities come from a model, or from a stated offline heuristic with names normalized across inflections
    (Russian included).
  * Hybrid BM25 + vector search fused by reciprocal rank, with a similarity floor for vector hits.
  * Personalized PageRank by forward push.
  * Agentic GraphRAG with `[n]` citations and a grounding report.
* **Skill graph.**
  * One IR for plans, skills and realized runs. Op kinds: `llm`, `tool`, `code`, `skill`, `agent`, `human`.
    Edge kinds: `data`, `cond`, `error`, `fallback`. Plus `foreach`, `until`, `when` and retries.
  * A wave-parallel runtime with live repair: retry, replace, re-plan.
  * A versioned library (provisional → confirmed → retired, rollback) with SKILL.md import and export.
* **Reasoning graphs** inside every `llm` op: `direct`, `cot`, `sc`, `tot`, `got`, `heavy`, stored with the run.
* **Recursive agent.**
  * Selects a skill before generating a plan; otherwise plans, or works in a tool loop.
  * Verifies the result and refines it once.
  * Sub-agents get curated context, a tool grant, a model role and a postcondition, under a shared budget and a
    depth cap.
  * Whole run trees can be cancelled.
* **Self-learning.**
  * Feedback replaces self-check statistics instead of adding to them.
  * A backward pass (causal diagnosis, then textual gradients that recurse into child runs) produces proposals:
    `eval_add`, `playbook_add`, `skill_edit`, `skill_new`.
  * Skill edits pass an eval gate with leakage exclusion and non-regression.
  * ACE-style playbook, case memory, eval suites with nine check types.
* **Self-harness.** A UCB1 bandit over harness configurations per task type, with single-knob mutation,
  DGM-style parent sampling and pruning.
* **Models.** Offline deterministic model by default; any OpenAI-compatible endpoint (OpenAI, vLLM, Ollama,
  LM Studio, llama.cpp); Anthropic; a model per role.
* **Tools.**
  * Built-ins: files, search, calculator, HTTP, shell, Python, memory.
  * Any MCP server (stdio client) and declarative HTTP APIs.
  * Permission modes, allow/deny rules and approvals.

### Surfaces

* **CLI** `neuronium` / `nrn`: `init`, `run`, `chat`, `think`, `ingest`, `ask`, `remember`, `graph`,
  `skills`, `flow`, `feedback`, `good`, `bad`, `learn`, `playbook`, `eval`, `runs`, `trace`, `serve`, `mcp`,
  `export`, `config`, `doctor`, `tools`, `harness`, `info`.
* **HTTP JSON API** (`/v1`, 41 routes): runs with Server-Sent Events, an approval queue, both graphs, feedback,
  proposals, playbook, harness, evals and trajectories. It binds to loopback by default, with bearer-token auth
  and opt-in CORS.
* **MCP server** over stdio with seven tools.
