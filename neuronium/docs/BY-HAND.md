# A process put together by hand

A task given in words gets its steps from the agent. A process that must run the same way every day is better laid out by a
person, step by step: take the orders, sort them, write to the big customers, send. This page says what such steps are, how
rows of data pass between them, and what can be written into them. It is the same graph as a plan and a skill
([ARCHITECTURE.md](ARCHITECTURE.md#the-skill-graph)): it is drawn on the same page, goes on after a stop from the step it
was at, has versions, shadow runs and approval. A step costs a model call only when it asks a model.

```bash
neuronium flow run examples/flows/orders.json --input rows=@examples/orders.json    # once, as it is written
neuronium process new orders --from examples/flows/orders.json                      # a process, version 1
neuronium process run orders --input rows=@examples/orders.json                     # every day
neuronium process propose orders --from changed.json                                # version 2, in shadow beside it
```

A workflow made in n8n is brought over with the same commands: [N8N.md](N8N.md).

## The file

```json
{"steps": [
  {"id": "start", "kind": "code", "code": "start"},
  {"id": "sort",  "kind": "code", "code": "rows.split", "after": "start",
   "args": {"exits": [{"name": "big", "where": "= $json.total >= 100"}], "else": "small"}},
  {"id": "write", "kind": "llm", "after": "sort.big", "foreach": "$input", "strategy": "direct",
   "prompt": "Two warm lines to {{= $json.customer }} about order {{= $json.id }}", "form": {"subject": "", "text": ""}},
  {"id": "send",  "kind": "tool", "tool": "mail_send", "after": "write", "foreach": "$input", "gives": "rows",
   "args": {"to": "{{= $('start').item.json.email }}", "text": "{{= $json.text }}"}}
], "output": "send"}
```

A step is one operation (`kind`):

| `kind` | What it is | Its fields |
|---|---|---|
| `llm` | one answer of a model | `prompt`, `system`, `form` ([more](#a-step-that-asks-a-model)) |
| `agent` | a model that works with tools until it is done | `task`, `system`, `tools`, `form` ([more](#a-step-that-asks-a-model)) |
| `tool` | one call of a tool | `tool`, `args` |
| `code` | an operation of the engine's own | `code`, `args` |
| `skill` | another graph, by its name; or a group, with the steps in it | `skill`, `inputs`; `graph` |
| `human` | a question to a person | `prompt` |

`after` names what comes before it; a step's `id` or its `name` is how the others call it. A step may also have `retries`,
`until` with `max_iter` (done again until a condition is true) and what the next section says. Beside the steps the file may
hold `notes`, `[{"text": "Ask Ann first", "at": [40, 200]}]`: what a person wrote on the board, for people only.

## Rows

What a step gives is read as **rows**: a list is its parts, one record is one row, a text that is JSON is what the JSON says,
any other text is one row, nothing is no rows. What came to a step is the rows of the steps before it, in the order of its
lines. A step takes them with `$input`:

| In a step | It means |
|---|---|
| `"foreach": "$input"` | once for each row that came; `batch`: so many rows at a time; `at_once`: so many side by side; `pace`: one begins so many seconds after the one before it, at least |
| `"when": "$input"` | once for all of them, and not at all when none came |
| `"rows": "{{$input}}"` | all of them in one field: a service that writes ten rows in one request gets the ten |
| `"gives": "rows"` | what a tool or a model gave is read as rows, those of every item in one list; another word: a record with it in the field of this name, or of this path (`message.content`) |
| `"retries": 3, "pause": 2` | tried again, after 2 seconds, then 4, then 8 |
| `"on_error": "pass"` | a row that fails goes on with the reason in its field `error`; a step that takes all its rows at once, as a program for all of them does, gives one row with the reason. Without it, the step fails |
| `"once": true` | it takes the first row that came, and no other |
| `"never_empty": true` | it gives one empty row where it has nothing to give, so that the steps after it run |
| `"off": true` | the step is switched off: what came goes on as it is |

**A row knows where it is from.** `$('start').item` is the row of the step `start` that this row came from, however many
steps lie between them: an order whose lines were spread into rows, sorted and sent is still found. A program that makes
rows of its own says it with `pairedItem`; where nothing says, the formula fails with a message and does not guess.

**Exits.** `rows.split` and `rows.compare` sort rows into exits, and a line after them takes one: `"after": "sort.big"`. A
branch no row went to does not run. A line of the kind `error` takes the rows a step could not work on, each with its reason:
`{"id": "tell", "on_error": ["send"], …}`. One step may take them of several others, and let its own pass:
`"on_error": ["send", "save", "pass"]`.

## Steps inside a step

A step may hold steps of its own: a **group**, `"kind": "skill"` with a `graph` and no name. It is how several steps are
repeated.

**For every row, or for ten at a time.** The group runs once for each part of the list, and what its last step gives, of all
parts, is what it gives:

```json
{"id": "each", "kind": "skill", "name": "Ten at a time", "after": "orders", "foreach": "$input", "batch": 10, "at_once": 1,
 "graph": {"steps": [
   {"id": "part", "kind": "code", "code": "start"},
   {"id": "send", "kind": "tool", "tool": "mail_send", "after": "part", "foreach": "$input", "gives": "rows",
    "args": {"to": "{{= $json.email }}", "text": "{{= $('orders').item.json.text }}"}},
   {"id": "rest", "kind": "code", "code": "wait", "args": {"seconds": 5}, "after": "send"}]}}
```

**Round until it is done.** `again` names the exit of the last step whose rows go through the group once more; the others
leave it, by the same exits. `max_iter` says how many times round at most (100 unless it is said); rows that are still not
done then fail the step.

```json
{"id": "report", "kind": "skill", "name": "Wait for the report", "after": "ask", "again": "no", "max_iter": 30,
 "graph": {"steps": [
   {"id": "begin", "kind": "code", "code": "start"},
   {"id": "rest", "kind": "code", "code": "wait", "args": {"seconds": 10}, "after": "begin"},
   {"id": "look", "kind": "tool", "tool": "report_state", "args": {"id": "{{= $json.id }}"}, "after": "rest",
    "foreach": "$input", "gives": "rows"},
   {"id": "ready", "kind": "code", "code": "rows.split", "after": "look",
    "args": {"exits": [{"name": "yes", "where": "= $json.state == 'ready'"}], "else": "no"}}]}}
```

The next step takes `"after": "report.yes"`. Where rows leave from several places, the last step is `rows.leave`, which
gives each place an exit.

The first step inside, a `start`, gives the rows the group took. The steps inside read the ones around them by their names,
and a row still knows the row it came from, through the walls of the group in both directions. After a stop the run goes on
from the part, or the time round, it was at. A group may stand in a group.

## Formulas

A text holds formulas in `{{= … }}`: `"Order {{= $json.id }}, {{= $json.total.toFixed(2) }}"`. A text that is one formula
gives its value, a number or a list as it is. A condition begins with `=`: `"when": "= $json.total > 100"`. They are the
everyday part of JavaScript, which people who build processes elsewhere know:

| Name | What it is |
|---|---|
| `$json`, `$json.customer.city` | the row the step is at, a field of it |
| `$input.all()`, `.first()`, `.last()`, `.item` | the rows that came |
| `$('Orders').item`, `.first()`, `.last()`, `.all()` | the rows of an earlier step; each is `{json: …}` |
| `$now`, `$today`, `DateTime`, `Date` | the time, in the zone of the start (`"args": {"zone": "Europe/Paris"}`) |
| `$if(a, b, c)`, `$ifEmpty`, `$min`, `$max` | short forms |
| `Math`, `JSON`, `Object`, `Array`, `Number`, `Intl`, `URL`, `crypto` | as they are known |
| `task`, `inputs`, a step's id | the engine's own names |

A field that is not there is an error that names it; `{{=? … }}` is empty instead.

**Nothing is reached from a formula but what it is given**: no file, no network, no Python, no secret of the environment. It
is read and counted by Neuronium itself (`neuronium/script`), with a limit on steps, on time (5 seconds) and on what it may
fill (250 MB); a pattern that may search for ever is tried in a process of its own.

**Programs.** The operation `script` runs one over the rows: `{"code": "script", "args": {"program": "return $input.all()…"}}`.
It ends with `return` and the rows. `"each": true` runs it once for each row (`$json`, `item`). It has functions, loops,
`async` and `await`, dates, patterns, `console.log`, and runs in a process of its own with a limit on time and memory. It has
no classes, generators or modules, and a request is a step of its own, not a line of a program.

## Operations on rows

They work on all the rows that came at once and cost no model call. A field is named by its path: `customer.city`.

| Operation | What it does | Its settings |
|---|---|---|
| `start` | what the process was started with: the input `rows`, or one row with all inputs, or its task | `sample`: a row, or a list of them, that a process given nothing begins with; `zone` |
| `rows.set` | writes fields into every row | `fields`; `keep`: `all`, `none` or the names kept; `drop`; `types`; `json`: the whole row as text |
| `rows.keep` | keeps the rows for which a condition is true | `where` |
| `rows.split` | sorts rows into exits | `exits`: `[{name, where}]`; `else`; `every`: to each exit that fits; `by`: a formula with the exit's name |
| `rows.sort` | in order | `by`: `"city, -total"`; `shuffle` |
| `rows.limit` | the first ones | `most`; `from: "end"` |
| `rows.unique` | takes out repeats | `by` or `without` |
| `rows.new` | the rows that no earlier run of the process had | `by`: a formula with what tells one from another; `after`: `number` or `date`: only what is larger than all that came before; `most` (10,000); `name`; `forget` |
| `rows.spread` | a row of every part of a list | `field`, `as`, `keep` |
| `rows.gather` | one row of all | `into`, or `fields`: `{"names": "customer.name"}` |
| `rows.group` | totals for each group | `by`; `count`: `[{how, field, as}]`, `how`: `count`, `different`, `sum`, `average`, `least`, `most`, `list`, `first`, `last`, `join` |
| `rows.merge` | several lists together | `inputs`; `how`: `append`, `place`, `all`, `key` (with `on`), `sql`; `keep`: `both`, `all`, `first`, `second`, `rest`; `clash`: `last`, `first`, `both` |
| `rows.compare` | two lists by a key, into `first`, `same`, `different`, `second` | `inputs`, `on`, `without` |
| `rows.rename` | other names for fields | `names` |
| `rows.same` | the rows as they came: a place where lines meet | |
| `rows.leave` | the rows of several steps, each by an exit of its own: the way out of a group | `exits`: `{"done": "{{check.yes}}", "again": "{{rest}}"}` |
| `script` | a program | `program`, `each` |
| `file.read` | what is in a file the row carries: the rows of a table (CSV, Excel), records (JSON), text (PDF, Word, a page) | `file`; `as`: `table`, `json`, `text`, `base64`; `into`; `keep`; `sheet`, `header`, `skip`, `delimiter`, `encoding` |
| `file.make` | a file of the rows, or of a text for each | `as`: `csv`, `tsv`, `xlsx`, `json`, `text`, `html`, `markdown`, `xml`, `base64`; `text` or `from`; `name`; `into`; `fields`; `each`; `keep`; `header`, `delimiter`, `sheet`, `bom` |
| `html.pick` | takes parts of a page by CSS selectors | `from`; `take`: `[{name, select, what, all}]`, `what`: `text`, `html`, `value` or an attribute; `keep` |
| `convert` | turns a text into another form | `how`: `html to markdown`, `html to text`, `markdown to html`, `xml to records`, `json to records`, `records to xml`, `records to html`; `from`, `into`, `keep` |
| `wait` | goes on some seconds later, an hour at most | `seconds` |
| `answer` | what the process answers whoever began it; its rows go on | `as`: `first`, `all`, `json`, `text`, `html`, `file`, `redirect`, `none`; `body`; `status`, `headers`; `title` |
| `fail` | stops the process with a message | `message` |

**A condition** is a formula, or parts a person can choose: `{"left": "{{= $json.total }}", "is": ">", "right": 100}`. `is`:
`exists`, `missing`, `empty`, `filled`, `true`, `false`, `=`, `!=`, `>`, `>=`, `<`, `<=`, `has`, `starts`, `ends`, `matches`,
and the last four with `not`; `as`: `number`, `date`, `text`, `yesno`, `length`; `case: false`: capital letters do not count.
Several go into `{"all": […]}` and `{"any": […]}`.

**What a process remembers.** `rows.new` lets a row through once, however many times the process is run: a process that looks
for letters every hour answers each letter once. The rows count as had from the moment they went through: if the run fails
after that, go on with it (`resume`), for the next one will not take them again. Steps with the same `name` share what they
remember, and `"forget": true` makes every row new again. Of a value only its hash is kept. A program writes down what it
needs next time with `$getWorkflowStaticData('global')`: a record that all programs of the process share, or `'node'`: of this
step alone. A run in shadow finds all this as the run beside it found it, and writes nothing.

## Files

A row carries a file in a field, as a card with its name, type and size; the bytes lie in the folder of the run
(`.neuronium/files`) for 30 days after the last one came (`files.keep_days`), or until the run is forgotten. A formula reads
it as `$binary.invoice`: `{{= $binary.invoice.fileName }}`; a field that takes a file gets the card, `{{= $binary.invoice }}`.

```json
{"steps": [
  {"id": "take", "kind": "tool", "tool": "fs_open", "args": {"path": "sales/*.xlsx"}, "gives": "rows"},
  {"id": "rows", "kind": "code", "code": "file.read", "after": "take"},
  {"id": "sums", "kind": "code", "code": "rows.group", "after": "rows",
   "args": {"by": ["city"], "count": [{"how": "sum", "field": "total", "as": "total"}]}},
  {"id": "book", "kind": "code", "code": "file.make", "after": "sums", "args": {"as": "xlsx", "name": "by city"}},
  {"id": "save", "kind": "tool", "tool": "fs_save", "after": "book", "foreach": "$input", "gives": "rows",
   "args": {"file": "{{= $binary.file }}", "path": "reports/"}}
], "output": "save"}
```

The tool `fs_open` takes files of the project into the rows, `fs_save` puts one back (it writes: it asks, unless the
permissions allow it), `listen` writes down what is said in a recording (`{"file": "{{= $binary.voice }}"}`), by the model of
the settings that hears voice messages (`speech`). A program gets the bytes with
`this.helpers.getBinaryDataBuffer(0, "invoice")` and gives a new file with `prepareBinaryData`. A text from outside that looks like a card opens nothing: only files that a step of a process gave
can be opened, and by an employee only those of its own run.

## Requests to other services

Google Sheets, a mailbox, Telegram, Slack, Notion, PostgreSQL and some thirty others have steps of their own, with a field for
each thing to fill in, and are connected by a command: [APPS.md](APPS.md). Any other service is asked with `http_request`.

`http_request` sends one request and gives what the service answers: JSON as data, a text in the field `data`, anything else
as a file there.

```json
{"steps": [
  {"id": "start", "kind": "code", "code": "start"},
  {"id": "goods", "kind": "tool", "tool": "http_request", "after": "start", "gives": "rows",
   "args": {"url": "https://api.shop.example/goods", "query": {"state": "new"}, "connection": "shop",
            "pages": {"query": {"page": "= $pageCount + 1"}}}},
  {"id": "order", "kind": "tool", "tool": "http_request", "after": "goods", "foreach": "$input", "gives": "rows",
   "retries": 2, "pause": 2,
   "args": {"method": "POST", "url": "https://api.shop.example/orders", "connection": "shop",
            "json": {"goods": "{{= $json.id }}", "count": 10}}}
], "output": "order"}
```

| Setting | What it says |
|---|---|
| `method`, `url`, `query`, `headers` | the request; a list in the query gives its name many times (`arrays`: `brackets`, `indices`) |
| `json`, `form`, `parts`, `text`, `file` | its body, one of them: `parts` may hold files; `type`: its content type |
| `connection` | the connection that signs it |
| `answer`, `into`, `whole`, `any_status` | how the answer is taken: `auto`, `json`, `text`, `file`, `none`; the field for a text or a file; with status and headers; an answer that says it failed is an answer |
| `pages` | the next page: `next`, a formula with its address, or fields of the `query`, `json`, `form`, `headers` that are formulas of `$response`, `$pageCount`; `until`, `status`, `most` (100), `pause`; `given`: other names these formulas know, `{"$json": "{{= $json }}"}` |
| `timeout`, `redirects`, `repeat` | seconds (300); `false`: a redirect is the answer; `true`: it changes nothing, though it is a POST |

**A connection** is how steps sign in to a service. `neuronium connect shop` makes one by questions. It stands in the settings
under a name of yours, and its secrets in the environment or in `secrets.env`:

    "connections": {"shop": {"hosts": ["api.shop.example"], "headers": {"X-Key": "${SHOP_KEY}"}}}

`headers`, `query` and `basic` (`["user", "${PASSWORD}"]`) are what it adds. **A secret goes to the hosts of its connection
and nowhere else**: not to an address that came with the data, nor to where a service sends the request on. It does not stand
in the step, in what is kept of a run, or in an error.

**What is sent once is sent once.** A service that asks to wait (429, 503) is waited for. A request that changes something
and got no answer may have been done: it is not sent again by itself, whatever `retries` says. A person is asked; with nobody
there it goes by the line `error` or on with its reason (`on_error`), and where neither is laid out the run stops there, and
asks when it is gone on with.

## A step that asks a model

An `llm` step is one answer. An `agent` works with tools, turn by turn, until it is done. Either is told what you wrote for
it, the date and the rules of the product that runs the process, and **nothing else of the engine's**: no lessons, no similar
tasks, nothing it remembers. So what one customer said does not reach another. No model judges the answer unless you ask.

```json
{"id": "help", "kind": "agent", "after": "start", "foreach": "$input", "gives": "answer",
 "system": "You answer the customers of a flower shop, in two or three sentences.",
 "task": "{{= $json.text }}", "talk": "{{= $json.chat }}",
 "tools": ["calc",
   {"name": "find_order", "about": "Finds an order by its number", "kind": "tool", "tool": "http_request",
    "args": {"url": "https://api.shop.example/orders/{{= $fromAI('number', 'the number of the order') }}", "connection": "shop"}},
   {"name": "return_money", "about": "Gives the money back for an order", "kind": "skill",
    "inputs": {"order": "{{= $fromAI('number') }}", "why": "{{= $fromAI('reason', 'why, in one line') }}", "chat": "{{= $json.chat }}"},
    "graph": {"steps": [
      {"id": "asked", "kind": "code", "code": "start"},
      {"id": "boss", "kind": "human", "prompt": "Money back for order {{= $json.order }}: {{= $json.why }}?", "after": "asked"},
      {"id": "note", "kind": "tool", "tool": "fs_write", "after": "boss",
       "args": {"path": "returns/{{= $('asked').item.json.order }}.txt", "content": "{{= $json }}"}}]}}]}
```

| Field | What it says |
|---|---|
| `system` | what the model is told whatever it works on: who it is, how it writes, what it does not do |
| `prompt`; of an agent `task` | what it works on this time |
| `talk` | the conversation it goes on with: a formula with what tells one from another. `{"key": …, "last": 10}`: it reads the last ten exchanges and not five. The process keeps them (500 of a conversation); a run in shadow reads them and adds none; those of a run that is forgotten go with it |
| `pictures` | the files whose pictures it is shown: `"{{= $binary.photo }}"`, or `"{{= $binary }}"`, all of the row. A model that sees none (`vision` in its settings) fails the step: what nobody looked at is not described |
| `form` | the form of the answer, [below](#the-form-of-an-answer) |
| `role` | which of the models in the settings (`roles`) answers |
| `strategy` of an `llm` | `direct`, as it is unless you say, or `cot`, `tot`… to think first |
| `tools` of an `agent` | all it may call: names of tools, and steps. `mcp__crm__*`: every tool of the server `crm`, which may be connected later. Without the field: what it could call in a task given in words, but for the engine's memory. `ask_person` and `delegate` are names, too |
| `turns` of an `agent` | how many times over it may call them; unless you say, only the limits of the run stop it |
| `check` of an `agent` | what its result must be; a second model looks, and sends it back once |
| `mode` of an `agent` | `plan`: it lays out a graph of its own first, as with a task given in words |

**A step as a tool.** An agent may use steps of yours as tools: a `tool` with everything filled in but one number, a program,
a group, a question to a person, another agent. The model is shown its `name`, what it is `about` and what is left for it to
fill in, `$fromAI('number', 'what it is', 'number', 1)`: a name, what it is, its type (`string`, `number`, `boolean`, `json`)
and what holds when it says nothing. It sees neither the address nor the connection, and cannot change them. A permission is
asked, and a rule holds, for the tool behind the step, with what it is called with. The steps read the row the agent works on.

## The form of an answer

A step that asks a model may say the form of the answer: a JSON Schema, or an example, `"form": {"subject": "", "urgent":
true}`. The model is asked for it; code reads the answer, mends what can only mean one thing (a fence round it, `"3"` where a
number is meant) and checks it. An answer in another form is sent back once, with what is wrong; a second one fails the step.
The next step reads a record and not a text. A form may hold formulas, or be one: the kinds to choose from can stand in a
table of yours.

## What it may cost, and when it fails

* What a tool is not given and needs, or is given and does not take, a formula that cannot be read, a step that is not there:
  all of it is said when the process is laid out, before anything runs.
* A run of a process has limits of its own, larger than a task's: `processes.max_total_ops` (5000 calls of tools, models and
  helpers), `max_llm_calls` (500), `max_seconds` (3600), `max_foreach` (500 rows through a step that asks a model, an agent
  or a person), `max_rows` (5000 rows through a step that calls a tool). Operations on rows and programs count towards none
  of them but the time. A limit that is reached fails the run and names its setting; nothing is left out in silence.
* Nothing plans such a process, and no model judges its answer: it costs the calls its steps make, an agent one for each
  turn. A checklist set for the skill is checked as always.
* A step that fails fails the run, wherever it stands, unless a line `error` or `fallback` leaves it. The run can go on from
  there once the cause is gone (`neuronium resume RUN`): what was done is not done again.
* A run gives what a step `answer` says, else what the `output` gives. When no row got as far as the output, there was nothing
  to do: the run did well, and gives no rows.
* A tool that acts asks a person as anywhere else (`permissions`).

## Not there yet

* A wait is at most an hour and holds the run; waiting for days, a schedule and a start by an event of another program are on
  the way (NG-1502, NG-1602).
