# Services that a process works with

A step of a process [put together by hand](BY-HAND.md) writes a row into Google Sheets, sends a message to Telegram, looks an
order up in PostgreSQL. What a service can do is described in a file: its address, how one signs in to it, its actions, each
with the fields a person fills in. 39 such apps come with Neuronium; [your own](#an-app-of-your-own) is one more file.

| What for | Apps |
|---|---|
| tables and databases | `tables` (the workspace's own, no service needed), `google_sheets`, `airtable`, `notion`, `supabase`, `postgres`, `mysql`, `sqlite`, `redis` |
| letters, calendars, people | `gmail`, `outlook`, `mail` (any mailbox, by SMTP and IMAP), `google_calendar`, `google_contacts`, `google_tasks` |
| messengers | `telegram`, `whatsapp`, `slack`, `discord`, `discord_webhook`, `teams`, `twilio` |
| files and documents | `google_drive`, `google_docs`, `onedrive` |
| customers, tasks, code | `hubspot`, `pipedrive`, `jira`, `clickup`, `github` |
| networks, sites, news | `facebook`, `linkedin`, `x`, `reddit`, `youtube`, `wordpress`, `rss`, `apify` |
| other automation | `n8n` |

**What has been tried.** SQL and Redis were run against real servers (PostgreSQL 16, MariaDB 10.11, Redis). The requests to
Google and GitHub were compared with the descriptions their owners publish. Everything else was run against doubles of our
own: **no action has yet been asked of a live account.** A first run of a process may show a field a service wants otherwise;
the step then says what the service answered.

## Connecting

```bash
neuronium connect telegram          # asks what the service needs and checks it
neuronium connect google            # sheets, mail, drive, calendar… with one sign-in
neuronium connect shop --app jira   # a second account, under a name of yours
neuronium connect                   # what is connected, and what is still missing
neuronium connect telegram --remove
```

The questions are asked in the terminal of the computer that Neuronium works on, in English or Russian (`--lang ru`). A
secret is typed unseen and goes into `.neuronium/secrets.env`; the settings keep only the name of the app and what is no
secret. Nothing of it is asked in a chat or on a page, no model sees it, and it never stands in a step, a run or an error. It
goes to the hosts of its app and nowhere else. A server that runs beside sees the new connection at its next call.

How one signs in depends on the service: most give a token to be copied (`connect` says where). Google and Microsoft are
signed in to through a browser: an application is registered once in their console, `connect` asks for its two values, opens
the page and takes what comes back. When the browser is on another computer, copy the address it ended at and paste it. For
Google there is also a service account: a key file, and no browser at all.

## In a step

```json
{"id": "tell", "kind": "tool", "tool": "app__telegram__send", "foreach": "$input",
 "args": {"chat": "-1001234567890", "text": "Order {{= $json.id }}: {{= $json.total }}", "buttons": [["Take it", "Later"]]}}
```

A tool is called `app__APP__ACTION`. `neuronium apps` lists the apps, `neuronium apps telegram` everything one can do, field by
field; `GET /v1/apps` gives the same to a page.

* **`connection`** names the connection when there are several to one app; else the only one is taken.
* **Lists** come page after page up to `limit` (100 unless said), or `all` there are. A list is rows for the steps after it.
* **Files** go in as a file that the row carries (`{{= $binary.bill }}`) and come out the same way ([Files](BY-HAND.md#files)).
* **Several rows in one request**: `"rows": "{{$input}}"` with `"when": "$input"` (sheets, databases, Airtable).
* **`request`** is in every app with an address: any other thing the service can do, signed the same way.
* **Fields are checked before anything is sent**: what is missing, a word that is none of the choices, a date that is none.
* What only reads needs the permission `network`, what writes the permission `write`; approving a version of a process
  allows its steps. A step whose request went out without an answer is not repeated by itself: a person is asked
  ([more](BY-HAND.md#requests-to-other-services)).
* These tools stand in processes only: no model is offered them of itself. An agent in a process may be given them by name
  ([an agent's steps](BY-HAND.md#a-step-that-asks-a-model)).

PostgreSQL and MySQL need a driver: `pip install 'neuronium[postgres]'`, `pip install 'neuronium[mysql]'`.

## An app of your own

One file in `.neuronium/apps/`, called as you like. This one is complete:

```json
{"app": "shop", "title": ["Our shop", "Наш магазин"], "hosts": ["api.shop.example"], "base": "https://api.shop.example/v1",
 "ways": {"key": {"title": "A key", "ask": {"key": {"title": "Key", "secret": true}}, "headers": {"X-Key": "{key}"}}},
 "check": "GET /me", "who": "=$json.name",
 "actions": {
   "orders": {"title": ["Find orders", "Найти заказы"], "request": "GET /orders", "may": ["city", "limit"], "rows": "=$json.items",
              "pages": {"query": {"page": "=$json.more && $page + 1"}},
              "fields": {"city": {"title": ["City", "Город"]}}},
   "ship": {"title": ["Ship an order", "Отправить заказ"], "request": "POST /orders/{order}/ship", "need": ["order"], "may": ["note"],
            "fields": {"order": {"title": "Order", "cut": "/orders/(\\d+)"}, "note": {"title": "Note", "to": "message.text"}}}}}
```

`neuronium connect shop` then asks for the key and tries it; the steps are `app__shop__orders`, `app__shop__ship` and
`app__shop__request`. A file that cannot be used is named with the reason by `neuronium apps`.

A title or a hint is one text, or two: English and Russian. A text that begins with `=` is a [formula](BY-HAND.md#formulas) over
the fields by their names, `$values` (what the connection knows), and of an answer `$json`, `$headers`, `$page`, `$count`; `$time(v)`
writes a time as services take it, `$day(v)` a day, `$isDay(v)` says whether it is a whole day.

| The app | |
|---|---|
| `app`, `title`, `about`, `docs`, `note` | its name in steps; words for people; where the service describes itself; a remark for whoever reads the file |
| `hosts`, `base` | the only hosts its secrets go to; the address that every `request` begins with |
| `ways` | how one signs in: one or several, or names of the shared ones (`["google"]`) |
| `family`, `scopes` | the connection that several apps share; what a sign-in through a browser is to allow |
| `check`, `who` | a request that says whether a connection works; whose it is, from the answer |
| `fault`, `hints` | what an answer that looks fine says is wrong; `{"a word of an error": "what to do about it"}` |
| `headers`, `fields`, `pages`, `size` | what every request has; fields that several actions share; how lists go on |
| `actions` | what can be done |
| `inside`, `same` | the app is the workspace's own and nothing leaves it; actions of another app that are here too |

| An action | |
|---|---|
| `title`, `help`, `note` | words for people |
| `request` | `POST /path/{field}`; or `does`: the function in the code that does it |
| `need`, `may`, `fields` | the fields that are to be filled in, those that may be, and their descriptions |
| `query`, `json`, `form`, `parts`, `headers`, `text`, `file` | what is sent, when it is not simply the fields: a record with formulas in it |
| `body` | where the fields go by themselves: `json`, `form`, `parts`, `query` |
| `answer`, `gives`, `rows` | `file`, `text`, `none` when it is no JSON; what of the answer is given on; the list in it |
| `pages`, `size` | what is sent for the next page (`query`, `json`, `form`: formulas; one that gives nothing ends the list), or its address: `{"next": "=$json.next"}`, `{"next": "link"}` for the header `Link`; `["per_page", 100]`: how a page's size is said, and the most it may be |
| `reads`, `again` | it changes nothing; it can be sent twice without harm |

| A field | |
|---|---|
| `title`, `help`, `need` | words for people; a sign-in field that may stay empty has `"need": false` |
| `kind` | `text`, `long`, `number`, `yesno`, `choice`, `list`, `record`, `date`, `file`, `any` |
| `choices`, `usual` | the words it may be; what holds when nothing is said |
| `cut` | what is meant of a pasted address: a pattern with brackets |
| `to`, `make` | where it goes: `message.text`, `query:q`, `-` for nowhere by itself; a formula of what is sent of it (`value`) |
| `secret` | of a sign-in: typed unseen and kept apart |

| A way to sign in | |
|---|---|
| `title`, `help`, `ask` | words for people; the fields that `connect` asks for (`site`, `host` are kinds for addresses) |
| `headers`, `query`, `basic` | what goes with a request: `{"X-Key": "{key}"}`, `["{user}", "{password}"]` |
| `oauth2` | through a browser: `authorize`, `token` (addresses), `scopes`, `more` |

## Not there yet

* An event of a service does not begin a process: a new letter, a new row, a message (NG-1602).
* The page does not take keys: it says what is missing, and the command.
* Trello, Asana, Todoist, Shopify, WooCommerce, Stripe and others have no description; `http_request` or a file of yours does it.
