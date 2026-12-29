# A workflow from n8n

A workflow made in n8n becomes a process here ([BY-HAND.md](BY-HAND.md)): its nodes become steps, its lines the order they go
in, its expressions and programs work as they are written. A node there is no step for yet stands in its place under its own
name and stops the run when it is reached: nothing is left out in silence.

```bash
neuronium flow show orders.json                        # what it would be, and what is left to do; nothing is kept
neuronium process new orders --from orders.json        # a process, version 1
neuronium process run orders                           # begins with the rows pinned to its trigger, or --input rows=@rows.json
neuronium process propose orders --from orders.json    # the workflow after a change there: the next version, in shadow
```

The file is what n8n gives as *Download*, what it puts on the clipboard when nodes are copied, or a template as its gallery
gives it. Over HTTP it goes as `plan` to `POST /v1/processes`, and to `/v1/processes/check` for a look
([API.md](API.md#static-processes)). Nothing in the file is run while it is read.

## The report

It says one of four things of every node:

| | |
|---|---|
| **ready** | it works. Where it works, but not quite as there, the report says in what |
| **to connect** | it works once its service is connected: the report names each connection, how it signs in and to which host. How to write one: [BY-HAND.md](BY-HAND.md#requests-to-other-services). A secret is never in the file, and never asked for by the report |
| **to finish by hand** | there is no step for it yet, or something in it could not be read. The step keeps the settings it had there (`meta.was`) |
| **left out** | nothing leads to it, so it never ran there either, or it does nothing that is needed here |

## What becomes of what

| There | Here |
|---|---|
| What begins it: `manualTrigger`, `start`, `scheduleTrigger`, `cron`, `interval`, `webhook`, `formTrigger`, `chatTrigger`, `manualChatTrigger`, `executeWorkflowTrigger`, `errorTrigger`, `workflowTrigger`, `n8nTrigger`, `evaluationTrigger`, `localFileTrigger`, `emailReadImap`, `rssFeedReadTrigger`, `mcpTrigger`, `sseTrigger` | a `start`, with what is to begin it kept beside it (`meta.trigger`). For now a person or a program begins it, with the data that would come; starting by itself is NG-1602 |
| Rows: `set`, `if`, `filter`, `switch`, `merge`, `compareDatasets`, `aggregate`, `splitOut`, `sort`, `limit`, `removeDuplicates`, `summarize`, `renameKeys`, `itemLists`, `noOp` | `rows.*` |
| Programs: `code`, `function`, `functionItem`; expressions in any field | `script` and formulas, in the language of the engine's own. No modules and no requests from a program; Python in a node is to be written anew |
| Loops: `splitInBatches`, and any lines that lead back | a group, gone over in parts or round until it is done. Steps around it and in it read each other as there |
| `wait`, `stopAndError`, `respondToWebhook`, `executionData`, `debugHelper` | `wait` (an hour at most for now), `fail`, `answer` |
| `executeWorkflow` that calls the workflow itself | a group with the steps it calls. One that calls another workflow is to be finished by hand |
| `httpRequest`, with its pages, files, forms and ways to sign in | `http_request` with a connection |
| Files: `extractFromFile`, `convertToFile`, `readWriteFile`, `spreadsheetFile`, `readPDF`, `readBinaryFile`, `readBinaryFiles`, `writeBinaryFile`, `moveBinaryData` | `file.read`, `file.make`, `fs_open`, `fs_save` in the project's folder |
| Texts: `html`, `htmlExtract`, `markdown`, `xml`, `crypto`, `dateTime` | `html.pick`, `convert`, formulas |
| `form`, the page at its end | `answer` |
| An `agent` with its model, memory, tools and the form of its answer | an `agent` step: the model of your settings, `talk`, steps as tools, `form` |
| Its tools: a program, a part of the workflow, a request, another agent, a server of tools, a calculator | steps of their own, as they are laid out in the process |
| `chainLlm`, `openAi`, `googleGemini`, `anthropic` | an `llm` step: words, words about pictures. A recording is written down by the model of your settings that hears (`speech`). Making pictures and speech: not yet |
| `informationExtractor`, `textClassifier`, `sentimentAnalysis`, `chainSummarization` | an `llm` step with a form, and exits where the node has them |
| `mcpClient` | a tool of a server in your settings (`mcp_servers`) |
| What a node does when it fails, how often it tries again, that it runs once, always gives something, or is switched off | the same settings of a step (`on_error`, `retries`, `once`, `never_empty`, `off`) |
| Sticky notes, places on the board, notes at a node | kept (`notes`, `meta.at`, `meta.note`) |

**Not there yet**: services by their names (`googleSheets`, `gmail`, `slack`, `telegram`, a data base…), their triggers, tables
of n8n's own, stores of vectors. Every such node is named in the report as one to finish by hand; a service that takes a key
can be called with `http_request` meanwhile.

## What works in another way

* **The models are yours.** A step asks the models of your settings and not the one the file names; the report says which
  one that was. No model is asked anything the workflow does not say.
* **A person is asked before a step acts**, unless your permissions allow it: a request that changes something, a file
  written. n8n asks nobody.
* **A request that changes something is sent once.** Where no answer came, a person is asked whether it was done. There it is
  sent again.
* **A run that stopped goes on from the step it was at**, inside a loop as well.
* Secrets go to the host of their connection only.

## How it was checked

* Every kind of node above is laid out and run in the tests, on small workflows written for them
  (`tests/test_n8n.py`), with what the node gives there read from its description. Nothing of n8n's code, texts or tests is
  copied; n8n's licence does not allow it, and no part of n8n is needed here.
* The 11,813 different formulas found in 1,042 published templates were counted here and by n8n's own library, on the same
  made-up data: 11,794 gave the same.
* The templates themselves were read and laid out, and **not run against real services**: that takes accounts of their own.
* Of 1,042 templates (the 299 most viewed and 759 taken at random, 14,448 in all; 33 of them are sold and show no settings):
  none stops the reading; 68 % of the nodes are ready, need a connection only, or are not needed; 11 % of the templates come
  over whole. What keeps the rest is almost always a service by its name.
