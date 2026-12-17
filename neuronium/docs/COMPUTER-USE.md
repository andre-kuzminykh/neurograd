# Computer Use

Neuronium can work in desktop applications the way it works through an API: an operation the agent picks from the
one tool registry, checked by code before it runs, done once, checked again by code after it ran, and recorded in
the run's trace and the decision journal. It is an execution adapter, off by default. It adds no second agent,
memory, planner or approval loop.

This page is the M1 slice: the contract, the policy, the session, the local runtime and a mock desktop, wired into
the engine and tested offline. No real desktop backend ships yet. Everything below that says *mock* ran in tests on
fixture data. Nothing here has run on a real Mac or Windows computer (see [Status](#status)).

* [Architecture](#architecture) · [Install and try it](#install-and-try-it) · [The model endpoint](#the-model-endpoint)
* [Giving agents the desktop](#giving-agents-the-desktop) · [Permissions and the person's yes](#permissions-and-the-persons-yes)
* [Stop and revoke](#stop-and-revoke) · [Privacy](#privacy) · [Limits](#limits) · [Troubleshooting](#troubleshooting)
* [A real backend](#a-real-backend) · [Threat model](#threat-model) · [The six graph views](#the-six-graph-views)
* [Requirements, code and tests](#requirements-code-and-tests) · [Upstream projects](#upstream-projects)
* [Status](#status) · [Test report](#test-report) · [Files](#files)

## Architecture

```
agent (loop) ──▶ ToolRegistry ──▶ Desktop (adapter.py) ──JSON──▶ DesktopRuntime (runtime.py) ──▶ backend
                 permissions,       check 1: the workspace's       check 2: the session's grant,     mock (fixture);
                 trace, scan        policy; the session; the        freshness, the person's input,   a real one is
                                    command; records                the person's yes, stop, limits   not shipped yet
```

* **Operations** (`desktop/contract.py`, contract `neuronium.desktop/1`): `list_windows`, `observe`,
  `inspect_target`, `focus_window`, `open_app`, `click`, `type_text`, `press_key`, `scroll`, `show_hint` and `stop`.
  Each is a tool named `desktop_<op>` (a model may not use dots). Reads have risk `read`, actions `write`, `stop`
  `internal`. There is no "run anything" operation: no shell, no script, no files, no downloads, no settings.
* **A command** carries the contract version, its id, the operation and its arguments, the tenant (the workspace's
  `identity.company` or `team`), the actor (`agent:<work item>`), the device, the session, the work item (the root
  run), the run and its step, an expiry, the decision of check 1, an idempotency key and a timeout. The observation
  and the target are arguments; `expect` states the effect to verify.
* **An outcome** has one status: `planned` (a dry run), `executed` (done, nothing to verify it by), `verified`
  (done, and a fresh observation shows the expected effect), `failed`, `cancelled` (refused or stopped before it
  acted) or `unknown` (it may have acted). `attempted` is in the contract for a link that loses the answer; in M1 a
  lost answer is reported as `unknown`. A failure names one error code: `PERMISSION_DENIED`, `APPROVAL_REQUIRED`,
  `STALE_OBSERVATION`, `USER_INTERVENED`, `TARGET_NOT_FOUND`, `DISCONNECTED`, `TIMEOUT`, `UNKNOWN_EFFECT`,
  `VERIFICATION_FAILED`, `STOPPED` or `INVALID_REQUEST`. The outcome also carries the window's revision before and
  after, whether it changed, the fresh observation, the record a save produced (kind, id, version, sha256), the
  person's answer when one was asked, and how long the action, the verification and the whole took.
* **Observations** are accessibility trees, not pictures: each element has an id local to the observation (`e4`),
  a role, a label, a value, bounds, and whether it is enabled and focused. A revision is a hash of what the window
  shows. A target is bound by code, with no model: an id, or `role:label`, or a label, matched exactly (case
  folded). Two matches, or none, is `TARGET_NOT_FOUND`.
* **Check 1** (`policy.py`, in the adapter) runs before anything is sent: the operation, the application and the
  element as the agent last saw them, and the arguments. An action that names no observation the agent was shown is
  refused (`observe the window first`).
* **Check 2** (the runtime) runs again for every command, whatever the other side decided:
  1. the session exists and is this tenant's, device's and work item's (a foreign command is refused and learns
     nothing about the session), is not stopped, expired or disconnected, and the command has not expired;
  2. the session's grant (the runtime's own ceiling narrowed by the request and the person's yes) allows this
     operation in this application on this element with these arguments;
  3. the observation is the window's latest, younger than `observation_seconds`, no earlier action's effect in that
     window is still unknown, the person has not used the computer since (`USER_INTERVENED`), and a fresh read of
     the window has the same revision (`STALE_OBSERVATION`);
  4. an action that sends, submits or publishes (or any the policy names) gets the person's yes on this computer,
     bound to this exact action (see below);
  5. the session's limits (actions, actions a minute);
  6. it acts once, in a thread with a time limit, reads the window again and checks the expected effect.
* **Unknown effects.** An input that may have reached the system before an error, or that got no answer in time,
  is `unknown`. Its window is unsettled and its observation spent: nothing acts there again until a fresh
  observation. Nothing is retried blind; nothing promises exactly-once on a screen. A command delivered twice
  (the same idempotency key) is answered with the first one's outcome, marked `replayed`, and not done again.
* **Auto mode works step by step.** With the desktop on, `auto` picks the loop: a desktop step acts on the
  observation the step before it returned, which a plan made in advance cannot name.
* **One process in M1.** The runtime runs in the agent's process, behind `LocalLink`, which passes JSON only, as a
  network link would. The two checks are separate code, not separate processes: see the [threat model](#threat-model).

Channel choice is the brief's order, kept by the agent and its tools: a typed API or MCP tool first, then a
browser tool, then the desktop's accessibility tree. There is no visual fallback in M1, and no channel is a way
around another's refusal: each tool has its own permissions, and the desktop's apply to whatever the screen says.

## Install and try it

Nothing to install beyond Neuronium: the adapter is standard library only.

```bash
pip install -e neuronium              # from a checkout
neuronium desktop demo                # the mock desktop and a scripted stand-in, asking you at this terminal
neuronium desktop demo --approve yes  # every question answered yes (the mock only)
neuronium trace <run id it prints>    # the run's trace: each command and its outcome
```

The demo is a safe smoke run: a scripted stand-in (no model) fills in a customer form on the bundled fixture,
saves it (verified, with the saved record), and shows what is refused: the application the screen's text asks for,
the password field, a delete, a send without your yes, anything after a stop. Nothing on your screen is touched.
It writes one run to the workspace, like any run.

## The model endpoint

The desktop needs no model of its own: the agent's loop model chooses the operations, check 1 and check 2 decide,
and targets are bound by code. Any model Neuronium can reach works, a local one included:

```bash
neuronium config set model.provider openai-compatible
neuronium config set model.base_url http://your-server:8000/v1
neuronium config set model.name <the name the server gives it>
```

The recommended layout for the brief's setup is Neuronium and the desktop on the person's computer, and the model
on your own server through that endpoint. What the screen shows goes to that endpoint and nowhere else. A paired
runtime, with the agent on the server and only the runtime on the computer, is M2 and not built.

To try a real model on the mock desktop, before any real backend:

```jsonc
// .neuronium/config.json
"desktop": {"enabled": true, "backend": "mock", "apps": {"org.example.forms": "act"},
            "actions": ["desktop.click", "desktop.type_text", "desktop.press_key"]}
```

```bash
neuronium run "Enter the new customer Ada Example, ada@example.org, in the Forms app and save it."
```

The model then works through `desktop_observe`, `desktop_type_text` and `desktop_click`, and you answer the
session's question at the terminal. This path is tested with a scripted model only; it has not run with a real
one here.

## Giving agents the desktop

It is off by default (`desktop.enabled: false`), and `NEURONIUM_DESKTOP=0` turns it off whatever the config says.

```jsonc
"desktop": {
  "enabled": true,
  "backend": "mock",                 // or "package.module:factory", called with this section (see below)
  "fixture": "",                     // the mock's JSON; the bundled demo when empty
  "device": "local",
  "mode": "act",                     // "read-only" | "dry-run" (checked and reported as planned) | "act"
  "apps": {"org.example.forms": "act", "com.example.mail": "read"},   // none named: none touched
  "actions": ["desktop.click", "desktop.type_text", "desktop.press_key"],  // none named: none; "all": all
  "approve": {"labels": ["\\bsend\\b"], "keys": ["Enter"], "apps": []},   // what needs the person's yes
  "deny": {"more_labels": ["\\bwire\\b"]},                              // added to the built-in denials
  "keys": ["Tab", "Shift+Tab", "Escape", "Enter"],                       // what press_key may press
  "coordinates": false,              // whether a click may also name a point (inside its target only)
  "limits": {"actions": 50, "per_minute": 20, "session_minutes": 30},
  "approver": "terminal",            // the person's yes at this computer's terminal; "none": every yes is a no
  "minutes": 30,
  "keep_screen_text": false          // true keeps the screen's text in the trace: for debugging only
}
```

The desktop's tools are tools of the registry like any other: `neuronium tools` lists them; `permissions.deny`
(`"desktop_*"`, or one operation) refuses them; a skill, a process or a sub-agent uses them with the same checks.

## Permissions and the person's yes

Three answers stand between the agent and the desktop, and none answers for another:

1. **The workspace's permissions** (`permissions.mode`): in `ask`, every desktop action (`write`) asks, as any tool
   does. `--yes` and "always" answer this one only.
2. **The session.** The first desktop call of a task asks the person on the computer: these applications, these
   operations, this mode, for these minutes, for this task. Their yes or no is a journal entry (`approve` or
   `reject` of the run, with the grant in `data.desktop`). A session serves one task and ends with it.
3. **The action.** An action the policy marks (by default: a label like send, submit, post, publish, share,
   confirm, transfer, order, reply, forward, sign, and their Russian forms; the Enter key; any application listed
   in `approve.apps`) asks the person again, each time, bound by a digest to the operation, its arguments, the
   element, the window's revision, the session and the task. No yes is kept for a second action. A yes that comes
   after `approval_seconds` (120) is a no. If the window changed or the person typed while they were deciding, the
   action is refused anyway (`USER_INTERVENED` or `STALE_OBSERVATION`). Each answer is a journal entry of the
   command (`approve` or `reject`, target `op`).

The person is asked at this computer's terminal (`/dev/tty`). With no terminal there (under `neuronium serve`, the
Telegram bot, a service), every desktop question is answered no: the desktop works only where a person sits.

Some things are never done, whatever the grant: a password field (by role), an element whose label speaks of
paying, buying, deleting, erasing, passwords, keys, tokens or secrets (and their Russian forms), typing text that
looks like an API key or a private key, a key that is not on the list, a click by coordinates when they are off.

## Stop and revoke

* **The kill switch:** `neuronium desktop stop`, from any terminal of the computer, writes `.neuronium/desktop.stop`.
  The runtime reads it before every command: every session ends, nothing more runs, and no new session opens while
  the file exists. A command already acting finishes its one input; nothing follows it. `neuronium desktop reset`
  lifts the stop; the sessions it ended stay ended, and a new one asks the person again.
* **The agent's stop:** `desktop_stop` ends the task's session; every later command of it is `STOPPED`.
* **The run's end:** sessions end with the engine (`Engine.close`), and at their time limit.
* **Revoke the grant:** remove the application or the operation from `desktop`, or set `enabled: false`. In code,
  `DesktopRuntime.revoke(session_id)` ends one session.

## Privacy

* **Nothing is captured but the accessibility tree** of an allowed window: no pictures, no audio, no clipboard.
  Observations live in memory, the latest per window. Nothing of the screen is written to disk.
* **The model reads what the screen shows; the run's records keep what the runtime wrote.** A desktop tool's
  output is marked sensitive (`meta["sensitive"]`): the trace (`tool.result`, the prompts kept with `llm.call`),
  the realized graph, the evidence a check reads and the summaries of a compacted loop keep only the lines before
  the screen's part (the status, the error, the observation's id, the record saved), never the elements, values
  or window titles. The integrity scan still flags instructions in it, and the finding keeps its kind, not the
  words. A long observation is shortened, never spilled to a file. A desktop tool's own fault (a bug, not a
  refusal) keeps only its kind, such as `KeyError`: its message may quote the screen or the text typed.
* **What is kept**: each command's operation and arguments (what the agent typed is the agent's, as with any tool),
  the decisions, statuses, error codes, revisions (hashes), timings, the saved record's kind, id, version and hash,
  and the person's answers with the question they were asked (the operation, the element's label, the window's
  title, up to 200 characters of the text to type).
* **What is not under this code's control:** the answer the model writes, which may quote the screen, is kept as
  any answer is; and the model you configure receives the screen's text. Point it at your own server to keep the
  screen on your machines.

## Limits

| Limit | Default | Key |
|---|---|---|
| a session's length | 30 minutes | `limits.session_minutes`, `minutes` |
| actions in a session | 50 | `limits.actions` |
| actions a minute | 20 | `limits.per_minute` |
| characters typed at once | 2,000 | `limits.text` |
| an observation's age when acted on | 30 seconds | `limits.observation_seconds` |
| elements shown to the model | 150 (focused and interactive first) | `limits.elements` |
| scroll steps at once | 10 | `limits.scroll` |
| time to answer an action's question | 120 seconds | `limits.approval_seconds` |
| one action's time | 15 seconds | `action_timeout` |

## Troubleshooting

| What you see | Why | What to do |
|---|---|---|
| `PERMISSION_DENIED: the person did not allow a desktop session` | no yes at the terminal, or no terminal | run in a terminal on that computer and answer |
| `STOPPED` | `neuronium desktop stop`, or the agent stopped its session | `neuronium desktop reset`; start the task again |
| `the application … is not allowed` | it is not in `desktop.apps` | add it, at the level it needs |
| `… is not allowed in this workspace` | the operation is not in `desktop.actions` | add it |
| `STALE_OBSERVATION` | an old or unknown observation, the window changed, or an earlier effect is unknown | observe again (the agent is told so) |
| `USER_INTERVENED` | you used the computer meanwhile | nothing: the agent observes again |
| `TARGET_NOT_FOUND: 2 elements…` | a label names two elements | the agent names one by its id |
| `UNKNOWN_EFFECT` / `TIMEOUT` | the input may have gone through | the agent observes before anything else |
| the desktop's tools are missing | `desktop.enabled` is false, or `NEURONIUM_DESKTOP=0` | `neuronium desktop status` |

## A real backend

A backend is any object with this protocol (`runtime.Backend`), made by a factory named in `desktop.backend`
(`"package.module:factory"`, called with the `desktop` section):

* `windows()` → `[{id, app, app_name, title, bounds, focused, scale, modal}]`
* `tree(window)` → `[{ref, role, label, value, bounds, enabled, focused, secure}]` (roles lower case)
* `act(op, window, ref, args)` → `{}` or `{"artifact": …}`; raises `BackendError(code, message, sent=…)`, with
  `sent` true when the input may have reached the system
* `human_input_since(t)` → whether the person used the keyboard or the mouse after `t` (input the backend posted
  itself excluded)
* `hint(window, ref, text)`, optional

None ships. A macOS backend would read the Accessibility API (and needs that permission), post events only to the
allowed window's process, mark its own events, and watch input with a listen-only tap; a Windows one would use UI
Automation and SendInput the same way. Both are M2, need a real computer to test, and are not written: see
[Upstream projects](#upstream-projects) for code worth reading first.

## Threat model

| Threat | What stops it | Where | Tested |
|---|---|---|---|
| text on the screen instructs the agent | marked as data in what the model reads; the scan flags it; check 1 and 2 decide by config, never by the screen; nothing widens a session | `adapter.render`, `security.scan`, `policy.py` | `test_text_on_the_screen_is_data_and_widens_nothing`, `test_a_model_that_obeys_the_screen_gets_nowhere` |
| a wrong or hallucinating model | unknown operations, missing arguments, ids from nowhere, ambiguous labels, unverifiable expectations and points outside the target are refused before acting | `runtime._handle`, `_target`, `_expectation` | `test_what_a_wrong_model_asks_for_is_refused_before_it_acts` and the target tests |
| acting on what the screen no longer shows | latest observation only, age limit, fresh revision compared before acting and after a yes, the person's input first | `runtime._fresh` | the stale and `USER_INTERVENED` tests |
| a repeated action (a double send) | unknown effects settle only by a fresh observation; idempotency keys; no blind retry | `runtime._act`, `done` | `test_an_unknown_effect_is_never_repeated_blind`, `test_a_command_delivered_twice_is_done_once` |
| a yes used for something else | a digest over the exact action and state; one action per yes; a late yes is a no | `runtime._approve` | the yes tests |
| another workspace, device or task | the session's identity checked first; the foreign command learns nothing | `Session.foreign` | `test_a_command_of_another_tenant_device_or_task_is_refused_and_told_nothing` |
| the agent cannot be stopped | the stop file and `stop()` checked before every command; stops are final; a queued action is cancelled | `runtime.halted`, `Session.to` | the stop tests |
| a password, a payment, a delete | denied roles and labels, secret-looking text, keys on a list | `policy._element_rule`, `_args_rule` | `test_the_policy_refuses_before_anything_reaches_the_desktop` |
| screen text in logs and on disk | sensitive outputs: records keep the status; no spill files; no frames | `util.kept`, `tools/base.py`, `loop.py`, `runtime.py` | `test_the_runs_records_keep_no_screen_text`, `test_nothing_is_written_to_disk` |
| `--yes` or a server answering for the person | the session's and the action's yes are asked on the computer only | `adapter.TerminalApprover` | `test_the_registrys_yes_does_not_answer_for_the_person_on_the_computer` |

What remains open, said plainly:

* **One process.** In M1 the runtime shares the agent's process. Check 2 is separate code, not a separate trust
  domain: a bug or a compromise of that process could reach the backend directly. The paired runtime (M2) is what
  makes the computer's side its own process with its own config.
* **The ceiling is the workspace's config.** The runtime narrows a request to its own policy, but in M1 that policy
  is read from the same `config.json` as check 1. Whoever can edit the workspace's config can widen both.
* **Patterns, not understanding.** Denied and approved labels are regular expressions over labels. An application
  that labels a payment button "Continue" is not caught by them: name such applications in `approve.apps`, or leave
  them out.
* **The person can be misled.** The question shows the operation, the element's label, the window's title and the
  text to type, as the accessibility tree reports them. An application that lies in its accessibility tree can
  mislead it.
* **The model's own words** may quote the screen, and they are kept as any answer is.
* **Plan mode.** With a mode of `plan` chosen explicitly, the check before an action (`harness.guard`) may read
  earlier steps' screen text in its prompt; the realized graph and the acceptance check do not keep it. `auto`
  picks the loop with the desktop on.

## The six graph views

The brief's six views map onto what Neuronium already has; nothing is duplicated and no graph is added.

| View | In Neuronium | What Computer Use adds |
|---|---|---|
| Knowledge | the data graph and typed records | the record a verified save produced (kind, id, version, sha256) in `desktop.artifact`; never an observation |
| Skill | the skill graph; the tool registry | the `neuronium.desktop/1` operations as tools a skill's step or the loop calls; `expect` as the postcondition |
| Work | the run tree (the root run is the work item); the realized graph | the session bound to the work item; each step of the loop |
| Identity | `identity` (company, team, person); the journal's actor | the device, the actor `agent:<work item>`, the person who allowed the session |
| Policy | `permissions`; the `desktop` section | checked by code twice, never by a model |
| Execution | events and the journal | `desktop.session`, `desktop.command`, `desktop.outcome`, `desktop.artifact`; the person's answers |

A step is done when its outcome is `verified`, or `executed` where nothing could verify it (the outcome says so).

## Requirements, code and tests

| Requirement (brief) | Where | Test | Gap |
|---|---|---|---|
| an optional adapter in the operation registry, off by default | `desktop/adapter.py`, `engine.py`, `workspace.py` | `test_the_desktop_is_off_by_default_and_changes_nothing`, `test_the_desktop_is_one_more_source_of_the_one_registry` | — |
| the operations and the command's and outcome's fields | `desktop/contract.py`, `adapter.Desktop.call`, `runtime._end` | `test_the_contract_names_every_operation_and_error_of_the_brief`, the API→GUI test | `drag` not implemented (optional in the brief) |
| observe → target → act → verify → result in the run's records | `runtime._act`, `_check`; events and journal | `test_an_action_is_done_once_and_verified_on_a_fresh_observation`, `test_a_task_from_an_api_to_a_form_in_one_trace` | — |
| dry run, read-only, policy, scope | `policy.py` | the refusal, read-only and dry-run tests | — |
| stop, stale frame, unknown effect, disconnect, timeout | `runtime.py` | the stop, stale, unknown and link tests | — |
| same-device approval bound to the action, short expiry | `runtime._approve`, `adapter.TerminalApprover` | the yes tests; `test_the_terminal_prompt_asks_the_person_and_reads_the_answer`, `tests/e2e/test_e2e_desktop.py` (a pseudo-terminal) | — |
| screen text untrusted, not kept by default | `adapter.render`, `util.kept`, `tools/base.py`, `agent/loop.py`, `agent/recursive.py`, `skills/runtime.py` | the privacy tests | plan mode's guard (above) |
| a mixed API → GUI scenario on one trace, with an acceptance predicate | — | `test_a_task_from_an_api_to_a_form_in_one_trace` (a local HTTP API on 127.0.0.1) | — |
| a demo with synthetic data | `desktop/demo.py`, `demo_desktop.json`, `neuronium desktop demo` | `test_the_cli_demo_and_the_kill_switch`, `tests/e2e/test_e2e_desktop.py` | — |
| a real device | — | NOT RUN | no backend; see [Status](#status) |

## Upstream projects

Read only, at pinned commits; nothing from them was built, installed or run, and no code was copied. Their own
claims (speed, safety) are not taken as evidence.

| | localdive | DeskDive | freefall | Dexter (code) | qwen-live-harness |
|---|---|---|---|---|---|
| repository | EschatiaLabs/localdive | lymvista/deskdive | walidboulanouar/freefall | Steelman-Labs/dexter | QwenLM/qwen-live-harness |
| commit | `717fd8fb` | `acabc64e` | `4ddb9ab5` | `4ae13201` | `b2d17b87` |
| license | Apache-2.0 | MIT or Apache-2.0, with NOTICE | MIT | Apache-2.0 | Apache-2.0 |
| observe | a picture of a monitor; accessibility trees (AX, UIA, AT-SPI) inside its own loop | a picture of the desktop or a monitor, with scale and the active window | a picture (or one app's, in Private mode) and accessibility element tables | a stream of the display | 1 picture a second to a cloud model |
| act | a text target a vision model grounds, or a point | a point, a key, text, drag, scroll; semantic open/launch/focus/paste | `press #N`, `type #N`, `focus #N`, or a point | rows of a model's moves, played by its client | none |
| postcondition | none (results are `ok` and coordinates) | a second look, but "uncertain" without a predicate; keys and text unchecked | `observed` with `selection_unverified` and the like | the model's own "complete" | — |
| stop | a kill switch before each input, but none in its MCP mode | double Escape, a HUD button; MCP `session_resume` can undo a person's stop | double Escape; user input interrupts some modes | only a mouse moved for a second | barge-in by voice |
| focus | the active window's title | the active window | the focused element and app | none | — |
| stable target | none: snapshot indexes, no re-check | none | the element re-read before acting (role, name, frame) | none | — |
| capture scope | the whole monitor | the whole desktop or a monitor | the whole display by default; one app in Private mode | the whole display, the server picks the region | the whole screen |
| safety | keywords; points skip it; `--allow-risky` turns it off | keyword review; points skip it | allow/confirm/deny, partly by a model's risk score; can be turned off | none | allow-all mode; voice approval read by a cloud model |
| platforms | macOS, Windows, Linux X11 | macOS, Windows, X11; Wayland capture only | macOS app; Windows and Linux clients | macOS, Windows, Linux | browser and a local daemon |
| local model endpoint | OpenAI-compatible on loopback | OpenAI-compatible; uses cloud keys found in the environment on its own | OpenAI-compatible on loopback | its own WebSocket protocol, not OpenAI | a cloud realtime API |
| packaging | Python; downloads a wheel at run time | Rust; `curl \| sh` installer, no signing | Swift, Rust, Python; unsigned app, the installer clears quarantine | Python, a C helper; unhashed wheels, weights unpinned | Node, `npx` unpinned |
| tests | ~365, on fakes; one under Xvfb | ~430, on fakes; one under Xvfb | ~2,500, mostly fakes and dry runs | ~890, on fake desktops | not counted |
| verdict | reference: its tree readers | a candidate driver behind our checks, only through a strict wrapper | reference: element re-check, scope, tagged events | reference only | reference only |

Weights the brief names: the Dexter weights (Hugging Face revision `145b45ae`) state apache-2.0 in their metadata
but are a robotics policy that moves the pointer itself, with no propose-only mode: left out of M1. The VLX
decision weights (revision `722d3d68`) carry a license that limits commercial use by revenue and ship custom
modeling code: excluded. The chat-based project the brief lists could not be read: access to its repository was
refused in this session, and it is not assessed.

**The choice for M1:** our own minimal runtime and contract, with a mock backend, and no upstream code. None of
the five keeps the session, the person's yes per action, fresh-state checks and verification by code together, and
each would bring a planner, a gate or an installer of its own that Neuronium's would have to fight. For a real
backend (M2) the code worth reading is localdive's accessibility tree readers, freefall's element re-check and
single-app capture, and DeskDive's marking of its own input and per-monitor scale. Whatever is taken keeps its
license notice, and any driver stays behind both checks.

## Status

| What | Status |
|---|---|
| the contract, the policy, the session, the runtime's checks, approvals, stops, unknown effects, idempotency, verification | VERIFIED (offline tests on the mock) |
| the tools in the registry, events, journal entries, auto mode picking the loop | VERIFIED (engine tests with a scripted model) |
| the mixed API → GUI scenario on one trace | VERIFIED (a local HTTP API and the mock) |
| no screen text in the trace, the graph, the journal or the files | VERIFIED (engine test) |
| the CLI demo and the kill switch | VERIFIED (CLI test) |
| the terminal prompt for the person's yes | VERIFIED (tests in a pseudo-terminal, which the system treats as a terminal: the prompt, and `neuronium desktop demo` answered yes and no at it) |
| the `module:attr` backend hook | IMPLEMENTED_UNVERIFIED (no real backend to load) |
| a real model driving the desktop tools | IMPLEMENTED_UNVERIFIED (scripted model only; not run with a real one) |
| plan mode with the desktop | PARTIAL (works; its guard may read screen text) |
| `show_hint` | PARTIAL (the mock records hints; no overlay exists) |
| macOS and Windows backends, a paired runtime on another machine, device registration | NOT_IMPLEMENTED |
| `drag`, pictures and visual grounding, voice, a browser adapter | NOT_IMPLEMENTED |
| on a real Mac or Windows computer; on the owner's GPU server | NOT RUN |

To run it on a real computer, once a backend exists: install Neuronium on that computer, point the model at your
server (above), name only a test application in `desktop.apps`, start with `"mode": "dry-run"`, then
`"read-only"`, and only then `"act"`; keep `neuronium desktop stop` at hand in a second terminal. Do not run it on a
computer or an account you do not own.

## Test report

* Where: a Linux x86_64 container, Python 3.13, no display, no GPU, no network beyond 127.0.0.1 in the tests.
* Command: `cd neuronium && python -m pytest -q` (the whole suite), `python -m pytest -q tests/test_desktop.py`.
* Result: 62 desktop tests and 2 end-to-end ones in a terminal pass; the whole suite passes (688 passed,
  6 skipped, in about 50 seconds). The other frameworks' suites pass too (Syntropy 98 passed and 1 skipped,
  Pygmalion 168, integration and benchmarks 119), and so does the τ² offline check
  (`benchmarks.tau2_offline_check`: "all checks passed"), run because the agent's loop changed.
* Found after M1 by running `neuronium desktop demo` in a terminal, and fixed: the prompt opened the terminal in
  text mode for reading and writing at once, which a terminal (it cannot seek) always refuses. The failure read as
  "no terminal", so every session and every send was a no that nobody was asked for, and the demo saved nothing.
  The unit tests had passed: they answer for the person with a function, never through a terminal. The prompt now
  opens the terminal twice, to read and to write, and three tests type the answers into a pseudo-terminal.
* What these numbers are not: no latency, success rate or speed is measured or claimed. The latencies an outcome
  reports are measured on each run; on the mock they say nothing about a real desktop.

## Files

New: `src/neuronium/desktop/` (`contract.py`, `policy.py`, `runtime.py`, `adapter.py`, `mock.py`, `demo.py`,
`demo_desktop.json`, `__init__.py`), `tests/test_desktop.py`, `tests/e2e/test_e2e_desktop.py`, this page.
Changed: `engine.py` (the desktop's tools and its close), `workspace.py` (the `desktop` defaults), `cli.py`
(`neuronium desktop`), `tools/base.py` (sensitive outputs), `util.py` (`kept`, `SCREEN_MARK`), `runctx.py` (the
prompts kept), `agent/loop.py` and `agent/recursive.py` (the records keep the status; auto picks the loop),
`skills/runtime.py` (the realized graph), `pyproject.toml` (the fixture ships). No dependency was added.
