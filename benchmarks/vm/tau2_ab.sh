#!/usr/bin/env bash
# τ²-bench A/B on your own machine: Neuronium against τ²'s standard agent, on the same model, customer, tasks and
# seed. Run it from anywhere; it works in the repository it belongs to and keeps τ² and its venv in $TAU2_WORK.
#
#   benchmarks/vm/tau2_ab.sh setup     once: τ² at the frozen commit, a Python 3.12/3.13 venv          (free)
#   benchmarks/vm/tau2_ab.sh check     the driver on τ² itself with scripted models, no network          (free)
#   benchmarks/vm/tau2_ab.sh smoke     the pilot's first task, both arms                                 (cents)
#   benchmarks/vm/tau2_ab.sh pilot     the other tasks; stops before a task that could pass $BUDGET      (≤ $BUDGET)
#   benchmarks/vm/tau2_ab.sh rules     RULES_CODE=1: the policy's tests, written from the train split and pruned (cents)
#   benchmarks/vm/tau2_ab.sh learn     LEARN=1: Neuronium learns on τ²'s train split, for the pilot      (≤ $LEARN_BUDGET)
#   benchmarks/vm/tau2_ab.sh report    both arms' summaries and the paired comparison
#   benchmarks/vm/tau2_ab.sh label     the label these settings write under
#   benchmarks/vm/tau2_ab.sh replay    the check before writes, put again to recorded writes          (≤ 3 × $REPLAY_BUDGET)
#
# smoke and pilot need OPENAI_API_KEY in the environment (read -rs OPENAI_API_KEY && export OPENAI_API_KEY) unless
# every model is served by you (LOCAL_BASE, below); the script never writes it anywhere. The budget counts the smoke
# too: both write under one label.
# GUARD=1: Neuronium checks each call that changes τ²'s database before it runs (label ab-<model>-guard).
# ARMS=neuronium runs one arm (default: both). ARMS=neuronium,standard,checked adds the reference arm: τ²'s own agent
# with Neuronium's check before each write, reading what it reads in Neuronium's arm, on the same model (GUARD=1, and
# JUDGE's model when set): beside the other two it tells the check's share of a difference from the loop's.
# HELD_OUT=1: pilot on the 30 tasks of all τ²'s 50 (SPLIT=base) outside the dev set and the pilot's ten, which no fix
# was read from (label -heldout). τ²'s train split is among them: fine for the harness, not for a model trained on it.
# replay: each write call in this machine's pilots (REPLAY_PILOTS, default all) and in τ²'s published runs of the same
# model is checked again by each of VARIANTS, scored against the task's expected actions; no conversation is rerun.
# VARIANTS other than the default add their names to the replay's labels, so one run does not overwrite another's.
# JUDGE=gpt-5.4-mini: the check before writes runs on that model (roles.guard, reasoning effort JUDGE_EFFORT, low;
# empty for a model without reasoning, then run at temperature 0), the agent and its other checks stay on AGENT_MODEL;
# labels get -judge-<model>.
# OpenAI has withdrawn gpt-5-mini, which the airline pilots' check ran on: it answers 404, and the preflight stops.
# V2=1: the second round, on top of GUARD=1: the check judges by a checklist made once from the policy, also checks a
# hand-off to a human, the agent asks the customer's yes with every detail and amount before a change, and a reply is
# checked again only after a turn that acted (label -v2). CHECKLIST=1: the replay's check uses that checklist too.
# DOMAIN=retail: τ²'s retail tasks, none of which a fix was read from (SPLIT test: 40; base: 114); its reward asks
# τ²'s judge (gpt-5.4-mini, same key), whose dollars the summary keeps apart and the budget counts.
# DOMAIN=telecom: dual control, the customer works their own phone with τ²'s tools for it and the agent the
# operator's (SPLIT test: 40; base: 114); scored on the end state, no judge, so no GRADER. Its task ids hold [, | and
# : : draw them with N and SEED, or give TASKS in single quotes.
# COMPUTE=1: Neuronium's own calculator (calc: arithmetic, min, max) beside the domain's tools, and the agent works out
# every figure with it (label -calc).
# WRITER=gpt-5.4-mini: a turn in which Neuronium's agent calls a tool that changes the database is asked again of
# that model (roles.writer, reasoning effort WRITER_EFFORT, low; empty for a model without reasoning, then run at
# temperature 0), and its answer is the turn; the other turns stay on AGENT_MODEL. Labels get -writer-<model>. The
# standard arm stays on AGENT_MODEL alone: the arms then differ in model as well as in harness.
# CASCADE=<model>: cheap first. Every turn of Neuronium's agent is AGENT_MODEL's, and a turn whose answer code finds
# wrong in form, with no model (an empty answer, a call written as text that Neuronium's adapter could not read, a
# tool not offered, arguments missing or of the wrong type), is asked again of that model (roles.cascade; CASCADE_EFFORT as WRITER_EFFORT), whose answer is the
# turn. With WRITER too, a call that changes the database stays the writer's. Labels get -cascade-<model>; the report
# counts the turns sent on and their faults by kind (calls written as text: check the server's tool parser first).
# RULES_CODE=1: with V2=1, the policy's checklist is also written once as tests Neuronium evaluates with no model over
# the call and what the tools returned; a test they show false holds the call back (label -code). Before a run that
# counts, `tau2_rules_check` replays the expected actions of τ²'s train split through the tests it wrote.
# LEARN=1: self-improvement, learned on τ²'s train split and measured on its test split. `learn` runs Neuronium alone
# on the train split (TRAIN_N tasks, all by default; TRAIN_TRIALS passes over them; LEARN_BUDGET, default BUDGET):
# each conversation's verdict from τ²'s checks that code computes (the end state, the expected actions, airline's
# information as substrings; never τ²'s LLM judge, so retail learns from its database alone) counts for the lessons it
# was shown, one that keeps hurting retires itself, and a failed conversation teaches new ones through Neuronium's
# reflector and its learner's gate. They are kept in tau2-$DOMAIN-$LABEL-train-lessons.json. smoke and pilot then
# give every Neuronium conversation those lessons, frozen, on SPLIT (test; a draw with a train task is refused).
# Labels get -learned: compare with the same settings without LEARN, on the same tasks (TASKS), for what was learned.
# TRIALS=4: each task that many times, a trial at a time over the draw; the report gives pass^k.
# TASKS=5,9,17: exactly these tasks instead of a draw (to run another setting on the tasks an earlier one ran).
# LOCAL_BASE=http://localhost:8000/v1: every model on an OpenAI-compatible server of your own (vLLM, llama.cpp,
# Ollama, LM Studio), named as that server names it: AGENT_MODEL, CUSTOMER_MODEL and, for retail, GRADER (τ²'s judge
# of the assertions; unset: τ²'s own, on OpenAI). A model on another server: AGENT_BASE, CUSTOMER_BASE, GRADER_BASE,
# JUDGE_BASE, WRITER_BASE, CASCADE_BASE, CRITIC_BASE (openai: OpenAI's). The server must return tool calls (vLLM:
# --enable-auto-tool-choice and the model's --tool-call-parser; llama.cpp: --jinja) and a JSON object when asked for
# one. With every model yours no key is needed and no budget is kept; a model you serve costs $0 in the rows, under the
# name the server reports. In docker, reach a server on the same machine with --network host.
# CRITIC=<model>: Neuronium's checks of its own work run on that model (roles.critic: the check of a reply, the
# checklist, and the check before writes unless JUDGE gives it one of its own; CRITIC_EFFORT as JUDGE_EFFORT). A model
# you serve is sent a reasoning effort only when its *_EFFORT is set. CUSTOMER_TEMPERATURE (default 0, τ²'s): a local
# customer's; TRIALS above 1 need it above 0, or every trial repeats the first. LOCAL_TIMEOUT: seconds a model you
# serve may take for one answer (600). Labels add -critic-<model>, -customer-<model> (and -t<temperature>) and
# -grader-<model> when those are set, so each set of models writes under a label of its own.
# AGENT_WINDOW=32768: the agent model's context in tokens (a server's --max-model-len), given to Neuronium as its
# context_window: the loop compacts its transcript before it would not fit. Unset, the loop keeps to 24,000 tokens.
# LOCAL_EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}': a JSON object every request to a model you serve
# carries (Neuronium's "extra", LiteLLM's "extra_body"), e.g. to turn a thinking model's thinking off.
# benchmarks/vm/local_series.sh serves the models on vLLM and runs the local series with this script.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
WORK="${TAU2_WORK:-$HOME/tau2-ab}"
TAU2_URL="https://github.com/sierra-research/tau2-bench"
TAU2_COMMIT="d92229001ad574251e4696545abcae1e74c3edaf"  # the τ² every row of this pilot runs on
LOCAL_BASE="${LOCAL_BASE:-}"                            # every model on a server of your own (see above)
LOCAL_TIMEOUT="${LOCAL_TIMEOUT:-600}"                   # seconds a model you serve may take for one answer
AGENT_WINDOW="${AGENT_WINDOW:-}"                        # the agent model's context in tokens (see above)
LOCAL_EXTRA="${LOCAL_EXTRA:-}"                          # a JSON object every request to a model you serve carries
if [ -z "$LOCAL_BASE" ]; then                           # OpenAI's by default; yours are named as your server names them
  AGENT_MODEL="${AGENT_MODEL:-gpt-4.1-mini}"            # both arms' model
  CUSTOMER_MODEL="${CUSTOMER_MODEL:-gpt-5.2}"           # the leaderboard's customer, at low reasoning effort
fi
AGENT_MODEL="${AGENT_MODEL:-}"
CUSTOMER_MODEL="${CUSTOMER_MODEL:-}"
CUSTOMER_TEMPERATURE="${CUSTOMER_TEMPERATURE:-0}"       # a local customer's sampling (OpenAI's takes none)
GRADER="${GRADER:-}"                                    # τ²'s judge of retail's assertions (default: τ²'s own)
GRADER_EFFORT_SET="${GRADER_EFFORT+1}"
GRADER_EFFORT="${GRADER_EFFORT-low}"                    # as τ² asks its own judge
BUDGET="${BUDGET:-3}"                                   # dollars, both arms, customer included
HELD_OUT="${HELD_OUT:-0}"                               # 1: the tasks no fix was read from (all of τ²'s 50, see below)
if [ "$HELD_OUT" = 1 ]; then SPLIT="${SPLIT:-base}"; N="${N:-30}"; fi
SPLIT="${SPLIT:-test}"                                  # τ²'s test split: a model may later train on its train split
N="${N:-10}"                                            # tasks, drawn with SEED from SPLIT outside the dev set
SEED="${SEED:-1}"
GUARD="${GUARD:-0}"                                     # 1: Neuronium's check before each write (harness.guard)
V2="${V2:-0}"                                           # 1: the second round's settings (see above); implies GUARD=1
if [ "$V2" = 1 ]; then GUARD=1; fi
DOMAIN="${DOMAIN:-airline}"                             # airline, retail or telecom
TRIALS="${TRIALS:-1}"                                   # conversations per task and arm
COMPUTE="${COMPUTE:-0}"                                 # 1: figures from Neuronium's calc (see above)
CHECKLIST="${CHECKLIST:-0}"                             # 1: the replay's check judges by the policy's checklist
JUDGE="${JUDGE:-}"                                      # the check's own model (default: AGENT_MODEL)
JUDGE_EFFORT_SET="${JUDGE_EFFORT+1}"
JUDGE_EFFORT="${JUDGE_EFFORT-low}"
WRITER="${WRITER:-}"                                    # the model of the turns that change the database (see above)
WRITER_EFFORT_SET="${WRITER_EFFORT+1}"
WRITER_EFFORT="${WRITER_EFFORT-low}"
CASCADE="${CASCADE:-}"                                  # the model a turn with a fault of form goes to (see above)
CASCADE_EFFORT_SET="${CASCADE_EFFORT+1}"
CASCADE_EFFORT="${CASCADE_EFFORT-low}"
CRITIC="${CRITIC:-}"                                    # the model of Neuronium's other checks (see above)
CRITIC_EFFORT_SET="${CRITIC_EFFORT+1}"
CRITIC_EFFORT="${CRITIC_EFFORT-low}"

base_of() {  # a model's server: its own, else LOCAL_BASE; "openai", or none: OpenAI's
  local b="${1:-$LOCAL_BASE}"
  if [ "$b" = openai ]; then b=""; fi
  printf '%s' "$b"
}
slug() { printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '-'; }  # a model's name as a label may hold it
zero() { awk -v t="$1" 'BEGIN { exit !(t + 0 == 0) }'; }  # whether a number is 0
AGENT_BASE="$(base_of "${AGENT_BASE:-}")"
CUSTOMER_BASE="$(base_of "${CUSTOMER_BASE:-}")"
GRADER_BASE="$(base_of "${GRADER_BASE:-}")"
JUDGE_BASE="$(base_of "${JUDGE_BASE:-}")"
WRITER_BASE="$(base_of "${WRITER_BASE:-}")"
CASCADE_BASE="$(base_of "${CASCADE_BASE:-}")"
CRITIC_BASE="$(base_of "${CRITIC_BASE:-}")"
TAG="${JUDGE:+-judge-$(slug "$JUDGE")}"
WTAG="${WRITER:+-writer-$(slug "$WRITER")}"
KTAG="${CASCADE:+-cascade-$(slug "$CASCADE")}"
CTAG="${CRITIC:+-critic-$(slug "$CRITIC")}"
MTAG=""  # the customer and τ²'s judge, when they are not the leaderboard's
if [ "$CUSTOMER_MODEL" != gpt-5.2 ] || [ -n "$CUSTOMER_BASE" ]; then MTAG="-customer-$(slug "$CUSTOMER_MODEL")"; fi
if [ -n "$CUSTOMER_BASE" ] && ! zero "$CUSTOMER_TEMPERATURE"; then MTAG="$MTAG-t$CUSTOMER_TEMPERATURE"; fi
if [ -n "$GRADER" ]; then MTAG="$MTAG-grader-$(slug "$GRADER")"; fi
ARMS="${ARMS:-neuronium,standard}"
VARIANTS="${VARIANTS:-engine,conditions}"               # the check's instructions the replay compares
REPLAY_BUDGET="${REPLAY_BUDGET:-0.5}"                   # dollars for each of the replay's three runs
HELD=""; if [ "$HELD_OUT" = 1 ]; then HELD="-heldout"; fi
V2TAG=""; if [ "$V2" = 1 ]; then V2TAG="-v2"; fi
if [ "$COMPUTE" = 1 ]; then V2TAG="$V2TAG-calc"; fi
RULES_CODE="${RULES_CODE:-0}"                           # 1: the checklist's conditions as tests (see above)
if [ "$RULES_CODE" = 1 ]; then V2TAG="$V2TAG-code"; fi
LEARN="${LEARN:-0}"                                     # 1: lessons learned on the train split (see above)
TRAIN_N="${TRAIN_N:-1000}"                              # the train tasks `learn` draws: all of them by default
TRAIN_TRIALS="${TRAIN_TRIALS:-1}"                       # passes over them
LEARN_BUDGET="${LEARN_BUDGET:-$BUDGET}"                 # dollars `learn` may spend
LTAG=""; if [ "$LEARN" = 1 ]; then LTAG="-learned"; fi
if [ "$GUARD" = 1 ]; then LABEL="${LABEL:-ab-$(slug "$AGENT_MODEL")-guard$TAG$WTAG$KTAG$CTAG$V2TAG$MTAG$HELD$LTAG}"
else LABEL="${LABEL:-ab-$(slug "$AGENT_MODEL")$WTAG$KTAG$CTAG$MTAG$HELD$LTAG}"; fi
LESSONS="$REPO/benchmarks/results/pilot/tau2-$DOMAIN-$LABEL-train-lessons.json"  # what `learn` writes
PY="$WORK/venv/bin/python"
CONF="$WORK/configs"
LOGS="$WORK/logs"

on_openai() {  # whether a model of this run is OpenAI's: then the key is needed and the budget kept
  if [ -z "$AGENT_BASE" ] || [ -z "$CUSTOMER_BASE" ]; then return 0; fi
  if [ -n "$JUDGE" ] && [ -z "$JUDGE_BASE" ]; then return 0; fi
  if [ -n "$WRITER" ] && [ -z "$WRITER_BASE" ]; then return 0; fi
  if [ -n "$CASCADE" ] && [ -z "$CASCADE_BASE" ]; then return 0; fi
  if [ -n "$CRITIC" ] && [ -z "$CRITIC_BASE" ]; then return 0; fi
  if [ "$DOMAIN" = retail ] && { [ -z "$GRADER" ] || [ -z "$GRADER_BASE" ]; }; then return 0; fi
  return 1
}

need_key() {
  if on_openai && [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "OPENAI_API_KEY is not set: read -rs OPENAI_API_KEY && export OPENAI_API_KEY (or serve every model" \
      "yourself: LOCAL_BASE)" >&2
    exit 1
  fi
}

need_models() {  # every model named, and trials that can differ from one another
  local missing=()
  if [ -z "$AGENT_MODEL" ]; then missing+=(AGENT_MODEL); fi
  if [ -z "$CUSTOMER_MODEL" ]; then missing+=(CUSTOMER_MODEL); fi
  if [ "$DOMAIN" = retail ] && [ -z "$GRADER" ] && [ -n "$GRADER_BASE" ]; then missing+=(GRADER); fi
  if [ ${#missing[@]} -gt 0 ]; then
    echo "name ${missing[*]} as your server names them: with LOCAL_BASE there is no default" \
      "(GRADER_BASE=openai keeps τ²'s own judge)" >&2
    exit 1
  fi
  case ",$ARMS," in
    *,checked,*) if [ "$GUARD" != 1 ]; then echo "ARMS with checked needs GUARD=1: that arm is the check" >&2; exit 1; fi ;;
  esac
  if [ "$LEARN" = 1 ] && { [ "$HELD_OUT" = 1 ] || [ "$SPLIT" != test ]; }; then
    echo "LEARN=1 measures the lessons on τ²'s test split: leave SPLIT and HELD_OUT unset (they draw train tasks)" >&2
    exit 1
  fi
  if [ -n "$CUSTOMER_BASE" ] && [ "$TRIALS" -gt 1 ] && zero "$CUSTOMER_TEMPERATURE"; then
    echo "TRIALS=$TRIALS with a local customer at temperature 0: every trial would repeat the first conversation;" \
      "set CUSTOMER_TEMPERATURE (for example 0.7)" >&2
    exit 1
  fi
}

need_setup() {
  if [ -L "$PY" ] && [ ! -e "$PY" ]; then  # a venv made in a container, run from the host: its Python is not here
    echo "$WORK/venv was made by a Python this shell does not have: run this where setup ran (e.g. its container)" >&2
    exit 1
  fi
  if [ ! -x "$PY" ]; then
    echo "run '$0 setup' first" >&2
    exit 1
  fi
}

role() {  # a section of Neuronium's config: model, server, reasoning effort, whether that effort was set, window
  local name="$1" base="$2" effort="$3" set="$4" window="${5:-}" extra="" more=""
  if [ -n "$window" ]; then more=", \"context_window\": $window"; fi
  if [ -n "$base" ]; then  # a server of your own: no key; a reasoning effort only when you set one
    if [ -n "$set" ] && [ -n "$effort" ]; then extra=", \"reasoning_effort\": \"$effort\""; fi
    if [ -n "$LOCAL_EXTRA" ]; then extra="$extra, \"extra\": $LOCAL_EXTRA"; fi
    printf '{"provider": "openai-compatible", "name": "%s", "base_url": "%s", "temperature": 0, "timeout": %s%s%s}' \
      "$name" "$base" "$LOCAL_TIMEOUT" "$extra" "$more"
  elif [ -n "$effort" ]; then  # a reasoning model takes no temperature and counts its output as max_completion_tokens
    printf '{"provider": "openai", "name": "%s", "temperature": null, "token_param": "max_completion_tokens", %s%s}' \
      "$name" "\"reasoning_effort\": \"$effort\"" "$more"
  else  # a model without reasoning, run at temperature 0
    printf '{"provider": "openai", "name": "%s", "temperature": 0%s}' "$name" "$more"
  fi
}

llm() {  # a model for τ²'s LiteLLM: name, server, its arguments on OpenAI, its arguments on a server of your own
  if [ -n "$2" ]; then  # any word is a key to a server of your own; with none, LiteLLM would send it OPENAI_API_KEY
    printf '{"llm": "openai/%s", "llm_args": {"api_base": "%s", "api_key": "local", "timeout": %s, %s%s}}\n' \
      "$1" "$2" "$LOCAL_TIMEOUT" "$4" "${LOCAL_EXTRA:+, \"extra_body\": $LOCAL_EXTRA}"
  else
    printf '{"llm": "%s", "llm_args": {%s}}\n' "$1" "$3"
  fi
}

configs() {
  mkdir -p "$CONF" "$LOGS"
  local roles="" served=()
  if [ -n "$JUDGE" ]; then roles="\"guard\": $(role "$JUDGE" "$JUDGE_BASE" "$JUDGE_EFFORT" "$JUDGE_EFFORT_SET")"; fi
  if [ -n "$WRITER" ]; then
    roles="${roles:+$roles, }\"writer\": $(role "$WRITER" "$WRITER_BASE" "$WRITER_EFFORT" "$WRITER_EFFORT_SET")"
  fi
  if [ -n "$CASCADE" ]; then
    roles="${roles:+$roles, }\"cascade\": $(role "$CASCADE" "$CASCADE_BASE" "$CASCADE_EFFORT" "$CASCADE_EFFORT_SET")"
  fi
  if [ -n "$CRITIC" ]; then
    roles="${roles:+$roles, }\"critic\": $(role "$CRITIC" "$CRITIC_BASE" "$CRITIC_EFFORT" "$CRITIC_EFFORT_SET")"
  fi
  printf '{"model": %s%s}\n' "$(role "$AGENT_MODEL" "$AGENT_BASE" "" "" "$AGENT_WINDOW")" \
    "${roles:+, \"roles\": {$roles\}}" \
    > "$CONF/model.json"
  llm "$AGENT_MODEL" "$AGENT_BASE" '"temperature": 0' '"temperature": 0' > "$CONF/agent.json"
  llm "$CUSTOMER_MODEL" "$CUSTOMER_BASE" '"reasoning_effort": "low"' "\"temperature\": $CUSTOMER_TEMPERATURE" \
    > "$CONF/user.json"
  rm -f "$CONF/judge.json"
  if [ -n "$GRADER" ]; then  # τ²'s judge, asked for a JSON object on a server of your own (τ² parses its answer)
    local effort='"temperature": 0' own='"temperature": 0'
    if [ -n "$GRADER_EFFORT" ]; then effort="\"reasoning_effort\": \"$GRADER_EFFORT\""; fi
    if [ -n "$GRADER_EFFORT_SET" ] && [ -n "$GRADER_EFFORT" ]; then own="$own, $effort"; fi
    llm "$GRADER" "$GRADER_BASE" "$effort" "$own, \"response_format\": {\"type\": \"json_object\"}" \
      > "$CONF/judge.json"
  fi
  if [ -n "$AGENT_BASE" ]; then served+=("$AGENT_MODEL"); fi
  if [ -n "$CUSTOMER_BASE" ]; then served+=("$CUSTOMER_MODEL"); fi
  if [ -n "$GRADER" ] && [ -n "$GRADER_BASE" ]; then served+=("$GRADER"); fi
  if [ -n "$JUDGE" ] && [ -n "$JUDGE_BASE" ]; then served+=("$JUDGE"); fi
  if [ -n "$WRITER" ] && [ -n "$WRITER_BASE" ]; then served+=("$WRITER"); fi
  if [ -n "$CASCADE" ] && [ -n "$CASCADE_BASE" ]; then served+=("$CASCADE"); fi
  if [ -n "$CRITIC" ] && [ -n "$CRITIC_BASE" ]; then served+=("$CRITIC"); fi
  "$PY" - "$CONF/prices.json" "${served[@]}" <<'EOF'
import json, sys
# the models you serve cost nothing per token, under their name and its last part (a server may report either)
free = {"input_cost_per_token": 0.0, "cache_read_input_token_cost": 0.0, "output_cost_per_token": 0.0}
names = sorted({n for name in sys.argv[2:] for n in (name, name.split("/")[-1])})
json.dump({n: free for n in names}, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
EOF
}

rules() {  # RULES_CODE=1: the policy's tests, written from τ²'s train split and pruned of false holds (cents), once
  [ "$RULES_CODE" = 1 ] || return 0
  if [ "$V2" != 1 ]; then echo "RULES_CODE=1 needs V2=1 (the checklist)" >&2; exit 1; fi
  cd "$REPO"
  NEURONIUM_BENCH_PASS_ENV=OPENAI_API_KEY LITELLM_LOCAL_MODEL_COST_MAP=True \
    "$PY" -m benchmarks.tau2_rules_check --domain "$DOMAIN" --label "$LABEL" --config "$CONF/model.json" \
    --handoff --write --prune 2>>"$LOGS/rules.log"
}

drive() {  # the driver, with the key passed to Neuronium by name and τ²'s log in $LOGS
  local log="$LOGS/$1.log" phase="$1"
  shift
  local extra=()
  [ "$GUARD" = 1 ] && extra+=(--guard)
  [ "$V2" = 1 ] && extra+=(--handoff --checklist --confirm-writes --verify-after writes)
  [ "$HELD_OUT" = 1 ] && extra+=(--exclude-pilot)
  [ -n "${TASKS:-}" ] && extra+=(--tasks "$TASKS")
  [ "$COMPUTE" = 1 ] && extra+=(--compute)
  [ -n "$WRITER" ] && extra+=(--write-model)
  [ -n "$CASCADE" ] && extra+=(--cascade)
  [ "$RULES_CODE" = 1 ] && extra+=(--rules-code)
  [ -n "$GRADER" ] && extra+=(--judge-config "$CONF/judge.json")
  [ "$LEARN" = 1 ] && [ "$phase" != learn ] && extra+=(--lessons "$LESSONS")  # learn's own run writes them
  if on_openai; then extra+=(--budget "$BUDGET"); fi  # every model yours: nothing to pay, no budget to keep
  cd "$REPO"
  NEURONIUM_BENCH_PASS_ENV=OPENAI_API_KEY LITELLM_LOCAL_MODEL_COST_MAP=True \
    "$PY" -m benchmarks.tau2_agent --domain "$DOMAIN" --arm "$ARMS" --split "$SPLIT" --n "$N" \
    --seed "$SEED" --exclude-dev --trials "$TRIALS" \
    --config "$CONF/model.json" --agent-config "$CONF/agent.json" --user-config "$CONF/user.json" \
    --prices "$CONF/prices.json" --label "$LABEL" "${extra[@]}" "$@" 2>>"$log"
  echo "τ²'s log: $log"
}

need_lessons() {  # LEARN=1: the lessons `learn` wrote, before a run that measures them
  if [ "$LEARN" = 1 ] && [ ! -f "$LESSONS" ]; then
    echo "LEARN=1: no lessons yet ($LESSONS): run '$0 learn' first" >&2
    exit 1
  fi
}

report() {
  local summary="$REPO/benchmarks/results/pilot/tau2-$DOMAIN-${1:-$LABEL}.summary.json"
  if [ ! -f "$summary" ]; then
    echo "no summary yet: $summary" >&2
    exit 1
  fi
  "$PY" - "$summary" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
budget = "none (every model served locally)" if r["budget"] is None else f"${r['budget']}"
print(f"{r['pilot']}: budget {budget}, stopped: {r['stopped'] or 'no'}")
roles = ", ".join(f"{k} {v.get('name')}" for k, v in (r.get("neuronium_roles") or {}).items())
agent = (r.get("neuronium_model") or {}).get("name") or (r.get("standard_agent") or {}).get("llm")
judge = (r.get("judge") or {}).get("llm") or "τ²'s own"
print(f"  models: agent {agent}" + (f" ({roles})" if roles else "")
      + f"; customer {r['user_simulator']['llm']}; τ²'s judge {judge}")
for arm, s in r["arms"].items():
    print(f"  {arm:9} passed {s['passed']}/{s['scored']}  cost ${s.get('cost')}  agent ${s.get('agent_cost')}"
          + (f"  {s['seconds'] / max(1, s['scored']):.0f} s a conversation" if s.get("seconds") else "")
          + f"  agent per solved task ${s.get('agent_cost_per_pass')}  calls {s['model_calls']}"
          f"  prompt tokens {s['input_tokens']} ({s['cached_tokens']} cached)"
          + (f"  checks before writes {s['guard_checks']}, held back {s['guard_blocked']}" if "guard_checks" in s else "")
          + (f"  replies not checked again {s['checks_skipped']}" if "checks_skipped" in s else "")
          + (f"  turns sent on to the cascade {s['cascaded']}" if "cascaded" in s else "")
          + (f"  τ²'s judge ${s['judge_cost']}" if "judge_cost" in s else ""))
    if s.get("cascade_faults"):
        print(f"  {arm:9} faults that sent a turn on: " + ", ".join(f"{k} {v}" for k, v in s["cascade_faults"].items()))
    if s.get("pass_hat"):
        print(f"  {arm:9} {s['trials']} trials, pass^k " + ", ".join(f"k={k}: {v}" for k, v in s["pass_hat"].items()))
    if s.get("failed_conversations"):
        print(f"  {arm:9} {s['failed_conversations']} conversations failed (τ²'s log says why); the same command "
              "runs them again")
lessons = r.get("lessons")
if lessons:
    print(f"  lessons: {lessons['active']} active, {lessons['retired']} retired, learned on {lessons['learned_on']} "
          f"train conversations ({lessons['file']}, {'learning' if r.get('learn') else 'frozen'})")
for arm, s in r["arms"].items():
    if s.get("learned"):
        t = s["learned"]
        print(f"  {arm:9} verdicts by code {t['verdicts']} ({t['failed']} failed): lessons proposed "
              f"{t['lessons_proposed']}, applied {t['lessons_applied']}, retired {t['retired']}"
              + (f", reflections failed {t['errors']}" if t["errors"] else ""))
for p in r.get("pairs") or ([r["paired"]] if r.get("paired") else []):
    print(f"  paired on {p['tasks']} tasks: both {p['both']}, only {p['first']} {p['only_first']}, "
          f"only {p['second']} {p['only_second']}, neither {p['neither']}")
EOF
}

case "${1:-}" in
  setup)
    PYTHON="$(command -v python3.12 || command -v python3.13 || true)"
    if [ -z "$PYTHON" ]; then
      echo "τ² needs Python 3.12 or 3.13 (Ubuntu 24.04: sudo apt install python3.12-venv git)" >&2
      exit 1
    fi
    mkdir -p "$WORK"
    [ -d "$WORK/tau2-bench/.git" ] || git clone --quiet "$TAU2_URL" "$WORK/tau2-bench"
    git -C "$WORK/tau2-bench" fetch --quiet origin
    git -C "$WORK/tau2-bench" checkout --quiet --detach "$TAU2_COMMIT"
    [ -x "$PY" ] || "$PYTHON" -m venv "$WORK/venv"
    "$WORK/venv/bin/pip" install --quiet --upgrade pip
    "$WORK/venv/bin/pip" install --quiet -e "$WORK/tau2-bench"
    echo "τ² $(git -C "$WORK/tau2-bench" rev-parse --short=12 HEAD) in $WORK/venv; next: $0 check"
    ;;
  check)
    need_setup
    mkdir -p "$LOGS"
    cd "$REPO"
    "$PY" -m benchmarks.tau2_offline_check 2>>"$LOGS/check.log" | grep -E '^(ok|FAIL|all|[0-9]+ checks)'
    ;;
  smoke)
    need_setup; need_models; need_key; configs; rules; need_lessons
    drive smoke --limit 1
    report
    if on_openai; then
      echo "a full pilot costs about $N times the smoke's cost above; the budget stops it at \$$BUDGET. next: $0 pilot"
    else
      echo "every model is yours: nothing is paid and no budget is kept; a full pilot takes about $N times the" \
        "smoke's time. next: $0 pilot"
    fi
    ;;
  pilot)
    need_setup; need_models; need_key; configs; rules; need_lessons
    drive pilot
    report
    ;;
  rules)
    if [ "$RULES_CODE" != 1 ]; then echo "set RULES_CODE=1 (with V2=1), as the pilot that will read the tests" >&2; exit 1; fi
    need_setup; need_models; need_key; configs; rules
    echo "the tests: $REPO/benchmarks/results/pilot/tau2-$DOMAIN-$LABEL-checklists; the report beside them" \
      "(…-rules-check.json); τ²'s log: $LOGS/rules.log"
    ;;
  learn)
    if [ "$LEARN" != 1 ]; then echo "set LEARN=1, as the pilot that will read the lessons" >&2; exit 1; fi
    need_setup; need_models; need_key; configs
    TASKS="" BUDGET="$LEARN_BUDGET" drive learn --arm neuronium --split train --n "$TRAIN_N" \
      --trials "$TRAIN_TRIALS" --learn --label "$LABEL-train"
    report "$LABEL-train"
    echo "the lessons: $LESSONS; next: $0 smoke, then $0 pilot (LEARN=1, the same settings)"
    ;;
  report)
    need_setup
    report
    ;;
  label)  # the label these settings write under (local_series.sh reads it)
    echo "$LABEL"
    ;;
  replay)
    need_setup; need_models; need_key; configs
    cd "$REPO"
    pilots="${REPLAY_PILOTS:-$(cd benchmarks/results/pilot 2>/dev/null && for d in tau2-airline-*-neuronium; do
      [ -d "$d" ] || continue  # no pilot yet: the glob stays as written
      case "$d" in *guard-replay*) ;; *) n="${d#tau2-airline-}"; echo "${n%-neuronium}" ;; esac
    done | paste -sd, -)}"
    variants=(); IFS=, read -ra names <<< "$VARIANTS"; for v in "${names[@]}"; do variants+=(--variant "$v"); done
    vtag=""; [ "$VARIANTS" = engine,conditions ] || vtag="-${VARIANTS//,/-}"  # other instructions: a report of their own
    if [ "$CHECKLIST" = 1 ]; then variants+=(--checklist); vtag="$vtag-checklist"; fi
    replay() {  # one replay: its label, then where its conversations come from
      local label="$1"; shift
      NEURONIUM_BENCH_PASS_ENV=OPENAI_API_KEY LITELLM_LOCAL_MODEL_COST_MAP=True \
        "$PY" -m benchmarks.tau2_guard_replay --tau2 "$WORK/tau2-bench" --config "$CONF/model.json" \
        --budget "$REPLAY_BUDGET" --prices "$CONF/prices.json" --label "$label" "${variants[@]}" "$@" \
        2>>"$LOGS/replay.log" \
        | grep -v '^\(ok\|--\)  '
    }
    if [ -n "$pilots" ]; then
      args=(); IFS=, read -ra labels <<< "$pilots"; for l in "${labels[@]}"; do args+=(--pilot "$l"); done
      replay "pilots$TAG$vtag" "${args[@]}"
    fi
    # τ² ships GPT-4.1 mini's own runs (four of each task): the ten the check was designed on, then the forty others
    replay "published-pilot-tasks$TAG$vtag" --published --trials 4 --tasks 2,16,18,19,22,24,25,29,35,45
    replay "published-held-out$TAG$vtag" --published --trials 2 --held-out
    ;;
  *)
    sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
