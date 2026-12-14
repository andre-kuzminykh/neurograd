#!/usr/bin/env bash
# τ²-bench A/B on your own machine: Neuronium against τ²'s standard agent, on the same model, customer, tasks and
# seed. Run it from anywhere; it works in the repository it belongs to and keeps τ² and its venv in $TAU2_WORK.
#
#   benchmarks/vm/tau2_ab.sh setup     once: τ² at the frozen commit, a Python 3.12/3.13 venv          (free)
#   benchmarks/vm/tau2_ab.sh check     the driver on τ² itself with scripted models, no network          (free)
#   benchmarks/vm/tau2_ab.sh smoke     the pilot's first task, both arms                                 (cents)
#   benchmarks/vm/tau2_ab.sh pilot     the other tasks; stops before a task that could pass $BUDGET      (≤ $BUDGET)
#   benchmarks/vm/tau2_ab.sh rules     RULES_CODE=1: the policy's tests, written from the train split and pruned (cents)
#   benchmarks/vm/tau2_ab.sh report    both arms' summaries and the paired comparison
#   benchmarks/vm/tau2_ab.sh replay    the check before writes, put again to recorded writes          (≤ 3 × $REPLAY_BUDGET)
#
# smoke and pilot need OPENAI_API_KEY in the environment (read -rs OPENAI_API_KEY && export OPENAI_API_KEY); the
# script never writes it anywhere. The budget counts the smoke too: both write under one label.
# GUARD=1: Neuronium checks each call that changes τ²'s database before it runs (label ab-<model>-guard).
# ARMS=neuronium runs one arm (default: both).
# HELD_OUT=1: pilot on the 30 tasks of all τ²'s 50 (SPLIT=base) outside the dev set and the pilot's ten, which no fix
# was read from (label -heldout). τ²'s train split is among them: fine for the harness, not for a model trained on it.
# replay: each write call in this machine's pilots (REPLAY_PILOTS, default all) and in τ²'s published runs of the same
# model is checked again by each of VARIANTS, scored against the task's expected actions; no conversation is rerun.
# VARIANTS other than the default add their names to the replay's labels, so one run does not overwrite another's.
# JUDGE=gpt-5.4-mini: the check before writes runs on that model (roles.guard, reasoning effort JUDGE_EFFORT, low;
# empty for a model without reasoning), the agent and its other checks stay on AGENT_MODEL; labels get -judge-<model>.
# OpenAI has withdrawn gpt-5-mini, which the airline pilots' check ran on: it answers 404, and the preflight stops.
# V2=1: the second round, on top of GUARD=1: the check judges by a checklist made once from the policy, also checks a
# hand-off to a human, the agent asks the customer's yes with every detail and amount before a change, and a reply is
# checked again only after a turn that acted (label -v2). CHECKLIST=1: the replay's check uses that checklist too.
# DOMAIN=retail: τ²'s retail tasks, none of which a fix was read from (SPLIT test: 40; base: 114); its reward asks
# τ²'s judge (gpt-5.4-mini, same key), whose dollars the summary keeps apart and the budget counts.
# COMPUTE=1: Neuronium's own calculator (calc: arithmetic, min, max) beside the domain's tools, and the agent works out
# every figure with it (label -calc).
# WRITER=gpt-5.4-mini: a turn in which Neuronium's agent calls a tool that changes the database is asked again of
# that model (roles.writer, reasoning effort WRITER_EFFORT, low; empty for a model without reasoning, then run at
# temperature 0), and its answer is the turn; the other turns stay on AGENT_MODEL. Labels get -writer-<model>. The
# standard arm stays on AGENT_MODEL alone: the arms then differ in model as well as in harness.
# RULES_CODE=1: with V2=1, the policy's checklist is also written once as tests Neuronium evaluates with no model over
# the call and what the tools returned; a test they show false holds the call back (label -code). Before a run that
# counts, `tau2_rules_check` replays the expected actions of τ²'s train split through the tests it wrote.
# TRIALS=4: each task that many times, a trial at a time over the draw; the report gives pass^k.
# TASKS=5,9,17: exactly these tasks instead of a draw (to run another setting on the tasks an earlier one ran).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${TAU2_WORK:-$HOME/tau2-ab}"
TAU2_URL="https://github.com/sierra-research/tau2-bench"
TAU2_COMMIT="d92229001ad574251e4696545abcae1e74c3edaf"  # the τ² every row of this pilot runs on
AGENT_MODEL="${AGENT_MODEL:-gpt-4.1-mini}"              # both arms' model
CUSTOMER_MODEL="${CUSTOMER_MODEL:-gpt-5.2}"             # the leaderboard's customer, at low reasoning effort
BUDGET="${BUDGET:-3}"                                   # dollars, both arms, customer included
HELD_OUT="${HELD_OUT:-0}"                               # 1: the tasks no fix was read from (all of τ²'s 50, see below)
if [ "$HELD_OUT" = 1 ]; then SPLIT="${SPLIT:-base}"; N="${N:-30}"; fi
SPLIT="${SPLIT:-test}"                                  # τ²'s test split: a model may later train on its train split
N="${N:-10}"                                            # tasks, drawn with SEED from SPLIT outside the dev set
SEED="${SEED:-1}"
GUARD="${GUARD:-0}"                                     # 1: Neuronium's check before each write (harness.guard)
V2="${V2:-0}"                                           # 1: the second round's settings (see above); implies GUARD=1
if [ "$V2" = 1 ]; then GUARD=1; fi
DOMAIN="${DOMAIN:-airline}"                             # airline or retail
TRIALS="${TRIALS:-1}"                                   # conversations per task and arm
COMPUTE="${COMPUTE:-0}"                                 # 1: figures from Neuronium's calc (see above)
CHECKLIST="${CHECKLIST:-0}"                             # 1: the replay's check judges by the policy's checklist
JUDGE="${JUDGE:-}"                                      # the check's own model (default: AGENT_MODEL)
JUDGE_EFFORT="${JUDGE_EFFORT-low}"
TAG="${JUDGE:+-judge-$JUDGE}"
WRITER="${WRITER:-}"                                    # the model of the turns that change the database (see above)
WRITER_EFFORT="${WRITER_EFFORT-low}"
WTAG="${WRITER:+-writer-$WRITER}"
ARMS="${ARMS:-neuronium,standard}"
VARIANTS="${VARIANTS:-engine,conditions}"               # the check's instructions the replay compares
REPLAY_BUDGET="${REPLAY_BUDGET:-0.5}"                   # dollars for each of the replay's three runs
HELD=""; if [ "$HELD_OUT" = 1 ]; then HELD="-heldout"; fi
V2TAG=""; if [ "$V2" = 1 ]; then V2TAG="-v2"; fi
if [ "$COMPUTE" = 1 ]; then V2TAG="$V2TAG-calc"; fi
RULES_CODE="${RULES_CODE:-0}"                           # 1: the checklist's conditions as tests (see above)
if [ "$RULES_CODE" = 1 ]; then V2TAG="$V2TAG-code"; fi
if [ "$GUARD" = 1 ]; then LABEL="${LABEL:-ab-$AGENT_MODEL-guard$TAG$WTAG$V2TAG$HELD}"
else LABEL="${LABEL:-ab-$AGENT_MODEL$WTAG$HELD}"; fi
PY="$WORK/venv/bin/python"
CONF="$WORK/configs"
LOGS="$WORK/logs"

need_key() {
  if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "OPENAI_API_KEY is not set: read -rs OPENAI_API_KEY && export OPENAI_API_KEY" >&2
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

configs() {
  mkdir -p "$CONF" "$LOGS"
  local roles=""
  if [ -n "$JUDGE" ]; then  # a reasoning model takes no temperature and counts its output as max_completion_tokens
    roles="$(printf '"guard": {"name": "%s", %s%s}' "$JUDGE" '"temperature": null, "token_param": "max_completion_tokens"' \
      "${JUDGE_EFFORT:+, \"reasoning_effort\": \"$JUDGE_EFFORT\"}")"
  fi
  if [ -n "$WRITER" ]; then  # with an effort, a reasoning model as above; without one, a model run at temperature 0
    if [ -n "$WRITER_EFFORT" ]; then
      roles="${roles:+$roles, }$(printf '"writer": {"name": "%s", %s, "reasoning_effort": "%s"}' "$WRITER" \
        '"temperature": null, "token_param": "max_completion_tokens"' "$WRITER_EFFORT")"
    else
      roles="${roles:+$roles, }$(printf '"writer": {"name": "%s", "temperature": 0}' "$WRITER")"
    fi
  fi
  printf '{"model": {"provider": "openai", "name": "%s", "temperature": 0}%s}\n' "$AGENT_MODEL" \
    "${roles:+, \"roles\": {$roles\}}" > "$CONF/model.json"
  printf '{"llm": "%s", "llm_args": {"temperature": 0}}\n' "$AGENT_MODEL" > "$CONF/agent.json"
  printf '{"llm": "%s", "llm_args": {"reasoning_effort": "low"}}\n' "$CUSTOMER_MODEL" > "$CONF/user.json"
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
  local log="$LOGS/$1.log"
  shift
  local extra=()
  [ "$GUARD" = 1 ] && extra+=(--guard)
  [ "$V2" = 1 ] && extra+=(--handoff --checklist --confirm-writes --verify-after writes)
  [ "$HELD_OUT" = 1 ] && extra+=(--exclude-pilot)
  [ -n "${TASKS:-}" ] && extra+=(--tasks "$TASKS")
  [ "$COMPUTE" = 1 ] && extra+=(--compute)
  [ -n "$WRITER" ] && extra+=(--write-model)
  [ "$RULES_CODE" = 1 ] && extra+=(--rules-code)
  cd "$REPO"
  NEURONIUM_BENCH_PASS_ENV=OPENAI_API_KEY LITELLM_LOCAL_MODEL_COST_MAP=True \
    "$PY" -m benchmarks.tau2_agent --domain "$DOMAIN" --arm "$ARMS" --split "$SPLIT" --n "$N" \
    --seed "$SEED" --exclude-dev --trials "$TRIALS" \
    --config "$CONF/model.json" --agent-config "$CONF/agent.json" --user-config "$CONF/user.json" \
    --budget "$BUDGET" --label "$LABEL" "${extra[@]}" "$@" 2>>"$log"
  echo "τ²'s log: $log"
}

report() {
  local summary="$REPO/benchmarks/results/pilot/tau2-$DOMAIN-$LABEL.summary.json"
  if [ ! -f "$summary" ]; then
    echo "no summary yet: $summary" >&2
    exit 1
  fi
  "$PY" - "$summary" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"{r['pilot']}: budget ${r['budget']}, stopped: {r['stopped'] or 'no'}")
for arm, s in r["arms"].items():
    print(f"  {arm:9} passed {s['passed']}/{s['scored']}  cost ${s.get('cost')}  agent ${s.get('agent_cost')}"
          f"  agent per solved task ${s.get('agent_cost_per_pass')}  calls {s['model_calls']}"
          f"  prompt tokens {s['input_tokens']} ({s['cached_tokens']} cached)"
          + (f"  checks before writes {s['guard_checks']}, held back {s['guard_blocked']}" if "guard_checks" in s else "")
          + (f"  replies not checked again {s['checks_skipped']}" if "checks_skipped" in s else "")
          + (f"  τ²'s judge ${s['judge_cost']}" if "judge_cost" in s else ""))
    if s.get("pass_hat"):
        print(f"  {arm:9} {s['trials']} trials, pass^k " + ", ".join(f"k={k}: {v}" for k, v in s["pass_hat"].items()))
    if s.get("failed_conversations"):
        print(f"  {arm:9} {s['failed_conversations']} conversations failed (τ²'s log says why); the same command "
              "runs them again")
p = r.get("paired")
if p:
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
    need_setup; need_key; configs; rules
    drive smoke --limit 1
    report
    echo "a full pilot costs about $N times the smoke's cost above; the budget stops it at \$$BUDGET. next: $0 pilot"
    ;;
  pilot)
    need_setup; need_key; configs; rules
    drive pilot
    report
    ;;
  rules)
    if [ "$RULES_CODE" != 1 ]; then echo "set RULES_CODE=1 (with V2=1), as the pilot that will read the tests" >&2; exit 1; fi
    need_setup; need_key; configs; rules
    echo "the tests: $REPO/benchmarks/results/pilot/tau2-$DOMAIN-$LABEL-checklists; the report beside them" \
      "(…-rules-check.json); τ²'s log: $LOGS/rules.log"
    ;;
  report)
    need_setup
    report
    ;;
  replay)
    need_setup; need_key; configs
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
        --budget "$REPLAY_BUDGET" --label "$label" "${variants[@]}" "$@" 2>>"$LOGS/replay.log" \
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
    sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
