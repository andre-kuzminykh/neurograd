#!/usr/bin/env bash
# The local series: τ²-bench with every model served on your own GPU by vLLM, one role changed at a time. Three runs
# on the same customer, τ²'s judge and tasks: the small model alone, the small model with the big one as its cascade
# (a turn whose answer code finds wrong in form is asked again of the big one), and the big model alone. Made for an
# RTX 8000 (48 GB, Turing): no bf16 there, so the servers run in fp16 (--dtype half) on 4-bit weights (AWQ or
# GPTQ; no FP8 on Turing). It runs tau2_ab.sh, so run `benchmarks/vm/tau2_ab.sh setup` once first.
#
#   benchmarks/vm/local_series.sh serve    vLLM in docker: BIG on port 8002, then SMALL on 8001  (free; weights download)
#   benchmarks/vm/local_series.sh check    each server answers a tool call as a call and a JSON object as one
#   benchmarks/vm/local_series.sh smoke    the first task of each run
#   benchmarks/vm/local_series.sh run      the three runs, one after another (RUNS=small,cascade,big)
#   benchmarks/vm/local_series.sh report   each run's report, then the three side by side
#   benchmarks/vm/local_series.sh stop     stop the servers this script started
#
# SMALL and BIG: the models, as Hugging Face names them, 4-bit (AWQ or GPTQ), for example an 8B and a 32B instruct
# model of one family; served under the last part of that name. CUSTOMER: τ²'s customer, the same in every run
# (default: BIG, on BIG's server, so two servers fit the card); another model gets a server of its own on port 8003.
# For retail the customer's model is τ²'s judge of the assertions too (GRADER), unless GRADER is given.
# MAX_LEN (32768): each server's context in tokens, given to Neuronium as the agent's window (AGENT_WINDOW): the
# loop compacts its transcript before it would not fit. BIG_MEM (0.62), SMALL_MEM (0.3), CUSTOMER_MEM (0.3): the share
# of the card's memory each server takes, weights and cache; vLLM stops at start when its share cannot hold MAX_LEN
# (lower MAX_LEN or raise the share), and the server's log says so. TOOL_PARSER (hermes): vLLM's tool-call parser for
# the family. REASONING_PARSER: its reasoning parser, for a thinking model. LOCAL_EXTRA: a JSON object every request
# carries, e.g. '{"chat_template_kwargs": {"enable_thinking": false}}' to turn the thinking off. VLLM_IMAGE
# (vllm/vllm-openai:latest; pin the version that ran on your card), VLLM_ARGS (more flags for every server, e.g.
# --enforce-eager to save memory), HF_HOME (where the weights are kept), HF_TOKEN (passed to the servers by name,
# for a gated model), READY_TIMEOUT (seconds a server may take to start, 1800), HOST (localhost; in docker, run this
# with --network host).
# The cascade run is Neuronium's arm alone (CASCADE_ARMS, default neuronium): τ²'s agent has no cascade, and its
# numbers on the small model are the first run's. Every other setting goes to tau2_ab.sh as it is: DOMAIN, SPLIT, N,
# SEED, TASKS, TRIALS (above 1: set CUSTOMER_TEMPERATURE), ARMS, GUARD, V2, COMPUTE, LEARN, and JUDGE or CRITIC with
# their *_BASE to put Neuronium's checks on one model in every run (default: each run's agent model).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
AB="$HERE/tau2_ab.sh"
SMALL="${SMALL:-}"
BIG="${BIG:-}"
CUSTOMER="${CUSTOMER:-$BIG}"
HOST="${HOST:-localhost}"
SMALL_PORT="${SMALL_PORT:-8001}"
BIG_PORT="${BIG_PORT:-8002}"
CUSTOMER_PORT="${CUSTOMER_PORT:-8003}"
MAX_LEN="${MAX_LEN:-32768}"
SMALL_MEM="${SMALL_MEM:-0.3}"
BIG_MEM="${BIG_MEM:-0.62}"
CUSTOMER_MEM="${CUSTOMER_MEM:-0.3}"
TOOL_PARSER="${TOOL_PARSER:-hermes}"
REASONING_PARSER="${REASONING_PARSER:-}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
VLLM_ARGS="${VLLM_ARGS:-}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
READY_TIMEOUT="${READY_TIMEOUT:-1800}"
RUNS="${RUNS:-small,cascade,big}"
CASCADE_ARMS="${CASCADE_ARMS:-neuronium}"
DOMAIN="${DOMAIN:-airline}"
export LOCAL_EXTRA="${LOCAL_EXTRA:-}"

name_of() { printf '%s' "${1##*/}"; }  # the name a model is served under: the last part of its Hugging Face name
SMALL_NAME="$(name_of "$SMALL")"
BIG_NAME="$(name_of "$BIG")"
CUSTOMER_NAME="$(name_of "$CUSTOMER")"
SMALL_URL="http://$HOST:$SMALL_PORT/v1"
BIG_URL="http://$HOST:$BIG_PORT/v1"
if [ "$CUSTOMER" = "$BIG" ]; then CUSTOMER_URL="$BIG_URL"; else CUSTOMER_URL="http://$HOST:$CUSTOMER_PORT/v1"; fi

need_models() {
  if [ -z "$SMALL" ] || [ -z "$BIG" ]; then
    echo "name SMALL and BIG as Hugging Face names them (4-bit, AWQ or GPTQ)" >&2
    exit 1
  fi
  if [ "$SMALL" = "$BIG" ]; then echo "SMALL and BIG are one model: the series compares two" >&2; exit 1; fi
}

container() { printf 'ng-series-%s' "$1"; }  # the containers this script starts, and the only ones stop removes

start() {  # one vLLM server: which (small, big, customer), the model, the port, the share of memory
  local which="$1" model="$2" port="$3" mem="$4" name extra=()
  name="$(container "$which")"
  if docker ps -a --format '{{.Names}}' | grep -qx "$name"; then
    echo "$name is there already ($0 stop removes it)"
  else
    if [ -n "$REASONING_PARSER" ]; then extra+=(--reasoning-parser "$REASONING_PARSER"); fi
    # shellcheck disable=SC2086  # VLLM_ARGS: flags, split as written
    docker run -d --name "$name" --label neurograd.series=1 --gpus all --ipc=host -p "$port:8000" \
      -v "$HF_HOME:/root/.cache/huggingface" ${HF_TOKEN:+-e HF_TOKEN} "$VLLM_IMAGE" \
      --model "$model" --served-model-name "$(name_of "$model")" --dtype half --max-model-len "$MAX_LEN" \
      --gpu-memory-utilization "$mem" --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
      "${extra[@]}" $VLLM_ARGS >/dev/null
    echo "$name: $model on port $port, ${mem} of the card's memory"
  fi
  ready "$name" "http://$HOST:$port/v1"
}

ready() {  # wait until a server answers, or say why it stopped
  local name="$1" url="$2" waited=0
  until curl -sf --noproxy '*' "$url/models" >/dev/null 2>&1; do
    if [ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" != true ]; then
      echo "$name stopped; the end of its log:" >&2
      docker logs --tail 40 "$name" >&2 || true
      exit 1
    fi
    if [ "$waited" -ge "$READY_TIMEOUT" ]; then
      echo "$name did not answer in $READY_TIMEOUT s (docker logs $name)" >&2
      exit 1
    fi
    if [ $((waited % 60)) -eq 0 ] && [ "$waited" -gt 0 ]; then echo "  $name: still starting (${waited} s)"; fi
    sleep 5
    waited=$((waited + 5))
  done
  echo "  $name answers at $url"
}

settings() {  # the settings of one run of the series for tau2_ab.sh: small, cascade or big
  export LOCAL_BASE="" AGENT_WINDOW="$MAX_LEN" CUSTOMER_MODEL="$CUSTOMER_NAME" CUSTOMER_BASE="$CUSTOMER_URL"
  export DOMAIN CASCADE="" CASCADE_BASE=""
  if [ "$DOMAIN" = retail ]; then
    export GRADER="${GRADER:-$CUSTOMER_NAME}" GRADER_BASE="${GRADER_BASE:-$CUSTOMER_URL}"
  fi
  case "$1" in
    small) export AGENT_MODEL="$SMALL_NAME" AGENT_BASE="$SMALL_URL" ;;
    cascade) export AGENT_MODEL="$SMALL_NAME" AGENT_BASE="$SMALL_URL" CASCADE="$BIG_NAME" CASCADE_BASE="$BIG_URL" \
               ARMS="$CASCADE_ARMS" ;;
    big) export AGENT_MODEL="$BIG_NAME" AGENT_BASE="$BIG_URL" ;;
    *) echo "RUNS takes small, cascade and big, comma-separated: not $1" >&2; exit 1 ;;
  esac
}

each() {  # tau2_ab.sh's command for each run of RUNS, one after another, each in its own settings
  local runs
  IFS=, read -ra runs <<< "$RUNS"
  for run in "${runs[@]}"; do
    echo "=== $run: $(settings "$run"; "$AB" label)"
    (settings "$run"; "$AB" "$@")
  done
}

compare() {  # the runs side by side, from their summaries
  local runs files=()
  IFS=, read -ra runs <<< "$RUNS"
  for run in "${runs[@]}"; do
    files+=("$run" "$REPO/benchmarks/results/pilot/tau2-$DOMAIN-$(settings "$run"; "$AB" label).summary.json")
  done
  python3 - "${files[@]}" <<'EOF'
import json, os, sys
args = sys.argv[1:]
print(f"{'run':8} {'arm':9} {'passed':>9} {'s/conv':>7} {'calls':>6} {'prompt tok':>11} {'cached':>8} "
      f"{'cascaded':>8}  faults")
for run, path in zip(args[::2], args[1::2]):
    if not os.path.exists(path):
        print(f"{run:8} not run yet ({os.path.basename(path)})")
        continue
    r = json.load(open(path))
    for arm, s in r["arms"].items():
        per = f"{s['seconds'] / s['scored']:.0f}" if s.get("seconds") and s.get("scored") else "-"
        faults = ", ".join(f"{k} {v}" for k, v in (s.get("cascade_faults") or {}).items())
        print(f"{run:8} {arm:9} {s['passed']:>4}/{s['scored']:<4} {per:>7} {s['model_calls']:>6} "
              f"{s['input_tokens']:>11} {s['cached_tokens']:>8} {s.get('cascaded', '-'):>8}  {faults}")
EOF
}

case "${1:-}" in
  serve)
    need_models
    mkdir -p "$HF_HOME"
    start big "$BIG" "$BIG_PORT" "$BIG_MEM"  # the larger share first, while the card is free
    start small "$SMALL" "$SMALL_PORT" "$SMALL_MEM"
    if [ "$CUSTOMER" != "$BIG" ]; then start customer "$CUSTOMER" "$CUSTOMER_PORT" "$CUSTOMER_MEM"; fi
    echo "next: $0 check"
    ;;
  check)
    need_models
    servers=(--server "$SMALL_URL" "$SMALL_NAME" --server "$BIG_URL" "$BIG_NAME")
    if [ "$CUSTOMER" != "$BIG" ]; then servers+=(--server "$CUSTOMER_URL" "$CUSTOMER_NAME"); fi
    cd "$REPO"
    python3 -m benchmarks.served_check "${servers[@]}" --extra "$LOCAL_EXTRA"
    echo "next: $0 smoke"
    ;;
  smoke)
    need_models
    each smoke
    compare
    echo "next: $0 run"
    ;;
  run)
    need_models
    each pilot
    compare
    ;;
  report)
    need_models
    each report
    compare
    ;;
  stop)
    for which in small big customer; do
      name="$(container "$which")"
      if docker ps -a --format '{{.Names}}' | grep -qx "$name"; then docker rm -f "$name" >/dev/null && echo "$name stopped"; fi
    done
    ;;
  *)
    sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
