#!/usr/bin/env bash
# Business Bench adapter: Neuronium solves the ask in the task's workspace, headless, approving its own tool calls.
#
#   harnesses/neuronium.sh <workspace_dir> <prompt_file> <out_dir>      (the benchmark's adapter contract)
#
# benchmarks/business_bench.py links this file into a clone of the benchmark and sets NEURONIUM_BENCH_CONFIG (a
# JSON file merged into the engine's config: the model), NEURONIUM_BENCH_ENGINE (auto, plan or loop) and PYTHONPATH
# (Neuronium's src). The engine keeps its state (database, config, trace) outside the workspace, where the graders
# do not look for deliverables; the answer and the trace go to out_dir.
set -u
WS=$1; PROMPT_FILE=$2; OUT=$3
STATE=${BENCH_RUN_DIR:-$OUT}/home/neuronium
PY=${NEURONIUM_PYTHON:-python3}
mkdir -p "$STATE" "$OUT"
# learning is off: every task starts from a fresh engine, so nothing learned would be used, and the harness is not
# varied between tasks
"$PY" -I - "${NEURONIUM_BENCH_CONFIG:-}" "$STATE/config.json" <<'EOF' || exit 2
import json, sys
src, dest = sys.argv[1], sys.argv[2]
cfg = {"permissions": {"mode": "ask"}, "learn": {"explore": False, "auto_skills": False}}
for key, value in (json.load(open(src, encoding="utf-8")) if src else {}).items():
    cfg[key] = {**cfg[key], **value} if isinstance(value, dict) and isinstance(cfg.get(key), dict) else value
json.dump(cfg, open(dest, "w", encoding="utf-8"), indent=1)
EOF
# the engine answers before the runner's deadline: half a minute is kept for writing the answer and exiting
SECONDS_LEFT=$(( ${BENCH_TIMEOUT_MS:-1200000} / 1000 - 30 ))
export NEURONIUM_HOME=$STATE NO_COLOR=1
cd "$WS" || exit 2
# -P: the workspace is the task's data, not code; nothing in it is put on the import path
exec "$PY" -P -m neuronium run --yes --engine "${NEURONIUM_BENCH_ENGINE:-auto}" --set "max_seconds=$SECONDS_LEFT" \
    < "$PROMPT_FILE" > "$OUT/answer.txt" 2> "$OUT/trace.txt"
