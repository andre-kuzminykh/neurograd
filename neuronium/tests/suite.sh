#!/bin/bash
# The engine's tests in four parts at once, the end-to-end ones beside them: bash tests/suite.sh [python]
# Exit 0 when every part passed; the output of a part that did not is printed.
cd "$(dirname "$0")/.." || exit 1
PY=${1:-python}; OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
ls -S tests/test_*.py > "$OUT/all"
for i in 1 2 3 4; do awk -v i=$i 'NR%8==i-1 || NR%8==8-i' "$OUT/all" > "$OUT/part$i"; done  # large and small ones in each
echo tests/e2e > "$OUT/part5"
for i in 1 2 3 4 5; do ( "$PY" -m pytest -q -p no:cacheprovider $(cat "$OUT/part$i") > "$OUT/said$i" 2>&1; echo $? > "$OUT/code$i" ) & done
wait; bad=0
for i in 1 2 3 4 5; do code=$(cat "$OUT/code$i"); echo "part $i: exit $code"; [ "$code" = 0 ] || { bad=1; tail -60 "$OUT/said$i"; }; done
exit $bad
