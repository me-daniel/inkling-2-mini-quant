#!/bin/sh
# After the Q8_0 generation and the tools-B reference (scripts/a36-gen.sh, "a36 done"): the tools-B part of amendment
# 35's tool guard (selection; per-token dumps, as Mt), then Fc (confirmation) on a35-full, UD-IQ2_XXS, Ora 2.6bpw and
# c1-F2 in one pass, so each part's 13 GB reference is built once whichever file the owner picks (CHANGELOG 8 Dec 16:30).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
step() { echo "[$(date '+%H:%M:%S')] $*"; }
until grep -q -E "a36 done|FAIL" logs/a36-gen.log; do sleep 120; done
grep -q "a36 done" logs/a36-gen.log || { step "FAIL: a36-gen"; exit 1; }
for n in a35-full UD-IQ2_XXS c1-F2 ora-2.6bpw; do TOKDUMP=1 sh scripts/gpuq.sh "$n tools-B"; done
step "tools-B scored"
sh scripts/a36-fc-score.sh a35-full UD-IQ2_XXS ora-2.6bpw c1-F2
step "a36 after done"
