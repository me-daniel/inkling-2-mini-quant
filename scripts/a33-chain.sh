#!/bin/sh
# Amendment 33 scale-up chain (CHANGELOG 5 Dec): batch N's refinement starts once its Grams are captured; batch N+1's
# capture starts once batch N-1's DV runs are done (so the GPU scores before it captures). Stops at the first FAIL.
# Stop rules are read by hand from the scores; touch logs/a33-chain.stop to halt before the next step.
#   sh scripts/a33-chain.sh FIRST LAST
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/kld-done.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
stop() { [ -e logs/a33-chain.stop ] && { step "stop file"; exit 0; }; }
dv_done() { for d in python javascript german english math; do done_log logs/ppl-dv-$d-c1-b$1-P3.log || return 1; done; }
for N in $(seq $1 $2); do
    until grep -q "capture $N done" logs/a33-scale-cap$N.out 2>/dev/null; do stop; sleep 60; done
    stop; step "build batch $N"
    sh scripts/a33-scale.sh $N > logs/a33-scale-$N.out 2>&1 &
    b=$!
    if [ $N -lt $2 ]; then
        until dv_done $((N - 1)); do stop; sleep 60; done
        stop; step "capture batch $((N + 1))"
        sh scripts/a33-scale.sh capture $((N + 1)) > logs/a33-scale-cap$((N + 1)).out 2>&1 || { step "FAIL capture $((N + 1))"; exit 1; }
    fi
    wait $b || { step "FAIL batch $N"; exit 1; }
done
step "chain done"
