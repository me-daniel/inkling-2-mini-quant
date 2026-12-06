#!/bin/sh
# Amendment 33, pick and task check (CHANGELOG 6 Dec, "Neon step-back and the pick rule"). Waits for c1-F3's Mt.
# F3 / F2 on Mt written > 1.005: F2 is the release candidate; starts battery B and BFCL multi-turn on it and the rivals.
# Otherwise queues F3's DV and stops (the pick then needs DV).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"; . scripts/kld-done.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
until done_log logs/ppl-final-c1-F3-Mt-P3.log logs/kld-tokens-c1-F3-Mt.f32; do grep -qx 'c1-F3 Mt' logs/gpu-jobs-failed.txt 2>/dev/null && { step "FAIL: c1-F3 Mt"; exit 1; }; sleep 60; done
r=$(.venv/bin/python -I analysis/mt-tokens.py c1-F2 c1-F3 | grep '^| written (' | awk -F'|' '{print $6}' | awk '{print $1}')
step "F3 / F2 Mt written: $r"
if awk "BEGIN{exit !($r <= 1.005)}"; then
    F=logs/gpu-jobs.txt; J=; for d in python javascript german english math; do J="$J${J:+
}c1-F3 DV-$d"; done
    { printf '%s\n' "$J"; cat $F; } > $F.p; mv $F.p $F; step "F3 within the tie band: DV queued, pick by hand"; exit 0
fi
step "release candidate: c1-F2; task check starts"
SPECS="F2:models/c1-F2.gguf ora:models/ora-2.6bpw.gguf UD-IQ2_XXS:models/UD-IQ2_XXS.gguf a30-r:models/a30-r.gguf UD-IQ3_XXS:models/UD-IQ3_XXS.gguf" sh scripts/battery-B.sh
for s in F2:c1-F2 ora:ora-2.6bpw UD-IQ2_XXS:UD-IQ2_XXS ista-IQ2_S:ista-IQ2_S; do sh scripts/bfcl-mt.sh ${s%%:*} models/${s#*:}.gguf; done
step "task check done"
