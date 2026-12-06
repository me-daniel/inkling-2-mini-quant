#!/bin/sh
# Amendment 33, after arm p-nf's refinement (the orphaned refine-codes.py run, PID 45286) writes its file: mark it,
# splice its four gate_up tensors into m0rk-A (models/a33-p-nf.gguf), write the p-f rule and the per-sweep shares
# (analysis/a33-pnf.py -> results/a33/pnf.md), then score p-nf on DV and M in idle GPU time (scripts/gpuq.sh).
# Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"; RX='7|10|12|15'
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
until [ -f $R/a33-p-nf.gguf.json ] && [ -f $R/a33-p-nf.gguf ]; do sleep 60; done
touch $R/a33-p-nf.gguf.ok
if [ ! -f $M/a33-p-nf.gguf ]; then
    step "splice a33-p-nf"; cpu_take
    $PY scripts/splice.py $M/m0rk-A.gguf $M/tmp/a33-p-nf.part.gguf --take $R/a33-p-nf.gguf "^blk\.($RX)\.ffn_gate_up_exps\.weight\$" \
        --verify > $L/splice-a33-p-nf.json
    cpu_give; mv $M/tmp/a33-p-nf.part.gguf $M/a33-p-nf.gguf
    shasum -a 256 $M/a33-p-nf.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
[ -s results/a33/pnf.md ] || { step "p-f rule and sweep shares"; cpu_take; nice -n 10 $PY analysis/a33-pnf.py > results/a33/pnf.md.part; cpu_give; mv results/a33/pnf.md.part results/a33/pnf.md; }
sh scripts/gpuq.sh "a33-p-nf DV-python" "a33-p-nf DV-javascript" "a33-p-nf DV-german" "a33-p-nf DV-english" \
    "a33-p-nf DV-math" "a33-p-nf M"
step "a33-pnf done"
