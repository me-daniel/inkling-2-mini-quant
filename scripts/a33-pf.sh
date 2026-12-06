#!/bin/sh
# Amendment 33, arm p-f (CHANGELOG ~14:05): guarded refinement of gate_up in layers 7, 10, 12, 15 at one sweep, under
# scripts/yield-watch.sh; splice into m0rk-A; score on DV, M and Mt in idle GPU time. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"; RX='7|10|12|15'; OUT=$R/a33-p-f.gguf
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
if [ ! -f $OUT.ok ]; then
    step "refine p-f"
    nice -n 19 $PY scripts/refine-codes.py --quant $M/m0rk-A.gguf --bf16 $M/Inkling-2-Mini-BF16.gguf \
        --grams $M/grams/gu-7-10-12-15-mixc --layers 7 10 12 15 --sweeps 1 --tol 1e-4 --shrink 0.1 --min-tokens 2304 \
        --workers 6 --init ldlq --out $OUT > $L/refine-a33-p-f.log 2>&1 &
    p=$!; sh scripts/yield-watch.sh $p >> $L/yield-watch-p-f.log 2>&1 &
    wait $p || { step "FAIL: $L/refine-a33-p-f.log"; exit 1; }
    touch $OUT.ok
fi
if [ ! -f $M/a33-p-f.gguf ]; then
    step "splice a33-p-f"; cpu_take
    $PY scripts/splice.py $M/m0rk-A.gguf $M/tmp/a33-p-f.part.gguf --take $OUT "^blk\.($RX)\.ffn_gate_up_exps\.weight\$" \
        --verify > $L/splice-a33-p-f.json
    cpu_give; mv $M/tmp/a33-p-f.part.gguf $M/a33-p-f.gguf
    shasum -a 256 $M/a33-p-f.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
sh scripts/gpuq.sh "a33-p-f M" "a33-p-f Mt" "a33-p-f DV-python" "a33-p-f DV-javascript" "a33-p-f DV-german" \
    "a33-p-f DV-english" "a33-p-f DV-math"
step "a33-pf done"
