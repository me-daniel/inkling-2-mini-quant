#!/bin/sh
# Amendment 33, mixed-Gram arm (CHANGELOG 5 Dec ~08:1x): gate_up of layers 7 10 12 15 refined start-only on the
# mixc and gen Grams summed (refine-codes.py sums comma-joined Gram dirs, weighted by tokens), spliced into m0rk-A,
# queued on Mt and DV. Same flags as p-gen0 in scripts/a33-dom.sh. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"; BF=$M/Inkling-2-Mini-BF16.gguf; RX='7|10|12|15'
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
out=$R/a33-p-mix0.gguf
if [ ! -f $out.ok ]; then
    step "refine p-mix0"
    VECLIB_MAXIMUM_THREADS=2 nice -n 19 $PY scripts/refine-codes.py --quant $M/m0rk-A.gguf --bf16 $BF \
        --grams $M/grams/gu-7-10-12-15-mixc,$M/grams/gu-7-10-12-15-gen --layers 7 10 12 15 --sweeps 0 --tol 1e-4 \
        --shrink 0.1 --min-tokens 2304 --workers 6 --init ldlq --no-gain-guard --out $out > $L/refine-a33-p-mix0.log 2>&1 &
    p=$!; sh scripts/yield-watch.sh $p >> $L/yield-watch-mix.log 2>&1 &
    wait $p || { step "FAIL: $L/refine-a33-p-mix0.log"; exit 1; }
    touch $out.ok
fi
if [ ! -f $M/a33-p-mix0.gguf ]; then
    step "splice a33-p-mix0"; cpu_take
    $PY scripts/splice.py $M/m0rk-A.gguf $M/tmp/a33-p-mix0.part.gguf --take $out "^blk\.($RX)\.ffn_gate_up_exps\.weight\$" \
        --verify > $L/splice-a33-p-mix0.json
    cpu_give; mv $M/tmp/a33-p-mix0.part.gguf $M/a33-p-mix0.gguf
    shasum -a 256 $M/a33-p-mix0.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
# after the decider (p-gen0 DV) and DASLab's DV runs, before the descriptive rest
F=$L/gpu-jobs.txt; J="a33-p-mix0 Mt"; for d in python javascript german english math; do J="$J
a33-p-mix0 DV-$d"; done
{ grep -E "^(a33-p-gen0 DV|ista-IQ2_S DV)" $F || true; printf "%s\n" "$J" | grep -vxFf $F || true; grep -vE "^(a33-p-gen0 DV|ista-IQ2_S DV)" $F || true; } > $F.mix
mv $F.mix $F
step "a33-mix done"
