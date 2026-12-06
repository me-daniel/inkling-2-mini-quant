#!/bin/sh
# Amendment 33, layer 6/8 promotion (CHANGELOG 5 Dec, Neon reviews/2026-12-05-cap-neon.md point 1): gate_up of layers
# 6 and 8 IQ2_XXS -> IQ2_XS, refined start-only on fresh mixc+gen Grams captured after batch 4's. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
M=models; G=$M/grams/gu-6-8; SRC=$M/tmp/q-prom3.gguf; OUT=$M/refined/a33-prom-6-8.gguf
if [ ! -f $SRC ]; then
    step "quantize q-prom3"
    set --; while IFS= read -r o; do [ -n "$o" ] && set -- "$@" --tensor-type "$o"; done < configs/prom-6-7-8-12.tensor-types
    cpu_take
    nice -n 10 vendor/llama.cpp/build/bin/llama-quantize --imatrix $M/ggml-org/imatrix.gguf "$@" $M/Inkling-2-Mini-BF16.gguf \
        $M/tmp/q-prom3.part.gguf Q8_0 > logs/quant-q-prom3.log 2>&1
    cpu_give; mv $M/tmp/q-prom3.part.gguf $SRC
fi
until grep -q "capture 4 done" logs/a33-scale-cap4.out 2>/dev/null; do sleep 60; done
for c in mixc gen; do
    [ -f $G-$c/done ] && continue
    step "capture layers 6 8 $c"
    LAYERS="6 8" KIND=gate_up CALIB=calib-$c.txt CHUNKS=400 GSUF=-$c sh scripts/gram-gu.sh >> logs/gram-prom3.out 2>&1
    [ -f $G-$c/done ] || { step "FAIL: capture $c"; exit 1; }
done
if [ ! -f $OUT.ok ]; then
    step "refine prom-6-8"
    VECLIB_MAXIMUM_THREADS=2 nice -n 19 .venv/bin/python -I scripts/refine-codes.py --quant $SRC --bf16 $M/Inkling-2-Mini-BF16.gguf \
        --grams $G-mixc,$G-gen --layers 6 8 --sweeps 0 --tol 1e-4 --shrink 0.1 --min-tokens 2304 --workers 6 --init ldlq \
        --no-gain-guard --out $OUT > logs/refine-a33-prom-6-8.log 2>&1 &
    p=$!; sh scripts/yield-watch.sh $p >> logs/yield-watch-prom3.log 2>&1 &
    wait $p || { step "FAIL: refine prom-6-8"; exit 1; }
    touch $OUT.ok
fi
rm -rf $G-mixc $G-gen
step "prom-6-8 refined; the final map is assembled by hand after the cut results (CHANGELOG)"
