#!/bin/sh
# Amendment 33, third promotion (CHANGELOG 5 Dec, Neon reviews/2026-12-05-attc2-neon.md point 3): gate_up of layer 8
# IQ2_XXS -> IQ2_XS, refined start-only on fresh mixc+gen Grams (captured after batch 4's), spliced with the layer 7/12
# promotion onto c1-b4 as c1-b4p, queued on Mt and DV. Resumes; waits for its inputs.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
M=models; G=$M/grams/gu-8; SRC=$M/tmp/q-prom2.gguf; OUT=$M/refined/a33-prom-8.gguf
if [ ! -f $SRC ]; then
    step "quantize q-prom2"
    set --; while IFS= read -r o; do [ -n "$o" ] && set -- "$@" --tensor-type "$o"; done < configs/prom-7-8-12.tensor-types
    cpu_take
    nice -n 10 vendor/llama.cpp/build/bin/llama-quantize --imatrix $M/ggml-org/imatrix.gguf "$@" $M/Inkling-2-Mini-BF16.gguf \
        $M/tmp/q-prom2.part.gguf Q8_0 > logs/quant-q-prom2.log 2>&1
    cpu_give; mv $M/tmp/q-prom2.part.gguf $SRC
fi
until grep -q "capture 4 done" logs/a33-scale-cap4.out 2>/dev/null; do sleep 60; done
for c in mixc gen; do
    [ -f $G-$c/done ] && continue
    step "capture layer 8 $c"
    LAYERS="8" KIND=gate_up CALIB=calib-$c.txt CHUNKS=400 GSUF=-$c sh scripts/gram-gu.sh >> logs/gram-prom2.out 2>&1
    [ -f $G-$c/done ] || { step "FAIL: capture $c"; exit 1; }
done
if [ ! -f $OUT.ok ]; then
    step "refine prom-8"
    VECLIB_MAXIMUM_THREADS=2 nice -n 19 .venv/bin/python -I scripts/refine-codes.py --quant $SRC --bf16 $M/Inkling-2-Mini-BF16.gguf \
        --grams $G-mixc,$G-gen --layers 8 --sweeps 0 --tol 1e-4 --shrink 0.1 --min-tokens 2304 --workers 6 --init ldlq \
        --no-gain-guard --out $OUT > logs/refine-a33-prom-8.log 2>&1 &
    p=$!; sh scripts/yield-watch.sh $p >> logs/yield-watch-prom2.log 2>&1 &
    wait $p || { step "FAIL: refine prom-8"; exit 1; }
    touch $OUT.ok
fi
rm -rf $G-mixc $G-gen
until [ -f $M/c1-b4.gguf ]; do sleep 60; done
if [ ! -f $M/c1-b4p.gguf ]; then
    step "splice c1-b4p"; cpu_take
    .venv/bin/python -I scripts/splice.py $M/c1-b4.gguf $M/tmp/c1-b4p.part.gguf \
        --take $M/refined/a33-prom-7-12.gguf '^blk\.(7|12)\.ffn_gate_up_exps\.weight$' \
        --take $OUT '^blk\.8\.ffn_gate_up_exps\.weight$' --verify > logs/splice-c1-b4p.json
    cpu_give; mv $M/tmp/c1-b4p.part.gguf $M/c1-b4p.gguf
    shasum -a 256 $M/c1-b4p.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
s=$(stat -f%z $M/c1-b4p.gguf); [ $s -le 9000000000 ] || { step "FAIL: c1-b4p is $s B, over 9 GB"; exit 1; }
F=logs/gpu-jobs.txt; J="c1-b4p Mt"; for d in python javascript german english math; do J="$J
c1-b4p DV-$d"; done
{ printf '%s\n' "$J" | grep -vxFf $F || true; cat $F; } > $F.p2; mv $F.p2 $F
step "c1-b4p built ($s B) and queued"
