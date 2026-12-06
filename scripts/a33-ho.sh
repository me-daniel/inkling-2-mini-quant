#!/bin/sh
# Amendment 33 G3 (plan v3): held-out Gram check. After the calib-gen captures (scripts/a33-gram-gen.sh), refine 8
# experts each of layers 7 (IQ2_XXS) and 10 (IQ2_XS), start-only (--init ldlq --sweeps 0, no gain guard, as p-nf),
# on mixc Grams (arm A) and on mixc + gen-A (arm B), then analysis/a33-heldout.py -> results/a33/heldout.md. CPU about
# 20 min at nice 19 under scripts/yield-watch.sh. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; G=$M/grams; PY=".venv/bin/python -I"
until [ -f $G/gu-7-10-12-15-genA/done ] && [ -f $G/gu-7-10-12-15-genB/done ]; do sleep 60; done
arm() { # name grams
    [ -f $M/refined/a33-ho-$1.gguf.json ] && return 0
    nice -n 19 $PY scripts/refine-codes.py --quant $M/m0rk-A.gguf --bf16 $M/Inkling-2-Mini-BF16.gguf --grams "$2" \
        --layers 7 10 --experts 0:128:16 --sweeps 0 --shrink 0.1 --min-tokens 2304 --no-gain-guard --init ldlq \
        --workers 4 --out $M/refined/a33-ho-$1.gguf > logs/refine-a33-ho-$1.log 2>&1 &
    p=$!; sh scripts/yield-watch.sh $p >> logs/yield-watch-ho.log 2>&1 &
    wait $p
}
arm A $G/gu-7-10-12-15-mixc
arm B $G/gu-7-10-12-15-mixc,$G/gu-7-10-12-15-genA
nice -n 10 $PY analysis/a33-heldout.py > results/a33/heldout.md.part && mv results/a33/heldout.md.part results/a33/heldout.md
cat results/a33/heldout.md | tail -1
