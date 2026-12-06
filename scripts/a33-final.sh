#!/bin/sh
# Amendment 33, final candidates under 8.9e9 B (CHANGELOG 6 Dec). Demoted layers re-refined from batch 4's kept Grams
# at their new types (start codes from m0rk-A: layer 20 gate_up IQ2_S, layer 21 down Q2_0); then
#   F1 = c1-b4 + layer 21 down (refined Q2_0) + layer 7/12 gate_up (IQ2_XS)
#   F2 = F1 + layer 20 gate_up (refined IQ2_S) + layer 6/8 gate_up (IQ2_XS)
# spliced, size-checked and queued first on Mt and DV. Resumes; waits for its inputs.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
M=models; R=$M/refined; G=$M/grams/gu-19-20-21-22-23; BF=$M/Inkling-2-Mini-BF16.gguf
until grep -q "capture 4 done" logs/a33-scale-cap4.out 2>/dev/null; do sleep 60; done
ref() { # name kind layer sweeps
    [ -f $R/a33-$1.gguf.ok ] && return 0
    step "refine $1"
    VECLIB_MAXIMUM_THREADS=2 nice -n 19 .venv/bin/python -I scripts/refine-codes.py --quant $M/m0rk-A.gguf --bf16 $BF \
        --grams $G-mixc,$G-gen --kind $2 --layers $3 --sweeps $4 --tol 1e-4 --shrink 0.1 --min-tokens 2304 --workers 6 \
        --init ldlq --no-gain-guard --out $R/a33-$1.gguf > logs/refine-a33-$1.log 2>&1 &
    p=$!; sh scripts/yield-watch.sh $p >> logs/yield-watch-final.log 2>&1 &
    wait $p || { step "FAIL: refine $1"; exit 1; }
    touch $R/a33-$1.gguf.ok
}
ref f-dn21 down 21 1
ref f-gu20 gate_up 20 0
until [ -f $M/c1-b4.gguf ] && [ -f $R/a33-prom-6-8.gguf.ok ]; do grep -q FAIL logs/a33-chain.out logs/a33-prom3.out 2>/dev/null && { step "FAIL upstream"; exit 1; }; sleep 60; done
sp() { # out args...
    o=$1; shift; [ -f $M/$o.gguf ] && return 0
    step "splice $o"; cpu_take
    .venv/bin/python -I scripts/splice.py $M/c1-b4.gguf $M/tmp/$o.part.gguf "$@" --verify > logs/splice-$o.json
    cpu_give; mv $M/tmp/$o.part.gguf $M/$o.gguf
    s=$(stat -f%z $M/$o.gguf); [ $s -lt 8900000000 ] || { step "FAIL: $o is $s B"; exit 1; }
    shasum -a 256 $M/$o.gguf | sed "s|$M/||" >> results/a33/sha256.txt; step "$o $s B"
}
sp c1-F1 --take $R/a33-f-dn21.gguf '^blk\.21\.ffn_down_exps\.weight$' \
    --take $R/a33-prom-7-12.gguf '^blk\.(7|12)\.ffn_gate_up_exps\.weight$'
sp c1-F2 --take $R/a33-f-dn21.gguf '^blk\.21\.ffn_down_exps\.weight$' \
    --take $R/a33-prom-7-12.gguf '^blk\.(7|12)\.ffn_gate_up_exps\.weight$' \
    --take $R/a33-f-gu20.gguf '^blk\.20\.ffn_gate_up_exps\.weight$' \
    --take $R/a33-prom-6-8.gguf '^blk\.(6|8)\.ffn_gate_up_exps\.weight$'
F=logs/gpu-jobs.txt; J="c1-F1 Mt
c1-F2 Mt"; for o in c1-F1 c1-F2; do for d in python javascript german english math; do J="$J
$o DV-$d"; done; done
{ printf '%s\n' "$J" | grep -vxFf $F || true; cat $F; } > $F.fin; mv $F.fin $F
rm -rf $G-mixc $G-gen
step "final candidates built and queued"
