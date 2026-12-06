#!/bin/sh
# Amendment 33, scale-up on c1-A (CHANGELOG 5 Dec, Neon's step-back review reviews/2026-12-05-scale-neon.md).
#   sh scripts/a33-scale.sh N          build batch N (0-4) on top of c1-b(N-1) (batch 0 on c1-A), queue Mt + DV
#   sh scripts/a33-scale.sh capture N  only capture batch N's Grams (to overlap with the previous batch's refinement)
# Per batch: gate_up and down Grams from calib-mixc (400 chunks) and calib-gen (400 chunks) in two separate
# llama-imatrix runs (gram-gu.sh, cand.gguf, P = 3); gate_up refined start-only (p-gen0's flags) and the Q2_0 downs
# with one sweep, both on the two Gram sets summed; spliced byte for byte; Grams deleted once both refinements are done.
# Batch 0 reuses p-mix0's refined gate_up (layers 7 10 12 15 share types with c1-A) and the on-disk Grams.
# Stop rules are applied by hand from the scores (CHANGELOG); this script never starts the next batch. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"; BF=$M/Inkling-2-Mini-BF16.gguf; Q=$M/c1-A.gguf
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
mode=build; [ "$1" = capture ] && { mode=capture; shift; }
N=$1
case $N in  # gate_up layers | Q2_0 down layers of c1-A among them
    0) GU="7 10 12 15"; DN="7 10 12 15";;
    1) GU="6 8 13 14 9"; DN="6 14";;
    2) GU="11 16 17 5 4"; DN="16 4";;
    3) GU="0 1 2 3 18"; DN="0 1 2 3";;
    4) GU="19 20 21 22 23"; DN="20 22 23";;
    *) echo "batch 0-4"; exit 2;;
esac
TAG=$(echo "$GU" | tr ' ' '-'); GD=$M/grams/gu-$TAG
capture() {
    for c in mixc gen; do
        [ -f $GD-$c/done ] && continue
        step "capture $TAG $c"
        LAYERS="$GU" KIND='(gate_up|down)' CALIB=calib-$c.txt CHUNKS=400 GSUF=-$c sh scripts/gram-gu.sh >> $L/gram-scale.out 2>&1
        [ -f $GD-$c/done ] || { step "FAIL: capture $TAG $c"; exit 1; }
    done
}
refine() { # name kind layers sweeps
    out=$R/a33-$1.gguf; [ -f $out.ok ] && return 0
    step "refine $1"
    VECLIB_MAXIMUM_THREADS=2 nice -n 19 $PY scripts/refine-codes.py --quant $Q --bf16 $BF --grams $GD-mixc,$GD-gen \
        --kind $2 --layers $3 --sweeps $4 --tol 1e-4 --shrink 0.1 --min-tokens 2304 --workers 6 --init ldlq \
        --no-gain-guard --out $out > $L/refine-a33-$1.log 2>&1 &
    p=$!; sh scripts/yield-watch.sh $p >> $L/yield-watch-scale.log 2>&1 &
    wait $p || { step "FAIL: $L/refine-a33-$1.log"; exit 1; }
    touch $out.ok
}
if [ $mode = capture ]; then [ $N = 0 ] || capture; step "capture $N done"; exit 0; fi

if [ $N = 0 ]; then
    GD=$M/grams/gu-7-10-12-15; GUF=$R/a33-p-mix0.gguf; BASE=$Q
    [ -f $GUF.ok ] || { step "FAIL: p-mix0 not refined"; exit 1; }
else
    capture; GUF=$R/a33-s$N-gu.gguf; BASE=$M/c1-b$((N - 1)).gguf
    [ -f $BASE ] || { step "FAIL: $BASE missing"; exit 1; }
    refine s$N-gu gate_up "$GU" 0
fi
refine s$N-dn down "$DN" 1
# batch 4 keeps its Grams (CHANGELOG 5 Dec ~22:4x: the size cap may change layer 19-23 types, needing a re-refine)
[ $N = 0 ] || [ $N = 4 ] || rm -rf $GD-mixc $GD-gen
RG=$(echo "$GU" | tr ' ' '|'); RD=$(echo "$DN" | tr ' ' '|'); OUT=c1-b$N
if [ ! -f $M/$OUT.gguf ]; then
    step "splice $OUT"; cpu_take
    $PY scripts/splice.py $BASE $M/tmp/$OUT.part.gguf --take $GUF "^blk\.($RG)\.ffn_gate_up_exps\.weight\$" \
        --take $R/a33-s$N-dn.gguf "^blk\.($RD)\.ffn_down_exps\.weight\$" --verify > $L/splice-$OUT.json
    cpu_give; mv $M/tmp/$OUT.part.gguf $M/$OUT.gguf
    shasum -a 256 $M/$OUT.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
F=$L/gpu-jobs.txt; J="$OUT Mt"; for d in python javascript german english math; do J="$J
$OUT DV-$d"; done
P='^(a33-p-gen0 DV|ista-IQ2_S DV|a33-p-mix0 )'  # the open rules' scores stay first
{ grep -E "$P" $F || true; printf '%s\n' "$J" | grep -vxFf $F || true; grep -vE "$P" $F || true; } > $F.scale
mv $F.scale $F
step "batch $N built and queued"
