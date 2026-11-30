#!/bin/sh
# Addendum H amendment 28: the optimizer pilot. Starts when a26's refinement and splice are done (note 1). On amendment 26's calib-gen Grams
# for gate_up 6, 7, 8, 12 (kept as hard links in models/grams/keep-6-7-8-12-gen), refines from a26's starting codes
# with a26's settings but --init ldlq: arm L with the gain floor, arm Lu without (--no-gain-guard). Each file is
# v2c-A with a28's 6, 7, 8, 12 and a26's own 15, 16, 20, 21, so against a26-gen only the optimizer of four layers
# differs. Scored on DV; analysis/a28.py writes results/a28/a28.md. Resumes. Also keeps a26's 15-21 Grams (hard links)
# for a later full rebuild.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; GR=$M/grams; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; INIT=$M/tmp/a26-init.gguf
G1="6 7 8 12"; GD=$GR/keep-6-7-8-12-gen; A26G2=$R/a26-15-16-20-21-gen.gguf
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
dv_done() { for d in python javascript german english math; do done_log $L/ppl-dv-$d-$1-P3.log || return 1; done; }
mkdir -p results/a28 $R $M/tmp

# start once a26's refinement and splice are done (its DV score may still run on the GPU); keep the second group's
# Grams once captured (a26 deletes its own directory after refining)
K2=$GR/keep-15-16-20-21-gen
until [ -f $A26G2.json ] && { [ -f $M/a26-gen.gguf ] || ! pgrep -f 'scripts/a26\.sh' > /dev/null; }; do
    if [ ! -f $K2/done ] && [ -f $GR/gu-15-16-20-21-gen/done ]; then
        mkdir -p $K2 && ln $GR/gu-15-16-20-21-gen/* $K2/ && step "kept the 15-16-20-21 Grams"
    fi
    sleep 60
done
[ -f $GD/done ] && [ -f $BF ] && [ -f $INIT ] && [ -f $A26G2 ] || { step "STOP: Grams, BF16, starting codes or a26's 15-21 file missing"; exit 1; }

for arm in ${ARMS:-Lu}; do  # note 1: Lu first; L only on note 1's condition (ARMS=L)
    out=$R/a28-$arm-6-7-8-12-gen.gguf; extra="--init ldlq"; ok=""
    [ $arm = Lu ] && { extra="--init ldlq --no-gain-guard"; ok="--no-guard-ok"; }
    if [ ! -f $out.ok ]; then
        rm -f $out $out.json
        step "refine arm $arm (CPU lock, 4 workers)"; cpu_take
        n=0
        until $PY scripts/refine-codes.py --quant $INIT --bf16 $BF --grams $GD --layers $G1 --sweeps 4 --tol 1e-4 \
            --shrink 0.1 --min-tokens 2304 --workers 4 $extra --out $out > $L/refine-a28-$arm.log 2>&1; do
            grep -q 'STOP: memory_pressure' $L/refine-a28-$arm.log && [ $n -lt 30 ] || { cpu_give; step "FAIL: $L/refine-a28-$arm.log"; exit 1; }
            n=$((n + 1)); step "memory low, retry $n in 60 s"; sleep 60; mem_wait
        done
        $PY scripts/v2r-check.py group $out $INIT $GD $G1 $ok > $L/a28-check-$arm.txt 2>&1 || { cpu_give; step "FAIL: $L/a28-check-$arm.txt"; exit 1; }
        cpu_give; cat $L/a28-check-$arm.txt; touch $out.ok
    fi
    n=a28-$arm
    dv_done $n && continue
    if [ ! -f $M/$n.gguf ]; then
        rm -f $L/ppl-dv-*-$n-P3.log
        step "splice $n (CPU lock)"; cpu_take; set -f
        $PY scripts/splice.py $M/v2c-A.gguf $M/tmp/$n.part.gguf \
            --take $out '^blk\.(6|7|8|12)\.ffn_gate_up_exps\.weight$' \
            --take $A26G2 '^blk\.(15|16|20|21)\.ffn_gate_up_exps\.weight$' --verify > $L/splice-$n.json
        set +f; cpu_give; mv $M/tmp/$n.part.gguf $M/$n.gguf
    fi
    [ "$(stat -f %z $M/$n.gguf)" = "$(stat -f %z $M/v2c-A.gguf)" ] || { step "STOP: $n bytes differ from v2c-A"; exit 1; }
    shasum -a 256 $M/$n.gguf >> results/a28/sha256.txt
    NAMES=$n sh scripts/dv-score.sh
    rm -f $M/$n.gguf
done
while pgrep -f 'scripts/a26\.sh' > /dev/null; do sleep 60; done
dv_done a26-gen || { step "STOP: a26-gen is not scored on DV"; exit 1; }
$PY analysis/a28.py > results/a28/a28.md.part && mv results/a28/a28.md.part results/a28/a28.md
cat results/a28/a28.md
step "a28 done"
