#!/bin/sh
# Addendum H amendment 28, note 2: the optimizer on v2c's own calibration. After a26 failed (calib-gen raised KL), arm
# Lm = --init ldlq --no-gain-guard on calib-mixc Grams of gate_up 6, 7, 8, 12 (scripts/a29-capture.sh: same text, chunk
# count and capture as v2c), from v2a's starting codes with v2c's settings. File = v2c-A with these four tensors, so
# against v2c-A only the optimizer of four layers differs, at equal bytes. Scored on DV; analysis/a28m.py writes
# results/a28/a28m.md. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; INIT=$M/tmp/a26-init.gguf; G1="6 7 8 12"; GD=$M/grams/gu-6-7-8-12-mixc
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
dv_done() { for d in python javascript german english math; do done_log $L/ppl-dv-$d-$1-P3.log || return 1; done; }
until [ -f $GD/done ]; do sleep 60; done
[ -f $BF ] && [ -f $INIT ] || { step "STOP: BF16 or starting codes missing"; exit 1; }
out=$R/a28-Lm-6-7-8-12-mixc.gguf
if [ ! -f $out.ok ]; then
    rm -f $out $out.json
    step "refine arm Lm (CPU lock, 4 workers)"; mem_wait; cpu_take
    n=0
    until $PY scripts/refine-codes.py --quant $INIT --bf16 $BF --grams $GD --layers $G1 --sweeps 4 --tol 1e-4 \
        --shrink 0.1 --min-tokens 2304 --workers 4 --init ldlq --no-gain-guard --out $out > $L/refine-a28-Lm.log 2>&1; do
        grep -q 'STOP: memory_pressure' $L/refine-a28-Lm.log && [ $n -lt 30 ] || { cpu_give; step "FAIL: $L/refine-a28-Lm.log"; exit 1; }
        n=$((n + 1)); step "memory low, retry $n in 60 s"; sleep 60; mem_wait
    done
    $PY scripts/v2r-check.py group $out $INIT $GD $G1 --no-guard-ok > $L/a28-check-Lm.txt 2>&1 || { cpu_give; step "FAIL: $L/a28-check-Lm.txt"; exit 1; }
    cpu_give; cat $L/a28-check-Lm.txt; touch $out.ok
fi
n=a28-Lm
if ! dv_done $n; then
    if [ ! -f $M/$n.gguf ]; then
        rm -f $L/ppl-dv-*-$n-P3.log
        step "splice $n (CPU lock)"; cpu_take; set -f
        $PY scripts/splice.py $M/v2c-A.gguf $M/tmp/$n.part.gguf \
            --take $out '^blk\.(6|7|8|12)\.ffn_gate_up_exps\.weight$' --verify > $L/splice-$n.json
        set +f; cpu_give; mv $M/tmp/$n.part.gguf $M/$n.gguf
    fi
    [ "$(stat -f %z $M/$n.gguf)" = "$(stat -f %z $M/v2c-A.gguf)" ] || { step "STOP: $n bytes differ from v2c-A"; exit 1; }
    shasum -a 256 $M/$n.gguf >> results/a28/sha256.txt
    NAMES=$n sh scripts/dv-score.sh
    rm -f $M/$n.gguf
fi
$PY analysis/a28m.py > results/a28/a28m.md.part && mv results/a28/a28m.md.part results/a28/a28m.md
cat results/a28/a28m.md
step "a28m done"
