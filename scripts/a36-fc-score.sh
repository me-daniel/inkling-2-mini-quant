#!/bin/sh
# Amendment 36: score the fresh chat set Fc, part by part. Per part: Q8_0 reference (about 13 GB, through disk-reserve),
# keep its token ids (analysis/fc.py keep), score each file with the per-token dump, delete the reference. Then
# results/a36/fc.md. Starts after scripts/a36-gen.sh has rendered the parts. Resumes: a part whose token ids and dumps
# are complete is skipped. Files: sh scripts/a36-fc-score.sh [NAME ...] (default c1-F2 UD-IQ2_XXS ora-2.6bpw; the
# first name is the candidate).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
PY=".venv/bin/python -I"; L=logs; RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh
. scripts/kld-done.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
[ $# -gt 0 ] || set -- c1-F2 UD-IQ2_XXS ora-2.6bpw
until [ -f data/tools-B.txt ] && [ -f results/a36/manifest.json ]; do sleep 120; done
done_part() { [ -s models/logits/tok-$1.bin ] || return 1; for n in "$@"; do [ $n = $1 ] && continue
    done_log $L/ppl-tok-$n-$1-P3.log $L/kld-tokens-$n-$1.f32 || return 1; done; }
for f in $(ls data/Fc-*.txt | sort -t- -k2 -n); do
    p=$(basename $f .txt)
    [ ${p#Fc-} -le ${FC_PARTS:-13} ] || continue  # 10 Dec trim: parts 1..FC_PARTS (analysis/fc.py reweights sources)
    if done_part $p "$@"; then step "$p: done before"; continue; fi
    step "$p: Q8_0 reference"
    until REF_BIN=vendor/llama.cpp-vg/build/bin REF_FLAGS=--parse-special $RES 14 inkling-a36-ref-$p sh scripts/gpuq.sh "Q8_0 $p"; do
        [ $? -eq 75 ] || { step "FAIL: $p reference"; exit 1; }; sleep 300  # 75: disk-reserve refused; wait for space
    done
    [ -s models/logits/ref-$p-P3.kld ] || { step "FAIL: $p reference"; exit 1; }
    $PY analysis/fc.py keep $p
    for n in "$@"; do TOKDUMP=1 sh scripts/gpuq.sh "$n $p"; done
    done_part $p "$@" || { step "FAIL: $p scores"; exit 1; }
    rm -f models/logits/ref-$p-P3.kld
    step "$p: scored, reference deleted"
done
$PY analysis/fc.py "$@" > results/a36/fc.md.part && mv results/a36/fc.md.part results/a36/fc.md
step "a36 Fc done"
