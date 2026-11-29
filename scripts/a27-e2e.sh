#!/bin/sh
# Amendment 27: end-to-end check of the pending per-visit Gram capture (patches/llama.cpp-pending/0008, 0009, built in
# vendor/llama.cpp-vg) on cand.gguf at P = 3, layer 6 gate_up, the first 8 chunks of calib-mixc. Reference: the
# sibling repo's pooled capture (its patch 0010) on the same chunks, plus the GRAM_TRACE dump (patch 0011) for the
# independent reconstruction. Runs before scripts/a26.sh (Astra's ruling, point 5); needs about 28 GB.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
SIB="$HOME/GitHub/inkling-2-mini-under10/vendor/llama.cpp/build/bin/llama-imatrix"; VG=vendor/llama.cpp-vg/build/bin/llama-imatrix
W=blk.6.ffn_gate_up_exps.weight; D=models/grams/e2e; mkdir -p $D/pooled $D/visits results/a27
while pgrep -f 'scripts/a2[56]\.sh' > /dev/null; do sleep 60; done
run() { # binary dir extra-env
    mem_wait; gpu_take
    env GRAM_DIR="$2" GRAM_MATCH='^blk\.6\.ffn_gate_up_exps\.weight$' $3 "$1" -m models/cand.gguf -f data/calib-mixc.txt \
        --chunks 8 -c 512 -ngl 99 --parse-special --override-kv "inkling2_loop.loop.count=int:3" -o "$2/imatrix.gguf" \
        > "$2/run.log" 2>&1 || { gpu_give; echo "FAIL: $2/run.log"; exit 1; }
    gpu_give
}
run "$SIB" $D/pooled ""
run "$VG" $D/visits "GRAM_VISITS=3 GRAM_TRACE=$D/trace.bin"
{ .venv/bin/python -I analysis/a27-e2e.py $D/pooled $D/visits $W $D/trace.bin; echo "exit $?"; } 2>&1 | tee results/a27/e2e.txt
grep -q '^e2e check: OK' results/a27/e2e.txt || { echo "FAIL: e2e check, captures kept in $D"; exit 1; }
rm -rf $D
