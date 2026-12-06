#!/bin/sh
# Amendment 33: set M (replies written by the Q8_0 reference to mixed chat prompts, scripts/m-set.py), then KL on M
# for UD-IQ2_XXS, Ora, c1-A, m0rk-A and every a33 pilot arm that exists (-c 1024, all chunks, P = 3). Descriptive.
# Starts after a33.sh has scored a33-p-ud on DV. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; PY=".venv/bin/python -I"
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
until grep -q "DV a33-p-ud done" $L/a33.out 2>/dev/null; do sleep 60; done
if [ ! -f data/M.txt ]; then
    step "generate M"; mem_wait; gpu_take
    $PY scripts/m-set.py gen > $L/m-set-gen.log 2>&1 || { gpu_give; step "FAIL: $L/m-set-gen.log"; exit 1; }
    gpu_give
fi
ppl() { # log model extra...
    log=$1; m=$2; shift 2
    mem_wait; gpu_take
    $BIN/llama-perplexity -m "$m" -f data/M.txt -c 1024 -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" "$@" > "$log" 2>&1
    gpu_give
}
K=$M/logits/ref-M-P3.kld
[ -s $K ] || { step "Q8_0 reference on M"; ppl $L/ppl-final-ref-M-P3.log $M/Inkling-2-Mini-Q8_0.gguf --kl-divergence-base $K.part; mv $K.part $K; }
for n in UD-IQ2_XXS ora-2.6bpw c1-A m0rk-A a33-p-ud a33-p-nf a33-p-f; do
    [ -f $M/$n.gguf ] || continue
    log=$L/ppl-final-$n-M-P3.log; done_log $log && continue
    ppl $log $M/$n.gguf --kl-divergence-base $K --kl-divergence
    step "$n M: $(grep -E 'Mean +KLD' $log)"
done
