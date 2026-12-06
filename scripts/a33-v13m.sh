#!/bin/sh
# Amendment 33, descriptive: v1.3 (a30-r) and UD-IQ3_XXS on set M, after scripts/a33-m.sh. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; K=$M/logits/ref-M-P3.kld
. scripts/gpu-lock.sh
while pgrep -f "scripts/a33-m.sh" > /dev/null; do sleep 30; done
for n in a30-r UD-IQ3_XXS; do
    log=$L/ppl-final-$n-M-P3.log; [ -f $log ] && grep -q 'Mean *KLD' $log && continue
    mem_wait; gpu_take
    $BIN/llama-perplexity -m $M/$n.gguf -f data/M.txt -c 1024 -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" \
        --kl-divergence-base $K --kl-divergence > $log 2>&1
    gpu_give; echo "[$(date '+%H:%M:%S')] $n M: $(grep -E 'Mean +KLD' $log)"
done
