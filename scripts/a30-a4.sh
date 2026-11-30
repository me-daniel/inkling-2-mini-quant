#!/bin/sh
# Amendment 31 (descriptive): score a30-r on A4's four domains. A4's Q8_0 references were deleted after amendment 25,
# so each is rebuilt with the same command; its log must match the old reference log's final estimate exactly (the
# reference is deterministic), else STOP. Then a30-r against it; the reference is deleted again. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; K=$M/logits; N=a30-r
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
ppl() { out=$1; m=$2; shift 2; mem_wait; gpu_take
    $BIN/llama-perplexity -m "$m" -f "$F" -c 1024 --chunks 48 -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" "$@" > "$out" 2>&1 || { gpu_give; step "FAIL: $out"; exit 1; }
    gpu_give; }
for d in python javascript english math; do
    F=data/battery/A4-$d.txt; base=$K/a4-$d-P3.kld; log=$L/ppl-a4-$d-$N-P3.log
    done_log "$log" && continue
    if [ ! -s "$base" ]; then
        step "$d: Q8_0 reference again"
        ppl $L/ppl-a4-$d-ref2-P3.log $M/Inkling-2-Mini-Q8_0.gguf --kl-divergence-base "$base.part"
        a=$(sed -n 's/.*Final estimate//p' $L/ppl-a4-$d-ref-P3.log); b=$(sed -n 's/.*Final estimate//p' $L/ppl-a4-$d-ref2-P3.log)
        [ -n "$a" ] && [ "$a" = "$b" ] || { step "STOP: $d reference differs: '$a' vs '$b'"; exit 1; }
        mv "$base.part" "$base"
    fi
    step "$d: $N"; ppl "$log" $M/$N.gguf --kl-divergence-base "$base" --kl-divergence
    echo "$d $N: $(grep -E 'Mean +KLD' "$log")"; rm -f "$base"
done
step "a30-a4 done"
