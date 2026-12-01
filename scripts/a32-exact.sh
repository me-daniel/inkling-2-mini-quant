#!/bin/sh
# Amendment 32: A5 against the exact reference (models/ref-exact.gguf), descriptive. Per domain: ref-exact logits,
# then Q8_0, a30-r and UD against them, each once, on vendor/llama.cpp-nvfp4 (Metal NVFP4), P = 3, as A5.
# The ref-exact logits are deleted after the domain. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp-nvfp4/build/bin; M=models; L=logs; K=$M/logits
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
[ "$(stat -L -f %z $M/ref-exact.gguf)" = 22924076128 ] || { step "STOP: ref-exact size"; exit 1; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
run() { _out=$1; _m=$2; shift 2; mem_wait; gpu_take
    $BIN/llama-perplexity -m "$_m" -f "$F" -c 1024 --chunks 48 -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" "$@" > "$_out" 2>&1 || { gpu_give; step "FAIL: $_out"; exit 1; }
    gpu_give; }
for d in python javascript english math german; do
    F=data/battery/A5-$d.txt; base=$K/a5x-$d-P3.kld
    all=1; for n in Inkling-2-Mini-Q8_0 a30-r UD-IQ3_XXS; do done_log $L/ppl-a5x-$d-$n-P3.log || all=0; done
    [ $all = 1 ] && { rm -f "$base"; continue; }
    if [ ! -s "$base" ]; then
        step "$d: ref-exact logits"
        run $L/ppl-a5x-$d-ref-exact-P3.log $M/ref-exact.gguf --kl-divergence-base "$base.part"
        mv "$base.part" "$base"
    fi
    for n in Inkling-2-Mini-Q8_0 a30-r UD-IQ3_XXS; do
        o=$L/ppl-a5x-$d-$n-P3.log
        done_log "$o" && continue
        step "$d: $n"; run "$o" $M/$n.gguf --kl-divergence-base "$base" --kl-divergence
        echo "$d $n: $(grep -E 'Mean +KLD' "$o")"
    done
    rm -f "$base"
done
step "a5x done"
