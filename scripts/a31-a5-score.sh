#!/bin/sh
# Amendment 31 (note 3): the confirmatory score on A5. Per domain: Q8_0 reference logits, then a30-r and UD against
# them, each once; the reference logits are deleted after the domain. Files are checked by sha256 and exact bytes
# first. P = 3, -c 1024, 48 chunks, as on DV and A4. Resumes (a finished log is kept, never rerun).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; K=$M/logits
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
check() { # file sha256 bytes
    [ "$(stat -L -f %z "$1")" = "$3" ] || { step "STOP: $1 size"; exit 1; }
    [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" ] || { step "STOP: $1 sha256"; exit 1; }
}
check $M/a30-r.gguf e4cd4125f91afbbfdbb8bde92cb70bde89258ebb32bceaa3e84548c8dba9f1c1 11658506368
check $M/UD-IQ3_XXS.gguf fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 11663310784
step "files checked"
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
run() { _out=$1; _m=$2; shift 2; mem_wait; gpu_take
    $BIN/llama-perplexity -m "$_m" -f "$F" -c 1024 --chunks 48 -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" "$@" > "$_out" 2>&1 || { gpu_give; step "FAIL: $_out"; exit 1; }
    gpu_give; }
for d in python javascript english math german; do
    F=data/battery/A5-$d.txt; base=$K/a5-$d-P3.kld
    if done_log $L/ppl-a5-$d-a30-r-P3.log && done_log $L/ppl-a5-$d-UD-IQ3_XXS-P3.log; then rm -f "$base"; continue; fi
    if [ ! -s "$base" ]; then
        step "$d: Q8_0 reference"
        run $L/ppl-a5-$d-ref-P3.log $M/Inkling-2-Mini-Q8_0.gguf --kl-divergence-base "$base.part"
        mv "$base.part" "$base"
    fi
    for n in a30-r UD-IQ3_XXS; do
        o=$L/ppl-a5-$d-$n-P3.log
        done_log "$o" && continue
        step "$d: $n"; run "$o" $M/$n.gguf --kl-divergence-base "$base" --kl-divergence
        echo "$d $n: $(grep -E 'Mean +KLD' "$o")"
    done
    rm -f "$base"
done
step "a5 done"
