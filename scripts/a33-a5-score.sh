#!/bin/sh
# Amendment 34: the 8.9G card's document claim confirmed on A5 (built 1 Dec for v1.3, never used in the 9 GB work).
# Same settings as scripts/a31-a5-score.sh: per domain a fresh Q8_0 reference (deleted after the domain), then each file
# once. Files are checked by sha256 and exact bytes first. P = 3, -c 1024, 48 chunks. Resumes (a finished log is kept).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; K=$M/logits
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
check() { # file sha256 bytes
    [ "$(stat -L -f %z "$1")" = "$3" ] || { step "STOP: $1 size"; exit 1; }
    [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" ] || { step "STOP: $1 sha256"; exit 1; }
}
check $M/c1-F2.gguf 2dd6a73289cc2b26543600d35e9e262cab70185b09a9a5cd5b0f1a2af25a3cb9 8879042272
check $M/ora-2.6bpw.gguf c301933ae1023faae1831c0fac38b0605a442d23cf98435de5505ab1b1e8bd3b 8449059776
check $M/UD-IQ2_XXS.gguf 2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544 8486237632
check $M/ista-IQ2_S.gguf 3a94bfe6e8f2741a438c0356fdc6a96ced55d453c3215e7b10a7bedcc470bd26 8975863424
step "files checked"
FILES="c1-F2 ora-2.6bpw UD-IQ2_XXS ista-IQ2_S"
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
run() { _out=$1; _m=$2; shift 2; mem_wait; gpu_take
    $BIN/llama-perplexity -m "$_m" -f "$F" -c 1024 --chunks 48 -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" "$@" > "$_out" 2>&1 || { gpu_give; step "FAIL: $_out"; exit 1; }
    gpu_give; }
for d in python javascript english math german; do
    F=data/battery/A5-$d.txt; base=$K/a5-$d-P3.kld
    todo=; for n in $FILES; do done_log $L/ppl-a5-$d-$n-P3.log || todo="$todo $n"; done
    [ -z "$todo" ] && { rm -f "$base"; continue; }
    if [ ! -s "$base" ]; then
        step "$d: Q8_0 reference"
        run $L/ppl-a5-$d-ref34-P3.log $M/Inkling-2-Mini-Q8_0.gguf --kl-divergence-base "$base.part"
        mv "$base.part" "$base"
    fi
    for n in $todo; do
        o=$L/ppl-a5-$d-$n-P3.log
        step "$d: $n"; run "$o" $M/$n.gguf --kl-divergence-base "$base" --kl-divergence
        echo "$d $n: $(grep -E 'Mean +KLD' "$o")"
    done
    rm -f "$base"
done
step "a34 A5 done"
