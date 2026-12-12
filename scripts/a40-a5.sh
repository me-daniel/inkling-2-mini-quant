#!/bin/sh
# 10 Dec (from scripts/a33-a5-score.sh): A5 for the 9 GB candidates c3-dn and a35-full; rivals' logs exist.
# Amendment 34: the 8.9G card's document claim confirmed on A5 (built 1 Dec for v1.3, never used in the 9 GB work).
# Same settings as scripts/a31-a5-score.sh: per domain a fresh Q8_0 reference (deleted after the domain), then each file
# once. Files are checked by sha256 and exact bytes first. P = 3, -c 1024, 48 chunks. Resumes (a finished log is kept).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; K=$M/logits
RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
check() { # file sha256 bytes
    [ "$(stat -L -f %z "$1")" = "$3" ] || { step "STOP: $1 size"; exit 1; }
    [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" ] || { step "STOP: $1 sha256"; exit 1; }
}
check $M/c3-dn.gguf f289e663ea65ce22a0c1987a7829028d8a9aba8f20c167e6b5ea656a69351e9a 8879049088
check $M/a35-full.gguf 4d428519af1b81f853f1d355d5c9eb2a0cadc675ff0e9fd6de89f9ae4e3df7d1 8429614528
step "files checked"
FILES="c3-dn a35-full"
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
P=$HOME/GitHub/.gpu.priority
mem_pct() { while :; do _f=$(memory_pressure 2>/dev/null | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p'); [ "${_f:-0}" -ge $1 ] && return 0; sleep 30; done; }
SH=$HOME/GitHub/.gpu.share  # "inkling": run beside the GPU owner without the lock (compute manager, 10 Dec)
run() { _out=$1; _m=$2; shift 2; _s=0
    until { [ "$(cat "$SH" 2>/dev/null)" = inkling ] && [ "$(head -1 "$P")" = schleife ]; } || [ ! -s "$P" ] || [ "$(head -1 "$P")" = inkling ]; do sleep 60; done
    _mw=mem_wait; [ -n "${RESV:-}" ] && _mw="mem_pct 65"  # Q8_0 reference load: 65% free (compute manager, 10 Dec)
    if [ "$(cat "$SH" 2>/dev/null)" = inkling ] && [ "$(head -1 "$P" 2>/dev/null)" = schleife ]; then _s=1; $_mw; else $_mw; gpu_take; fi
    ${RESV:+$RES $RESV inkling-a40-a5} $BIN/llama-perplexity -m "$_m" -f "$F" -c 1024 --chunks 48 -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" "$@" > "$_out" 2>&1 || { [ $_s = 1 ] || gpu_give; step "FAIL: $_out"; exit 1; }
    [ $_s = 1 ] || gpu_give; }
for d in python javascript english math german; do
    F=data/battery/A5-$d.txt; base=$K/a5-$d-P3.kld
    todo=; for n in $FILES; do done_log $L/ppl-a5-$d-$n-P3.log || todo="$todo $n"; done
    [ -z "$todo" ] && { rm -f "$base"; continue; }
    if [ ! -s "$base" ]; then
        step "$d: Q8_0 reference"
        while [ "$($RES status | sed -n 's/^free \([0-9]*\) GB.*/\1/p')" -lt 66 ]; do sleep 300; done  # 9.8 GB reference, 50 GB floor, others' reservations
        RESV=11 run $L/ppl-a5-$d-ref34-P3.log $M/Inkling-2-Mini-Q8_0.gguf --kl-divergence-base "$base.part"
        unset RESV  # sh (bash, POSIX mode) keeps an assignment made before a function call
        mv "$base.part" "$base"
    fi
    for n in $todo; do
        o=$L/ppl-a5-$d-$n-P3.log
        step "$d: $n"; run "$o" $M/$n.gguf --kl-divergence-base "$base" --kl-divergence
        echo "$d $n: $(grep -E 'Mean +KLD' "$o")"
    done
    rm -f "$base"
done
step "a40 A5 done"
