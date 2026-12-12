#!/bin/sh
# Idle-time GPU queue: sh scripts/gpuq.sh "NAME SET" ...  scores models/NAME.gguf on data/SET.txt against
# models/logits/ref-SET-P3.kld at P = 3 (-c 2048 for T2, else 1024) into logs/ppl-final-NAME-SET-P3.log, then rewrites
# results/a33/a33.md. From scripts/a33-gpuq.sh (4 Dec, the owner: "let it run if it's not in the way of mcpm5").
# A job starts only after the shared GPU lock has been free for 5 minutes in a row and ~/GitHub/.gpu.priority is
# absent. While it runs, any other process waiting for the GPU lock, or the priority file, aborts it at once (the
# partial log is deleted and the job goes back into the queue), so no other project waits for us longer than one
# 30 s check. Resumes: complete logs are skipped.
# Job "Q8_0 SET" builds the reference logits models/logits/ref-SET-P3.kld instead, with ${REF_BIN:-$BIN} and
# ${REF_FLAGS} (set Mt: REF_BIN=vendor/llama.cpp-vg/build/bin REF_FLAGS=--parse-special for chat-template tokens;
# scoring needs neither, since KL runs read the tokens from the reference file).
# Set Mt, and any set with TOKDUMP=1, scores with vendor/llama.cpp-vg (patch 0013) and writes the per-token
# KL to logs/kld-tokens-NAME-SET.f32 (analysis/mt-tokens.py); TOKDUMP=1 logs to logs/ppl-tok-NAME-SET-P3.log so a
# finished run is redone with the dump.
# Set "DV-<domain>" scores on data/battery/DV-<domain>.txt with 48 chunks against models/logits/dv-<domain>-P3.kld
# into logs/ppl-dv-<domain>-NAME-P3.log, as scripts/dv-score.sh.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; PRIO=$HOME/GitHub/.gpu.priority
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
. scripts/kld-done.sh
SHARE=$HOME/GitHub/.gpu.share
mem_pct() { while :; do _f=$(memory_pressure 2>/dev/null | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p'); [ "${_f:-0}" -ge $1 ] && return 0; sleep 30; done; }
shared() { [ "$(cat "$SHARE" 2>/dev/null)" = inkling ] && [ "$(head -1 "$PRIO" 2>/dev/null)" = schleife ]; }  # only beside Schleife (10 Dec)  # compute manager lets us run beside another project, lock-free (10 Dec)
idle() { /usr/bin/lockf -t 0 "$GLOCK" true 2>/dev/null; }  # KL jobs gap-fill whenever the lock is free, whoever is head (10 Dec)
others_wait() { # 0 if a lockf on the GPU lock runs that is not ours (ours is our child); the queue file no longer aborts us (10 Dec)
    for q in $(pgrep -f "lockf -k.*\.gpu\.lock"); do [ "$(ps -o ppid= -p $q | tr -d ' ')" = $$ ] || return 0; done
    return 1
}
run() { # name set: 0 done, 1 yielded or lock lost (retry), 2 failed
    log=$L/ppl-final-$1-$2-P3.log; c=1024; [ $2 = T2 ] && c=2048; K=$M/logits/ref-$2-P3.kld; F=data/$2.txt; X=
    case $2 in DV-*) F=data/battery/$2.txt; K=$M/logits/dv-${2#DV-}-P3.kld; log=$L/ppl-dv-${2#DV-}-$1-P3.log; X="--chunks 48";; esac
    D=; B=$BIN; [ "${TOKDUMP:-0}" = 1 ] && log=$L/ppl-tok-$1-$2-P3.log
    # Mt always keeps the per-token dump (the chat reading is Mt on model-written tokens, CL ~21:50); the vg build
    # reproduced the pinned build's Mt means exactly on four files
    if [ "${TOKDUMP:-0}" = 1 ] || [ $2 = Mt ]; then D=$L/kld-tokens-$1-$2.f32; B=vendor/llama.cpp-vg/build/bin; fi
    if [ $1 = Q8_0 ]; then [ -s $K ] && return 0; log=$L/ppl-final-ref-$2-P3.log; else done_log "$log" $D && return 0; fi
    calm=0; until [ $calm -ge 10 ] || shared; do if idle; then calm=$((calm + 1)); else calm=0; fi; sleep 30; done
    mw=mem_wait; [ $1 = Q8_0 ] && mw="mem_pct 65"  # the 27.8 GB Q8_0 load waits for 65% free (compute manager, 10 Dec)
    sh_=0; if shared; then sh_=1; $mw; else $mw; gpu_try || return 1; fi
    if [ $1 = Q8_0 ]; then
        # set Mt's reference always tokenizes the chat-template tokens (Astra 5 Dec point 10)
        [ $2 = Mt ] && { REF_BIN=vendor/llama.cpp-vg/build/bin; REF_FLAGS=--parse-special; }
        ${REF_BIN:-$BIN}/llama-perplexity -m $M/Inkling-2-Mini-Q8_0.gguf -f $F -c $c $X -ngl 99 ${REF_FLAGS:-} \
            --override-kv "inkling2_loop.loop.count=int:3" --kl-divergence-base $K.part > "$log" 2>&1 &
    else
        ${D:+env KLD_TOKEN_DUMP=$D} $B/llama-perplexity -m $M/$1.gguf -f $F -c $c $X -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" \
            --kl-divergence-base $K --kl-divergence > "$log" 2>&1 &
    fi
    p=$!
    while kill -0 $p 2>/dev/null; do
        if { [ $sh_ = 1 ] && ! shared; } || { [ $sh_ = 0 ] && others_wait; }; then
            kill $p; wait $p 2>/dev/null; rm -f "$log" $K.part; [ $sh_ = 1 ] || gpu_give; sleep 45; step "$1 $2: yielded"; return 1; fi
        sleep 30
    done
    # Back off 45 s after a run, longer than one 30 s idle check, so another waiting queue counts its calm minutes
    # first: without it the queue that just finished always won the next slot (4 Dec, 11:15-13:10, two queues starved).
    wait $p; r=$?; [ $sh_ = 1 ] || gpu_give; sleep 45
    if [ $1 = Q8_0 ]; then [ $r = 0 ] && grep -q 'Final estimate' "$log" && [ -s $K.part ] && mv $K.part $K && step "reference $2 done" && return 0; step "reference $2: FAILED, see $log"; return 2; fi
    done_log "$log" $D && step "$1 $2: $(grep -E 'Mean +KLD' "$log")" || { step "$1 $2: FAILED, see $log"; return 2; }
}
for j in "$@"; do
    while :; do run $j; r=$?; [ $r = 1 ] || break; done
done
.venv/bin/python -I analysis/a33.py > results/a33/a33.md.part && mv results/a33/a33.md.part results/a33/a33.md
step "queue done"
