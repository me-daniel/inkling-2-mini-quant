#!/bin/sh
# Amendment 33, descriptive GPU scores, run only in the GPU's idle time (4 Dec, the owner: "let it run if it's not in the
# way of mcpm5"; Qwen4 freed the Mac at ~06:05 UTC). Jobs: set M for a33-p-ud, a30-r and UD-IQ3_XXS; T2 for Ora,
# UD-IQ2_XXS and m0rk-A. A job starts only after the shared GPU lock has been free for 5 minutes in a row and
# ~/GitHub/.gpu.priority is absent. While it runs, any other process waiting for the GPU lock, or the priority file,
# aborts it at once (the partial log is deleted and the job goes back into the queue), so no other project waits
# for us longer than one 30 s check. Jobs take 2-10 minutes each. Resumes.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; PRIO=$HOME/GitHub/.gpu.priority
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
idle() { [ ! -e "$PRIO" ] && /usr/bin/lockf -t 0 "$GLOCK" true 2>/dev/null; }
others_wait() { # 0 if the priority file exists or a lockf on the GPU lock runs that is not ours (ours is our child)
    [ -e "$PRIO" ] && return 0
    for q in $(pgrep -f "lockf -k.*\.gpu\.lock"); do [ "$(ps -o ppid= -p $q | tr -d ' ')" = $$ ] || return 0; done
    return 1
}
run() { # name set: 0 when its log is complete
    log=$L/ppl-final-$1-$2-P3.log; c=1024; [ $2 = T2 ] && c=2048
    done_log "$log" && return 0
    calm=0; until [ $calm -ge 10 ]; do if idle; then calm=$((calm + 1)); else calm=0; fi; sleep 30; done
    mem_wait; gpu_try || return 1
    $BIN/llama-perplexity -m $M/$1.gguf -f data/$2.txt -c $c -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" \
        --kl-divergence-base $M/logits/ref-$2-P3.kld --kl-divergence > "$log" 2>&1 &
    p=$!
    while kill -0 $p 2>/dev/null; do
        if others_wait; then kill $p; wait $p 2>/dev/null; rm -f "$log"; gpu_give; step "$1 $2: yielded"; return 1; fi
        sleep 30
    done
    wait $p; gpu_give
    done_log "$log" && step "$1 $2: $(grep -E 'Mean +KLD' "$log")" || { step "$1 $2: FAILED, see $log"; return 2; }
}
for j in "a33-p-ud M" "a30-r M" "UD-IQ3_XXS M" "ora-2.6bpw T2" "UD-IQ2_XXS T2" "m0rk-A T2"; do
    while :; do run $j; r=$?; [ $r = 1 ] || break; done
done
.venv/bin/python -I analysis/a33.py > results/a33/a33.md.part && mv results/a33/a33.md.part results/a33/a33.md
step "queue done"
