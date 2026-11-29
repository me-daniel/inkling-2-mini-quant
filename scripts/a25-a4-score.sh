#!/bin/sh
# Amendment 25 part 4 (fourth note): score A4 once for the frozen candidate, v2c-A and UD, then analysis/a25_a4.py
# writes results/a25/a4.md. Waits for A4's data and amendment 25's freeze; checks the frozen file's sha256 first.
# Per domain: the Q8_0 reference (-c 1024, 4 chunks per document, P = 3), the three files, then the reference is
# deleted (about 10 GB each). Resumes: a complete log is never rescored. GPU through the shared lock.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; K=$M/logits; PY=".venv/bin/python -I"
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
until [ -f results/a25/A4-manifest.json ] && [ -f results/a25/a25.md ] && ! pgrep -f 'scripts/a25\.sh' > /dev/null && [ $L/a26.out -nt results/a25/a25.md ]; do sleep 60; done  # a26 started: the other project's window and the capture check have passed
fz=$(sed -n 's/^Frozen: \(a25-c[0-9]\).*/\1/p' results/a25/a25.md)
[ -n "$fz" ] || { step "STOP: nothing frozen, A4 has nothing to score"; exit 1; }
want=$(awk -v f="$fz" '$2 == f {print $1}' results/a25/sha256.txt | tail -1)
[ -n "$want" ] && [ "$(shasum -a 256 $M/$fz.gguf | cut -d' ' -f1)" = "$want" ] || { step "STOP: $fz does not match its recorded sha256"; exit 1; }
mkdir -p $K
ppl() { log=$1; m=$2; shift 2; mem_wait; gpu_take
    $BIN/llama-perplexity -m "$m" -f "$F" -c 1024 --chunks "$C" -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" "$@" > "$log" 2>&1 || { gpu_give; step "FAIL: $log"; exit 1; }
    gpu_give; }
DOMS=$($PY -c "import json; print(' '.join(json.load(open('results/a25/A4-manifest.json'))))")  # German joins later (fifth note)
for d in $DOMS; do
    F=data/battery/A4-$d.txt; base=$K/a4-$d-P3.kld
    C=$((4 * $($PY -c "import json; print(len(json.load(open('results/a25/A4-manifest.json'))['$d']))")))
    all=1; for n in $fz v2c-A UD-IQ3_XXS; do done_log $L/ppl-a4-$d-$n-P3.log || all=0; done
    [ $all = 1 ] && { rm -f "$base"; continue; }
    if [ ! -s "$base" ]; then step "$d: Q8_0 reference ($C chunks)"; ppl $L/ppl-a4-$d-ref-P3.log $M/Inkling-2-Mini-Q8_0.gguf --kl-divergence-base "$base.part"; mv "$base.part" "$base"; fi
    for n in $fz v2c-A UD-IQ3_XXS; do
        log=$L/ppl-a4-$d-$n-P3.log; done_log "$log" && continue
        ppl "$log" $M/$n.gguf --kl-divergence-base "$base" --kl-divergence
        step "$d $n: $(grep -E 'Mean +KLD' "$log")"
    done
    rm -f "$base"
done
$PY analysis/a25_a4.py $fz > results/a25/a4.md.part && mv results/a25/a4.md.part results/a25/a4.md
cat results/a25/a4.md
