#!/bin/sh
# BFCL multi-turn on Ora's harness, on the Mac: a35-full against Ora 2.6, paired (CHANGELOG 18 Dec; compute manager,
# Mac GPU priority, no spend). Same harness and settings as scripts/pod/mt.sh (inspect_evals BFCL V3, 5 categories,
# effort "none", 4,096 tokens a turn, temperature 0, seed 0, 65,536 tokens per conversation), but per-slot KV instead
# of the shared pool: -kvu made prompts 2.3x and generation 1.7x slower at 8 x 8k (logs/attn-bench-8x8k.log).
#   caffeinate -s sh scripts/bfcl-local.sh > logs/bfcl-local.log 2>&1
# Cases: the first 24 of each category's seed-0 order, all 5 categories, 120 per file, 240 paired (rule set before any
# result, docs/ora-evidence.md; 40 a category projected over 24 h on the Mac). Rounds raise the cases per category to
# 2 (pilot), 10, 20, 24, both files each round, so a stop at any point leaves paired data. Resumable: finished cases
# are skipped (scripts/pod/todo_ids.py). Gates on the projected wall time for 240 cases: stop after the pilot if over
# 36 h, after round 10 if over 24 h (LOCAL-STOP).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
NP=${NP:-8}; KV=${KV:-q8_0}; PER=24; TOTAL=240; PORT=8094; IPY=.venv-inspect/bin; R=results/bfcl-inspect
Q=$HOME/GitHub/quants/quant-guide/tools/gpu-queue.sh
step() { echo "[$(date '+%d %b %H:%M:%S')] $*"; }
SP=
up() {  # MODEL: start the server, 0 when healthy
    [ -n "$SP" ] && { kill $SP; wait $SP 2>/dev/null || :; SP=; }
    vendor/llama.cpp/build/bin/llama-server -m $1 -ngl 99 -fa on -c $((NP * 65536)) -np $NP -ctk $KV -ctv $KV -n 4096 \
        --jinja --port $PORT --seed 0 --cache-ram 0 --override-kv "inkling2_loop.loop.count=int:3" \
        --chat-template-kwargs '{"reasoning_effort":"none"}' > logs/bfcl-local-server.log 2>&1 & SP=$!
    i=0; until curl -sf 127.0.0.1:$PORT/health > /dev/null; do
        kill -0 $SP 2>/dev/null || { SP=; return 1; }; i=$((i + 1)); [ $i -lt 300 ] || return 1; sleep 2; done
    step "server up: $1, $NP slots x 65,536, KV $KV; $(memory_pressure | tail -1)"; }
down() { [ -n "$SP" ] && { kill $SP; wait $SP 2>/dev/null || :; SP=; }; :; }
done_n() { # cases finished (scored, no error) for both files, first $PER a category
    n=0; for f in ora-2.6bpw a35-full; do
        t=$($IPY/python -I scripts/pod/todo_ids.py $f-mac 0 $PER | tr ',' '\n' | grep -c . || :); n=$((n + 5 * PER - t)); done; echo $n; }
mem_wait; gpu_take; trap 'down; gpu_give' EXIT
T=logs/bfcl-local.elapsed; [ -f $T ] || echo 0 > $T
for hi in 2 10 20 $PER; do
    for f in ora-2.6bpw a35-full; do
        ids=$($IPY/python -I scripts/pod/todo_ids.py $f-mac 0 $hi); [ -n "$ids" ] || continue
        until up models/$f.gguf; do
            [ $NP -gt 4 ] || { step "LOCAL-STOP: server does not start at $NP slots"; exit 3; }
            NP=$((NP - 2)); step "server failed, retrying at $NP slots"; done
        step "$f: cases to $hi a category ($(echo $ids | tr ',' '\n' | wc -l | tr -d ' ') to run)"
        t=$(date +%s)
        LLAMA_BASE_URL=http://127.0.0.1:$PORT/v1 LLAMA_API_KEY=local $IPY/inspect eval inspect_evals/bfcl \
            -T 'categories=[multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context,multi_turn_composite]' \
            --model openai-api/llama/inkling --sample-id "$ids" --sample-shuffle 0 --max-connections $NP --max-tokens 4096 \
            --temperature 0 --seed 0 --timeout 3600 --no-fail-on-error --log-dir $R/$f-mac --display plain \
            > logs/bfcl-local-inspect-$f-$hi.log 2>&1 || :
        echo $(( $(cat $T) + $(date +%s) - t )) > $T
        down
    done
    n=$(done_n); e=$(cat $T)
    p=$(awk -v e=$e -v n=$n -v t=$TOTAL 'BEGIN{printf "%.1f", n ? e / n * t / 3600 : 999}')
    step "round $hi done: $n of $TOTAL cases, $((e / 60)) min of inspect time, projection for $TOTAL: $p h"
    $IPY/python -I analysis/bfcl_inspect.py ora-2.6bpw-mac a35-full-mac > $R/report-mac.md 2>/dev/null || :
    if [ $hi = 2 ] && awk -v p=$p 'BEGIN{exit !(p > 36)}'; then step "LOCAL-STOP: projection $p h over 36 h"; exit 3; fi
    if [ $hi = 10 ] && awk -v p=$p 'BEGIN{exit !(p > 24)}'; then step "LOCAL-STOP: projection $p h over 24 h"; exit 3; fi
done
$Q done inkling || :
step "LOCAL-DONE"
