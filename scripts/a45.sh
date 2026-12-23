#!/bin/sh
# Amendment 45 (CHANGELOG 21 Dec 21:11): KL on multi-turn tool conversations written by Q8_0.
#   caffeinate -s sh scripts/a45.sh > logs/a45.log 2>&1
# 1. Q8_0 plays BFCL multi-turn cases 25-40 of each category (seed-0 order) on the 19 Dec harness and settings
#    (scripts/bfcl-local.sh), 4 slots, raw API calls logged. Rounds add 2 cases a category; no new round starts once
#    inspect time passes 6 h. Finished rounds go to logs/a45.rounds.
# 2. Render each finished case of the finished rounds with the chat template (analysis/a45.py render).
# 3. Per case: Q8_0 reference logits (through disk-reserve), then a35-full, ora-2.6bpw and c3-dn with the per-token
#    dump, keep the token ids, delete the reference. Then results/a45/a45.md.
# Resumable at every step: finished cases, renders and scores are skipped.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
. scripts/kld-done.sh
NP=4; KV=q8_0; LO=24; HI=40; CAP=21600; PORT=8095; IPY=.venv-inspect/bin; R=results/bfcl-inspect/q8_0-a45
VG=vendor/llama.cpp-vg/build/bin; Q8=models/Inkling-2-Mini-Q8_0.gguf; D=data/a45; LG=logs/a45
RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh; LOOP="--override-kv inkling2_loop.loop.count=int:3"
FILES="a35-full ora-2.6bpw c3-dn"
step() { echo "[$(date '+%d %b %H:%M:%S')] $*"; }
mkdir -p $D $LG results/a45
SP=
up() {  # NGL: Q8_0 server (99: generation; 0: template rendering only)
    down
    vendor/llama.cpp/build/bin/llama-server -m $Q8 -ngl $1 -fa on -c $((NP * 65536)) -np $NP -ctk $KV -ctv $KV -n 4096 \
        --jinja --port $PORT --seed 0 --cache-ram 0 $LOOP \
        --chat-template-kwargs '{"reasoning_effort":"none"}' > $LG/server.log 2>&1 & SP=$!
    i=0; until curl -sf 127.0.0.1:$PORT/health > /dev/null; do
        kill -0 $SP 2>/dev/null || { SP=; return 1; }; i=$((i + 1)); [ $i -lt 300 ] || return 1; sleep 2; done
    step "server up (ngl $1); $(memory_pressure | tail -1)"; }
down() { [ -n "$SP" ] && { kill $SP; wait $SP 2>/dev/null || :; SP=; }; :; }
trap 'down; gpu_give' EXIT
mem_wait; gpu_take
T=$LG/elapsed; [ -f $T ] || echo 0 > $T; touch $LG/rounds

# 1. conversations
for hi in 26 28 30 32 34 36 38 40; do
    grep -qx $hi $LG/rounds && continue
    [ $(cat $T) -lt $CAP ] || { step "inspect time $(($(cat $T) / 60)) min is past the cap: no new round"; break; }
    ids=$($IPY/python -I scripts/pod/todo_ids.py q8_0-a45 $LO $hi)
    if [ -n "$ids" ]; then
        [ -n "$SP" ] || up 99
        step "round $hi: $(echo $ids | tr ',' '\n' | wc -l | tr -d ' ') cases"
        t=$(date +%s)
        LLAMA_BASE_URL=http://127.0.0.1:$PORT/v1 LLAMA_API_KEY=local $IPY/inspect eval inspect_evals/bfcl \
            -T 'categories=[multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context,multi_turn_composite]' \
            --model openai-api/llama/inkling --sample-id "$ids" --sample-shuffle 0 --max-connections $NP --max-tokens 4096 \
            --temperature 0 --seed 0 --timeout 3600 --no-fail-on-error --log-model-api --log-dir $R --display plain \
            > $LG/inspect-$hi.log 2>&1 && rc=0 || rc=$?
        echo $(( $(cat $T) + $(date +%s) - t )) > $T
        [ $rc -lt 128 ] || { step "STOP: inspect killed (signal $((rc - 128))), round $hi not recorded"; exit 1; }
    fi
    left=$($IPY/python -I scripts/pod/todo_ids.py q8_0-a45 $LO $hi | tr ',' '\n' | grep -c . || :)
    echo $hi >> $LG/rounds
    step "round $hi done: $(($(cat $T) / 60)) min of inspect time, $left cases unfinished (retried next round)"
done
down

# 2. texts
[ -s $D/manifest.json ] || { up 0; $IPY/python -I analysis/a45.py render http://127.0.0.1:$PORT; down; }
step "texts: $($IPY/python -I -c "import json; m=json.load(open('$D/manifest.json')); print(len(m['cases']), 'cases,', len(m['skipped']), 'over the length cap')")"

# 3. scores
for id in $($IPY/python -I -c "import json; print(' '.join(c['id'] for c in json.load(open('$D/manifest.json'))['cases']))"); do
    n=$($IPY/python -I -c "import json; print({c['id']: c['n_ctx'] for c in json.load(open('$D/manifest.json'))['cases']}['$id'])")
    K=models/logits/a45-$id.kld; ok=1
    for f in $FILES; do done_log $LG/ppl-$f-$id.log $LG/kld-$f-$id.f32 || ok=0; done
    [ $ok = 1 ] && [ -s $LG/tok-$id.bin ] && { rm -f $K; continue; }
    if [ ! -s $K ]; then
        gb=$(( n * 2 / 5000 + 2 ))  # 2 chunks x n/2 positions x 200,060 x 2 B, about 0.4 MB a token
        until $RES $gb inkling-a45-$id $VG/llama-perplexity -m $Q8 -f $D/$id.txt -c $n -ngl 99 --parse-special $LOOP \
                --kl-divergence-base $K.part > $LG/ref-$id.log 2>&1; do
            [ $? -eq 75 ] || { step "FAIL: $id reference, see $LG/ref-$id.log"; exit 1; }; sleep 300; done
        grep -q 'Final estimate' $LG/ref-$id.log && [ -s $K.part ] && mv $K.part $K || { step "FAIL: $id reference"; exit 1; }
    fi
    head -c $((20 + 8 * n)) $K > $LG/tok-$id.bin  # header + token ids of both chunks (as analysis/fc.py keep)
    for f in $FILES; do
        done_log $LG/ppl-$f-$id.log $LG/kld-$f-$id.f32 && continue
        KLD_TOKEN_DUMP=$LG/kld-$f-$id.f32 $VG/llama-perplexity -m models/$f.gguf -c $n -ngl 99 $LOOP \
            --kl-divergence-base $K --kl-divergence > $LG/ppl-$f-$id.log 2>&1 || :
        done_log $LG/ppl-$f-$id.log $LG/kld-$f-$id.f32 || { step "FAIL: $f $id, see $LG/ppl-$f-$id.log"; exit 1; }
    done
    rm -f $K
    step "$id (n_ctx $n): scored, reference deleted"
done
gpu_give
.venv/bin/python -I analysis/a45.py report > results/a45/a45.md.part && mv results/a45/a45.md.part results/a45/a45.md
step "A45-DONE"
