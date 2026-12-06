#!/bin/sh
# Task check, BFCL multi-turn subset (CHANGELOG 5 Dec, "Task check for the release files"; the owner: add it).
#   sh scripts/bfcl-mt.sh NAME MODEL.gguf [N]
# 100 multi_turn_base cases (configs/bfcl-mt-ids.json, seed 0 of BFCL v4's 200; N limits it for a smoke test) through
# vendor/bfcl (BFCL at silent-zero df800f5: upstream 6ea5797 plus opt-in tolerant parsing, default official) with the
# OpenAI chat-completions handler against llama-server --jinja (native tool calls). Ora's card settings: reasoning
# effort "none", 4,096 tokens per turn; temperature 0, seed 0, 4 slots of 16,384 tokens (-c 65536, BFCL 4 threads), P = 3. Results and scores in
# results/bfcl-mt/NAME/ (BFCL_PROJECT_ROOT). The server runs under the GPU lock and waits for a running scoring job.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
NAME=$1 MODEL=$2 N=${3:-100}; R=$ROOT/results/bfcl-mt/$NAME; PORT=8093
mkdir -p $R
.venv-bfcl/bin/python -I -c "import json,sys; d=json.load(open('configs/bfcl-mt-ids.json')); d['multi_turn_base']=d['multi_turn_base'][:int(sys.argv[1])]; json.dump(d, open(sys.argv[2], 'w'))" $N $R/test_case_ids_to_generate.json
p=$(pgrep -f llama-perplexity | head -1 || true); [ -n "$p" ] && while kill -0 $p 2>/dev/null; do sleep 15; done
mem_wait; gpu_take
echo "[$(date '+%H:%M:%S')] bfcl-mt $NAME ($N cases)"
vendor/llama.cpp/build/bin/llama-server -m $MODEL -ngl 99 -c 65536 -np 4 -n 4096 --jinja --port $PORT --seed 0 \
    --override-kv "inkling2_loop.loop.count=int:3" --chat-template-kwargs '{"reasoning_effort":"none"}' \
    > logs/bfcl-mt-$NAME-server.log 2>&1 &
s=$!
trap 'kill $s 2>/dev/null; gpu_give' EXIT
until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do kill -0 $s || { echo "server died"; exit 1; }; sleep 5; done
OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1 OPENAI_API_KEY=local BFCL_PROJECT_ROOT=$R \
    .venv-bfcl/bin/bfcl generate --model inkling-local-FC --run-ids --temperature 0 --num-threads 4 \
    > logs/bfcl-mt-$NAME-gen.log 2>&1
kill $s; wait $s 2>/dev/null || true; gpu_give; trap - EXIT
OPENAI_API_KEY=local BFCL_PROJECT_ROOT=$R .venv-bfcl/bin/bfcl evaluate --model inkling-local-FC --test-category multi_turn_base --partial-eval \
    > logs/bfcl-mt-$NAME-eval.log 2>&1
echo "[$(date '+%H:%M:%S')] bfcl-mt $NAME done"; grep -iE 'accuracy|overall' logs/bfcl-mt-$NAME-eval.log | head -5
