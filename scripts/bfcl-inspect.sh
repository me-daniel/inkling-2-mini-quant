#!/bin/sh
# BFCL multi-turn on Ora's harness (CHANGELOG 15 Dec, amendment 43): the inspect_evals port of BFCL (V3, 5 categories),
# the harness behind the BFCL multi-turn line of Ora's Inkling card. Ora ran it on vLLM with each GGUF dequantized to
# BF16; we run llama-server (patched llama.cpp, P = 3) with the GGUF itself, so our numbers are llama.cpp numbers.
#   sh scripts/bfcl-inspect.sh NAME MODEL.gguf N
# N cases per category: the first N of each category's seed-0 order in configs/bfcl-inspect-mt-order.json (prefixes
# nest, so a larger N extends a smaller run). Settings as Ora's card: reasoning effort "none", 4,096 max tokens per
# turn; temperature 0 and seed 0 (Ora names no BFCL sampling; greedy keeps files paired). Context per conversation:
# NP slots of CTX/NP tokens (default 2 x 32,768; Ora: 65,536). A failed or errored sample counts as wrong.
# Logs in results/bfcl-inspect/NAME/ (inspect .eval logs), server log in logs/. Runs under the GPU lock.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
NAME=$1 MODEL=$2 N=$3; NP=${NP:-2} CTX=${CTX:-65536}; R=$ROOT/results/bfcl-inspect/$NAME; PORT=8094
mkdir -p $R
IDS=$(.venv-inspect/bin/python -I -c "import json,sys; d=json.load(open('configs/bfcl-inspect-mt-order.json')); print(','.join(i for c in sorted(d) for i in d[c][:int(sys.argv[1])]))" $N)
p=$(pgrep -f llama-perplexity | head -1 || true); [ -n "$p" ] && while kill -0 $p 2>/dev/null; do sleep 15; done
mem_wait; gpu_take
echo "[$(date '+%H:%M:%S')] bfcl-inspect $NAME ($N per category, $NP x $((CTX / NP)) ctx)"
# --cache-ram: the RAM prompt cache (default 8 GiB) held 3-5.5 GB entries in the smoke and pushed the Mac into swap
# (compute manager, 15 Dec); a slot keeps its own conversation's prefix anyway, so it is off by default.
vendor/llama.cpp/build/bin/llama-server -m $MODEL -ngl 99 -c $CTX -np $NP -n 4096 --jinja --port $PORT --seed 0 --cache-ram ${CRAM:-0} \
    --override-kv "inkling2_loop.loop.count=int:3" --chat-template-kwargs '{"reasoning_effort":"none"}' \
    > logs/bfcl-inspect-$NAME-server.log 2>&1 &
s=$!
trap 'kill $s 2>/dev/null; gpu_give' EXIT
until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do kill -0 $s || { echo "server died"; exit 1; }; sleep 5; done
LLAMA_BASE_URL=http://127.0.0.1:$PORT/v1 LLAMA_API_KEY=local .venv-inspect/bin/inspect eval inspect_evals/bfcl \
    -T 'categories=[multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context,multi_turn_composite]' \
    --model openai-api/llama/inkling --sample-id "$IDS" --max-connections $NP --max-tokens 4096 --temperature 0 --seed 0 \
    --timeout 3600 --no-fail-on-error --log-dir $R --display plain > logs/bfcl-inspect-$NAME.log 2>&1 || :
kill $s; wait $s 2>/dev/null || true; gpu_give; trap - EXIT
echo "[$(date '+%H:%M:%S')] bfcl-inspect $NAME done"; grep -E '_acc|accuracy|error' logs/bfcl-inspect-$NAME.log | tail -12
