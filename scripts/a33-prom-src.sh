#!/bin/sh
# Amendment 33, rank 2 source (CHANGELOG 5 Dec): stock IQ2_XS codes for gate_up of layers 7 and 12 (ggml-org imatrix,
# UD's map otherwise), the --quant start for refine-codes.py (experts under --min-tokens keep these codes).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
[ -f models/tmp/q-prom.gguf ] && exit 0
set --; while IFS= read -r o; do [ -n "$o" ] && set -- "$@" --tensor-type "$o"; done < configs/prom-7-12.tensor-types
cpu_take
nice -n 10 vendor/llama.cpp/build/bin/llama-quantize --imatrix models/ggml-org/imatrix.gguf "$@" models/Inkling-2-Mini-BF16.gguf \
    models/tmp/q-prom.part.gguf Q8_0 > logs/quant-q-prom.log 2>&1
cpu_give; mv models/tmp/q-prom.part.gguf models/tmp/q-prom.gguf
