#!/bin/sh
# Check of the pending patch 0010: rerun v2c-A on DV python with the patched llama-perplexity (vendor/llama.cpp-vg)
# and KLD_CHUNK_SUMS=1, compare with the scored log (analysis/kld-precision-check.py). About 12 GB, about 11 min.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
mkdir -p results/a27; NEW=logs/ppl-dv-python-v2c-A-P3-exact.log
mem_wait; gpu_take
KLD_CHUNK_SUMS=1 vendor/llama.cpp-vg/build/bin/llama-perplexity -m models/v2c-A.gguf -f data/battery/DV-python.txt -c 1024 \
    --chunks 48 -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" --kl-divergence-base models/logits/dv-python-P3.kld \
    --kl-divergence > $NEW 2>&1
gpu_give
.venv/bin/python -I analysis/kld-precision-check.py logs/ppl-dv-python-v2c-A-P3.log $NEW | tee results/a27/precision-check.txt
