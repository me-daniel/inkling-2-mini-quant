#!/bin/sh
# How far the 8-bit reference (Q8_0) sits from the full model: the BF16 file scored on DV against the stored Q8_0
# logits, P = 3, same settings as every DV score. llama-perplexity reports KL(Q8_0 || BF16) here, the reverse
# direction of the quant scores (KL(Q8_0 || quant)); for KL this small the two directions agree to first order.
# BF16 is 52 GB on a 48 GB Mac: CPU only (-ngl 0), memory-mapped, so its pages are file-backed and evictable.
# Owner's go for a short run above 32 GB, 1 Dec: 2 chunks (the first half of DV's first document) in each of four
# domains, about 25 min at the measured 171 s per chunk. CHUNKS and DOMAINS override.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
for d in ${DOMAINS:-english python german math}; do
    C=${CHUNKS:-2}; log=logs/ppl-dv-$d-bf16-c$C-P3.log
    [ -f "$log" ] && grep -q 'Mean *KLD' "$log" && continue
    cpu_take
    step "$d: BF16 against the Q8_0 logits"
    $BIN/llama-perplexity -m models/Inkling-2-Mini-BF16.gguf -f data/battery/DV-$d.txt -c 1024 --chunks $C -ngl 0 \
        --override-kv "inkling2_loop.loop.count=int:3" --kl-divergence-base models/logits/dv-$d-P3.kld --kl-divergence \
        > "$log" 2>&1 || { cpu_give; step "FAIL: $log"; exit 1; }
    cpu_give
    echo "$d BF16: $(grep -E 'Mean +KLD' "$log")"
done
step "q8-drift done"
