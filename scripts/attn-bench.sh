#!/bin/sh
# Why BFCL decode is slow (CHANGELOG 17 Dec): Inkling's attention passes a relative-position bias (kq_b), so llama.cpp
# never takes the flash-attention path; with -fa on the V cache is stored untransposed and every layer pass copies it
# whole, and with -kvu every sequence attends over the whole shared pool. Four server configurations, same file.
#   sh scripts/attn-bench.sh MODEL NPP NTG NPL
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
M=$1 NPP=$2 NTG=$3 NPL=$4; C=$((NPL * (NPP + NTG)))
mem_wait; gpu_take; trap gpu_give EXIT
for cfg in "-fa on -ctk q8_0 -ctv q8_0 -kvu" "-fa on -ctk q8_0 -ctv q8_0" "-fa off -kvu" "-fa off"; do
    echo "== $cfg"
    vendor/llama.cpp/build/bin/llama-batched-bench -m $M -ngl 99 -c $C -b 2048 -ub 512 -npp $NPP -ntg $NTG -npl $NPL \
        $cfg 2>&1 | grep -E '^\|' | tail -1
done
