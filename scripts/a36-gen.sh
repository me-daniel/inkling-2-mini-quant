#!/bin/sh
# Amendment 36: generate and render the fresh chat set Fc and the tool traces (scripts/fresh-sets.py), then build the
# Q8_0 reference logits of tools-B (the selection set; kept, like ref-Mt). Starts after the A5 run (amendment 34) and
# after amendment 35's Gram captures, so the Route A pilot's refinement is not delayed. Holds the GPU lock for the
# whole generation (one llama-server, about 3 h). Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
PY=".venv/bin/python -I"; L=logs
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
while alive $L/a34-a5.pid; do sleep 120; done
# 8 Dec 03:20: paused after the tool traces; resumes after amendment 35's scores (the Route A decision first)
while alive $L/a35-udr.pid && ! grep -q "a35 done" $L/a35-udr.log 2>/dev/null; do sleep 120; done
if [ ! -f data/tools-B.txt ]; then
    # 8 Dec: pauses while models/grams/WANT-gpu exists (scripts/a35-full.sh's Gram captures); gen resumes from its file
    W=models/grams/WANT-gpu
    while :; do
        while [ -e $W ]; do sleep 30; done
        step "generate"; mem_wait; gpu_take
        nice -n 5 $PY scripts/fresh-sets.py gen >> $L/fresh-sets-gen.log 2>&1 & g=$!
        while kill -0 $g 2>/dev/null && [ ! -e $W ]; do sleep 15; done
        if kill -0 $g 2>/dev/null; then
            pkill -P $g || :; kill $g; wait $g 2>/dev/null || :; gpu_give; step "generate: paused for Grams"; continue
        fi
        if wait $g; then gpu_give; break; fi
        gpu_give; step "FAIL gen"; exit 1
    done
    step "render"; $PY scripts/fresh-sets.py render > $L/fresh-sets-render.log 2>&1
fi
step "Q8_0 tools-B reference"
REF_BIN=vendor/llama.cpp-vg/build/bin REF_FLAGS=--parse-special \
    $HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh 12 inkling-a36-ref-toolsB sh scripts/gpuq.sh "Q8_0 tools-B"
step "a36 done"
