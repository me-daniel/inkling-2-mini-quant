#!/bin/sh
# Amendment 33 path check, item 2 (descriptive): set Mt (scripts/m-set.py mt) in idle GPU time after
# scripts/a33-donor-m.sh. The Q8_0 reference on Mt runs with the pending build's --parse-special (patch 0012,
# tests/test-ppl-parse-special.sh); the scores read the tokens from that reference, so they use the pinned build. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
while pgrep -f "scripts/a33-(gpuq|donor-m)\.sh" > /dev/null; do sleep 60; done
REF_BIN=vendor/llama.cpp-vg/build/bin REF_FLAGS=--parse-special sh scripts/gpuq.sh "Q8_0 Mt" "UD-IQ2_XXS Mt" \
    "ora-2.6bpw Mt" "c1-A Mt" "m0rk-A Mt" "a33-p-ud Mt"
