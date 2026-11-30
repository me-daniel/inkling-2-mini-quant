#!/bin/sh
# Addendum H amendment 29: held-out Grams for the CPU refiner pilot. After a26 and the precision check have ended,
# captures gate_up Grams of layers 6, 7, 8 and 12 on the first 400 chunks of calib-mixc (v2c's text, so the second source next
# to a26's calib-gen Grams), with the same capture as a26 (scripts/gram-gu.sh). About 1.5 GPU h, 10 GB; note 1 widened it from 6 and 7 after a26 failed. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
CH=${CHAIN_OUT:?}  # the chain's output file, which logs "precision check exit"
until ! pgrep -f 'scripts/a26\.sh' > /dev/null && grep -q 'precision check exit' "$CH"; do sleep 60; done
LAYERS="6 7 8 12" CALIB=calib-mixc.txt CHUNKS=400 GSUF=-mixc sh scripts/gram-gu.sh > logs/gram-gu-6-7-8-12-mixc.out 2>&1
echo "[$(date '+%H:%M:%S')] a29 capture done"
