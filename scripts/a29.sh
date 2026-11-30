#!/bin/sh
# Addendum H amendment 29: run the CPU refiner pilot once the held-out Grams exist (scripts/a29-capture.sh), under the
# CPU lock, then analysis/a29.py -> results/a29/a29.md. Resumes (the pilot skips finished jobs).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
# after amendment 28 note 2 has refined (it gets the CPU first)
until [ -f models/grams/gu-6-7-8-12-mixc/done ] && [ -f models/refined/a28-Lm-6-7-8-12-mixc.gguf.ok ]; do sleep 60; done
mkdir -p results/a29
mem_wait; cpu_take
.venv/bin/python -I scripts/a29-pilot.py results/a29/pilot.jsonl --workers 4 > logs/a29-pilot.log 2>&1 || { cpu_give; echo "FAIL: logs/a29-pilot.log"; exit 1; }
cpu_give
.venv/bin/python -I analysis/a29.py results/a29/pilot.jsonl > results/a29/a29.md
cat results/a29/a29.md
