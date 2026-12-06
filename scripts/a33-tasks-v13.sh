#!/bin/sh
# v1.3 task check, after the 9 GB tier's (CHANGELOG 6 Dec ~10:14: the owner wants it for v1.3, "just maybe not now").
# Waits for logs/a33-tasks.out to say "task check done", then battery B on a30-r and UD-IQ3_XXS.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
until grep -q 'task check done' logs/a33-tasks.out 2>/dev/null; do pgrep -f a33-tasks.sh >/dev/null || { echo "9 GB task check stopped without finishing"; exit 1; }; sleep 120; done
SPECS="a30-r:models/a30-r.gguf UD-IQ3_XXS:models/UD-IQ3_XXS.gguf" sh scripts/battery-B.sh
echo "[$(date '+%H:%M:%S')] v1.3 task check done"
