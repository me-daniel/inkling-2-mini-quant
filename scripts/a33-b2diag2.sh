#!/bin/sh
# Amendment 33, tool-call check 2 (CHANGELOG 6 Dec 14:42): B2 on c1-A, c1-b4's types before amendment 33's refinement.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BTASKS=B2 SPECS="c1-A:models/c1-A.gguf" sh scripts/battery-B.sh
echo "[$(date '+%H:%M:%S')] b2 diag2 done"
