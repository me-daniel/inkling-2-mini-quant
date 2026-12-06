#!/bin/sh
# Amendment 33, tool-call check (CHANGELOG 6 Dec ~10:17): battery B2 (100 BFCL live_simple) on c1-b4 (no layer 21 cut)
# and c1-F1 (the cut alone plus layers 7/12), to see whether F2's B2 loss against Q8_0 comes from the size cut.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BTASKS=B2 SPECS="c1-b4:models/c1-b4.gguf c1-F1:models/c1-F1.gguf" sh scripts/battery-B.sh
echo "[$(date '+%H:%M:%S')] b2 diag done"
