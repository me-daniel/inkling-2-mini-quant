#!/bin/sh
# Amendment 35 tool guard, B2 part (CHANGELOG 8 Dec 04:46 and 15:55): battery B2 (100 BFCL live_simple) on a35-full at
# reasoning_effort "low" and "none", beside UD-IQ2_XXS and Ora from amendment 37. Pauses the Q8_0 generation while it
# runs (models/grams/WANT-gpu). Writes results/battery/b2-a35full.md.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
W=models/grams/WANT-gpu; touch $W; trap 'rm -f $W' EXIT
BTASKS=B2 SPECS="a35-full:models/a35-full.gguf" sh scripts/battery-B.sh
BTASKS=B2 EFFORT=none SPECS="a35-full-none:models/a35-full.gguf" sh scripts/battery-B.sh
.venv/bin/python -I analysis/battery_B.py > /dev/null
.venv/bin/python -I analysis/b2-fail.py UD-IQ2_XXS ora F2 a35-full UD-none ora-none F2-none a35-full-none > results/battery/b2-a35full.md
echo "[$(date '+%H:%M:%S')] a35 tools done"
