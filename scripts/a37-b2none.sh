#!/bin/sh
# Amendment 37: battery B2 (100 BFCL live_simple) at reasoning_effort "none", Ora's recommended setting for tool use,
# on c1-F2, Ora 2.6bpw and UD-IQ2_XXS. Starts after amendment 35's scores. Writes results/battery/b2-none.md.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
until grep -q -E "a35 done|FAIL" logs/a35-udr.log; do sleep 120; done
BTASKS=B2 EFFORT=none SPECS="F2-none:models/c1-F2.gguf ora-none:models/ora-2.6bpw.gguf UD-none:models/UD-IQ2_XXS.gguf" \
    sh scripts/battery-B.sh
.venv/bin/python -I analysis/battery_B.py > /dev/null
.venv/bin/python -I analysis/b2-fail.py F2 ora UD-IQ2_XXS F2-none ora-none UD-none > results/battery/b2-none.md
echo "[$(date '+%H:%M:%S')] a37 done"
