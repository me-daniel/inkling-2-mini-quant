#!/bin/sh
# Amendment 40 (CHANGELOG 10 Dec): c3-dn (c1-F2 + UD attention + UD down where c1-F2's differs) as the 8.9G candidate.
# Guard: B2 at "none", then Mt, M, DV x5. Confirmation: B5 (158 held-out tool calls) on c3-dn, a35-full, UD, Ora; A5 on
# c3-dn and a35-full; Fc on a35-full, UD, Ora and c3-dn. Every GPU step waits for an Inkling slot (priority file).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
PY=".venv/bin/python -I"; step() { echo "[$(date '+%H:%M:%S')] $*"; }
BTASKS=B2 EFFORT=none SPECS="c3-dn-none:models/c3-dn.gguf" sh scripts/battery-B.sh
sh scripts/gpuq.sh "c3-dn Mt" "c3-dn M" "c3-dn DV-python" "c3-dn DV-javascript" "c3-dn DV-german" "c3-dn DV-english" "c3-dn DV-math"
$PY analysis/battery_B.py > /dev/null
$PY analysis/b2-fail.py UD-IQ2_XXS ora F2 c2-att a35-full c3-dn UD-none ora-none F2-none c2-att-none a35-full-none c3-dn-none > results/battery/b2-c3dn.md
step "guard done"
BTASKS=B5 SPECS="c3-dn:models/c3-dn.gguf a35-full:models/a35-full.gguf UD-IQ2_XXS:models/UD-IQ2_XXS.gguf ora:models/ora-2.6bpw.gguf" sh scripts/battery-B.sh
$PY analysis/battery_B.py > results/battery/B5.md
step "B5 done"
sh scripts/a40-a5.sh
for f in c3-dn a35-full; do $PY analysis/a34.py $f > results/a33/a5-$f.md; done
step "A5 done"
sh scripts/a36-fc-score.sh c3-dn a35-full UD-IQ2_XXS ora-2.6bpw
step "a40 done"
