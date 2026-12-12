#!/bin/sh
# Amendment 38 fix candidate c2-att: c1-F2 with UD-IQ2_XXS's attention projections (same types, same bytes), then the
# selection guard against c1-F2 (Mt, M, DV x5 via the polite GPU queue) and B2 at "low" and "none" (each run starts
# after 5 idle GPU minutes; Nemotron has priority). Writes results/battery/b2-c2att.md.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; PY=".venv/bin/python -I"; RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh; N=c2-att
step() { echo "[$(date '+%H:%M:%S')] $*"; }
if [ ! -f $M/$N.gguf ]; then
    $RES 10 inkling-a38-$N $PY scripts/splice.py $M/c1-F2.gguf $M/tmp/$N.part.gguf \
        --take $M/UD-IQ2_XXS.gguf '^blk\.\d+\.attn_(q|k|v|output|gate|rel)\.weight$' --verify > logs/splice-$N.json
    mv $M/tmp/$N.part.gguf $M/$N.gguf
    shasum -a 256 $M/$N.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
step "$N: $(stat -f%z $M/$N.gguf) bytes"
sh scripts/gpuq.sh "$N Mt" "$N M" "$N DV-python" "$N DV-javascript" "$N DV-german" "$N DV-english" "$N DV-math"
. scripts/gpu-lock.sh
calm() { s=0; while [ $s -lt 300 ]; do if /usr/bin/lockf -t 0 "$GLOCK" true 2>/dev/null; then s=$((s + 30)); else s=0; fi; sleep 30; done; }
calm; BTASKS=B2 SPECS="$N:$M/$N.gguf" sh scripts/battery-B.sh
calm; BTASKS=B2 EFFORT=none SPECS="$N-none:$M/$N.gguf" sh scripts/battery-B.sh
$PY analysis/battery_B.py > /dev/null
$PY analysis/b2-fail.py UD-IQ2_XXS ora F2 $N UD-none ora-none F2-none $N-none > results/battery/b2-c2att.md
step "a38 fix done"
