#!/bin/sh
# Amendment 39 (CHANGELOG 9 Dec): the announce-and-stop habit survives c2-att (B2 "low" 69, 7 stops, 4 shared with
# c1-F2), while a35-full (UD layout, our refined gate_up) has none. Two expert swaps on c2-att: V-gu takes a35-full's
# gate_up (all 24 layers; .scale folded, no .scale tensors), V-dn takes UD's down where c1-F2's differs (layers 0-4, 6,
# 7, 10, 12, 14-16, 20-23; with UD's .scale). Each: B2 at "low" and tools-B. GPU only in our slot (gpuq/battery-B).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; PY=".venv/bin/python -I"; RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
DL='(0|1|2|3|4|6|7|10|12|14|15|16|20|21|22|23)'
build() { n=$1; shift; [ -f $M/$n.gguf ] && return 0
    $RES 10 inkling-a39-$n $PY scripts/splice.py $M/c2-att.gguf $M/tmp/$n.part.gguf "$@" --verify > logs/splice-$n.json
    mv $M/tmp/$n.part.gguf $M/$n.gguf; shasum -a 256 $M/$n.gguf | sed "s|$M/||" >> results/a33/sha256.txt
    step "$n: $(stat -f%z $M/$n.gguf) bytes"; }
build c3-gu --take $M/a35-full.gguf '^blk\.\d+\.ffn_gate_up_exps\.weight$'
build c3-dn --take $M/UD-IQ2_XXS.gguf "^blk\.$DL\.ffn_down_exps\.weight\$" --add $M/UD-IQ2_XXS.gguf "^blk\.$DL\.ffn_down_exps\.scale\$"
for n in c3-gu c3-dn; do
    BTASKS=B2 SPECS="$n:$M/$n.gguf" sh scripts/battery-B.sh
    TOKDUMP=1 sh scripts/gpuq.sh "$n tools-B"
done
$PY analysis/battery_B.py > /dev/null
$PY analysis/b2-fail.py UD-IQ2_XXS F2 c2-att a35-full c3-gu c3-dn > results/battery/b2-a39.md
step "a39 done"
