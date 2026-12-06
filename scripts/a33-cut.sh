#!/bin/sh
# Amendment 33, size cut (CHANGELOG 5 Dec ~22:5x; the owner: under 8.9 GB, 8.94 GB hard cap). Diagnostics on c1-b3:
# layer 20 and/or 23 gate_up IQ3_XXS -> IQ2_S (m0rk-A's tensors), and the swap with the layer 7/12 promotion.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
M=models
sp() { # out regex-for-m0rk-A extra-args...
    o=$1; rx=$2; shift 2
    [ -f $M/$o.gguf ] && return 0
    cpu_take
    .venv/bin/python -I scripts/splice.py $M/c1-b3.gguf $M/tmp/$o.part.gguf --take $M/m0rk-A.gguf "$rx" "$@" --verify > logs/splice-$o.json
    cpu_give; mv $M/tmp/$o.part.gguf $M/$o.gguf
    echo "$o $(stat -f%z $M/$o.gguf) B"
}
sp c1-b3-d20 '^blk\.20\.ffn_gate_up_exps\.weight$'
sp c1-b3-d23 '^blk\.23\.ffn_gate_up_exps\.weight$'
sp c1-b3-swap '^blk\.(20|23)\.ffn_gate_up_exps\.weight$' --take $M/refined/a33-prom-7-12.gguf '^blk\.(7|12)\.ffn_gate_up_exps\.weight$'
F=logs/gpu-jobs.txt; J=""
for o in c1-b3-d20 c1-b3-d23 c1-b3-swap; do J="$J
$o Mt"; done
for o in c1-b3-d20 c1-b3-d23 c1-b3-swap; do for d in python javascript german english math; do J="$J
$o DV-$d"; done; done
{ printf '%s\n' "$J" | grep -v '^$' | grep -vxFf $F || true; cat $F; } > $F.cut; mv $F.cut $F
