#!/bin/sh
# Amendment 33, extra final arm (CHANGELOG 6 Dec, "Extra arm"): c1-F3 = c1-b4 + refined layer 20 gate_up (IQ2_S).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"; . scripts/gpu-lock.sh
M=models; R=$M/refined; o=c1-F3
[ -f $M/$o.gguf ] || { cpu_take
    .venv/bin/python -I scripts/splice.py $M/c1-b4.gguf $M/tmp/$o.part.gguf --take $R/a33-f-gu20.gguf '^blk\.20\.ffn_gate_up_exps\.weight$' --verify > logs/splice-$o.json
    cpu_give; mv $M/tmp/$o.part.gguf $M/$o.gguf; }
s=$(stat -f%z $M/$o.gguf); [ $s -lt 8900000000 ] || { echo "FAIL: $o is $s B"; exit 1; }
grep -q " $o.gguf$" results/a33/sha256.txt || shasum -a 256 $M/$o.gguf | sed "s|$M/||" >> results/a33/sha256.txt
F=logs/gpu-jobs.txt; J="$o Mt"; for d in python javascript german english math; do J="$J
$o DV-$d"; done
{ printf '%s\n' "$J" | grep -vxFf $F || true; cat $F; } > $F.f3; mv $F.f3 $F
echo "[$(date '+%H:%M:%S')] $o $s B, queued"
