#!/bin/sh
# Amendment 33 (CHANGELOG 5 Dec): our 17 Q2_0 downs scaled per row by their least-squares factor (degain2.py --ls,
# codes unchanged), spliced into m0rk-A (m0rk-A-ls) and m0rk-A-udgu (m0rk-A-udgu-ls). Diagnostics. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; PY=".venv/bin/python -I"; Q2='0 1 2 3 4 6 7 10 12 13 14 15 16 20 21 22 23'
. scripts/gpu-lock.sh
cpu_take
take=
for l in $Q2; do
    f=$M/tmp/dnls-$l.gguf
    [ -f $f ] || $PY scripts/degain2.py $M/m0rk-A.gguf $f $l --kind ffn_down_exps --ls | tee -a logs/a33-dnls.log
    take="$take --take $f ^blk\.$l\.ffn_down_exps\.weight\$"
done
for b in m0rk-A m0rk-A-udgu; do
    o=$b-ls; [ -f $M/$o.gguf ] && continue
    $PY scripts/splice.py $M/$b.gguf $M/tmp/$o.part.gguf $take --verify > logs/splice-$o.json
    mv $M/tmp/$o.part.gguf $M/$o.gguf
    shasum -a 256 $M/$o.gguf | sed "s|$M/||" >> results/a33/sha256.txt
done
cpu_give
rm -f $M/tmp/dnls-*.gguf
