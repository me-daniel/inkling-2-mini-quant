#!/bin/sh
# Amendment 33, Neon's angle 1 test (reviews/2026-12-05-angle-neon.md): does the chat gap left by m0rk-A-udgu sit in
# the non-expert tensors? m0rk-A-udne = m0rk-A with UD-IQ2_XXS's non-expert tensors; m0rk-A-udgune = m0rk-A-udgu with
# the same; m0rk-A-udgudn below. Diagnostics, never shipped. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; PY=".venv/bin/python -I"; UD=$M/UD-IQ2_XXS.gguf
. scripts/gpu-lock.sh
build() { # base out
    [ -f $M/$2.gguf ] && return 0
    cpu_take
    $PY scripts/splice.py $M/$1.gguf $M/tmp/$2.part.gguf --take $UD '^(?!.*_exps\.).*$' --verify > logs/splice-$2.json
    cpu_give; mv $M/tmp/$2.part.gguf $M/$2.gguf
    shasum -a 256 $M/$2.gguf | sed "s|$M/||" >> results/a33/sha256.txt
}
build m0rk-A m0rk-A-udne
build m0rk-A-udgu m0rk-A-udgune
# Fable 5 Dec point 1: the other half of the split, m0rk-A-udgu with UD's 17 Q2_0 downs and their .scale.
Q2='0|1|2|3|4|6|7|10|12|13|14|15|16|20|21|22|23'
[ -f $M/m0rk-A-udgudn.gguf ] || {
    cpu_take
    $PY scripts/splice.py $M/m0rk-A-udgu.gguf $M/tmp/m0rk-A-udgudn.part.gguf --take $UD "^blk\.($Q2)\.ffn_down_exps\.weight\$" \
        --add $UD "^blk\.($Q2)\.ffn_down_exps\.scale\$" --verify > logs/splice-m0rk-A-udgudn.json
    cpu_give; mv $M/tmp/m0rk-A-udgudn.part.gguf $M/m0rk-A-udgudn.gguf
    shasum -a 256 $M/m0rk-A-udgudn.gguf | sed "s|$M/||" >> results/a33/sha256.txt
}
