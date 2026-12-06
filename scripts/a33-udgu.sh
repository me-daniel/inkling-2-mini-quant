#!/bin/sh
# Amendment 33, splice forecast (Fable target review point 3, 4 Dec): m0rk-A with UD-IQ2_XXS's gate_up and .scale in
# all 24 layers. Since p-nf scores level with UD's codes on M, this file forecasts what a full gate_up rebuild can reach
# on chat. Diagnostic, never shipped. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; PY=".venv/bin/python -I"; UD=$M/UD-IQ2_XXS.gguf; O=m0rk-A-udgu
. scripts/gpu-lock.sh
[ -f $M/$O.gguf ] && exit 0
cpu_take
$PY scripts/splice.py $M/m0rk-A.gguf $M/tmp/$O.part.gguf --take $UD '^blk\.[0-9]+\.ffn_gate_up_exps\.weight$' \
    --add $UD '^blk\.[0-9]+\.ffn_gate_up_exps\.scale$' --verify > logs/splice-$O.json
cpu_give; mv $M/tmp/$O.part.gguf $M/$O.gguf
shasum -a 256 $M/$O.gguf | sed "s|$M/||" >> results/a33/sha256.txt
