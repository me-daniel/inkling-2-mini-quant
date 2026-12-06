#!/bin/sh
# Amendment 33 G5, first price (Neon ideas review 4 Dec, rank 1): m0rk-A with c1-A's IQ2_XXS gate_up in layers 4 and 6
# (IQ1_S in m0rk-A; +84,934,656 bytes). Prices two IQ1_S -> IQ2_XXS promotions inside the fit cap. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; O=m0rk-A-p46
. scripts/gpu-lock.sh
[ -f $M/$O.gguf ] && exit 0
cpu_take
.venv/bin/python -I scripts/splice.py $M/m0rk-A.gguf $M/tmp/$O.part.gguf --take $M/c1-A.gguf \
    '^blk\.(4|6)\.ffn_gate_up_exps\.weight$' --verify > logs/splice-$O.json
cpu_give; mv $M/tmp/$O.part.gguf $M/$O.gguf
shasum -a 256 $M/$O.gguf | sed "s|$M/||" >> results/a33/sha256.txt
