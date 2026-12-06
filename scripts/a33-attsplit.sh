#!/bin/sh
# Amendment 33 (CHANGELOG 5 Dec): UD's Q8_0 vs other attention tensors in c1-b2 (diagnostics), and c1-b3p (rank 2).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
sp() { # out base donor regex
    [ -f models/$1.gguf ] && return 0
    cpu_take
    .venv/bin/python -I scripts/splice.py models/$2.gguf models/tmp/$1.part.gguf --take $3 "$4" --verify > logs/splice-$1.json
    cpu_give; mv models/tmp/$1.part.gguf models/$1.gguf
    echo "$1 $(grep -o '"tensors_from": {[^}]*}' logs/splice-$1.json)"
}
sp c1-b2-udq8 c1-b2 models/UD-IQ2_XXS.gguf "$(cat configs/attn-q8.regex)"
sp c1-b2-udk c1-b2 models/UD-IQ2_XXS.gguf "$(cat configs/attn-k.regex)"
sp c1-b3p c1-b3 models/refined/a33-prom-7-12.gguf '^blk\.(7|12)\.ffn_gate_up_exps\.weight$'
shasum -a 256 models/c1-b3p.gguf | sed "s|models/||" >> results/a33/sha256.txt
F=logs/gpu-jobs.txt
{ printf '%s\n' "c1-b2-udq8 Mt" "c1-b2-udk Mt" "c1-b3p Mt" | grep -vxFf $F || true; cat $F; } > $F.as; mv $F.as $F
J=""; for d in python javascript german english math; do J="$J
c1-b3p DV-$d"; done
{ grep -E '^c1-b2-ud(q8|k) Mt|^c1-b3p Mt' $F; printf '%s\n' "$J" | grep -v '^$' | grep -vxFf $F || true; grep -vE '^c1-b2-ud(q8|k) Mt|^c1-b3p Mt' $F; } > $F.as; mv $F.as $F
