#!/bin/sh
# Amendment 33 (CHANGELOG 5 Dec): UD's Q8_0 attention by role spliced into c1-b2 (diagnostics), queued first on Mt.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
for t in qk vo gr; do
    o=c1-b2-udq8$t; [ -f models/$o.gguf ] && continue
    cpu_take
    .venv/bin/python -I scripts/splice.py models/c1-b2.gguf models/tmp/$o.part.gguf --take models/UD-IQ2_XXS.gguf \
        "$(cat configs/attn-q8-$t.regex)" --verify > logs/splice-$o.json
    cpu_give; mv models/tmp/$o.part.gguf models/$o.gguf
    echo "$o $(grep -o '"tensors_from": {[^}]*}' logs/splice-$o.json)"
done
F=logs/gpu-jobs.txt
{ printf '%s\n' "c1-b2-udq8qk Mt" "c1-b2-udq8vo Mt" "c1-b2-udq8gr Mt" | grep -vxFf $F || true; cat $F; } > $F.ar; mv $F.ar $F
