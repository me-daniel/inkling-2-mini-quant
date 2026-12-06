#!/bin/sh
# Amendment 33, split of the non-expert gain (CHANGELOG 5 Dec): UD-IQ2_XXS's output.weight, token_embd or attention
# tensors spliced into c1-b2 (diagnostics, never shipped), queued first on Mt.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
sp() { # name regex
    [ -f models/c1-b2-$1.gguf ] && return 0
    cpu_take
    .venv/bin/python -I scripts/splice.py models/c1-b2.gguf models/tmp/c1-b2-$1.part.gguf --take models/UD-IQ2_XXS.gguf "$2" \
        --verify > logs/splice-c1-b2-$1.json
    cpu_give; mv models/tmp/c1-b2-$1.part.gguf models/c1-b2-$1.gguf
    grep -o '"tensors_from": {[^}]*}' logs/splice-c1-b2-$1.json
}
sp udout '^output\.weight$'
sp udemb '^token_embd\.weight$'
sp udatt '^blk\.[0-9]+\.attn_.*\.weight$'
F=logs/gpu-jobs.txt
{ printf '%s\n' "c1-b2-udout Mt" "c1-b2-udemb Mt" "c1-b2-udatt Mt" | grep -vxFf $F || true; cat $F; } > $F.ns; mv $F.ns $F
