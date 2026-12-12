#!/bin/sh
# Amendment 38 (CHANGELOG 9 Dec): where c1-F2 loses tool-trace fidelity. c1-F2 with one tensor group taken from
# UD-IQ2_XXS (byte for byte, with UD's .scale tensors where its codes need them), scored on tools-B (selection,
# per-token dumps) through the polite GPU queue. One variant on disk at a time: build, score, delete.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; PY=".venv/bin/python -I"; RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh; U=$M/UD-IQ2_XXS.gguf
step() { echo "[$(date '+%H:%M:%S')] $*"; }
v() { # name, splice args
    n=$1; shift
    if [ -f logs/ppl-tok-$n-tools-B-P3.log ] && grep -q "Mean    KLD" logs/ppl-tok-$n-tools-B-P3.log; then step "$n: done before"; return; fi
    step "$n: splice"
    $RES 10 inkling-a38-$n $PY scripts/splice.py $M/c1-F2.gguf $M/tmp/$n.part.gguf "$@" --verify > logs/splice-$n.json
    mv $M/tmp/$n.part.gguf $M/$n.gguf
    step "$n: $(stat -f%z $M/$n.gguf) bytes"
    TOKDUMP=1 sh scripts/gpuq.sh "$n tools-B"
    rm -f $M/$n.gguf
}
v a38-attn --take $U '^blk\.\d+\.attn_(q|k|v|output|gate|rel)\.weight$'
v a38-eo   --take $U '^(token_embd|output)\.weight$'
v a38-gu   --take $U '^blk\.\d+\.ffn_gate_up_exps\.weight$' --add $U '^blk\.\d+\.ffn_gate_up_exps\.scale$'
v a38-dn   --take $U '^blk\.\d+\.ffn_down_exps\.weight$' --add $U '^blk\.\d+\.ffn_down_exps\.scale$'
grep -h "tools-B: Mean" logs/a36-after.log logs/a38-toolloc.log
step "a38 done"
