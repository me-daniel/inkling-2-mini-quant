#!/bin/sh
# Amendment 33, compensating attention (CHANGELOG 5 Dec): input dumps of attn_v / attn_output from the Q8_0 reference
# and from c1-b3p (patch 0014), the solve (scripts/attn-comp.py), splices into c1-b3p, queued first on Mt. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
D=models/xdump; RX='^blk\.[0-9]+\.attn_(v|output)\.weight$'; Q=models/c1-b3p.gguf
dump() { # tag model calib
    [ -f $D/$1/done ] && return 0
    rm -rf $D/$1; mkdir -p $D/$1
    p=$(pgrep -f llama-perplexity | head -1); [ -n "$p" ] && while kill -0 $p 2>/dev/null; do sleep 15; done
    mem_wait; gpu_take; step "dump $1"
    XDUMP_DIR=$D/$1 XDUMP_MATCH="$RX" vendor/llama.cpp-vg/build/bin/llama-imatrix -m $2 -f data/$3 -c 512 --chunks 25 \
        -ngl 99 --parse-special --override-kv "inkling2_loop.loop.count=int:3" -o $D/$1/im.gguf > logs/xdump-$1.log 2>&1
    gpu_give; touch $D/$1/done
}
dump r-mixc models/Inkling-2-Mini-Q8_0.gguf calib-mixc.txt
dump q-mixc $Q calib-mixc.txt
dump r-gen models/Inkling-2-Mini-Q8_0.gguf calib-gen.txt
dump q-gen $Q calib-gen.txt
O=models/refined/a33-attc
if [ ! -f $O.gguf ]; then
    step "solve"; cpu_take
    nice -n 10 .venv/bin/python -I scripts/attn-comp.py --quant $Q --xr $D/r-mixc,$D/r-gen --xq $D/q-mixc,$D/q-gen \
        --out $O > logs/attn-comp.log 2>&1
    cpu_give
fi
# Sol 5 Dec point 1: only the solved (Q8_0) tensors; the Q5_K/Q6_K matches are not in the donor
SEL=$(.venv/bin/python -I -c "import json,re; t=json.load(open('$O.json'))['tensors']; print('^(' + '|'.join(re.escape(n) for n in t if 'skipped' not in t[n]) + ')$')")
for v in "c1-b3p-attc $O.gguf" "c1-b3p-attch $O-half.gguf"; do
    set -- $v
    [ -f models/$1.gguf ] && continue
    cpu_take
    .venv/bin/python -I scripts/splice.py $Q models/tmp/$1.part.gguf --take $2 "$SEL" --verify > logs/splice-$1.json
    cpu_give; mv models/tmp/$1.part.gguf models/$1.gguf
    shasum -a 256 models/$1.gguf | sed "s|models/||" >> results/a33/sha256.txt
done
F=logs/gpu-jobs.txt
{ printf '%s\n' "c1-b3p-attc Mt" "c1-b3p-attch Mt" | grep -vxFf $F || true; cat $F; } > $F.at; mv $F.at $F
step "attc built and queued"
