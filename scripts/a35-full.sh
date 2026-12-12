#!/bin/sh
# Amendment 35, full Route A build (the pilot passed, CHANGELOG 8 Dec): UD-IQ2_XXS with its gate_up codes refined in
# all 24 layers (start from UD's codes, .scale folded, one sweep, no gain guard, as the pilot), Grams from calib-mixc and
# calib-gen (400 chunks each, as the pilot) plus tools-A (all of it; plan 1a), cand forward, P = 3; loop-control
# tensors as BF16 (bit-exact, scripts/bf16-loop.py). Out: models/a35-full.gguf, then Mt, M and DV (selection).
# Quarters of 6 layers; the next quarter's Grams are captured while the current one refines; sources are summed into
# one directory per quarter (scripts/gram-sum.py), so at most two quarters (about 33 GB) sit on disk. While a capture
# waits for the GPU, models/grams/WANT-gpu asks scripts/a36-gen.sh to pause the Q8_0 generation. Resumes.
# 8 Dec 07:20: the Q8_0 server (27.8 GB) leaves no room for a refine, so WANT-gpu is held from start to splice; the
# refine waits for 30% free memory, and the next capture starts 2 min later (gram-gu.sh waits for memory too).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"; N=a35-full; W=$M/grams/WANT-gpu
RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
trap 'rm -f $W' EXIT
. scripts/gpu-lock.sh
Q1="0 1 2 3 4 5"; Q2="6 7 8 9 10 11"; Q3="12 13 14 15 16 17"; Q4="18 19 20 21 22 23"
qs() { eval echo \$Q$1; }
acc() { echo $M/grams/full-q$1; }
capture() {
    ly=$(qs $1); tag=$(echo $ly | tr ' ' '-')
    for s in mixc:calib-mixc.txt:400 gen:calib-gen.txt:400 tools:tools-A.txt:1000; do
        n=${s%%:*}; r=${s#*:}; f=${r%%:*}; c=${r#*:}
        [ -e $(acc $1)/merged-gu-$tag-$n ] && continue
        step "q$1 Grams: $n"
        $RES 17 inkling-a35-full-gram env LAYERS="$ly" CALIB=$f CHUNKS=$c GSUF=-$n sh scripts/gram-gu.sh > /dev/null
        $PY scripts/gram-sum.py $(acc $1) $M/grams/gu-$tag-$n
    done
}
refine() {
    [ -f $R/$N-q$1.gguf ] && return 0
    tag=$(qs $1 | tr ' ' '-')
    for n in mixc gen tools; do [ -e $(acc $1)/merged-gu-$tag-$n ] || { step "FAIL: q$1 $n Grams not merged"; exit 1; }; done
    touch $(acc $1)/done  # refine-codes.py wants a capture's done marker; the sum is complete once all three are merged
    mem_wait
    step "q$1 refine: layers $(qs $1)"
    nice -n 19 $PY scripts/refine-codes.py --quant $M/UD-IQ2_XXS.gguf --grams $(acc $1) --layers $(qs $1) \
        --init quant --sweeps 1 --no-gain-guard --workers 6 --out $R/$N-q$1.gguf > $L/refine-$N-q$1.log 2>&1
}
if [ ! -f $M/$N.gguf ]; then
    touch $W
    if [ ! -f $R/$N-q1.gguf ]; then capture 1; fi  # not "|| capture": set -e is off inside an || list
    for k in 1 2 3 4; do
        cp=
        if [ $k -lt 4 ] && [ ! -f $R/$N-q$((k + 1)).gguf ]; then (sleep 120; capture $((k + 1))) & cp=$!; fi
        rc=0; refine $k || rc=$?
        [ -z "$cp" ] || wait $cp  # a failed refine still lets the running capture finish (no orphan)
        [ $rc -eq 0 ] || exit $rc
        rm -rf $(acc $k)
    done
    step "splice"
    $PY scripts/bf16-loop.py $M/UD-IQ2_XXS.gguf $M/tmp/ud-loop-bf16.gguf
    T=""; for k in 1 2 3 4; do T="$T --take $R/$N-q$k.gguf ^blk\.($(qs $k | tr ' ' '|'))\.ffn_gate_up_exps\.weight\$"; done
    $RES 10 inkling-a35-full-splice $PY scripts/splice.py $M/UD-IQ2_XXS.gguf $M/tmp/$N.part.gguf $T \
        --take $M/tmp/ud-loop-bf16.gguf '^blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight$' --verify > $L/splice-$N.json
    mv $M/tmp/$N.part.gguf $M/$N.gguf
    rm -f $W
    rm -f $M/tmp/ud-loop-bf16.gguf
    shasum -a 256 $M/$N.gguf | sed "s|$M/||" >> results/a33/sha256.txt
    step "$N: $(stat -f%z $M/$N.gguf) bytes (Ora 8449059776)"
fi
sh scripts/gpuq.sh "$N Mt" "$N M" "$N DV-python" "$N DV-javascript" "$N DV-german" "$N DV-english" "$N DV-math"
step "a35 full done"
