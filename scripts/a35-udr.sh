#!/bin/sh
# Amendment 35 (Route A pilot): UD-IQ2_XXS's own gate_up codes in layers 7, 10, 12, 15 refined by our refiner
# (start from UD's codes, .scale folded into the target), spliced back into UD-IQ2_XXS: a35-p-udr, same bytes as UD.
# Grams: calib-mixc and calib-gen, 400 chunks each, cand forward,
# P = 3 (as amendment 33). Refinement: --init quant --sweeps 1 --no-gain-guard, 6 workers, nice 19. Then scores on
# Mt (per-token dump), M and the 5 DV domains via scripts/gpuq.sh. The Grams are deleted after the refinement. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"; RX='7|10|12|15'; N=a35-p-udr
RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
# (7 Dec 22:25) no longer waits for amendment 34: 145 GB free after the deletion; GPU runs interleave on the lock
G1=$M/grams/gu-7-10-12-15-mixc; G2=$M/grams/gu-7-10-12-15-gen
if [ ! -f $R/$N.gguf ]; then
    step "Grams"
    [ -f $G1/done ] || $RES 12 inkling-a35-gram-mixc env LAYERS="7 10 12 15" CALIB=calib-mixc.txt CHUNKS=400 GSUF=-mixc sh scripts/gram-gu.sh
    [ -f $G2/done ] || $RES 12 inkling-a35-gram-gen env LAYERS="7 10 12 15" CALIB=calib-gen.txt CHUNKS=400 GSUF=-gen sh scripts/gram-gu.sh
    step "refine"
    nice -n 19 $PY scripts/refine-codes.py --quant $M/UD-IQ2_XXS.gguf --grams $G1,$G2 --layers 7 10 12 15 \
        --init quant --sweeps 1 --no-gain-guard --workers 6 --out $R/$N.gguf > $L/refine-$N.log 2>&1
fi
rm -rf $G1 $G2
if [ ! -f $M/$N.gguf ]; then
    step "splice"
    $RES 10 inkling-a35-splice $PY scripts/splice.py $M/UD-IQ2_XXS.gguf $M/tmp/$N.part.gguf --take $R/$N.gguf \
        "^blk\.($RX)\.ffn_gate_up_exps\.weight\$" --verify > $L/splice-$N.json
    mv $M/tmp/$N.part.gguf $M/$N.gguf
    shasum -a 256 $M/$N.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
sh scripts/gpuq.sh "$N Mt" "$N M" "$N DV-python" "$N DV-javascript" "$N DV-german" "$N DV-english" "$N DV-math"
step "a35 done"
