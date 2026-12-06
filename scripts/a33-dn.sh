#!/bin/sh
# Amendment 33, arm group p-dn: Q2_0 downs of layers 7, 10, 12, 15 on m0rk-A (CHANGELOG ~07:50). Refines both arms
# (2 workers, nice 19), splices them and p-dn-ud into m0rk-A, then scores all three on DV and M in idle GPU time. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"; RX='7|10|12|15'; UD=$M/UD-IQ2_XXS.gguf
GD=$M/grams/gu-7-10-12-15-mixc
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
refine() { # arm flags...
    arm=$1; shift; out=$R/a33-$arm.gguf
    [ -f "$out.ok" ] && return 0
    step "refine $arm"
    VECLIB_MAXIMUM_THREADS=2 nice -n 19 $PY scripts/refine-codes.py --quant $M/m0rk-A.gguf --bf16 $M/Inkling-2-Mini-BF16.gguf \
        --grams $GD --kind down --layers 7 10 12 15 --sweeps 4 --tol 1e-4 --shrink 0.1 --min-tokens 2304 --workers 2 \
        --init ldlq "$@" --out "$out" > $L/refine-a33-$arm.log 2>&1 || { step "FAIL: $L/refine-a33-$arm.log"; exit 1; }
    touch "$out.ok"
}
splice() { # out args...
    out=$1; shift
    [ -f $M/$out.gguf ] && return 0
    step "splice $out"; cpu_take
    $PY scripts/splice.py $M/m0rk-A.gguf $M/tmp/$out.part.gguf "$@" --verify > $L/splice-$out.json
    cpu_give; mv $M/tmp/$out.part.gguf $M/$out.gguf
    shasum -a 256 $M/$out.gguf | sed "s|$M/||" >> results/a33/sha256.txt
}
refine p-dn-g
refine p-dn-nf --no-gain-guard
splice a33-p-dn-g --take $R/a33-p-dn-g.gguf "^blk\.($RX)\.ffn_down_exps\.weight\$"
splice a33-p-dn-nf --take $R/a33-p-dn-nf.gguf "^blk\.($RX)\.ffn_down_exps\.weight\$"
splice a33-p-dn-ud --take $UD "^blk\.($RX)\.ffn_down_exps\.weight\$" --add $UD "^blk\.($RX)\.ffn_down_exps\.scale\$"
J=""; for n in a33-p-dn-g a33-p-dn-nf a33-p-dn-ud; do J="$J|$n M"; for d in python javascript german english math; do J="$J|$n DV-$d"; done; done
IFS='|'; set -- ${J#|}; unset IFS
sh scripts/gpuq.sh "$@"
step "a33-dn done"
