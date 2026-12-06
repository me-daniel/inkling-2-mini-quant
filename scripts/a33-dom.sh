#!/bin/sh
# Amendment 33, calibration-domain test (CHANGELOG 5 Dec, Neon's design). GPU chain: imatrix-gen, then gen Grams of
# gate_up and down for layers 7 10 12 15. CPU chain: dn4-mixc refine, the non-expert control and ne-gen quantize, then
# dn4-gen and p-gen0; each finished file is spliced and queued at the top of logs/gpu-jobs.txt (gpud scores it).
# Fable's arms (same entry): stock gate_up at UD's map from three imatrices (ggml-org, Unsloth's published one, gen),
# spliced into m0rk-A. Refinements run at nice 19 under scripts/yield-watch.sh. Resumes; every step is skipped once its
# output exists.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; UD=$M/UD-IQ2_XXS.gguf; PRIO=$HOME/GitHub/.gpu.priority
LAY="7 10 12 15"; RX='7|10|12|15'; GM=$M/grams/gu-7-10-12-15-mixc; GG=$M/grams/gu-7-10-12-15-gen; IMG=$M/imatrix-gen.gguf
TT=configs/ud-map.tensor-types; IMU=$M/unsloth-imatrix/imatrix_unsloth.gguf
GU='^blk\.[0-9]+\.ffn_gate_up_exps\.weight$'
NE='^(blk\.[0-9]+\.attn_(q|k|v|output|gate|rel|sink_proj|k_conv_proj|v_conv_proj)\.weight|token_embd\.weight|output\.weight)$'
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
prio_wait() { while [ -e "$PRIO" ]; do sleep 60; done; }
queue() { # jobs (args, each one or more lines) at the top of the dispatcher's list
    { printf '%s\n' "$@" | while IFS= read -r j; do [ -n "$j" ] && ! grep -qx "$j" $L/gpu-jobs.txt && echo "$j"; done
      cat $L/gpu-jobs.txt; } > $L/gpu-jobs.txt.dom
    mv $L/gpu-jobs.txt.dom $L/gpu-jobs.txt
}
dv() { for d in python javascript german english math; do echo "$1 DV-$d"; done; }
splice() { # out base args...
    out=$1; base=$2; shift 2
    [ -f $M/$out.gguf ] && return 0
    step "splice $out"; cpu_take
    $PY scripts/splice.py $base $M/tmp/$out.part.gguf "$@" --verify > $L/splice-$out.json
    cpu_give; mv $M/tmp/$out.part.gguf $M/$out.gguf
    shasum -a 256 $M/$out.gguf | sed "s|$M/||" >> results/a33/sha256.txt
}
refine() { # arm grams sweeps extra...
    arm=$1 gd=$2 sw=$3; shift 3; out=$R/a33-$arm.gguf
    [ -f $out.ok ] && return 0
    step "refine $arm"
    VECLIB_MAXIMUM_THREADS=2 nice -n 19 $PY scripts/refine-codes.py --quant $M/m0rk-A.gguf --bf16 $BF --grams $gd \
        --layers $LAY --sweeps $sw --tol 1e-4 --shrink 0.1 --min-tokens 2304 --workers 6 --init ldlq --no-gain-guard \
        "$@" --out $out > $L/refine-a33-$arm.log 2>&1 &
    p=$!; sh scripts/yield-watch.sh $p >> $L/yield-watch-dom.log 2>&1 &
    wait $p || { step "FAIL: $L/refine-a33-$arm.log"; exit 1; }
    touch $out.ok
}
quant() { # out imatrix: UD-IQ2_XXS's non-expert and gate_up types (under10's pool-ne-ud.sh and pool-map.sh), downs Q2_0
    [ -f $M/tmp/$1.gguf ] && return 0
    set -- "$1" "$2"
    while IFS= read -r o; do [ -n "$o" ] && set -- "$@" --tensor-type "$o"; done < $TT
    o=$1 im=$2; shift 2
    step "quantize $o"; cpu_take
    $BIN/llama-quantize --imatrix $im "$@" $BF $M/tmp/$o.part.gguf Q8_0 > $L/quant-$o.log 2>&1
    cpu_give; mv $M/tmp/$o.part.gguf $M/tmp/$o.gguf
}

mkdir -p configs $M/tmp $R
[ -f $TT ] || { cat ../inkling-2-mini-under10/configs/ne-ud.tensor-types; printf '%s\n' \
    'blk\.(0|1|2|3|4|6)\.ffn_gate_up_exps=iq1_s' 'blk\.(5|7|8|12|13|14|18)\.ffn_gate_up_exps=iq2_xxs' \
    'blk\.(9|10|11|15|17|22)\.ffn_gate_up_exps=iq2_xs' 'blk\.(16|19|20|21|23)\.ffn_gate_up_exps=iq2_s' 'ffn_down_exps=q2_0'; } > $TT

gpu_chain() {
    if [ ! -f $IMG ]; then
        prio_wait; mem_wait; gpu_take; step "imatrix-gen"
        $BIN/llama-imatrix -m $M/Inkling-2-Mini-Q8_0.gguf -f data/calib-gen.txt -c 512 --chunks 400 -ngl 99 --parse-special \
            --override-kv "inkling2_loop.loop.count=int:3" -o $IMG.part.gguf > $L/imatrix-gen.log 2>&1
        gpu_give; mv $IMG.part.gguf $IMG
    fi
    [ -f $GG/done ] || { prio_wait; step "gen Grams"; LAYERS="$LAY" KIND='(gate_up|down)' CALIB=calib-gen.txt CHUNKS=400 \
        GSUF=-gen sh scripts/gram-gu.sh > $L/gram-dom.out 2>&1; }
    step "GPU chain done"
}
gpu_chain &
g=$!

# CPU: dn4-mixc needs only the existing mixc Grams
refine dn4-mixc $GM 1 --kind down
splice m0rk-A-udgu-dn4-mixc $M/m0rk-A-udgu.gguf --take $R/a33-dn4-mixc.gguf "^blk\.($RX)\.ffn_down_exps\.weight\$"
splice m0rk-A-udgu-dn4-ud $M/m0rk-A-udgu.gguf --take $UD "^blk\.($RX)\.ffn_down_exps\.weight\$" \
    --add $UD "^blk\.($RX)\.ffn_down_exps\.scale\$"
queue "m0rk-A-udgu-dn4-mixc Mt" "m0rk-A-udgu-dn4-ud Mt"
# control: our quantize binary with ggml-org's imatrix must reproduce m0rk-A's non-experts, or udgu-negen is confounded
quant map-ggml $M/ggml-org/imatrix.gguf
$PY scripts/tensor-eq.py $M/tmp/map-ggml.gguf $M/m0rk-A.gguf "$NE" | tail -1 | tee $L/ne-ggml-eq.txt
# Fable: Unsloth's imatrix; its non-experts byte-compared with UD's tells whether it is UD's own
quant map-uds $IMU
$PY scripts/tensor-eq.py $M/tmp/map-uds.gguf $UD "$NE" | tail -1 | tee $L/ne-uds-eq.txt
splice a33-fa-ggml $M/m0rk-A.gguf --take $M/tmp/map-ggml.gguf "$GU"
splice a33-fa-uds $M/m0rk-A.gguf --take $M/tmp/map-uds.gguf "$GU"
queue "a33-fa-ggml Mt" "a33-fa-uds Mt" "$(dv a33-fa-ggml)" "$(dv a33-fa-uds)"
until [ -f $IMG ]; do kill -0 $g 2>/dev/null || { step "FAIL: GPU chain"; exit 1; }; sleep 60; done
quant map-gen $IMG
splice m0rk-A-udgu-negen $M/m0rk-A-udgu.gguf --take $M/tmp/map-gen.gguf "$NE"
splice a33-fa-gen $M/m0rk-A.gguf --take $M/tmp/map-gen.gguf "$GU"
queue "m0rk-A-udgu-negen Mt" "a33-fa-gen Mt" "$(dv m0rk-A-udgu-negen)" "$(dv a33-fa-gen)"
until [ -f $GG/done ]; do kill -0 $g 2>/dev/null || { step "FAIL: GPU chain"; exit 1; }; sleep 60; done
refine dn4-gen $GG 1 --kind down
splice m0rk-A-udgu-dn4-gen $M/m0rk-A-udgu.gguf --take $R/a33-dn4-gen.gguf "^blk\.($RX)\.ffn_down_exps\.weight\$"
queue "m0rk-A-udgu-dn4-gen Mt" "$(dv m0rk-A-udgu-dn4-gen)"
refine p-gen0 $GG 0
splice a33-p-gen0 $M/m0rk-A.gguf --take $R/a33-p-gen0.gguf "^blk\.($RX)\.ffn_gate_up_exps\.weight\$"
queue "a33-p-gen0 Mt" "$(dv a33-p-gen0)"
wait $g
step "a33-dom builds done"
