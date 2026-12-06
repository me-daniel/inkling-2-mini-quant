#!/bin/sh
# Addendum H amendment 33, parts 0-3: the 9 GB tier. Base m0rk-A (m0rk with the release's native NVFP4 downs at
# UD-IQ2_XXS's 7 NVFP4 slots, taken from c1-A), calib-mixc Grams for gate_up and down of layers 7, 10, 12 and 15,
# the pilot arms on m0rk-A (p-nf: --init ldlq --no-gain-guard; p-ud: UD's own gate_up in those layers, diagnostic;
# p-f: --init ldlq with the gain guard, last), DV scores, and T1/T2 for Ora, UD-IQ2_XXS and m0rk-A (descriptive).
# analysis/a33.py writes results/a33/a33.md after each score. Resumes; every step is skipped once its output exists.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; UD=$M/UD-IQ2_XXS.gguf; M0RK=../inkling-2-mini-under10/models/release/m0rk.gguf
LAY="7 10 12 15"; RX='7|10|12|15'; GD=$M/grams/gu-7-10-12-15-mixc
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
report() { $PY analysis/a33.py > results/a33/a33.md.part && mv results/a33/a33.md.part results/a33/a33.md; }
mkdir -p results/a33 $M/tmp $R
splice() { # out base args...
    out=$1; base=$2; shift 2
    [ -f $M/$out.gguf ] && return 0
    step "build $out"; cpu_take
    $PY scripts/splice.py "$base" $M/tmp/$out.part.gguf "$@" --verify > $L/splice-$out.json
    cpu_give; mv $M/tmp/$out.part.gguf $M/$out.gguf
    shasum -a 256 $M/$out.gguf | sed "s|$M/||" >> results/a33/sha256.txt
}
dv() { NAMES="$1" sh scripts/dv-score.sh >> $L/a33-dv.out 2>&1; report; step "DV $1 done"; }
tset() { # name set
    log=$L/ppl-final-$1-$2-P3.log; c=4096; [ $2 = T2 ] && c=2048
    done_log "$log" && return 0
    mem_wait; gpu_take
    $BIN/llama-perplexity -m $M/$1.gguf -f data/$2.txt -c $c -ngl 99 --override-kv "inkling2_loop.loop.count=int:3" \
        --kl-divergence-base $M/logits/ref-$2-P3.kld --kl-divergence > "$log" 2>&1
    gpu_give; step "$1 $2: $(grep -E 'Mean +KLD' "$log")"
}
refine() { # arm extra-flags...
    arm=$1; shift; out=$R/a33-$arm.gguf
    [ -f "$out.ok" ] && return 0
    [ -f "$GD/done" ] || { step "STOP: $GD/done missing"; exit 1; }
    step "refine $arm (CPU lock, 6 workers)"; mem_wait; cpu_take
    VECLIB_MAXIMUM_THREADS=2 $PY scripts/refine-codes.py --quant $M/m0rk-A.gguf --bf16 $BF --grams "$GD" --layers $LAY \
        --sweeps 4 --tol 1e-4 --shrink 0.1 --min-tokens 2304 --workers 6 --init ldlq "$@" --out "$out" \
        > "$L/refine-a33-$arm.log" 2>&1 || { cpu_give; step "FAIL: $L/refine-a33-$arm.log"; exit 1; }
    cpu_give; touch "$out.ok"
}

# 0: Ora on DV (scripts/dv-score.sh, started separately), then the descriptive T1/T2 below
# 2: base
[ -f $M/m0rk.gguf ] || ln -s ../$M0RK $M/m0rk.gguf
splice m0rk-A $M/m0rk.gguf --take $M/c1-A.gguf '^blk\.(5|8|9|11|17|18|19)\.ffn_down_exps\.weight$' \
    --add $M/c1-A.gguf '^blk\.(5|8|9|11|17|18|19)\.ffn_down_exps\.scale$'
# 3: Grams (GPU), then refinement (CPU) beside the GPU scores
[ -f $GD/done ] || { step "capture Grams $LAY (gate_up and down)"; LAYERS="$LAY" KIND='(gate_up|down)' CALIB=calib-mixc.txt \
    CHUNKS=400 GSUF=-mixc sh scripts/gram-gu.sh > $L/gram-a33.out 2>&1; }
splice a33-p-ud $M/m0rk-A.gguf --take $UD "^blk\.($RX)\.ffn_gate_up_exps\.weight\$" --add $UD "^blk\.($RX)\.ffn_gate_up_exps\.scale\$"
( refine p-nf --no-gain-guard
  splice a33-p-nf $M/m0rk-A.gguf --take $R/a33-p-nf.gguf "^blk\.($RX)\.ffn_gate_up_exps\.weight\$"
  refine p-f
  splice a33-p-f $M/m0rk-A.gguf --take $R/a33-p-f.gguf "^blk\.($RX)\.ffn_gate_up_exps\.weight\$" ) > $L/a33-cpu.out 2>&1 &
cpu=$!
dv m0rk-A
dv a33-p-ud
for n in ora-2.6bpw UD-IQ2_XXS m0rk-A; do for s in T1 T2; do tset $n $s; done; done
report
until [ -f $M/a33-p-nf.gguf ] || ! kill -0 $cpu 2>/dev/null; do sleep 60; done
[ -f $M/a33-p-nf.gguf ] && dv a33-p-nf
wait $cpu || { step "FAIL: CPU chain, see $L/a33-cpu.out"; exit 1; }
dv a33-p-f
step "a33 parts 0-3 done"
