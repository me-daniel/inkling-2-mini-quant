#!/bin/sh
# Addendum H amendment 26: pilot of model-generated calibration text for the refiner's Grams. Starts after
# scripts/a25.sh has ended. Generates data/calib-gen.txt with the Q8_0 reference (scripts/a26-gen.py), rebuilds BF16 and
# v2a's starting codes, captures Grams on calib-gen (400 chunks, as v2c's calib-mixc) for gate_up 6, 7, 8, 12 and
# 15, 16, 20, 21, refines them with v2c's settings, splices the 8 tensors into v2c-A (a26-gen) and scores it on DV
# against v2c-A, whose tensors for these layers were refined the same way on calib-mixc. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; R=$M/refined; GR=$M/grams; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; INIT=$M/tmp/a26-init.gguf
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
tag() { echo "$1" | tr ' ' '-'; }
free_gb() { df -g "$M" | awk 'NR==2{print $4}'; }
G1="6 7 8 12"; G2="15 16 20 21"
rfile() { echo "$R/a26-$(tag "$1")-gen.gguf"; }

while pgrep -f 'scripts/a25\.sh' > /dev/null; do sleep 60; done
mkdir -p results/a26 $R $M/tmp

# ---- 1: the calibration text --------------------------------------------------------------------------------------
if [ ! -f data/calib-gen.txt ]; then
    [ "$(shasum -a 256 data/calib-gen-prompts.jsonl | cut -d' ' -f1)" = 5831e5ffe2a6890a5b755af45b70a512eed4540dce0dce0e45d92095f4d52924 ] \
        || { step "STOP: the prompt file differs from the registered one"; exit 1; }
    step "generate calib-gen with Q8_0 (GPU lock)"; mem_wait; gpu_take
    $PY scripts/a26-gen.py > $L/a26-gen.out 2>&1 || { gpu_give; step "FAIL: $L/a26-gen.out"; exit 1; }
    gpu_give; cat results/a26/gen.md
fi

# ---- 2: starting codes (v2a's command) -----------------------------------------------------------------------------
all_refined() { for g in "$G1" "$G2"; do [ -f "$(rfile "$g").json" ] || return 1; done; }
if ! all_refined; then
    if [ ! -f $BF ]; then
        [ "$(free_gb)" -ge 90 ] || { step "STOP: under 90 GB free for the BF16 rebuild"; exit 1; }
        step "convert to BF16 (CPU lock)"; cpu_take
        .venv/bin/python vendor/llama.cpp/convert_hf_to_gguf.py $M/Inkling-2-Mini --outtype bf16 --outfile $BF.part > $L/convert-a26.log 2>&1
        cpu_give; mv $BF.part $BF
    fi
    if [ ! -f $INIT ]; then
        step "starting codes: v2a's command (CPU lock)"; cpu_take
        nice -n 5 $BIN/llama-quantize --imatrix $M/ggml-org/imatrix.gguf \
            --tensor-type 'blk\.0\.ffn_gate_up_exps=iq2_xxs' --tensor-type 'blk\.4\.ffn_gate_up_exps=iq2_xs' \
            --tensor-type 'blk\.(1|2|3|5|6|7|8|12|18)\.ffn_gate_up_exps=iq2_s' \
            --tensor-type 'blk\.(9|10|11|13|14|15|16|17|19|20|21|22|23)\.ffn_gate_up_exps=iq3_xxs' \
            --tensor-type 'ffn_down_exps=iq4_nl' --token-embedding-type q4_k --output-tensor-type q5_k \
            $BF $INIT.part Q6_K > $L/quant-a26-init.log 2>&1
        cpu_give; mv $INIT.part $INIT
    fi
fi

# ---- 3: Grams on calib-gen and refinement, v2c's settings; capture group 2 while group 1 is refined -----------------
capture() { LAYERS="$1" CALIB=calib-gen.txt CHUNKS=400 GSUF=-gen sh scripts/gram-gu.sh > "$L/gram-gu-$(tag "$1")-gen.out" 2>&1; }
refine() { # layers
    out=$(rfile "$1"); gd="$GR/gu-$(tag "$1")-gen"; t=$(tag "$1")-gen
    if [ ! -f "$out.json" ]; then
        [ -f "$gd/done" ] || { step "STOP: $gd/done missing"; exit 1; }
        step "refine $1 on calib-gen (CPU lock, 4 workers)"; cpu_take
        n=0
        until $PY scripts/refine-codes.py --quant $INIT --bf16 $BF --grams "$gd" --layers $1 --sweeps 4 --tol 1e-4 \
            --shrink 0.1 --min-tokens 2304 --workers 4 --out "$out" > "$L/refine-a26-$t.log" 2>&1; do
            grep -q 'STOP: memory_pressure' "$L/refine-a26-$t.log" && [ $n -lt 30 ] || { step "FAIL: $L/refine-a26-$t.log"; exit 1; }
            n=$((n + 1)); step "memory low, retry $n in 60 s"; sleep 60; mem_wait
        done
        $PY scripts/v2r-check.py group "$out" $INIT "$gd" $1 > "$L/a26-check-$t.txt"
        # code audit (diagnostic, about 1 min per layer): UD, v2c-A and this refinement under the calib-gen Gram, which
        # v2c-A never saw; it decides nothing in this amendment
        $PY scripts/gram-error.py --grams "$gd" --layers $1 --reg 0.1 --ours $INIT --extra v2cA=$M/v2c-A.gguf \
            --extra a26=$out --tsv results/a26/audit-$t.tsv --md results/a26/audit-$t.md > "$L/a26-audit-$t.log" 2>&1 \
            || step "code audit failed (diagnostic only): $L/a26-audit-$t.log"
        cpu_give; cat "$L/a26-check-$t.txt"
    fi
    rm -rf "$gd"
}
if ! all_refined; then
    [ -f "$(rfile "$G1").json" ] || capture "$G1"
    cap=""; [ -f "$(rfile "$G2").json" ] || { capture "$G2" & cap=$!; }
    refine "$G1"
    [ -n "$cap" ] && wait $cap
    refine "$G2"
fi
all_refined || { step "STOP: a refined group is missing"; exit 1; }
# chunks actually used by each capture (the Grams must come from 400 chunks)
grep -h "chunks" $L/gram-gu-*-gen.log 2>/dev/null | tail -4 > results/a26/capture-chunks.txt || true
if [ -f scripts/a27-pilot.sh ]; then step "refinement done; BF16 and starting codes kept for scripts/a27-pilot.sh"
else rm -f $BF $INIT; step "refinement done; BF16 and starting codes deleted"; fi

# ---- 4: the pilot file on DV ----------------------------------------------------------------------------------------
n=a26-gen
dv_done() { for d in python javascript german english math; do done_log $L/ppl-dv-$d-$1-P3.log || return 1; done; }
if ! dv_done $n; then
    if [ ! -f $M/$n.gguf ]; then
        step "splice $n (CPU lock)"; cpu_take
        set -f
        $PY scripts/splice.py $M/v2c-A.gguf $M/tmp/$n.part.gguf \
            --take "$(rfile "$G1")" '^blk\.(6|7|8|12)\.ffn_gate_up_exps\.weight$' \
            --take "$(rfile "$G2")" '^blk\.(15|16|20|21)\.ffn_gate_up_exps\.weight$' --verify > $L/splice-$n.json
        set +f
        cpu_give; mv $M/tmp/$n.part.gguf $M/$n.gguf
    fi
    [ "$(stat -f %z $M/$n.gguf)" = "$(stat -f %z $M/v2c-A.gguf)" ] || { step "STOP: $n bytes differ from v2c-A"; exit 1; }
    NAMES=$n sh scripts/dv-score.sh
fi
rm -f $M/$n.gguf
$PY analysis/a26.py > results/a26/a26.md
cat results/a26/a26.md
step "a26 done"
