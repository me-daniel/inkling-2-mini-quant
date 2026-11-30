ROLE: you review a BUILD PIPELINE for bugs that would make the produced model file differ from its description, or make its score misleading. Reply in at most 8 numbered points, each labelled measured, inference or guess, most severe first. "No bug found" is a fine answer for a point. Do not restate the script.

Description: a GGUF (looped MoE, 24 layers, fused gate_up expert tensor per layer) is rebuilt from a base file B by replacing the gate_up tensors of 22 layers with re-optimized codes. Each re-optimized tensor starts from llama-quantize codes (same imatrix, same per-layer types as B), keeps llama-quantize's block scales, and runs an error-feedback initialization plus coordinate-descent sweeps per expert on that layer's per-expert input Gram (captured on calibration text), without a gain floor. Layers 6 and 7 come from an earlier run with identical settings. The result must have B's exact bytes and differ only in these 22 tensors; it is then scored (KL to a reference) on a development set.

Measured after the build: 724 tensors, exactly the 22 expected ones differ byte-wise from B, no type or shape change, every fp16 block scale identical to B's, 97-100% of 256-weight blocks changed per tensor; same file size as B. A per-group check script passed for every group (types, shapes, bytes, scale bits, experts under the token threshold left unchanged).

Possible concerns you may weigh: the capture of group i+1 runs in the background while group i is refined; Grams are deleted after refinement; resumption after a crash; the shell regex passing; set -e behaviour in loops and && lists; the base B's own layers 6 and 7 vs the earlier run's start; whether calibration text could overlap the development set (the calibration text is a mix of web text and code, the development set is 2025+ code files, new Wikipedia articles and arXiv papers).

The pipeline script:
```sh
#!/bin/sh
# Addendum H amendment 30: the full rebuild with the error-feedback start (amendment 28 note 2's rule). Every refinable
# gate_up of the best file a25-c1 (IQ2_S 1, 2, 3, 5, 6, 7, 18; IQ3_XXS 8-17, 19-23; 0 and 4 have types the refiner does
# not handle and stay) is refined with --init ldlq --no-gain-guard on calib-mixc Grams (400 chunks, as v2c), from v2a's
# starting codes at a25-c1's types and v2c's settings. 6 and 7 come from arm Lm (same type, Grams, start and settings).
# File a30-r = a25-c1 with these 22 tensors, same bytes, scored on DV; analysis/a30.py writes results/a30/a30.md.
# Grams of group i+1 are captured on the GPU while group i is refined; each group's Grams are deleted once refined.
# The file is kept for the fresh test. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; R=$M/refined; GR=$M/grams; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; INIT=$M/tmp/a30-init.gguf; BASE=a25-c1; N=a30-r
LM=$R/a28-Lm-6-7-8-12-mixc.gguf
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
dv_done() { for d in python javascript german english math; do done_log $L/ppl-dv-$d-$1-P3.log || return 1; done; }
tag() { echo "$1" | tr ' ' '-'; }
G0="8 12"; G1="9 10 11 13"; G2="14 15 16 17"; G3="1 2 3 5"; G4="18 19 20 21"; G5="22 23"
rfile() { echo "$R/a30-$(tag "$1").gguf"; }
gdir() { [ "$1" = "$G0" ] && echo "$GR/gu-6-7-8-12-mixc" || echo "$GR/gu-$(tag "$1")-mixc"; }
mkdir -p results/a30 $M/tmp
[ -f $BF ] && [ -f $LM.ok ] && [ -f $M/$BASE.gguf ] || { step "STOP: BF16, arm Lm or $BASE missing"; exit 1; }

capture() { [ -f "$(gdir "$1")/done" ] || LAYERS="$1" CALIB=calib-mixc.txt CHUNKS=400 GSUF=-mixc sh scripts/gram-gu.sh > "$L/gram-gu-$(tag "$1")-mixc.out" 2>&1; }

# ---- 1: starting codes at a25-c1's gate_up types (v2a's command otherwise), beside the first capture ---------------
cap=""
[ -f "$(rfile "$G1").ok" ] || { capture "$G1" & cap=$!; }
if [ ! -f $INIT ]; then
    step "starting codes at $BASE's gate_up types (CPU lock)"; mem_wait; cpu_take
    nice -n 5 $BIN/llama-quantize --imatrix $M/ggml-org/imatrix.gguf \
        --tensor-type 'blk\.0\.ffn_gate_up_exps=iq2_xxs' --tensor-type 'blk\.4\.ffn_gate_up_exps=iq2_xs' \
        --tensor-type 'blk\.(1|2|3|5|6|7|18)\.ffn_gate_up_exps=iq2_s' \
        --tensor-type 'blk\.(8|9|10|11|12|13|14|15|16|17|19|20|21|22|23)\.ffn_gate_up_exps=iq3_xxs' \
        --tensor-type 'ffn_down_exps=iq4_nl' --token-embedding-type q4_k --output-tensor-type q5_k \
        $BF $INIT.part Q6_K > $L/quant-a30-init.log 2>&1
    cpu_give; mv $INIT.part $INIT
fi
$PY - $INIT $M/$BASE.gguf <<'EOF'
import sys, gguf
def types(f): return {x.name: x.tensor_type.name for x in gguf.GGUFReader(f).tensors if x.name.endswith("ffn_gate_up_exps.weight")}
a, b = types(sys.argv[1]), types(sys.argv[2])
assert a == b, {k: (a[k], b.get(k)) for k in a if a[k] != b.get(k)}
print("starting-code gate_up types equal a25-c1's")
EOF

# ---- 2: refine group by group; capture the next group meanwhile ----------------------------------------------------
refine() { # layers
    out=$(rfile "$1"); gd=$(gdir "$1"); t=$(tag "$1")
    if [ ! -f "$out.ok" ]; then
        [ -f "$gd/done" ] || { step "STOP: $gd/done missing"; exit 1; }
        rm -f "$out" "$out.json"
        step "refine $1 (CPU lock, 4 workers)"; mem_wait; cpu_take
        n=0
        until $PY scripts/refine-codes.py --quant $INIT --bf16 $BF --grams "$gd" --layers $1 --sweeps 4 --tol 1e-4 \
            --shrink 0.1 --min-tokens 2304 --workers 4 --init ldlq --no-gain-guard --out "$out" > "$L/refine-a30-$t.log" 2>&1; do
            grep -q 'STOP: memory_pressure' "$L/refine-a30-$t.log" && [ $n -lt 30 ] || { cpu_give; step "FAIL: $L/refine-a30-$t.log"; exit 1; }
            n=$((n + 1)); step "memory low, retry $n in 60 s"; sleep 60; mem_wait
        done
        $PY scripts/v2r-check.py group "$out" $INIT "$gd" $1 --no-guard-ok > "$L/a30-check-$t.txt" 2>&1 || { cpu_give; step "FAIL: $L/a30-check-$t.txt"; exit 1; }
        cpu_give; cat "$L/a30-check-$t.txt"; touch "$out.ok"
    fi
    rm -rf "$gd"
}
prev="$G0"
for g in "$G1" "$G2" "$G3" "$G4" "$G5" ""; do
    if [ -z "$cap" ] && [ -n "$g" ] && [ ! -f "$(rfile "$g").ok" ]; then capture "$g" & cap=$!; fi
    refine "$prev"
    [ -n "$cap" ] && { wait $cap || { step "FAIL: capture of $g"; exit 1; }; cap=""; }
    prev=$g
    [ -z "$g" ] && break
done
rm -f $INIT

# ---- 3: splice into a25-c1, check bytes, score on DV ----------------------------------------------------------------
if ! dv_done $N; then
    if [ ! -f $M/$N.gguf ]; then
        rm -f $L/ppl-dv-*-$N-P3.log
        T="--take $LM ^blk\\.(6|7)\\.ffn_gate_up_exps\\.weight\$"
        for g in "$G0" "$G1" "$G2" "$G3" "$G4" "$G5"; do
            T="$T --take $(rfile "$g") ^blk\\.($(echo "$g" | tr ' ' '|'))\\.ffn_gate_up_exps\\.weight\$"
        done
        step "splice $N (CPU lock)"; cpu_take; set -f
        $PY scripts/splice.py $M/$BASE.gguf $M/tmp/$N.part.gguf $T --verify > $L/splice-$N.json
        set +f; cpu_give; mv $M/tmp/$N.part.gguf $M/$N.gguf
    fi
    [ "$(stat -f %z $M/$N.gguf)" = "$(stat -f %z $M/$BASE.gguf)" ] || { step "STOP: $N bytes differ from $BASE"; exit 1; }
    shasum -a 256 $M/$N.gguf >> results/a30/sha256.txt
    NAMES=$N sh scripts/dv-score.sh
fi
$PY analysis/a30.py > results/a30/a30.md.part && mv results/a30/a30.md.part results/a30/a30.md
cat results/a30/a30.md
step "a30 done"
```
