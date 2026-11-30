#!/bin/sh
# Addendum H amendment 27 (note 1): the stage-3 pilot. Needs the capture acceptance check to have passed
# (results/a27/e2e.txt). Per loop layer 6, 7, 8, 12, one run each: per-visit Grams of gate_up on the first 400 chunks of
# calib-mixc (v2c's text) with cand at P = 3 (patched vendor/llama.cpp-vg), then analysis/a27_combine.py writes arm C
# (M = sum G_p + 2 sum C_pq) and control A' (sum G_p) in the pooled format and the raw files are deleted. Both are
# refined from v2a's starting codes with v2c's settings, spliced into v2c-A and scored on DV, unless A' reproduces
# v2c-A's tensors byte for byte (then v2c-A's score stands for it). Note 2 adds the descriptive arm W (visit weights
# 1, 1/sqrt 2, 1/2 with cross terms) from the same capture, refined and scored the same way. Note 4 adds two optimizer
# arms on A''s Grams: L (--init ldlq, gain floor kept) and Lu (--init ldlq --no-gain-guard). analysis/a27.py writes
# results/a27/a27.md. Resumes.
set -eu
# note 6 (30 Nov, Sol review): deferred, no capture or refinement until note 6's condition; remove this line to run
echo "a27 pilot deferred (CHANGELOG amendment 27 note 6)"; exit 0
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; VG=vendor/llama.cpp-vg/build/bin/llama-imatrix
M=models; L=logs; R=$M/refined; GR=$M/grams; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; INIT=$M/tmp/a26-init.gguf
LAYERS="6 7 8 12"; RX="6|7|8|12"; GC=$GR/a27-C; GA=$GR/a27-A; GW=$GR/a27-W
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
free_gb() { df -g "$M" | awk 'NR==2{print $4}'; }
dv_done() { for d in python javascript german english math; do done_log $L/ppl-dv-$d-$1-P3.log || return 1; done; }
mkdir -p results/a27 $R $M/tmp $GC $GA $GW
LOCK=$M/tmp/a27-pilot.lock  # one pilot at a time, from the checkpoint checks through cleanup
mkdir "$LOCK" 2>/dev/null || { step "STOP: $LOCK exists (another pilot running, or remove it after a crash)"; exit 1; }
trap 'rmdir "$LOCK"' EXIT

grep -q '^e2e check: OK' results/a27/e2e.txt || { step "STOP: the capture acceptance check has not passed"; exit 1; }
while pgrep -f 'scripts/a2[56]\.sh|kld-precision-check' > /dev/null; do sleep 60; done

# ---- 1: per-visit capture and combination, one layer per run -------------------------------------------------------
for l in $LAYERS; do
    w=blk.$l.ffn_gate_up_exps.weight
    [ -f $GC/blk.$l.done ] && continue
    D=$GR/a27-vis-$l
    if [ ! -f $D/done ]; then
        rm -rf "${D:?}"; mkdir -p $D  # a fresh directory for every capture attempt
        [ "$(free_gb)" -ge 40 ] || { step "STOP: under 40 GB free for layer $l's capture"; exit 1; }
        step "capture layer $l per visit (GPU lock)"; mem_wait; gpu_take
        GRAM_DIR=$D GRAM_MATCH="^blk\\.$l\\.ffn_gate_up_exps\\.weight\$" GRAM_VISITS=3 $VG -m $M/cand.gguf -f data/calib-mixc.txt \
            --chunks 400 -c 512 -ngl 99 --parse-special --override-kv "inkling2_loop.loop.count=int:3" -o $D/imatrix.gguf \
            > $L/a27-capture-$l.log 2>&1 || { gpu_give; step "FAIL: $L/a27-capture-$l.log"; exit 1; }
        gpu_give
        grep -q "computing over 400 chunks" $L/a27-capture-$l.log || { step "STOP: layer $l capture did not use 400 chunks"; exit 1; }
        touch $D/done
    fi
    step "combine layer $l (CPU lock)"; cpu_take
    $PY analysis/a27_combine.py $D $l $GC $GA --w $GW > $L/a27-combine-$l.log 2>&1 || { cpu_give; step "FAIL: $L/a27-combine-$l.log"; exit 1; }
    cpu_give; cat $L/a27-combine-$l.log
    rm -rf "${D:?}"
done
touch $GC/done $GA/done $GW/done

# ---- 2: refine both arms with v2c's settings; an arm is done only after its check passed ---------------------------
for arm in C A; do  # note 5: W deferred, L and Lu moved to amendment 28
    out=$R/a27-$arm-6-7-8-12.gguf; gd=$GR/a27-$arm; extra=""
    case $arm in L) gd=$GA; extra="--init ldlq";; Lu) gd=$GA; extra="--init ldlq --no-gain-guard";; esac
    [ -f $out.ok ] && continue
    [ -f $BF ] && [ -f $INIT ] || { step "STOP: $BF or $INIT missing (amendment 26 keeps them for this pilot)"; exit 1; }
    rm -f $out $out.json
    step "refine arm $arm (CPU lock, 4 workers)"; cpu_take
    n=0
    until $PY scripts/refine-codes.py --quant $INIT --bf16 $BF --grams $gd --layers $LAYERS --sweeps 4 --tol 1e-4 \
        --shrink 0.1 --min-tokens 2304 --workers 4 $extra --out $out > $L/refine-a27-$arm.log 2>&1; do
        grep -q 'STOP: memory_pressure' $L/refine-a27-$arm.log && [ $n -lt 30 ] || { cpu_give; step "FAIL: $L/refine-a27-$arm.log"; exit 1; }
        n=$((n + 1)); step "memory low, retry $n in 60 s"; sleep 60; mem_wait
    done
    ok=""; [ $arm = Lu ] && ok="--no-guard-ok"
    $PY scripts/v2r-check.py group $out $INIT $gd $LAYERS $ok > $L/a27-check-$arm.txt 2>&1 || { cpu_give; step "FAIL: $L/a27-check-$arm.txt"; exit 1; }
    cpu_give; cat $L/a27-check-$arm.txt
    touch $out.ok
done

# code audit (diagnostic): UD, v2c-A and both arms under the pooled calib-mixc Gram (A', v2c-A's own training text)
[ -f results/a27/audit.md ] || { cpu_take; $PY scripts/gram-error.py --grams $GA --layers $LAYERS --reg 0.1 --ours $INIT \
    --extra v2cA=$M/v2c-A.gguf --extra C=$R/a27-C-6-7-8-12.gguf --extra A=$R/a27-A-6-7-8-12.gguf --min-free 20 \
    --tsv results/a27/audit.tsv --md results/a27/audit.md > $L/a27-audit.log 2>&1 || step "code audit failed (diagnostic only)"; cpu_give; }

# ---- 3: does A' reproduce v2c-A's tensors? ---------------------------------------------------------------------------
$PY -c "
from gguf import GGUFReader
want = {f'blk.{l}.ffn_gate_up_exps.weight' for l in (6, 7, 8, 12)}
a = {t.name: t for t in GGUFReader('$R/a27-A-6-7-8-12.gguf').tensors if t.name in want}
b = {t.name: t for t in GGUFReader('$M/v2c-A.gguf').tensors if t.name in want}
same = [n for n in sorted(want) if n in a and n in b and a[n].tensor_type == b[n].tensor_type and a[n].data.tobytes() == b[n].data.tobytes()]
print('identical:', len(same), 'of 4', ' '.join(same))
" > results/a27/a-prime-bytes.txt
cat results/a27/a-prime-bytes.txt
NAMES="a27-C"; grep -q '^identical: 4 of 4' results/a27/a-prime-bytes.txt || NAMES="$NAMES a27-A"

# ---- 4: splice and score -----------------------------------------------------------------------------------------------
for n in $NAMES; do
    dv_done $n && continue
    if [ ! -f $M/$n.gguf ]; then
        rm -f $L/ppl-dv-*-$n-P3.log  # scores of an earlier build of this name never count
        step "splice $n (CPU lock)"; cpu_take; set -f
        $PY scripts/splice.py $M/v2c-A.gguf $M/tmp/$n.part.gguf --take $R/$n-6-7-8-12.gguf "^blk\\.($RX)\\.ffn_gate_up_exps\\.weight\$" \
            --verify > $L/splice-$n.json
        set +f; cpu_give; mv $M/tmp/$n.part.gguf $M/$n.gguf
    fi
    [ "$(stat -f %z $M/$n.gguf)" = "$(stat -f %z $M/v2c-A.gguf)" ] || { step "STOP: $n bytes differ from v2c-A"; exit 1; }
    shasum -a 256 $M/$n.gguf >> results/a27/sha256.txt
    NAMES=$n sh scripts/dv-score.sh
done
$PY analysis/a27.py > results/a27/a27.md.part && mv results/a27/a27.md.part results/a27/a27.md
cat results/a27/a27.md
pgrep -f 'scripts/a28\.sh' > /dev/null || rm -f $BF $INIT  # a28 needs both until its refinement is done
step "a27 pilot done"
