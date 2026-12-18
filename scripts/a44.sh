#!/bin/sh
# Amendment 44 (CHANGELOG 15 Dec): the 7.7 GB tier, reopened (Daniel: "optional build an even more efficient 7.7GB one";
# compute manager, Mac GPU free). Guide: Neon 13 Dec (reviews/2026-12-13-7g-neon.md). Selection sets only.
#   A  a44-att = UD-IQ1_S + loop-control tensors as BF16 (bit-exact) + 35 attention tensors to Q8_0 from our Q8_0
#      reference (scripts/a44-att.py, 54.4 MB), at least 1 MB under Ora 2.4bpw. Scored on Mt and DV x5.
#      Base for B: a44-att if it is no worse than UD-IQ1_S by more than 0.5% on either set (G <= 1.005), else a44-u0
#      (the same without the attention change).
#   B  Grams of every layer's gate_up on c3-dn's forward (cand.gguf is gone), three sources at 150 chunks each
#      (calib-mixc, calib-gen, tools-A), quarters of 6 layers; the next quarter captures while the current one refines
#      (scripts/refine-codes.py from the base's own codes, .scale folded, one sweep, as a35-full; experts under 2,304
#      Gram tokens stay as they are). a44-ref = base with the refined gate_up. Scored on Mt and DV x5.
# Resumable. Ends with gpu-queue.sh done inkling.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"; N=a44; CH=${CH:-150}
RES=$HOME/GitHub/quants/quant-guide/tools/disk-reserve.sh; Q=$HOME/GitHub/quants/quant-guide/tools/gpu-queue.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
. scripts/gpu-lock.sh
ORA=7764270688
sets() { echo "$1 Mt|$1 DV-german|$1 DV-english|$1 DV-math|$1 DV-python|$1 DV-javascript"; }
score() { IFS='|'; set -- $(sets $1); unset IFS; sh scripts/gpuq.sh "$@"; $PY analysis/a33.py > results/a33/a33.md; }
G() {  # NAME REF SET(DV|Mt): G of NAME / REF from results/a33/a33.md (DV table first, then the Mt table)
    $PY - "$1" "$2" "$3" <<'EOF'
import re, sys
n, r, s = sys.argv[1:]; t = open("results/a33/a33.md").read()
part = t.split("Set Mt, paired")[1] if s == "Mt" else t.split("Set M, paired")[0]
m = re.search(r"\| " + re.escape(f"{n} / {r}") + r" \| ([0-9.]+)", part); print(m[1] if m else "nan")
EOF
}
size_ok() { [ $(stat -f %z $1) -le $ORA ] || { step "FAIL: $1 is over Ora 2.4bpw's $ORA B"; exit 1; }; }
$Q first inkling || :

# --- A
if [ ! -f $M/$N-att.gguf ]; then
    step "A: build"
    [ -f $M/tmp/ud1-loop-bf16.gguf ] || $PY scripts/bf16-loop.py $M/UD-IQ1_S.gguf $M/tmp/ud1-loop-bf16.gguf
    RX=$($PY scripts/a44-att.py 2> $L/a44-att.txt)
    $RES 9 inkling-a44-att $PY scripts/splice.py $M/UD-IQ1_S.gguf $M/tmp/$N-att.part.gguf \
        --take $M/tmp/ud1-loop-bf16.gguf '^blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight$' \
        --take $M/Inkling-2-Mini-Q8_0.gguf "$RX" --verify > $L/splice-$N-att.json
    mv $M/tmp/$N-att.part.gguf $M/$N-att.gguf; size_ok $M/$N-att.gguf
    shasum -a 256 $M/$N-att.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
score $N-att
gm=$(G $N-att UD-IQ1_S Mt); gd=$(G $N-att UD-IQ1_S DV)
step "A: $N-att / UD-IQ1_S Mt $gm, DV $gd"
if awk -v a=$gm -v b=$gd 'BEGIN{exit !(a <= 1.005 && b <= 1.005)}'; then BASE=$M/$N-att.gguf; else
    BASE=$M/$N-u0.gguf
    [ -f $BASE ] || { $RES 9 inkling-a44-u0 $PY scripts/splice.py $M/UD-IQ1_S.gguf $M/tmp/$N-u0.part.gguf \
        --take $M/tmp/ud1-loop-bf16.gguf '^blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight$' --verify > $L/splice-$N-u0.json
        mv $M/tmp/$N-u0.part.gguf $BASE; }
fi
step "A done: base for B is $BASE"

# --- B (as scripts/a35-full.sh, without its Fc-generation pauses)
Q1="0 1 2 3 4 5"; Q2="6 7 8 9 10 11"; Q3="12 13 14 15 16 17"; Q4="18 19 20 21 22 23"
qs() { eval echo \$Q$1; }
acc() { echo $M/grams/$N-q$1; }
capture() {
    ly=$(qs $1); tag=$(echo $ly | tr ' ' '-')
    for s in mixc:calib-mixc.txt gen:calib-gen.txt tools:tools-A.txt; do
        n=${s%%:*}; f=${s#*:}
        [ -e $(acc $1)/merged-gu-$tag-$N$n ] && continue
        step "q$1 Grams: $n"
        $RES 17 inkling-a44-gram env GRAM_MODEL=$ROOT/$M/c3-dn.gguf LAYERS="$ly" CALIB=$f CHUNKS=$CH GSUF=-$N$n sh scripts/gram-gu.sh > /dev/null
        $PY scripts/gram-sum.py $(acc $1) $M/grams/gu-$tag-$N$n
    done
}
refine() {
    [ -f $R/$N-q$1.gguf ] && return 0
    tag=$(qs $1 | tr ' ' '-')
    for n in mixc gen tools; do [ -e $(acc $1)/merged-gu-$tag-$N$n ] || { step "FAIL: q$1 $n Grams not merged"; exit 1; }; done
    touch $(acc $1)/done
    mem_wait
    step "q$1 refine: layers $(qs $1)"
    nice -n 19 $PY scripts/refine-codes.py --quant $BASE --grams $(acc $1) --layers $(qs $1) \
        --init quant --sweeps 1 --no-gain-guard --workers 6 --out $R/$N-q$1.gguf > $L/refine-$N-q$1.log 2>&1
}
if [ ! -f $M/$N-ref.gguf ]; then
    [ -f $R/$N-q1.gguf ] || capture 1
    for k in 1 2 3 4; do
        cp=
        if [ $k -lt 4 ] && [ ! -f $R/$N-q$((k + 1)).gguf ]; then (sleep 120; capture $((k + 1))) & cp=$!; fi
        rc=0; refine $k || rc=$?
        [ -z "$cp" ] || wait $cp
        [ $rc -eq 0 ] || exit $rc
        rm -rf $(acc $k)
    done
    step "B: splice"
    T=""; for k in 1 2 3 4; do T="$T --take $R/$N-q$k.gguf ^blk\.($(qs $k | tr ' ' '|'))\.ffn_gate_up_exps\.weight\$"; done
    $RES 9 inkling-a44-ref $PY scripts/splice.py $BASE $M/tmp/$N-ref.part.gguf $T --verify > $L/splice-$N-ref.json
    mv $M/tmp/$N-ref.part.gguf $M/$N-ref.gguf; size_ok $M/$N-ref.gguf
    shasum -a 256 $M/$N-ref.gguf | sed "s|$M/||" >> results/a33/sha256.txt
fi
score $N-ref
step "B: $N-ref / UD-IQ1_S Mt $(G $N-ref UD-IQ1_S Mt), DV $(G $N-ref UD-IQ1_S DV); / Ora 2.4 Mt $(G $N-ref ora-2.4bpw Mt), DV $(G $N-ref ora-2.4bpw DV)"
rm -f $M/tmp/ud1-loop-bf16.gguf
$Q done inkling || :
step "a44 done"
