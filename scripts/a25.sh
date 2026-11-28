#!/bin/sh
# Addendum H amendment 25: (1) split of the gap to UD with donor tensors, (2) price list of own single edits on v2c-A,
# (3) v3 candidates by rule (analysis/a25.py select), (5) per-visit test of layer 6's promoted gate_up. All on DV
# against v2c-A. Starts after scripts/a24.sh has ended. Resumes; files are deleted after their DV score. Stops at a
# freeze: A4 (part 4) is built only after the owner has seen the result. Candidates are named a25-cN (c1 is the 8.9 GB
# release, whose DV logs exist), hashed at build, and the frozen one is kept.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; M=models; L=logs; R=$M/refined; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; Q8=$M/Inkling-2-Mini-Q8_0.gguf; UD=$M/UD-IQ3_XXS.gguf
SA=$M/tmp/a25-src-a.gguf; SB=$M/tmp/a25-src-b.gguf; RU=$R/a24-6-7-8-12.gguf
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
free_gb() { df -g "$M" | awk 'NR==2{print $4}'; }
gu() { echo "^blk\\.($1)\\.ffn_gate_up_exps\\.weight\$"; }

while pgrep -f 'scripts/a24\.sh' > /dev/null; do sleep 60; done
[ -f results/a24/b.md ] || { step "STOP: amendment 24 has no report"; exit 1; }
mkdir -p results/a25 $M/tmp

# ---- sources for the non-Q8_0 variants: v2a's command from a fresh BF16 ---------------------------------------------
quant() { # out output-type embedding-type
    [ -f $1 ] && return 0
    step "llama-quantize $1 (output $2, token_embd $3; CPU lock)"; cpu_take
    nice -n 5 $BIN/llama-quantize --imatrix $M/ggml-org/imatrix.gguf \
        --tensor-type 'blk\.0\.ffn_gate_up_exps=iq2_xxs' --tensor-type 'blk\.4\.ffn_gate_up_exps=iq2_xs' \
        --tensor-type 'blk\.(1|2|3|5|6|7|8|12|18)\.ffn_gate_up_exps=iq2_s' \
        --tensor-type 'blk\.(9|10|11|13|14|15|16|17|19|20|21|22|23)\.ffn_gate_up_exps=iq3_xxs' \
        --tensor-type 'ffn_down_exps=iq4_nl' --token-embedding-type $3 --output-tensor-type $2 \
        $BF $1.part Q6_K > $L/quant-$(basename $1 .gguf).log 2>&1
    cpu_give; mv $1.part $1
}
if [ ! -f $SA ] || [ ! -f $SB ]; then
    if [ ! -f $BF ]; then
        [ "$(free_gb)" -ge 90 ] || { step "STOP: under 90 GB free for the BF16 rebuild"; exit 1; }
        step "convert to BF16 (CPU lock)"; cpu_take
        .venv/bin/python vendor/llama.cpp/convert_hf_to_gguf.py $M/Inkling-2-Mini --outtype bf16 --outfile $BF.part > $L/convert-a25.log 2>&1
        cpu_give; mv $BF.part $BF
    fi
    quant $SA q4_k q3_k
    quant $SB q6_k q4_k
fi
rm -f $BF
# source check (descriptive): src-b's token_embd and src-a/src-b's attention should equal v2c-A's bytes if the recipe
# is reproduced from the fresh BF16
$PY - $SB $M/v2c-A.gguf <<'EOF' | tee results/a25/source-check.txt
import hashlib, sys, numpy as np, gguf
a, b = ({t.name: t for t in gguf.GGUFReader(p).tensors} for p in sys.argv[1:3])
h = lambda t: hashlib.sha256(np.asarray(t.data).view(np.uint8).tobytes()).hexdigest()
for n in ("token_embd.weight", "blk.6.attn_q.weight", "blk.20.attn_output.weight"):
    print(n, a[n].tensor_type.name, b[n].tensor_type.name, "same bytes" if h(a[n]) == h(b[n]) else "DIFFERENT bytes")
EOF

# ---- edits: name -> splice arguments on v2c-A -----------------------------------------------------------------------
args() {
    case $1 in
        g-att) echo "--take $UD ^blk\\.[0-9]+\\.attn_[a-z_]+\\.weight\$" ;;
        g-gu) echo "--take $UD $(gu '[0-9]+') --add $UD ^blk\\.[0-9]+\\.ffn_gate_up_exps\\.scale\$" ;;
        g-rest) echo "--take $UD ^(output|token_embd)\\.weight\$ --take $UD ^blk\\.(20|21|22|23)\\.ffn_down_exps\\.weight\$" ;;
        att-qgo) echo "--take $Q8 ^blk\\.[0-9]+\\.attn_(q|gate|output)\\.weight\$" ;;
        att-kvr) echo "--take $Q8 ^blk\\.[0-9]+\\.attn_(k|v|rel)\\.weight\$" ;;
        att-v) echo "--take $Q8 ^blk\\.([6-9]|1[0-7])\\.attn_v\\.weight\$" ;;
        out-q6) echo "--take $SB ^output\\.weight\$" ;;
        out-q4) echo "--take $SA ^output\\.weight\$" ;;
        emb-q3) echo "--take $SA ^token_embd\\.weight\$" ;;
        U) echo "--take $RU $(gu '6|7|8|12')" ;;
        U67) echo "--take $RU $(gu '6|7')" ;;
        U812) echo "--take $RU $(gu '8|12')" ;;
        U6) echo "--take $RU $(gu 6)" ;;
        *) return 1 ;;
    esac
}
build() { # name base extra-args...
    n=$1; base=$2; shift 2; [ -f $M/$n.gguf ] && return 0
    step "splice $n (CPU lock)"; cpu_take
    set -f; $PY scripts/splice.py $base $M/tmp/$n.part.gguf "$@" --verify > $L/splice-$n.json; set +f
    cpu_give; mv $M/tmp/$n.part.gguf $M/$n.gguf
    stat -f "%z $n" $M/$n.gguf >> results/a25/bytes.txt
    echo "$(shasum -a 256 $M/$n.gguf | cut -d' ' -f1) $n" >> results/a25/sha256.txt
}
dv_done() { for d in python javascript german english math; do done_log $L/ppl-dv-$d-$1-P3.log || return 1; done; }
edit() { # name edits... : v2c-A with the edits, scored on DV, deleted afterwards
    n=$1; shift; dv_done $n && return 0
    A=""; for e in "$@"; do x=$(args $e) || { step "STOP: unknown edit $e"; exit 1; }; A="$A $x"; done
    set -f; build $n $M/v2c-A.gguf $A; set +f
    NAMES=$n sh scripts/dv-score.sh; [ "${KEEP:-0}" = 1 ] || rm -f $M/$n.gguf
}

# ---- 1, 2: diagnostic and price list --------------------------------------------------------------------------------
for e in g-att g-gu g-rest att-qgo att-kvr att-v out-q6 out-q4 emb-q3 U67 U812; do edit e-$e $e; done

# ---- 3: candidates --------------------------------------------------------------------------------------------------
$PY analysis/a25.py select > results/a25/select.txt; cat results/a25/select.txt
i=0
while read -r edits; do i=$((i + 1)); KEEP=1 edit a25-c$i $edits; done < results/a25/select.txt
rm -f $SA $SB

# ---- 5: per-visit test (layer 6, slots 24 = pass 2, 36 = pass 3) ----------------------------------------------------
B0=$M/v2c-A.gguf; V6=$M/s-all.gguf
set -f; build s-all $B0 $(args U6); set +f
visit() { # name base slot-args...
    n=$1; dv_done $n && return 0; shift; build $n "$@"; NAMES=$n sh scripts/dv-score.sh; rm -f $M/$n.gguf
}
visit s-noop $B0 --slot $B0 6 24 --slot $B0 6 36
$PY analysis/a25.py noop || { step "STOP: the no-op slot build does not reproduce v2c-A"; exit 1; }
visit s-v1 $V6 --slot $B0 6 24 --slot $B0 6 36
visit s-v2 $B0 --slot $V6 6 24
visit s-v3 $B0 --slot $V6 6 36
dv_done s-all || NAMES=s-all sh scripts/dv-score.sh
rm -f $V6

$PY analysis/a25.py > results/a25/a25.md
cat results/a25/a25.md
# keep only the frozen candidate (the report's "Frozen: a25-cN" line); its hash is in results/a25/sha256.txt
fz=$(sed -n 's/^Frozen: \(a25-c[0-9]\).*/\1/p' results/a25/a25.md)
for f in $M/a25-c*.gguf; do [ "$f" = "$M/$fz.gguf" ] || rm -f "$f"; done
step "a25 done (frozen: ${fz:-none})"
