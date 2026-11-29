#!/bin/sh
# Amendment 25, third note (diagnostic, never shipped): the frozen candidate with UD's gate_up codes (and their .scale)
# in every layer where UD and the candidate store gate_up in the same type; the promoted layers keep ours. Scored on DV
# against the candidate and against UD (analysis/a25-donor.py -> results/a25/donor.md), then the file is deleted.
# Starts after amendment 25 has ended and amendment 26 has begun (so the other project's GPU window and the capture
# check keep their places); GPU and CPU through the shared locks.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; PY=".venv/bin/python -I"; UD=$M/UD-IQ3_XXS.gguf; n=a25-donor-gu
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
until [ -f results/a25/a25.md ] && ! pgrep -f 'scripts/a25\.sh' > /dev/null && [ $L/a26.out -nt results/a25/a25.md ]; do sleep 60; done
fz=$(sed -n 's/^Frozen: \(a25-c[0-9]\).*/\1/p' results/a25/a25.md)
[ -n "$fz" ] && [ -f $M/$fz.gguf ] || { step "no frozen candidate on disk; diagnostic skipped"; echo "skipped: no frozen candidate" > results/a25/donor.md; exit 0; }
echo "$fz" > results/a25/donor-base.txt
RX=$($PY -c "
from gguf import GGUFReader
u = {t.name: t.tensor_type for t in GGUFReader('$UD').tensors}
c = {t.name: t.tensor_type for t in GGUFReader('$M/$fz.gguf').tensors}
w = lambda l: f'blk.{l}.ffn_gate_up_exps.weight'
print('|'.join(str(l) for l in range(24) if u[w(l)] == c[w(l)]))")
echo "UD gate_up layers: $RX" >> results/a25/donor-base.txt
if [ ! -f $M/$n.gguf ]; then
    rm -f $L/ppl-dv-*-$n-P3.log
    step "splice $n on $fz (CPU lock)"; cpu_take; set -f
    $PY scripts/splice.py $M/$fz.gguf $M/tmp/$n.part.gguf --take $UD "^blk\\.($RX)\\.ffn_gate_up_exps\\.weight\$" \
        --add $UD "^blk\\.($RX)\\.ffn_gate_up_exps\\.scale\$" --verify > $L/splice-$n.json
    set +f; cpu_give; mv $M/tmp/$n.part.gguf $M/$n.gguf
fi
NAMES=$n sh scripts/dv-score.sh
$PY analysis/a25-donor.py "$fz" > results/a25/donor.md.part && mv results/a25/donor.md.part results/a25/donor.md
cat results/a25/donor.md
rm -f $M/$n.gguf
step "donor diagnostic done; $n deleted"
