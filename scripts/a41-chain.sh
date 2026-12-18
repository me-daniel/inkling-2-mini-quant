#!/bin/sh
# Amendment 41 (CHANGELOG 13 Dec): the 7.7 GB tier, first screen. a41-k1 = a35-full (UD-IQ2_XXS + our refined gate_up,
# BF16 loop tensors) with UD-IQ1_S's tensors at the 12 slots where UD-IQ1_S's layout differs (down 5 8 11 17 18 19,
# gate_up 10 17 19 21 22 23, with their .scale), 7,707,669,952 B. Against both 7.76 GB rivals, UD-IQ1_S and Ora 2.4bpw.
# Selection sets only (Mt, DV x5); nothing here goes on a card. Mt first for all three, then DV domain by domain.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
PY=".venv/bin/python -I"; step() { echo "[$(date '+%H:%M:%S')] $*"; }
F="a41-k1 UD-IQ1_S ora-2.4bpw"
J=""; for f in $F; do J="$J|$f Mt"; done
for d in german english math python javascript; do for f in $F; do J="$J|$f DV-$d"; done; done
IFS='|'; set -- ${J#|}; unset IFS
sh scripts/gpuq.sh "$@"
$PY analysis/a33.py > results/a33/a33.md
step "a41 screen done"
$HOME/GitHub/quants/quant-guide/tools/gpu-queue.sh done inkling || :  # end of our block
