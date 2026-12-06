#!/bin/sh
# Amendment 33 G3 (p-mix, plan v3): gate_up input Grams of layers 7, 10, 12, 15 on the two halves of calib-gen
# (model-written chat in the template; data/calib-gen-A.txt = even conversations, train; calib-gen-B.txt = odd, held
# out), forward on cand.gguf at P = 3 like gu-7-10-12-15-mixc. Waits while ~/GitHub/.gpu.priority exists. About 35 min
# of GPU in all, 2 x 10.9 GB of Grams. If it takes the GPU lock while our own scoring job runs, that job yields and
# requeues (at most one job lost). Resumes.
set -eu
cd "$(dirname "$0")/.."
for h in A B; do
    while [ -e "$HOME/GitHub/.gpu.priority" ]; do sleep 60; done
    LAYERS="7 10 12 15" CALIB=calib-gen-$h.txt CHUNKS=400 GSUF=-gen$h KIND=gate_up sh scripts/gram-gu.sh
done
