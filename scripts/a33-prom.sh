#!/bin/sh
# Amendment 33, rank 2 (CHANGELOG 5 Dec): gate_up of layers 7 and 12 as IQ2_XS, refined start-only on the summed
# mixc+gen Grams of batch 0 (start codes from models/tmp/q-prom.gguf). The splice onto the final file comes later.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
out=models/refined/a33-prom-7-12.gguf; G=models/grams/gu-7-10-12-15
[ -f $out.ok ] && exit 0
VECLIB_MAXIMUM_THREADS=2 nice -n 19 .venv/bin/python -I scripts/refine-codes.py --quant models/tmp/q-prom.gguf \
    --bf16 models/Inkling-2-Mini-BF16.gguf --grams $G-mixc,$G-gen --layers 7 12 --sweeps 0 --tol 1e-4 --shrink 0.1 \
    --min-tokens 2304 --workers 6 --init ldlq --no-gain-guard --out $out > logs/refine-a33-prom-7-12.log 2>&1 &
p=$!; sh scripts/yield-watch.sh $p >> logs/yield-watch-prom.log 2>&1 &
wait $p; touch $out.ok
