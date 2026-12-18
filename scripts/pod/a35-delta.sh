#!/bin/sh
# a35-full as public UD-IQ2_XXS plus a small delta (CHANGELOG 17 Dec): a35-full = UD-IQ2_XXS with its loop-control
# tensors as BF16 (scripts/bf16-loop.py, bit-exact) and refined gate_up codes. BASE = that BF16-loop splice of UD, which
# has a35-full's exact layout, so a35-full XOR BASE is zero except in the changed gate_up bytes (0.854 of 4.29 GB).
#   sh scripts/pod/a35-delta.sh make  UD.gguf A35.gguf DELTA.zst   (Mac)
#   sh scripts/pod/a35-delta.sh apply UD.gguf DELTA.zst OUT.gguf    (pod; stops unless sha256 = a35-full's)
# PY: a python with numpy and gguf-py (default .venv/bin/python -I).
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python -I}; SHA=4d428519af1b81f853f1d355d5c9eb2a0cadc675ff0e9fd6de89f9ae4e3df7d1
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
mode=$1 ud=$2; B=models/tmp/a35-base.gguf; mkdir -p models/tmp
if [ ! -f $B ]; then
    $PY scripts/bf16-loop.py $ud models/tmp/ud-loop-bf16.gguf
    $PY scripts/splice.py $ud $B.part --take models/tmp/ud-loop-bf16.gguf '^blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight$' --verify > /dev/null
    mv $B.part $B; rm -f models/tmp/ud-loop-bf16.gguf
fi
case $mode in
make)  $PY scripts/pod/xorstream.py $3 $B | zstd -q -15 -T0 -o $4; sha $4 ;;
apply) zstd -q -dc $3 | $PY scripts/pod/xorstream.py - $B > $4.part
       [ "$(sha $4.part)" = $SHA ] || { echo "STOP: rebuilt a35-full sha256 mismatch"; exit 1; }
       mv $4.part $4; echo "a35-full rebuilt, sha256 ok" ;;
*) echo "usage: make|apply"; exit 2 ;;
esac
