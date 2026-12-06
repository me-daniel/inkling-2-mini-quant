#!/bin/sh
# Resumable download of the abenzerps rival (revision 1521075, 8,476,859,744 B); retries until the size matches.
# The first plain curl died silently at 07:53 on 4 Dec, so this loops.
cd "$(dirname "$0")/.."
F=models/rivals/abenzerps-GSQ-RCO-IQ2_XS.gguf
U=https://huggingface.co/abenzerps/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/1521075ea92562d1f589b664cbea60720a1bf563/Inkling-2-Mini-GSQ-RCO-IQ2_XS.gguf
until [ "$(stat -f %z $F 2>/dev/null)" = 8476859744 ]; do
    curl -sSL -C - --retry 5 --retry-all-errors --speed-limit 1000 --speed-time 300 -o $F $U
    echo "[$(date '+%H:%M:%S')] curl exit $?, size $(stat -f %z $F)"; sleep 30
done
