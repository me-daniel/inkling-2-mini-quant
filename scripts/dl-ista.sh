#!/bin/sh
# Resumable download of ISTA-DASLab's GSQ-RCO IQ2_S (revision f0da109, 8,975,863,424 B, sha256 in results/a18/ista-sha256.txt),
# deleted after amendment 18; back for its first chat scores (5 Dec). Retries until the size matches, then checks sha256.
cd "$(dirname "$0")/.."
F=models/rivals/ISTA-GSQ-RCO-IQ2_S.gguf
U=https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf
until [ "$(stat -f %z $F 2>/dev/null)" = 8975863424 ]; do
    curl -sSL -C - --retry 5 --retry-all-errors --speed-limit 1000 --speed-time 300 -o $F $U
    echo "[$(date '+%H:%M:%S')] curl exit $?, size $(stat -f %z $F)"; sleep 30
done
[ "$(shasum -a 256 $F | cut -d' ' -f1)" = 3a94bfe6e8f2741a438c0356fdc6a96ced55d453c3215e7b10a7bedcc470bd26 ] && ln -sf rivals/ISTA-GSQ-RCO-IQ2_S.gguf models/ista-IQ2_S.gguf && echo "sha256 OK"
