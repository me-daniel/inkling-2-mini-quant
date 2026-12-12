#!/bin/sh
# Yield the GPU to the Qwen4 abliteration session (7 Dec): let a30-r's battery finish (or stop it at 01:15; it resumes
# per item), then stop the v1.3 chain before UD-IQ3_XXS starts, so the GPU lock is released.
cd "$(dirname "$0")/.."
while kill -0 70725 2>/dev/null && [ "$(date +%H%M)" -lt 0115 ]; do sleep 5; done
kill 79390 70699 2>/dev/null
pkill -f 'battery-B.py' ; pkill -f 'llama-server -m models/(a30-r|UD-IQ3_XXS)'
sleep 5
echo "[$(date +%T)] a30-r items: $(wc -l < results/battery/B-a30-r.jsonl); lock holders: $(lsof ~/GitHub/.gpu.lock 2>/dev/null | awk 'NR>1{print $2}' | tr '\n' ' ')"
