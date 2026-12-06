#!/bin/sh
# Amendment 33 task check, 9 GB tier only (CHANGELOG 6 Dec ~10:13: the owner dropped the 11.6 GB files from it).
# Battery B finishes UD-IQ2_XXS (battery-B.py resumes; F2 and Ora are done, ISTA-IQ2_S from 2 Dec), then BFCL multi-turn on four files.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
SPECS="UD-IQ2_XXS:models/UD-IQ2_XXS.gguf" sh scripts/battery-B.sh
for s in F2:c1-F2 ora:ora-2.6bpw UD-IQ2_XXS:UD-IQ2_XXS ista-IQ2_S:ista-IQ2_S; do sh scripts/bfcl-mt.sh ${s%%:*} models/${s#*:}.gguf; done
echo "[$(date '+%H:%M:%S')] task check done"
