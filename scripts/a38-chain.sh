#!/bin/sh
# 9 Dec slot order (compute manager): the verdict test first (scripts/a38-fix.sh: c2-att DV x5, then B2 at "low" and
# "none"), then Fc. Fc names are set again after the verdict (c2-att replaces c1-F2 if it holds).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
sh scripts/a38-fix.sh >> logs/a38-fix.log 2>&1
sh scripts/a36-fc-score.sh a35-full UD-IQ2_XXS ora-2.6bpw c2-att c1-F2 >> logs/a36-after.log 2>&1
