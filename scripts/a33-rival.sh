#!/bin/sh
# Amendment 33 path check, comparators (descriptive): abenzerps/Inkling-2-Mini-GSQ-RCO-GGUF at revision 1521075
# (Inkling-2-Mini-GSQ-RCO-IQ2_XS.gguf, ISTA's GSQ-RCO method, 8,476,859,744 bytes, sha256 c3cde616... from the repo's
# SHA256SUMS.txt) on DV and M in idle GPU time, after the download (logs/dl-abenzerps.log) ends. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
F=models/rivals/abenzerps-GSQ-RCO-IQ2_XS.gguf; N=abenzerps-IQ2_XS
while pgrep -f "curl .*abenzerps-GSQ-RCO-IQ2_XS" > /dev/null; do sleep 60; done
[ "$(stat -f %z $F)" = 8476859744 ] || { echo "STOP: size $(stat -f %z $F)"; exit 1; }
[ "$(shasum -a 256 $F | cut -d' ' -f1)" = c3cde616af54825246ba858a1f5b8ba8e62d201ce48cfd59a016e1460c5e8ff3 ] || { echo "STOP: sha256"; exit 1; }
[ -e models/$N.gguf ] || ln -s rivals/abenzerps-GSQ-RCO-IQ2_XS.gguf models/$N.gguf
sh scripts/gpuq.sh "$N M" "$N DV-python" "$N DV-javascript" "$N DV-german" "$N DV-english" "$N DV-math"
