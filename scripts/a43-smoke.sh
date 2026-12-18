#!/bin/sh
# Amendment 43 (CHANGELOG 15 Dec): smoke of BFCL multi-turn on Ora's harness (scripts/bfcl-inspect.sh), 10 cases per
# category (50) on Ora 2.6bpw, to measure hours per file and the longest prompt per category. Waits for the re-download
# and checks its sha256 against results/a33/sha256.txt, takes the queue head, hands it back when done.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
F=models/ora/Inkling-2-Mini-Ora-2.6bpw.gguf; Q=$HOME/GitHub/quants/quant-guide/tools/gpu-queue.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
until grep -q 'dl done' logs/dl-ora26.log 2>/dev/null; do sleep 30; done
[ "$(shasum -a 256 $F | cut -d' ' -f1)" = c301933ae1023faae1831c0fac38b0605a442d23cf98435de5505ab1b1e8bd3b ] || { step "FAIL: sha256"; exit 1; }
step "download verified"
$Q first inkling
until [ "$(head -1 $HOME/GitHub/.gpu.priority 2>/dev/null)" = inkling ] && /usr/bin/lockf -t 0 $HOME/GitHub/.gpu.lock true; do sleep 30; done
step "GPU ours"
sh scripts/bfcl-inspect.sh ora-2.6bpw-smoke $F 10
$Q done inkling || :
step "a43 smoke done"
