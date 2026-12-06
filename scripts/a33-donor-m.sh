#!/bin/sh
# Amendment 33 path check, item 3 (descriptive): the M half of the donor split. m0rk-A with UD-IQ2_XXS's non-expert
# tensors (m0rk-A-udne) and with UD's 17 Q2_0 downs and their .scale (m0rk-A-uddn), scored on M in idle GPU time
# after scripts/a33-gpuq.sh. The two files are deleted once scored (rebuilt byte for byte by this script). Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
M=models; L=logs; PY=".venv/bin/python -I"; UD=$M/UD-IQ2_XXS.gguf; Q2='0|1|2|3|4|6|7|10|12|13|14|15|16|20|21|22|23'
. scripts/gpu-lock.sh
build() { # out args...
    out=$1; shift
    [ -f $M/$out.gguf ] || grep -q 'Mean *KLD' $L/ppl-final-$out-M-P3.log 2>/dev/null && return 0
    cpu_take
    $PY scripts/splice.py $M/m0rk-A.gguf $M/tmp/$out.part.gguf "$@" --verify > $L/splice-$out.json
    cpu_give; mv $M/tmp/$out.part.gguf $M/$out.gguf
    shasum -a 256 $M/$out.gguf | sed "s|$M/||" >> results/a33/sha256.txt
}
build m0rk-A-udne --take $UD '^(?!.*_exps\.).*$'
build m0rk-A-uddn --take $UD "^blk\.($Q2)\.ffn_down_exps\.weight\$" --add $UD "^blk\.($Q2)\.ffn_down_exps\.scale\$"
while pgrep -f "scripts/a33-gpuq.sh" > /dev/null; do sleep 60; done
sh scripts/gpuq.sh "m0rk-A-udne M" "m0rk-A-uddn M"
for n in m0rk-A-udne m0rk-A-uddn; do grep -q 'Mean *KLD' $L/ppl-final-$n-M-P3.log && rm -f $M/$n.gguf; done
