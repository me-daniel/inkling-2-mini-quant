#!/bin/bash
# Pod plan, amendment 43 (CHANGELOG 15 Dec): BFCL multi-turn on Ora's harness (inspect_evals port, 5 categories,
# PER cases a category: 200 = Ora's 1,000 a file) on one L40S. NOT LAUNCHED: needs Daniel's go on the spend (compute manager, 15 Dec).
#   Block 1: Ora 2.6bpw, a35-full, UD-IQ2_XXS.   Block 2 (optional, BLOCK=2): Ora 2.4bpw, UD-IQ1_S.
# Steps: setup (llama.cpp at our pin + our patches, CUDA sm_89; the loop-scale test must pass, since the UD files carry
# per-expert .scale tensors), downloads checked against our recorded sha256, a pilot of 50 cases (10 a category, the
# Mac smoke's ids) on the block's first file, a cost projection that stops the session if it would pass CAP, then the
# rest. A watchdog stops everything at HARD dollars, estimated from the pod's uptime. Resumable: finished cases are
# skipped (each file's logs are merged by analysis/bfcl_inspect.py, first score per id).
# Settings as the Mac (scripts/bfcl-inspect.sh): reasoning effort "none", 4,096 max tokens a turn, temperature 0,
# seed 0, P = 3, native tool calls (--jinja); Ora's 65,536 tokens a conversation (NP slots x 65,536).
# KV: a shared q8_0 pool of 8 conversations first (MODE=pool), else 3 fixed 65,536 slots (f16, then q8_0); see serve().
# a35-full is not public. It is rebuilt on the pod from public UD-IQ2_XXS plus a 1.3 GB delta (scripts/pod/a35-delta.sh)
# that sits on Daniel's private RunPod volume (A35_DELTA, default /global/...), and must match its sha256 before any
# scoring (hard stop). A copy at models/a35-full.gguf is used as is (same sha256 check). Nothing goes anywhere else.
#   POD_T0=$(date +%s) BLOCK=1 CAP=... HARD=... [CUDA_ARCH=89 (Ada; 80 A100, 90 H100)] [RATE=...] bash scripts/pod/mt.sh > logs/pod-mt-1.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."; ROOT=$PWD; G=${GLOBAL:-/global/inkling-2-mini-quant}
RATE=${RATE:-1.09}; T0=${POD_T0:?pod start epoch}; CAP=${CAP:?block cap in dollars}; HARD=${HARD:?hard stop in dollars}
BLOCK=${BLOCK:-1}; NP=${NP:-3}; PER=${PER:-200}; PORT=8094; BIN=$ROOT/vendor/llama.cpp/build/bin; IPY=/root/venv-inspect/bin
LLAMA_REV=29b52d398b294509746ec0a3f28948a3107c0213  # PER: cases a category (200 = all 1,000; 80 = 400)
spent() { awk -v t=$(( $(date +%s) - T0 )) -v r=$RATE 'BEGIN{printf "%.2f", t/3600*r}'; }
step() { echo "[$(date '+%H:%M:%S')] $* (pod spend about \$$(spent))"; }
save() { mkdir -p $G && cp -r results/bfcl-inspect logs $G/ 2>/dev/null; }
stop() { echo "MT-STOP $*"; [ -n "${SP:-}" ] && kill $SP 2>/dev/null; save; exit 3; }
wd() { [ -f logs/mt.watchdog ] && stop "watchdog"; }
mkdir -p logs models/hf results/bfcl-inspect; rm -f logs/mt.watchdog
# Watchdog: from HARD dollars on it keeps stopping llama-server and inspect every minute, so a server started after it
# fired is stopped too; serve() refuses to start once it has fired. It does not terminate the pod: the launching
# session does that at MT-DONE or MT-STOP.
( while sleep 60; do awk -v s=$(spent) -v h=$HARD 'BEGIN{exit !(s >= h)}' && { [ -f logs/mt.watchdog ] || echo "MT-STOP watchdog at \$$(spent)";
    touch logs/mt.watchdog; pkill -x llama-server; pkill -f 'inspect eval'; }; done ) &

step "setup"
command -v cmake >/dev/null || { apt-get update -qq; apt-get install -y -qq cmake git build-essential >/dev/null; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if [ ! -x $BIN/llama-server ]; then
    [ -d vendor/llama.cpp/.git ] || git clone -q https://github.com/ggml-org/llama.cpp vendor/llama.cpp
    git -C vendor/llama.cpp checkout -q -B inkling-patches $LLAMA_REV
    # absolute patch paths: git -C resolves relative ones inside vendor/llama.cpp (found on the 17 Dec pod)
    git -C vendor/llama.cpp -c user.name=b -c user.email=b@invalid am -q "$ROOT"/patches/llama.cpp/*.patch || stop "patches"
    export PATH=/usr/local/cuda/bin:$PATH
    cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-89} -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release > logs/pod-cmake.log 2>&1 || stop "cmake"
    cmake --build vendor/llama.cpp/build -j "$(nproc)" --target llama-server test-llama-archs > logs/pod-build.log 2>&1 || stop "build"
fi
$BIN/test-llama-archs --loop-scales -s 42 > logs/pod-loopscales.log 2>&1 || stop "loop-scale test failed (logs/pod-loopscales.log)"
[ -x $IPY/inspect ] || { python3 -m venv /root/venv-inspect && $IPY/pip install -q inspect-ai==0.3.297 inspect-evals==0.30.0 \
    mpmath openai huggingface_hub numpy > logs/pod-pip.log 2>&1; } || stop "inspect install"
# the a35-full rebuild needs gguf-py (bf16-loop.py, splice.py) and zstd
$IPY/python -I -c "import gguf" 2>/dev/null || $IPY/pip install -q -e vendor/llama.cpp/gguf-py >> logs/pod-pip.log 2>&1 || stop "gguf-py install"
command -v zstd >/dev/null || apt-get install -y -qq zstd >/dev/null || stop "zstd install"

step "files"
declare -A F=([ora-2.6bpw]=oracomputing/Inkling-2-Mini-Ora-GGUF:Inkling-2-Mini-Ora-2.6bpw.gguf:bb3f8842fbaa865e000796de404d737b604b2728:c301933ae1023faae1831c0fac38b0605a442d23cf98435de5505ab1b1e8bd3b
  [UD-IQ2_XXS]=unsloth/Inkling-2-Mini-GGUF:Inkling-2-Mini-UD-IQ2_XXS.gguf:main:2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544
  [ora-2.4bpw]=oracomputing/Inkling-2-Mini-Ora-GGUF:Inkling-2-Mini-Ora-2.4bpw.gguf:bb3f8842fbaa865e000796de404d737b604b2728:f81ccaa973398ca861ddbd84b7cfe951730454f3dcdd7febd15b854f7cd35a51
  [UD-IQ1_S]=unsloth/Inkling-2-Mini-GGUF:Inkling-2-Mini-UD-IQ1_S.gguf:8078d149286eec7193795413b9e0643da6d11fa1:17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db
  [a35-full]=local:a35-full.gguf::4d428519af1b81f853f1d355d5c9eb2a0cadc675ff0e9fd6de89f9ae4e3df7d1)
[ $BLOCK = 1 ] && NAMES="ora-2.6bpw a35-full UD-IQ2_XXS" || NAMES="ora-2.4bpw UD-IQ1_S"
path() { IFS=: read -r repo file rev sha <<< "${F[$1]}"; [ $repo = local ] && echo models/$file || echo models/hf/$file; }
DELTA=${A35_DELTA:-/global/inkling-2-mini-quant/models/a35-full.delta.zst}
for n in $(echo $NAMES | tr ' ' '\n' | grep -v '^a35-full$') $(echo $NAMES | tr ' ' '\n' | grep '^a35-full$'); do  # a35-full last: it needs UD
    IFS=: read -r repo file rev sha <<< "${F[$n]}"; p=$(path $n)
    if [ ! -f $p ] && [ $repo = local ]; then
        [ -f "$DELTA" ] || stop "$p missing and no delta at $DELTA"
        step "rebuilding a35-full from UD-IQ2_XXS + $DELTA"
        PY="$IPY/python -I" sh scripts/pod/a35-delta.sh apply $(path UD-IQ2_XXS) "$DELTA" $p > logs/pod-a35-rebuild.log 2>&1 || stop "a35-full rebuild (logs/pod-a35-rebuild.log)"
    elif [ ! -f $p ]; then
        $IPY/python -I -c "from huggingface_hub import hf_hub_download as d; d('$repo', '$file', revision='$rev', local_dir='models/hf')" \
            > logs/pod-dl-$n.log 2>&1 || stop "download $n"; fi
    [ "$(sha256sum $p | cut -d' ' -f1)" = $sha ] || stop "sha256 $n"
done
step "files verified: $NAMES"

# KV layout, tried in order until a server comes up (logged per file):
#   pool: MODE=pool (default). NPOOL slots share one q8_0 pool of POOL tokens (--kv-unified); each conversation is
#         capped at Ora's 65,536 (--kv-unified-per-slot). Most conversations are far shorter (smoke: longest single
#         request 32,310 tokens), so 8 share what 3 fixed slots would hold. Overflow: llama-server first purges idle
#         slots and halves its batch; if the pool is still full it fails every active request ("Context size has been
#         exceeded") and frees them. inspect retries model requests without limit (no --max-retries), so a failed
#         request is sent again and waits for room; nothing is truncated. --sample-shuffle 0 mixes the categories, so
#         long_context cases do not all run at once. The pilot counts overflows (projection file).
#   fixed: NP slots of 65,536 each, KV f16 then q8_0 (the earlier plan).
POOL=${POOL:-196608}; NPOOL=${NPOOL:-8}
SP=; CONN=$NP
up() {  # NAME TAG ARGS...: start the server, return 0 when healthy
    local n=$1 tag=$2; shift 2; [ -n "$SP" ] && { kill $SP; wait $SP 2>/dev/null; SP=; }
    $BIN/llama-server -m $FILE -ngl 99 -fa on -n 4096 --jinja --port $PORT --seed 0 --cache-ram 0 "$@" \
        --override-kv "inkling2_loop.loop.count=int:3" --chat-template-kwargs '{"reasoning_effort":"none"}' \
        > logs/pod-server-$n-$tag.log 2>&1 & SP=$!
    for i in $(seq 300); do kill -0 $SP 2>/dev/null || return 1; curl -sf 127.0.0.1:$PORT/health > /dev/null && {
        echo "$n server: $tag ($*)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader; return 0; }; sleep 2; done; return 1; }
serve() {  # NAME FILE
    wd
    FILE=$2
    if [ "${MODE:-pool}" = pool ] && up $1 pool -c $POOL -np $NPOOL -kvu --kv-unified-per-slot 65536 -ctk q8_0 -ctv q8_0; then
        CONN=$NPOOL; return 0; fi
    for kv in f16 q8_0; do up $1 fixed-$kv -c $((NP * 65536)) -np $NP -ctk $kv -ctv $kv && { CONN=$NP; return 0; }; done
    stop "server $1 did not start"; }
run() {  # NAME FROM TO: cases [FROM, TO) of each category's seed-0 order
    ids=$($IPY/python -I scripts/pod/todo_ids.py $1-pod $2 $3 2>/dev/null); [ -n "$ids" ] || return 0  # finished cases are skipped
    LLAMA_BASE_URL=http://127.0.0.1:$PORT/v1 LLAMA_API_KEY=local $IPY/inspect eval inspect_evals/bfcl \
        -T 'categories=[multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context,multi_turn_composite]' \
        --model openai-api/llama/inkling --sample-id "$ids" --sample-shuffle 0 --max-connections $CONN --max-tokens 4096 --temperature 0 --seed 0 \
        --timeout 3600 --no-fail-on-error --log-dir results/bfcl-inspect/$1-pod --display plain > logs/pod-inspect-$1-$2-$3.log 2>&1
    wd; }

# Staged (compute manager, 16 Dec, on Daniel's go "make sure that it's worth it ... before commiting money"):
#   1 pilot: 50 cases on Ora 2.6; stop if the projection for stage 2 passes CAP, or if harness errors or tool-call
#     parse failures, not the model, would decide the score (scripts/pod/pilot_readout.py), and report.
#   2 Ora 2.6 to 5 x PER cases, then a35-full to 5 x PER, paired.
#   3 UD-IQ2_XXS to 5 x PER only if a35-full is clearly below Ora 2.6 (paired 95% CI of the difference below 0), so
#     UD says whether the gap is UD's or our refinement's; otherwise UD is skipped. Block 2 is not approved.
[ $BLOCK = 1 ] || stop "block 2 is not approved"
A=analysis/bfcl_inspect.py; R=results/bfcl-inspect
step "stage 1: pilot, 50 cases on ora-2.6bpw"
serve ora-2.6bpw $(path ora-2.6bpw)
if [ ! -f $R/pilot.tp ]; then t=$(date +%s); run ora-2.6bpw 0 10; echo $(( $(date +%s) - t )) > $R/pilot.tp; fi
tp=$(cat $R/pilot.tp); ov=$(cat logs/pod-server-ora-2.6bpw-*.log | grep -c 'Context size has been exceeded')
proj=$(awk -v tp=$tp -v r=$RATE -v s=$(spent) -v k=$PER 'BEGIN{printf "%.2f", s + (tp/50*(10*k - 50)/3600 + 0.5)*r}')
rd=$($IPY/python -I scripts/pod/pilot_readout.py ora-2.6bpw-pod 2>/dev/null); ok=$?
{ echo "pilot: $tp s for 50 cases ($(awk -v t=$tp 'BEGIN{printf "%.0f", t/50}') s a case, $CONN at once), $ov pool overflows"
  echo "$rd"
  echo "projected spend to the end of stage 2 (Ora 2.6 and a35-full, $((5 * PER)) each): about \$$proj (cap \$$CAP)"; } | tee $R/pilot.txt
[ $ok = 0 ] || stop "pilot readout: harness errors, parse failures or an implausible score (see $R/pilot.txt)"
awk -v p=$proj -v c=$CAP 'BEGIN{exit !(p > c)}' && stop "projection \$$proj over the cap"
echo PILOT-DONE

for n in ora-2.6bpw a35-full; do
    step "stage 2: $n, $((5 * PER)) cases"
    serve $n $(path $n); run $n 0 $PER; save
done
$IPY/python -I $A ora-2.6bpw-pod a35-full-pod > $R/report-stage2.md 2>/dev/null; cat $R/report-stage2.md
hi=$($IPY/python -I - <<'PYEOF' 2>/dev/null
import re; t = open("results/bfcl-inspect/report-stage2.md").read()
m = re.search(r"\| a35-full-pod \| \d+ \| [+-][0-9.]+ \[[+-][0-9.]+, ([+-][0-9.]+)\]", t); print(m[1] if m else "nan")
PYEOF
)
if awk -v h=$hi 'BEGIN{exit !(h < 0)}'; then
    proj3=$(awk -v s=$(spent) -v r=$RATE -v tp=$tp -v k=$PER 'BEGIN{printf "%.2f", s + (tp/50*5*k/3600 + 0.25)*r}')
    awk -v p=$proj3 -v c=$CAP 'BEGIN{exit !(p > c)}' && stop "stage 3 projection \$$proj3 over the cap"
    step "stage 3: a35-full clearly below Ora (upper CI $hi); UD-IQ2_XXS, $((5 * PER)) cases"
    serve UD-IQ2_XXS $(path UD-IQ2_XXS); run UD-IQ2_XXS 0 $PER; save
    $IPY/python -I $A ora-2.6bpw-pod a35-full-pod UD-IQ2_XXS-pod > $R/report.md 2>/dev/null
    $IPY/python -I $A a35-full-pod UD-IQ2_XXS-pod >> $R/report.md 2>/dev/null
else step "stage 3 skipped: a35-full not clearly below Ora 2.6 (upper CI $hi)"; cp $R/report-stage2.md $R/report.md; fi
kill $SP; wait $SP 2>/dev/null
step "done"; save; echo MT-DONE
