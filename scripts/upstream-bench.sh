#!/bin/sh
# Speed of the released file (v2c, refined2) against Unsloth UD-IQ3_XXS on current stock llama.cpp, unpatched.
# Upstream merged NVFP4 on Metal on 23 Nov (PR 32825, in b12672), so the card's CPU-fallback speed gap may be gone.
# Pinned to b12830 (f16e79d). Builds llama-bench only, into vendor/llama.cpp-up (git-ignored), under the CPU lock.
# Benches under the GPU lock only, so CPU jobs may run beside it; the files alternate (UD, v2c, UD, v2c) so any load
# hits both, and the load average is logged. Same settings as the card's benches: pp512 / tg128, 3 reps; depth 0 / 4K
# / 16K, 2 reps. Also logs where UD's NVFP4 expert tensors run. Writes results/upstream/. Resumes per file.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
TAG=b12830; SHA=f16e79da8921a6ad8e6499a68b27d109c5716a0a
SRC=vendor/llama.cpp-up; BIN=$SRC/build/bin; R=results/upstream; L=logs
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
mkdir -p $R
if [ ! -x $BIN/llama-bench ]; then
    [ -d $SRC/.git ] || { git init -q $SRC; git -C $SRC remote add origin https://github.com/ggml-org/llama.cpp.git; }
    git -C $SRC cat-file -e "$SHA^{commit}" 2>/dev/null || git -C $SRC fetch -q --depth 1 origin "$SHA"
    git -C $SRC checkout -q --detach "$SHA"
    CMAKE=cmake; command -v cmake >/dev/null 2>&1 || CMAKE="uvx --from cmake==4.4.5 cmake"
    step "build llama-bench at $TAG (CPU lock)"; cpu_take
    $CMAKE -S $SRC -B $SRC/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF > $L/upstream-build.log 2>&1 \
        && $CMAKE --build $SRC/build --target llama-bench -j 4 >> $L/upstream-build.log 2>&1 || { cpu_give; step "FAIL: $L/upstream-build.log"; exit 1; }
    cpu_give
fi
echo "llama.cpp $TAG $(git -C $SRC rev-parse HEAD), unpatched" > $R/env.txt
for run in 1 2; do
    for name in UD-IQ3_XXS v2c; do
        out=$R/bench-$name-$run.txt
        [ -s $out ] && continue
        mem_wait; step "bench $name, round $run (GPU lock)"; gpu_take
        echo "load before: $(sysctl -n vm.loadavg)" > $L/upstream-bench-$name-$run.log
        $BIN/llama-bench -m models/$name.gguf -ngl 99 -p 512 -n 128 -r 3 -o md > $out.part 2>> $L/upstream-bench-$name-$run.log \
            && $BIN/llama-bench -m models/$name.gguf -ngl 99 -p 512 -n 128 -d 0,4096,16384 -r 2 -o md >> $out.part 2>> $L/upstream-bench-$name-$run.log \
            || { gpu_give; step "FAIL: $L/upstream-bench-$name-$run.log"; exit 1; }
        echo "load after: $(sysctl -n vm.loadavg)" >> $L/upstream-bench-$name-$run.log
        gpu_give; mv $out.part $out; cat $out
    done
done
# where UD's expert tensors are placed: a one-token load with verbose logging
if [ ! -s $R/ud-placement.txt ]; then
    mem_wait; gpu_take
    $BIN/llama-bench -m models/UD-IQ3_XXS.gguf -ngl 99 -p 16 -n 1 -r 1 -v > /dev/null 2> $L/upstream-ud-verbose.log || :
    gpu_give
    grep -i -E 'nvfp4|CPU_REPACK|buffer size|offload|unsupported|fallback' $L/upstream-ud-verbose.log | head -40 > $R/ud-placement.txt || :
fi
step "upstream bench done"
