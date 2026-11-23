#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
source ~/anaconda3/etc/profile.d/conda.sh; conda activate llama-cuda
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp
B=$S/upstream
cfg() { # srcdir builddir
    cmake -S "$1" -B "$2" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_VULKAN=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="61;75" -DCMAKE_CUDA_HOST_COMPILER="$(which x86_64-conda-linux-gnu-g++)" \
        -DCUDAToolkit_ROOT="$CONDA_PREFIX" -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF
}
T="llama-server llama-bench llama-perplexity test-backend-ops"
echo "=== $(date +%H:%M) own configure"
cfg $R $R/build-cuda > $S/cuda-own-cfg.log 2>&1 || { tail -20 $S/cuda-own-cfg.log; exit 1; }
echo "=== $(date +%H:%M) own build"
nice cmake --build $R/build-cuda -j4 --target $T > $S/cuda-own-build.log 2>&1 || { grep -E "error" $S/cuda-own-build.log | head; exit 1; }
echo "=== $(date +%H:%M) upstream worktree"
cd $R && git worktree add --detach $B de5122d87 > /dev/null 2>&1
cfg $B $B/build-cuda > $S/cuda-up-cfg.log 2>&1 || { tail -20 $S/cuda-up-cfg.log; exit 1; }
nice cmake --build $B/build-cuda -j4 --target $T > $S/cuda-up-build.log 2>&1 || { grep -E "error" $S/cuda-up-build.log | head; exit 1; }
echo "=== $(date +%H:%M) done"
