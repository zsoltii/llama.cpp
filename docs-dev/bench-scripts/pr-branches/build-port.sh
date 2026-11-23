#!/bin/bash
source ~/anaconda3/bin/activate llama-cuda
cd $HOME/IdeaProjects/llama.cpp-speedup-port
export CPATH=$HOME/IdeaProjects/llama.cpp-pr-nvml/targets/x86_64-linux/include
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF >/dev/null 2>&1 || echo CONFIGURE-FAILED
nice -n 19 cmake --build build-cuda -j$(nproc) --target test-backend-ops llama-bench
echo BUILD-DONE rc=$?
