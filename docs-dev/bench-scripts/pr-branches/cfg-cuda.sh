#!/bin/bash
# configure + build CUDA (sm_86 only) in the PR worktree
source ~/anaconda3/bin/activate llama-cuda
cd $HOME/IdeaProjects/llama.cpp-pr
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF >/dev/null 2>&1 || cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_TESTS=ON
nice -n 19 cmake --build build-cuda -j$(nproc) --target test-backend-ops llama-bench llama-perplexity
