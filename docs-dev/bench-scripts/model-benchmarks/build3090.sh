#!/bin/bash
set -e
cd $HOME/IdeaProjects/llama.cpp-upstream
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON > /dev/null
cmake --build build-cuda -j16 --target llama-server llama-bench test-backend-ops 2>&1 | tail -2
cmake --build build-vk -j16 --target llama-server llama-bench test-backend-ops 2>&1 | tail -2
cd $HOME/IdeaProjects/llama.cpp
cmake --build build-cuda -j16 --target llama-server llama-bench test-backend-ops llama-perplexity 2>&1 | tail -2
cmake --build build-vk -j16 --target llama-server llama-bench test-backend-ops 2>&1 | tail -2
echo BUILD-DONE
