#!/bin/bash
source ~/anaconda3/bin/activate llama-cuda
export CPATH=$HOME/IdeaProjects/llama.cpp-pr-nvml/targets/x86_64-linux/include
cd $HOME/IdeaProjects/llama.cpp-upstream
nice -n 19 cmake --build build-cuda -j16 > $HOME/llama-bench-results/cuda-base-build.log 2>&1; echo "cuda base build rc=$? $(git rev-parse --short HEAD)" >> $HOME/llama-bench-results/cuda-base-build.log
