#!/bin/bash
source ~/anaconda3/bin/activate llama-cuda
export CPATH=$HOME/IdeaProjects/llama.cpp-pr-nvml/targets/x86_64-linux/include${CPATH:+:$CPATH}
cd $HOME/IdeaProjects/llama.cpp-pr
nice -n 19 cmake --build build-cuda -j$(nproc) --target test-backend-ops llama-bench llama-perplexity
echo "BUILD-DONE rc=$?"
