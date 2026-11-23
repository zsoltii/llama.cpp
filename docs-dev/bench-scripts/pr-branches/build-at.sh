#!/bin/bash
# usage: build-at.sh <commit>  - check out in the PR worktree and rebuild CUDA (keep going on errors)
source ~/anaconda3/bin/activate llama-cuda
export CPATH=$HOME/IdeaProjects/llama.cpp-pr-nvml/targets/x86_64-linux/include
cd $HOME/IdeaProjects/llama.cpp-pr && git checkout -q --detach "$1" && git log --oneline -1 &&
nice -n 19 cmake --build build-cuda -j$(nproc) --target test-backend-ops llama-bench llama-perplexity -- -k 0 2>&1 | grep -v "^\[" | grep "error\|FAILED\|ninja" | cut -c1-300 | sort | uniq -c | head -20
echo BUILD-DONE
