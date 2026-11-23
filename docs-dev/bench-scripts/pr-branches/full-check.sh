#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
S=$SCRATCH
M=$HOME/.cache/huggingface/hub/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
echo "### vulkan combined (fixed host-upload)"
git -C $B/llama.cpp-pr-vkc checkout -q --detach speedup-pr-20261119-vulkan
nice -n 19 cmake --build $B/llama.cpp-pr-vkc/build-vk -j8 --target test-backend-ops llama-bench llama-perplexity > $R/vkc-build3.log 2>&1; echo "build rc=$?"
export GGML_VK_VISIBLE_DEVICES=1; CB=$B/llama.cpp-pr-vkc/build-vk/bin
for op in ADD MUL_MAT; do echo "-- $op"; $CB/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed' | tail -2; done
echo "-- partial offload pp512"; $CB/llama-bench -m $M -ngl 24 -fa 1 -p 512 -n 64 -r 3 2>&1 | grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{print $8,$9}'
echo "-- ppl"; for ngl in 99 24; do $CB/llama-perplexity -m $M -f $S/ppl-corpus.txt -c 512 --chunks 8 -ngl $ngl -fa on 2>&1 | grep 'Final estimate'; done
unset GGML_VK_VISIBLE_DEVICES
echo "### CUDA full branch (3090)"
git -C $B/llama.cpp-pr checkout -q --detach speedup-pr-20261119-full
bash $BS/pr-branches/build-cuda.sh > $R/full-cuda-build.log 2>&1; tail -n 1 $R/full-cuda-build.log
bash $BS/pr-branches/test-cuda.sh 2>&1
echo FULL-CHECK-DONE
