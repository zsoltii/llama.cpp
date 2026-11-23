#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
S=$SCRATCH
CFGS=up-cuda-q40 bash $BS/model-benchmarks/base3090.sh
CFGS=up-cuda DEPTHS=0,16384 bash $BS/model-benchmarks/base3090.sh
B=$HOME/IdeaProjects/llama.cpp
echo "== FA own cuda"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/build-cuda/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b CUDA0 -p "kv=33280,nb=1," 2>&1 | grep -E "us/run"
echo "== FA own vk"
GGML_VK_VISIBLE_DEVICES=1 $B/build-vk/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 -p "kv=33280,nb=1," 2>&1 | grep -E "us/run"
