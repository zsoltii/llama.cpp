#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# prefill ub sweep on the ~100k long prompt, CUDA and Vulkan, no MTP, short generation
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
C="-c 131072 -fa on --parallel 1 -ctk iq4_nl -ctv iq4_nl --no-mmproj -ngl 99"
export PROMPTS=long NTOK=200
for ub in 512 1024 2048; do
  ENVS="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1" bash $BS/model-benchmarks/cmdbench.sh cu-ub$ub build-cuda/bin/llama-server -- $C -dev CUDA0 -ub $ub -b $ub
done
for ub in 512 1024 2048; do
  ENVS="GGML_VK_VISIBLE_DEVICES=1" bash $BS/model-benchmarks/cmdbench.sh vk-ub$ub build-vk/bin/llama-server -- $C -dev Vulkan0 -ub $ub -b $ub
done
