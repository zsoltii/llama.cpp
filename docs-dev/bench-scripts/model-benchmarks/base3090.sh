#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# base3090.sh: llama-bench baseline on the RTX 3090, ours vs upstream, CUDA and Vulkan
M=$(cat $SCRATCH/model.txt)
OWN=$HOME/IdeaProjects/llama.cpp; UP=$HOME/IdeaProjects/llama.cpp-upstream
A="-m $M -ngl 99 -fa 1 -p 2048 -n 128 -d ${DEPTHS:-0,16384,65536} -ub ${UB:-2048} -b ${UB:-2048} -r 2 -o md"
run() { tag=$1; shift; echo "== $tag"; env "$@" 2>&1 | grep -E "^\|" | grep -v -- "---" | sed 1d; }
for c in ${CFGS:-own-cuda up-cuda-q40 own-vk up-vk}; do case $c in
  own-cuda)    run $c CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $OWN/build-cuda/bin/llama-bench $A -ctk iq4_nl -ctv iq4_nl ;;
  up-cuda-q40) run $c CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $UP/build-cuda/bin/llama-bench $A -ctk q4_0 -ctv q4_0 ;;
  up-cuda)     run $c CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $UP/build-cuda/bin/llama-bench $A -ctk iq4_nl -ctv iq4_nl ;;
  own-vk)      run $c GGML_VK_VISIBLE_DEVICES=1 $OWN/build-vk/bin/llama-bench $A -ctk iq4_nl -ctv iq4_nl ;;
  up-vk)       run $c GGML_VK_VISIBLE_DEVICES=1 $UP/build-vk/bin/llama-bench $A -ctk iq4_nl -ctv iq4_nl ;;
esac; done
