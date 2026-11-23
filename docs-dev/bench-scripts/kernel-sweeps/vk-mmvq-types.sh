#!/bin/bash
# vk-mmvq-types.sh: tg128 per quantization type on Vulkan1, MMVQ default vs GGML_VK_DISABLE_MMVQ=1
cd ~/IdeaProjects/llama.cpp
D=~/llama-bench-results/models/rq
for t in Q4_K_M Q5_K_M IQ4_XS IQ4_NL IQ3_S Q3_K_S Q2_K Q6_K Q8_0 Q4_0; do
  for E in "X=1" "GGML_VK_DISABLE_MMVQ=1"; do
    printf "%-8s %-24s " $t "$E"
    env $E build-vk/bin/llama-bench -m $D/q14b-$t.gguf -p 0 -n 128 -fa 1 -ngl 99 -dev Vulkan1 -r 3 2>&1 | grep tg128 | sed -E 's/ +/ /g' | awk -F'|' '{print $(NF-1)}'
  done
done
echo finished
