#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# mvvar.sh VAR...: rebuild the dev build with MMVQ_XP_VAR=VAR and measure tg of four models for each variant
cd $HOME/IdeaProjects/llama.cpp; source ~/anaconda3/bin/activate llama-cuda
S=$SCRATCH
for v in "$@"; do
  sed -i "s/^#define MMVQ_XP_VAR .*/#define MMVQ_XP_VAR $v/" ggml/src/ggml-cuda/mmvq.cu
  nice -n 19 cmake --build build-cuda-dev -j$(nproc) --target llama-bench > $S/devbuild.log 2>&1 || { echo "var $v build failed"; grep error -A3 $S/devbuild.log | head -5; continue; }
  for rep in 1 2; do
    echo -n "var $v: "
    for key in Qwen3.8 Qwen3.5-9B GLM gpt-oss; do
      m=$(grep "$key" $S/models.txt | head -1)
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda-dev/bin/llama-bench -m $m -dev CUDA0 -p 0 -n 128 -ctk q8_0 -ctv q8_0 -fa 1 -ngl 99 -r 3 2>&1 | grep -E "^\| " | grep -vE "model|---" | tail -1 | awk -F'|' -v k=$key '{gsub(/^ +| +$/,"",$(NF-1)); split($(NF-1),a," "); printf "%s %s  ", k, a[1]}'
    done; echo
  done
done
