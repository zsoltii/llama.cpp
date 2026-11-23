#!/bin/bash
R=$HOME/llama-bench-results; B=$HOME/IdeaProjects
H=$HOME/.cache/huggingface/hub
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
echo "##### B50 recheck $(date)"
for i in 1 2; do
for side in base comb; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-vk-base/build-vk/bin; else BIN=$B/llama.cpp-pr-vkc/build-vk/bin; fi
  echo "### $side 9B q8_0 pp512@16k run$i"
  $BIN/llama-bench -m $M9 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 0 -d 16384 -r 4 2>&1 | grep -E '^\|' 
done; done
echo B50-RECHECK-DONE
