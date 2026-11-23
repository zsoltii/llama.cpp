#!/bin/bash
B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
M14=$H/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
U=GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92
tbl() { grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{print $(NF-2),$(NF-1)}' | sed 's/  */ /g'; }
for rep in 1 2; do
 for side in base branch; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-vk-base/build-cuda/bin; else BIN=$B/llama.cpp-pr/build-cuda/bin; fi
  echo "### cuda $side 14B f16 rep$rep"; CUDA_VISIBLE_DEVICES=$U $BIN/llama-bench -m $M14 -ngl 99 -fa 1 -p 512,2048 -n 0 -d 0,16384 -r 5 2>&1 | tbl
 done
done
export GGML_VK_VISIBLE_DEVICES=1
for rep in 1 2; do
 for side in base comb; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-vk-base/build-vk/bin; else BIN=$B/llama.cpp-pr-vkc/build-vk/bin; fi
  for kv in f16 q8_0; do echo "### vk $side 14B $kv rep$rep"; $BIN/llama-bench -m $M14 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,8 -n 0 -d 16384 -r 5 2>&1 | tbl; done
 done
done
echo RECHECK3090-DONE
