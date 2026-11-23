#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
MG=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
echo "##### B50 fix1: xe_fa on f16 scratch $(date)"
for kv in f16 q8_0 iq4_nl; do
  for w in base new; do
    d=$BASE; [ $w = new ] && d=$TB
    echo "### $w 9B $kv pp512 d8192"; $d/llama-bench -m $M9 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512 -n 0 -d 8192 -r 2 2>&1 | tbl
  done
done
for kv in q8_0 iq4_nl; do
  for w in base new; do
    d=$BASE; [ $w = new ] && d=$TB
    echo "### $w GLM $kv pp512 d8192"; $d/llama-bench -m $MG -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512 -n 0 -d 8192 -r 1 2>&1 | tbl
  done
done
echo B50-FIX1-DONE
