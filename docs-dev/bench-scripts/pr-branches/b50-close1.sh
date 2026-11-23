#!/bin/bash
B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
TB=$B/llama.cpp-pr-vkc/build-vk/bin
M27=$(ls $H/models--*27B*/snapshots/*/*IQ4_XS*.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
echo "##### close1 small-bar near-full $(date) model=$M27"
for kv in q4_0 q8_0; do
 for env in default old; do
  echo "### 27B IQ4_XS ub256 kv=$kv d32768 p256 n32 small-bar=$env"
  if [ $env = old ]; then export GGML_VK_ALLOW_SMALL_BAR_VIDMEM=1; else unset GGML_VK_ALLOW_SMALL_BAR_VIDMEM; fi
  $TB/llama-bench -m $M27 -ngl 99 -fa 1 -ub 256 -ctk $kv -ctv $kv -p 256 -n 32 -d 32768 -r 2 2>&1 | tail -6 | cut -c1-220
 done
done
echo CLOSE1-DONE
