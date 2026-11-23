#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
until grep -q AMD-QUEUE-DONE $R/amd-queue.log 2>/dev/null; do sleep 60; done
M27=$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf
tbl() { grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{printf "%s|%s|%s|%s|%s|%s\n",$2,$7,$8,$9,$10,$11}' | sed 's/  */ /g'; }
export GGML_VK_VISIBLE_DEVICES=1
for side in base comb; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-vk-base/build-vk/bin; else BIN=$B/llama.cpp-pr-vkc/build-vk/bin; fi
  echo "### vk $side 27B iq4_nl"
  $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
unset GGML_VK_VISIBLE_DEVICES
for side in base branch; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-hip-base-bin; else BIN=$B/llama.cpp-pr/build-hip/bin; fi
  echo "### hip $side 27B q8_0 KV"
  $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
echo AMD-27B-DONE
