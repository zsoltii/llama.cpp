#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
export GGML_VK_VISIBLE_DEVICES=1
S=$SCRATCH
R=$HOME/llama-bench-results
B=$HOME/IdeaProjects
until grep -q VK-TOPICS-DONE $R/vk-topics-round3.log 2>/dev/null; do sleep 60; done
CB=$B/llama.cpp-pr-vkc/build-vk/bin; BB=$B/llama.cpp-pr-vk-base/build-vk/bin
nice -n 19 cmake --build $B/llama.cpp-pr-vk-base/build-vk -j8 --target llama-perplexity > $R/vk-base-ppl-build.log 2>&1; echo "base ppl build rc=$?"
nice -n 19 cmake --build $B/llama.cpp-pr-vkc/build-vk -j8 --target test-backend-ops llama-bench llama-perplexity > $R/vkc-build2.log 2>&1; echo "comb build rc=$?"
echo "### combined tests"
for op in SET_ROWS CONCAT POOL_1D ADD MUL RMS_NORM MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "-- $op"; $CB/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-240; done
echo "### combined tests with KV chunks"
GGML_VK_FA_KV_CHUNK=256 $CB/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-240
M14=$HOME/.cache/huggingface/hub/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
for side in base comb; do
  if [ $side = base ]; then BIN=$BB; else BIN=$CB; fi
  for m in $M14 $M9; do
    echo "### bench $side $(basename $m)"
    for kv in f16 q8_0 q4_0 iq4_nl; do
      $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | grep -E '^\|' | grep -vE 'model|---'
    done
  done
  echo "### sched staging $side (partial offload)"
  $BIN/llama-bench -m $M14 -ngl 24 -fa 1 -p 512 -n 64 -r 2 2>&1 | grep -E '^\|' | grep -vE 'model|---'
  echo "### ppl $side"
  for ngl in 99 24; do
    $BIN/llama-perplexity -m $M14 -f $S/ppl-corpus.txt -c 512 --chunks 8 -ngl $ngl -fa on 2>&1 | grep -E 'Final estimate' 
  done
done
echo VK-FINAL-DONE
