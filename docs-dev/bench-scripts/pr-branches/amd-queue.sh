#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
until grep -q HIP-FULL-DONE $R/full-hip.log 2>/dev/null; do sleep 30; done
H=$HOME/.cache/huggingface/hub
M14=$H/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$(ls $H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/*/Qwen3.8-27B-UD-IQ4_XS.gguf | head -1)
tbl() { grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{printf "%s|%s|%s|%s|%s|%s\n",$2,$7,$8,$9,$10,$11}' | sed 's/  */ /g'; }
echo "##### HIP A/B (full branch vs upstream) on RX 6900 XT"
for side in base branch; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-hip-base-bin; else BIN=$B/llama.cpp-pr/build-hip/bin; fi
  for m in $M14 $M9; do
    for kv in f16 q8_0 q4_0; do
      echo "### hip $side $(basename $m) $kv"
      $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2048 -n 128 -d 0,16384 -r 2 2>&1 | tbl
    done
  done
done
echo "##### Vulkan combined vs base on RX 6900 XT (Vulkan1)"
export GGML_VK_VISIBLE_DEVICES=1
CB=$B/llama.cpp-pr-vkc/build-vk/bin; BB=$B/llama.cpp-pr-vk-base/build-vk/bin
git -C $B/llama.cpp-pr-vkc checkout -q --detach speedup-pr-20261119-vulkan
nice -n 19 cmake --build $B/llama.cpp-pr-vkc/build-vk -j8 --target test-backend-ops llama-bench llama-perplexity > $R/vkc-build4.log 2>&1; echo "vkc build rc=$?"
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "-- vk test $op"; $CB/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220; done
echo "-- vk test FA with KV chunks"; GGML_VK_FA_KV_CHUNK=256 $CB/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220
for side in base comb; do
  if [ $side = base ]; then BIN=$BB; else BIN=$CB; fi
  for m in $M14 $M9; do
    for kv in f16 q8_0 q4_0 iq4_nl; do
      echo "### vk $side $(basename $m) $kv"
      $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512,2048,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
    done
  done
  echo "### vk $side $(basename $M27) iq4_nl"
  $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
echo AMD-QUEUE-DONE
