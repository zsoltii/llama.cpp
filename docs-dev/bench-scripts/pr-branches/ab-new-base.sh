#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; P=speedup-pr-20261119
H=$HOME/.cache/huggingface/hub
M14=$H/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf
tbl() { grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{printf "%s|%s|%s|%s|%s|%s\n",$2,$7,$8,$9,$10,$11}' | sed 's/  */ /g'; }
echo "##### new-base A/B $(date)  base=origin/master 40b7a546d"
git -C $B/llama.cpp-pr-vk-base checkout -q --detach origin/master
git -C $B/llama.cpp-pr-hip checkout -q --detach origin/master
git -C $B/llama.cpp-pr-vkc checkout -q --detach $P-vulkan
nice -n 19 cmake --build $B/llama.cpp-pr-vk-base/build-vk -j8 --target llama-bench > $R/ab2-vkbase-build.log 2>&1; echo "vk base build rc=$?"
nice -n 19 cmake --build $B/llama.cpp-pr-vkc/build-vk -j8 --target llama-bench test-backend-ops > $R/ab2-vkc-build.log 2>&1; echo "vkc build rc=$?"
nice -n 19 cmake --build $B/llama.cpp-pr-hip/build-hip -j8 --target llama-bench > $R/ab2-hipbase-build.log 2>&1; echo "hip base build rc=$?"
echo "##### HIP"
for side in base branch; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-hip/build-hip/bin; else BIN=$B/llama.cpp-pr/build-hip/bin; fi
  for m in $M14 $M9; do for kv in f16 q8_0 q4_0; do
    echo "### hip $side $(basename $m) $kv"
    $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2048 -n 128 -d 0,16384 -r 2 2>&1 | tbl
  done; done
  echo "### hip $side 27B q8_0"; $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
echo "##### Vulkan"
export GGML_VK_VISIBLE_DEVICES=1
for side in base comb; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-vk-base/build-vk/bin; else BIN=$B/llama.cpp-pr-vkc/build-vk/bin; fi
  for m in $M14 $M9; do for kv in f16 q8_0 q4_0 iq4_nl; do
    echo "### vk $side $(basename $m) $kv"
    $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512,2048,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
  done; done
  echo "### vk $side 27B iq4_nl"; $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
echo AB2-DONE
