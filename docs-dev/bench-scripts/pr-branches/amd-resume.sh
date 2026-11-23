#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
H=$HOME/.cache/huggingface/hub
M14=$H/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf
tbl() { grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{printf "%s|%s|%s|%s|%s|%s\n",$2,$7,$8,$9,$10,$11}' | sed 's/  */ /g'; }
export GGML_VK_VISIBLE_DEVICES=1
CB=$B/llama.cpp-pr-vkc/build-vk/bin; BB=$B/llama.cpp-pr-vk-base/build-vk/bin
echo "##### resume: Vulkan RDNA2 benches (tests already passed)"
for side in base comb; do
  if [ $side = base ]; then BIN=$BB; else BIN=$CB; fi
  for m in $M14 $M9; do
    for kv in f16 q8_0 q4_0 iq4_nl; do
      [ $side = base ] && [ $m = $M14 ] && [ $kv = f16 ] && continue
      echo "### vk $side $(basename $m) $kv"
      $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512,2048,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
    done
  done
done
for side in base comb; do
  if [ $side = base ]; then BIN=$BB; else BIN=$CB; fi
  echo "### vk $side 27B iq4_nl"
  $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
unset GGML_VK_VISIBLE_DEVICES
for side in base branch; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-hip-base-bin; else BIN=$B/llama.cpp-pr/build-hip/bin; fi
  echo "### hip $side 27B q8_0 KV"
  $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
echo AMD-RESUME-DONE
