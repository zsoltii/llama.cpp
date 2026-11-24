#!/bin/bash
# RX 6900 XT: old upstream base (ede610678, merge base of `speedup`) / new upstream base (40b7a546d, base of the PR branches) / `speedup` / PR branch,
# for HIP and Vulkan, f16 KV, FA on. The build ORDER ROTATES every round (drift: the GPU/eGPU slows down over a long run, a fixed order always
# penalises the last build). 4 rounds, -r 3. Rows: 9B and 14B pp512 @d0 and @d16384, 14B tg64, Gemma-26B pp512 @d8192, GLM pp512 @d8192.
# Needs build-old-upstream.sh first. Usage: compare-four.sh [hip] [vk]
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
MG=$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf | head -1)
ML=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
SEL=${@:-hip vk}
for s in $SEL; do
  NAMES=(oldbase newbase speedup pr)
  if [ $s = hip ]; then DIRS=($B/llama.cpp-upstream-old/build-hip/bin $B/llama.cpp-pr-hip/build-hip/bin $REPO/build-rocm/bin $B/llama.cpp-pr/build-hip/bin)
  else DIRS=($B/llama.cpp-upstream-old/build-vk/bin $B/llama.cpp-pr-vk-base/build-vk/bin $REPO/build-vk/bin $B/llama.cpp-pr-vkc/build-vk/bin); fi
  echo "##### $s $(date)"
  for rep in 0 1 2 3; do
    for k in 0 1 2 3; do i=$(( (k + rep) % 4 )); n=${NAMES[$i]}; d=${DIRS[$i]}
      echo "### $s $n rep$rep 9B";  $d/llama-bench -m $M9  -ngl 99 -fa 1 -p 512 -n 0 -d 0,16384 -r 3 2>&1 | tbl
      echo "### $s $n rep$rep 14B"; $d/llama-bench -m $M14 -ngl 99 -fa 1 -p 512 -n 64 -d 0,16384 -r 3 2>&1 | tbl
      echo "### $s $n rep$rep gemma26"; $d/llama-bench -m $MG -ngl 99 -fa 1 -p 512 -n 0 -d 8192 -r 3 2>&1 | tbl
      echo "### $s $n rep$rep GLM"; $d/llama-bench -m $ML -ngl 99 -fa 1 -p 512 -n 0 -d 8192 -r 3 2>&1 | tbl
    done
  done
done
echo COMPARE-FOUR-DONE
