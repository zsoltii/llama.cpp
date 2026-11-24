#!/bin/bash
# fusion-switches-summary.sh: decode (tg128) and prefill (pp512) with all the Gemma-era fusion switches ON (default) vs OFF, on the
# HIP build (build-hip-merge) and the Vulkan build (build-vk-merge), for Gemma-4-26B, GLM-4.7-Flash REAP and Qwen3-14B. Interleaved
# A/B (OFF, ON, ON, OFF). The HIP mmvq warp-count change has no switch, so it stays in both columns.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
declare -A M=(
 [gemma26]="$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/*UD-IQ4_NL.gguf|head -1)"
 [glm]="$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf|head -1)"
 [14B]="$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf|head -1)"
)
OFF_HIP="GGML_CUDA_DISABLE_FUSION_ALIAS=1 GGML_CUDA_DISABLE_NORM_SCALAR_FUSION=1 GGML_CUDA_DISABLE_REPEAT_GET_ROWS=1"
OFF_VK="GGML_VK_DISABLE_RMS_NORM_SCALE_MUL=1 GGML_VK_DISABLE_REPEAT_GET_ROWS=1"
run() { # build off|on model test
  local env=""; [ "$2" = off ] && env=$([ "$1" = hip ] && echo "$OFF_HIP" || echo "$OFF_VK")
  local bin=$REPO/build-$1-merge/bin/llama-bench
  local args=$([ "$4" = tg ] && echo "-p 0 -n 128" || echo "-p 512 -n 0")
  env GGML_VK_VISIBLE_DEVICES=1 $env $bin -m ${M[$3]} $args -fa 1 -ngl 99 -r 3 2>&1 | grep -E "tg128|pp512" | grep -oE "[0-9.]+ ± " | head -1 | cut -d' ' -f1
}
for b in hip vk; do for k in gemma26 glm 14B; do for t in tg pp; do
  a=0; c=0
  for r in 1 2; do
    if [ $r = 1 ]; then o="off on"; else o="on off"; fi
    for s in $o; do x=$(run $b $s $k $t); [ $s = off ] && a=$(echo "$a+$x"|bc -l) || c=$(echo "$c+$x"|bc -l); done
  done
  echo "$b $k $t: off $(echo "$a/2"|bc -l|cut -c1-6)  on $(echo "$c/2"|bc -l|cut -c1-6)"
done; done; done
echo SUMMARY-DONE
