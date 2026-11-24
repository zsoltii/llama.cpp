#!/bin/bash
# prof-merged-rocm.sh: GGML_CUDA_OP_PROF per-op GPU time on the RX 6900 XT (ROCm) of the merged speedup build (build-hip-merge), f16 KV,
# decode (tg64) and prefill (pp512) at depth 0 and a long depth, for the models of merge-check.sh. Output: per-op/type/batch-class tables.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
declare -A M=(
 [9B]="$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf|head -1)"
 [14B]="$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf|head -1)"
 [gemma26]="$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/*UD-IQ4_NL.gguf|head -1)"
 [glm]="$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf|head -1)"
 [27B]="$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf"
)
for k in ${@:-9B 14B gemma26 glm 27B}; do
  for d in 0 8192; do
    for mode in "-p 512 -n 0 -ub 512" "-p 0 -n 64"; do
      echo "######## $k d$d $mode"
      GGML_CUDA_OP_PROF=1 $REPO/build-hip-merge/bin/llama-bench -m ${M[$k]} $mode -d $d -fa 1 -ngl 99 -r 1 2>&1 | grep -E "OP_PROF|^\| |^ *[a-zA-Z_]+.*ms|%" | cut -c1-140
    done
  done
done
echo PROF-DONE
