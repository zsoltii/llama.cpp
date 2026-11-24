#!/bin/bash
# HIP decode (tg64) sensitivity to CUDA-backend switches on the RX 6900 XT: default / no fusion / no graphs, for MoE models whose decode is
# launch/latency bound (GLM-4.7-Flash and Gemma-4-26B-A4B read only ~25-30 % of the memory bandwidth at 69-75 t/s). Order rotates per round.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
ML=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf|head -1)
MG=$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/*UD-IQ4_NL.gguf|head -1)
N=(default nofusion nographs); E=("" GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_DISABLE_GRAPHS=1)
for rep in 0 1 2; do for k in 0 1 2; do i=$(( (k+rep) % 3 ))
 for m in "$ML glm" "$MG gemma26"; do set -- $m
  echo "### ${N[$i]} rep$rep $2"; env ${E[$i]} $REPO/build-hip-merge/bin/llama-bench -m $1 -ngl 99 -fa 1 -p 0 -n 128 -r 3 2>&1 | grep -E '^\| (deepseek|gemma)' | sed 's/  */ /g'
 done; done; done
echo SW-DONE
