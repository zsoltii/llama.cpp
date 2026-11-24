#!/bin/bash
# HIP parallel-blocks threshold, long context: Qwen3-14B with q8_0 KV (fits 16 GB up to ~100k), tg64 at d32768 / 65536 / 98304.
# base (no parallel-blocks change) vs merged GGML_HIP_FA_PB_MIN_KV=0 (always) / 1000000 (never). Order rotates per round.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
NAMES=(base merged-pb0 merged-never)
DIRS=($B/llama.cpp-pr-hip/build-hip/bin $REPO/build-hip-merge/bin $REPO/build-hip-merge/bin)
ENVS=("" "GGML_HIP_FA_PB_MIN_KV=0" "GGML_HIP_FA_PB_MIN_KV=1000000")
for rep in 0 1; do for k in 0 1 2; do i=$(( (k + rep) % 3 ))
  echo "### ${NAMES[$i]} rep$rep"; env ${ENVS[$i]} ${DIRS[$i]}/llama-bench -m $M14 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 32768,65536,98304 -r 1 2>&1 | grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'
done; done
echo PB-DONE
