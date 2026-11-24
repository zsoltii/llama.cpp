#!/bin/bash
# HIP single-token decode FA "parallel blocks" threshold check on the RX 6900 XT: Qwen3-14B f16 KV tg64 at depth 32768 / 49152 (65536 does not fit in 16 GB).
# Compares the HIP base (no parallel-blocks change), the old speedup (always on) and the merged build with GGML_HIP_FA_PB_MIN_KV = default / 0 (always) / 1000000 (never). Order rotates per round.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
NAMES=(base old merged-default merged-pb0 merged-never)
DIRS=($B/llama.cpp-pr-hip/build-hip/bin $REPO/build-rocm/bin $REPO/build-hip-merge/bin $REPO/build-hip-merge/bin $REPO/build-hip-merge/bin)
ENVS=("" "" "" "GGML_HIP_FA_PB_MIN_KV=0" "GGML_HIP_FA_PB_MIN_KV=1000000")
n=${#NAMES[@]}
for rep in 0 1 2; do for k in $(seq 0 $((n-1))); do i=$(( (k + rep) % n ))
  echo "### ${NAMES[$i]} rep$rep"; env ${ENVS[$i]} ${DIRS[$i]}/llama-bench -m $M14 -ngl 99 -fa 1 -p 0 -n 64 -d 8192,32768,49152 -r 2 2>&1 | grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'
done; done
echo PB-DONE
