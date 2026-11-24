#!/bin/bash
# RX 6900 XT (HIP): interleaved recheck of the rows where the first speedup-vs-PR comparison looked odd (PR below base / speedup):
# 9B and 14B f16 pp512 at d0 and d16384, Gemma-26B pp512 @d8192, GLM pp512 @d8192. base / speedup / PR, 3 interleaved rounds, -r 3.
# Single runs of the comparison differed by up to 8 % from a repeat (14B pp512 @16k: PR 492 in the comparison, 536 in a direct run).
B=$HOME/IdeaProjects; REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-hip/build-hip/bin; SP=$REPO/build-rocm/bin; PR=$B/llama.cpp-pr/build-hip/bin
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
MG=$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf | head -1)
ML=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
echo "##### HIP recheck $(date) speedup=$(git -C $REPO rev-parse --short HEAD) pr=$(git -C $B/llama.cpp-pr rev-parse --short HEAD)"
for rep in 1 2 3; do
  for who in base speedup pr; do case $who in base) d=$BASE;; speedup) d=$SP;; pr) d=$PR;; esac
    echo "### $who 9B rep$rep";  $d/llama-bench -m $M9  -ngl 99 -fa 1 -p 512 -n 0 -d 0,16384 -r 3 2>&1 | tbl
    echo "### $who 14B rep$rep"; $d/llama-bench -m $M14 -ngl 99 -fa 1 -p 512 -n 0 -d 0,16384 -r 3 2>&1 | tbl
    echo "### $who gemma26 rep$rep"; $d/llama-bench -m $MG -ngl 99 -fa 1 -p 512 -n 0 -d 8192 -r 3 2>&1 | tbl
    echo "### $who GLM rep$rep"; $d/llama-bench -m $ML -ngl 99 -fa 1 -p 512 -n 0 -d 8192 -r 3 2>&1 | tbl
  done
done
echo HIP-RECHECK-DONE
