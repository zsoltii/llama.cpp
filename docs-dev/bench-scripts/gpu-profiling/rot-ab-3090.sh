#!/bin/bash
# rot-ab-3090.sh: A/B of the CUDA K/V block rotation (upstream #32407 port) on the RTX 3090.
# A = libs saved before the port ($SAVED, default scratchpad cuda-norot), B = current build-cuda-dev. The llama-bench binary finds its
# libs through RUNPATH, so LD_LIBRARY_PATH selects the side. Interleaved A B / B A, prefill and decode, depth 0 and 16384.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
SAVED=${SAVED:-/tmp/claude-1000/-home-zsoltii-IdeaProjects-llama-cpp/c9d10c19-6af8-4d46-a536-b9c4650c996d/scratchpad/cuda-norot}
BIN=$REPO/build-cuda-dev/bin/llama-bench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
declare -A M=(
 [14B]="$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf|head -1)"
 [9B]="$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf|head -1)"
 [gemma26]="$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/*UD-IQ4_NL.gguf|head -1)"
 [glm]="$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf|head -1)"
)
run() { # side model kv depth mode
  local lib=""; [ "$1" = A ] && lib=$SAVED
  local args=$([ "$5" = pp ] && echo "-p 512 -n 0" || echo "-p 0 -n 64")
  LD_LIBRARY_PATH=$lib $BIN -m ${M[$2]} $args -d $4 -fa 1 -ngl 99 -ctk $3 -ctv $3 -r 3 2>&1 | grep -E "tg64|pp512" | grep -oE "[0-9.]+ ± " | head -1 | cut -d' ' -f1
}
for k in 14B 9B gemma26 glm; do for kv in f16 q8_0; do for d in 0 16384; do for mode in pp tg; do
  a=0; b=0
  for r in 1 2; do
    if [ $r = 1 ]; then o="A B"; else o="B A"; fi
    for s in $o; do x=$(run $s $k $kv $d $mode); [ $s = A ] && a=$(echo "$a+${x:-0}"|bc -l) || b=$(echo "$b+${x:-0}"|bc -l); done
  done
  echo "$k $kv d$d $mode: before $(echo "$a/2"|bc -l|cut -c1-7)  rotation $(echo "$b/2"|bc -l|cut -c1-7)"
done; done; done; done
echo ROT-AB-DONE
