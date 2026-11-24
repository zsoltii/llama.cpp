#!/bin/bash
# sched-input-staging at depth on the RTX 3090 (Vulkan, partial offload): default (staged inputs) vs GGML_SCHED_SYNC_INPUTS=1 (old path),
# on the merged speedup build. 14B Q4_K_M -ngl 24 and 9B Q4_K_XL -ngl 20: pp512 at depth 0 and 16384, pp2 @16384, tg64 @16384.
# Interleaved A B / B A, -r 3.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
BIN=$REPO/build-vk-merge/bin/llama-bench
declare -A M=(
 [14B]="$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf|head -1)"
 [9B]="$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf|head -1)"
)
declare -A NGL=( [14B]=24 [9B]=20 )
run() { # side model args pattern
  local env=""; [ "$1" = B ] && env="GGML_SCHED_SYNC_INPUTS=1"
  env $env $BIN -m ${M[$2]} -ngl ${NGL[$2]} -fa 1 $3 -r 3 2>&1 | grep -E "$4" | grep -oE "[0-9.]+ ± " | head -1 | cut -d' ' -f1
}
t() { # model label args pattern
  local a=0 b=0 x
  for r in 1 2; do
    if [ $r = 1 ]; then o="A B"; else o="B A"; fi
    for s in $o; do x=$(run $s $1 "$3" "$4"); [ $s = A ] && a=$(echo "$a+${x:-0}"|bc -l) || b=$(echo "$b+${x:-0}"|bc -l); done
  done
  echo "$1 -ngl ${NGL[$1]} $2: staged $(echo "$a/2"|bc -l|cut -c1-7)  sync-inputs $(echo "$b/2"|bc -l|cut -c1-7)"
}
for k in 14B 9B; do
  t $k "pp512 d0"      "-p 512 -n 0 -d 0"       "pp512"
  t $k "pp512 d16384"  "-p 512 -n 0 -d 16384"   "pp512"
  t $k "pp2 d16384"    "-p 2 -n 0 -d 16384"     "pp2"
  t $k "tg64 d16384"   "-p 0 -n 64 -d 16384"    "tg64"
done
echo STAGING-DONE
