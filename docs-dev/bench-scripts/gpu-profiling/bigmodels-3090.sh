#!/bin/bash
# bigmodels-3090.sh: the larger models that fit the RTX 3090 (CUDA, build-cuda-dev), per model:
#  1. fusion switches OFF vs ON (GGML_CUDA_DISABLE_FUSION_ALIAS / _NORM_SCALAR_FUSION / _REPEAT_GET_ROWS), tg128 + pp512, interleaved
#  2. K/V rotation: libs saved before the port (A) vs current (B), pp512 and tg64 at depth 8192
#  3. GGML_CUDA_OP_PROF tg64 (unfused ops only, shares are meaningful) saved to $OUT/prof-<model>.txt for the next fusion round
# Usage: bigmodels-3090.sh [model-key ...]   (default: all keys below)
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
OUT=${OUT:-$HOME/llama-bench-results/bigmodels}; mkdir -p $OUT
SAVED=${SAVED:-/tmp/claude-1000/-home-zsoltii-IdeaProjects-llama-cpp/c9d10c19-6af8-4d46-a536-b9c4650c996d/scratchpad/cuda-norot}
BIN=$REPO/build-cuda-dev/bin/llama-bench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
f() { for x in $H/models--$1/snapshots/*/$2; do [ -f "$x" ] && { echo $x; return; }; done; }  # skip dangling snapshot links
declare -A M=(
 [gemma12]="$(f unsloth--gemma-4-12b-it-GGUF gemma-4-12b-it-UD-Q4_K_XL.gguf)"
 [gptoss20]="$(f unsloth--gpt-oss-20b-GGUF gpt-oss-20b-UD-Q4_K_XL.gguf)"
 [devstral24]="$(f unsloth--Devstral-Small-2-24B-Instruct-2512-GGUF Devstral-Small-2-24B-Instruct-2512-UD-Q4_K_XL.gguf)"
 [qwen27]="$(f unsloth--Qwen3.8-27B-GGUF Qwen3.8-27B-UD-IQ4_XS.gguf)"
 [magistral24]="$(f unsloth--Magistral-Small-2509-GGUF Magistral-Small-2509-UD-Q4_K_XL.gguf)"
 [lfm24]="$(f unsloth--LFM2.5-24B-A2B-GGUF LFM2.5-24B-A2B-UD-Q4_K_XL.gguf)"
 [muse30]="$(f unsloth--Muse-Glimmer-30B-GGUF Muse-Glimmer-30B-UD-Q4_K_XL.gguf)"
 [nemo30]="$(f unsloth--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS.gguf)"
 [laguna]="$(f bartowski--Laguna-XS-2.1-GGUF Laguna-XS-2.1-IQ4_NL.gguf)"
 [phi4]="$(f unsloth--Phi-4-reasoning-plus-GGUF Phi-4-reasoning-plus-UD-Q4_K_XL.gguf)"
)
OFF="GGML_CUDA_DISABLE_FUSION_ALIAS=1 GGML_CUDA_DISABLE_NORM_SCALAR_FUSION=1 GGML_CUDA_DISABLE_REPEAT_GET_ROWS=1"
bench() { # envs libdir model args pattern
  env $1 LD_LIBRARY_PATH=$2 $BIN -m $3 $4 -fa 1 -ngl 99 -r 2 2>&1 | grep -E "$5" | grep -oE "[0-9.]+ ± " | head -1 | cut -d' ' -f1
}
ab() { # label envA libA envB libB model args pattern
  local a=0 b=0 x
  for r in 1 2; do
    if [ $r = 1 ]; then o="A B"; else o="B A"; fi
    for s in $o; do
      if [ $s = A ]; then x=$(bench "$2" "$3" $6 "$7" "$8"); a=$(echo "$a+${x:-0}"|bc -l)
      else x=$(bench "$4" "$5" $6 "$7" "$8"); b=$(echo "$b+${x:-0}"|bc -l); fi
    done
  done
  printf "%s: A %s  B %s\n" "$1" "$(echo "$a/2"|bc -l|cut -c1-7)" "$(echo "$b/2"|bc -l|cut -c1-7)"
}
for k in ${@:-gemma12 gptoss20 devstral24 qwen27 magistral24 lfm24 muse30 nemo30 laguna phi4}; do
  m=${M[$k]}; [ -n "$m" ] && [ -f "$m" ] || { echo "$k: model missing"; continue; }
  echo "##### $k $(basename $m)"
  ab "$k fusion-off(A)/on(B) tg128" "$OFF" "" "" "" $m "-p 0 -n 128" "tg128"
  ab "$k fusion-off(A)/on(B) pp512" "$OFF" "" "" "" $m "-p 512 -n 0" "pp512"
  ab "$k rotation before(A)/after(B) pp512 d8192" "" "$SAVED" "" "" $m "-p 512 -n 0 -d 8192" "pp512"
  ab "$k rotation before(A)/after(B) tg64 d8192" "" "$SAVED" "" "" $m "-p 0 -n 64 -d 8192" "tg64"
  GGML_CUDA_OP_PROF=1 $BIN -m $m -p 0 -n 64 -fa 1 -ngl 99 -r 1 2>&1 | grep -E "us/call|OP_PROF" > $OUT/prof-$k.txt
done
echo BIGMODELS-DONE
