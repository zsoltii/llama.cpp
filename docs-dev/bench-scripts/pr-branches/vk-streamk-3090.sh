#!/bin/bash
# vk-streamk-3090.sh: Vulkan (build-vk-merge) pp2048 with upstream's coopmat2 Stream-K matmul (default) vs GGML_VK_DISABLE_STREAM_K=1,
# for every best-commands.md model; interleaved A B / B A, -r 2, plus pp512 and pp2048@d8192 for the models where it matters.
# Motivation: Muse-Glimmer-30B (dense) pp2048 1478 (pre-merge) -> 1427 (merged), the K=19968 down projection 6.5 -> 7.6 ms.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
BIN=$REPO/build-vk-merge/bin/llama-bench
f() { for x in $H/models--$1/snapshots/*/$2; do [ -f "$x" ] && { echo $x; return; }; done; }
MODELS="
$(f unsloth--Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf)
$(f ornith-ai--Ornith-1.5-9B-GGUF Ornith-1.5-9B-Q4_K_M.gguf)
$(f unsloth--Phi-4-reasoning-plus-GGUF Phi-4-reasoning-plus-UD-Q4_K_XL.gguf)
$(f unsloth--gemma-4-12b-it-GGUF gemma-4-12b-it-UD-Q4_K_XL.gguf)
$(f unsloth--gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-IQ4_NL.gguf)
$(f unsloth--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS.gguf)
$(f unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf)
$(f unsloth--flint-GGUF flint-UD-Q3_K_XL.gguf)
$(f unsloth--flint-GGUF flint-UD-IQ3_XXS.gguf)
$(f unsloth--gpt-oss-20b-GGUF gpt-oss-20b-UD-Q4_K_XL.gguf)
$(f unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf)
$(f unsloth--Qwen3-14B-GGUF Qwen3-14B-Q4_K_M.gguf)
$(f unsloth--Qwen3.8-27B-GGUF Qwen3.8-27B-UD-IQ4_XS.gguf)
$(f bartowski--Laguna-XS-2.1-GGUF Laguna-XS-2.1-IQ4_NL.gguf)
$(f unsloth--LFM2.5-24B-A2B-GGUF LFM2.5-24B-A2B-UD-Q4_K_XL.gguf)
$(f unsloth--Muse-Glimmer-30B-GGUF Muse-Glimmer-30B-UD-Q4_K_XL.gguf)
$(f unsloth--Devstral-Small-2-24B-Instruct-2512-GGUF Devstral-Small-2-24B-Instruct-2512-UD-Q4_K_XL.gguf)
$(f unsloth--Magistral-Small-2509-GGUF Magistral-Small-2509-UD-Q4_K_XL.gguf)
"
run() { # envs model args
  env $1 $BIN -m $2 $3 -ub 2048 -b 2048 -fa 1 -ngl 99 -r 2 2>&1 | grep -E "pp[0-9]+" | grep -oE "[0-9.]+ ± " | head -1 | cut -d' ' -f1; }
for m in $MODELS; do
  [ -f "$m" ] || continue
  for spec in "-p 512 -n 0" "-p 2048 -n 0"; do
    a=0; b=0
    for o in "A B" "B A"; do for s in $o; do
      if [ $s = A ]; then x=$(run "" $m "$spec"); a=$(echo "$a+${x:-0}"|bc -l); else x=$(run GGML_VK_DISABLE_STREAM_K=1 $m "$spec"); b=$(echo "$b+${x:-0}"|bc -l); fi
    done; done
    echo "$(basename $m .gguf) [$spec]: stream-K $(echo "$a/2"|bc -l|cut -c1-7)  no-stream-K $(echo "$b/2"|bc -l|cut -c1-7)"
  done
done
echo STREAMK-DONE
