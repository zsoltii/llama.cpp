#!/bin/bash
# prof-models-rocm.sh [model-substring...]: GGML_CUDA_OP_PROF breakdown for pp512 and tg64 of each model on ROCm0
cd ~/IdeaProjects/llama.cpp
H=$HOME/.cache/huggingface/hub
declare -A M=(
 [qwen35-9b]="$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf)"
 [bolt]="$(ls $H/models--unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf)"
 [gemma12]="$(ls $H/models--unsloth--gemma-4-12b-it-GGUF/snapshots/*/gemma-4-12b-it-UD-Q4_K_XL.gguf)"
 [gptoss]="$(ls $H/models--unsloth--gpt-oss-20b-GGUF/snapshots/*/gpt-oss-20b-UD-Q4_K_XL.gguf)"
 [gemma26]="$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/*UD-IQ4_NL.gguf)"
 [flint]="$(ls $H/models--unsloth--flint-GGUF/snapshots/*/flint-UD-IQ3_XXS.gguf)"
 [glm]="$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf)"
 [lfm]="$(ls $H/models--unsloth--LFM2.5-24B-A2B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf)"
 [qwen38]="$(ls $H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af*/Qwen3.8-27B-UD-IQ4_XS.gguf)"
 [muse]="$(ls $H/models--unsloth--Muse-Glimmer-30B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf)"
)
for k in ${@:-qwen35-9b bolt gemma12 gptoss gemma26 flint glm lfm qwen38 muse}; do
  echo "######## $k"
  for mode in "-p 512 -n 0 -ub 512" "-p 0 -n 64"; do
    echo "--- $mode"
    GGML_CUDA_OP_PROF=1 build-rocm/bin/llama-bench -m ${M[$k]} $mode -ctk q8_0 -ctv q8_0 -fa 1 -ngl 99 -r 1 2>&1 | grep -A9 "OP_PROF" | grep -v "^$\|build:" | cut -c1-110
  done
done
echo finished
