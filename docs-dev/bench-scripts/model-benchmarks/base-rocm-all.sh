#!/bin/bash
# base-rocm-all.sh OUT: pp2048 + tg128 (depth 0) for every model that fits the 16 GB 6900 XT, ROCm0, KV q8_0, ub 512
cd ~/IdeaProjects/llama.cpp
H=$HOME/.cache/huggingface/hub
for m in $(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf) \
  $H/models--unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf \
  $H/models--ornith-ai--Ornith-1.5-9B-GGUF/snapshots/*/Ornith-1.5-9B-Q4_K_M.gguf \
  $H/models--unsloth--gemma-4-12b-it-GGUF/snapshots/*/gemma-4-12b-it-UD-Q4_K_XL.gguf \
  $H/models--unsloth--Phi-4-reasoning-plus-GGUF/snapshots/*/*UD-Q4_K_XL.gguf \
  $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf \
  $H/models--unsloth--gpt-oss-20b-GGUF/snapshots/*/gpt-oss-20b-UD-Q4_K_XL.gguf \
  $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/*UD-IQ4_NL.gguf \
  $H/models--unsloth--Devstral-Small-2-24B-Instruct-2512-GGUF/snapshots/*/*UD-Q4_K_XL.gguf \
  $H/models--unsloth--flint-GGUF/snapshots/*/flint-UD-IQ3_XXS.gguf \
  $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf \
  $H/models--unsloth--LFM2.5-24B-A2B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf \
  $H/models--unsloth--Magistral-Small-2509-GGUF/snapshots/*/*UD-Q4_K_XL.gguf \
  $(ls $H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af*/Qwen3.8-27B-UD-IQ4_XS.gguf) \
  $H/models--unsloth--Muse-Glimmer-30B-GGUF/snapshots/*/*UD-Q4_K_XL.gguf; do
  echo "== $(basename $m)"
  build-rocm/bin/llama-bench -m $m -p 2048 -n 128 -ub 512 -ctk q8_0 -ctv q8_0 -fa 1 -ngl 99 -r 2 2>&1 | grep -E '^\| ' | grep -v -E "model|---" | sed -E 's/ +/ /g' | awk -F'|' '{print $2,$3,$(NF-2), $(NF-1)}'
done
echo finished
