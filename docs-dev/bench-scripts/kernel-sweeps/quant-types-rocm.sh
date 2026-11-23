#!/bin/bash
# quant-types-rocm.sh OUT: pp512 + tg128 per quantization type, ROCm0. Source: Qwen3-14B Q4_K_M requantized with --pure --allow-requantize
# (speed only, the quality of the requantized files is irrelevant). Usage: quant-types-rocm.sh [BIN_DIR] [TYPES...]
cd ~/IdeaProjects/llama.cpp
BIN=${1:-build-rocm/bin}; shift
SRC=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf)
D=$HOME/llama-bench-results/models/rq; mkdir -p $D
TYPES=${@:-"Q2_K Q3_K_S Q3_K_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS Q4_0 Q4_K_M Q5_K_M Q6_K Q8_0"}
for t in $TYPES; do
  f=$D/q14b-$t.gguf
  if [ ! -f $f ]; then
    imx=""; [ -n "$IMATRIX" ] && imx="--imatrix $IMATRIX"
    $BIN/llama-quantize --allow-requantize --pure $imx $SRC $f $t > $D/q-$t.log 2>&1 || { echo "== $t: quantize failed: $(tail -1 $D/q-$t.log)"; rm -f $f; continue; }
  fi
  echo "== $t $(du -h $f | cut -f1)"
  $BIN/llama-bench -m $f -p 512 -n 128 -ub 512 -fa 1 -ngl 99 -r 3 2>&1 | grep -E "pp512|tg128" | sed -E 's/ +/ /g' | awk -F'|' '{print $2,$(NF-2),$(NF-1)}'
done
echo finished
