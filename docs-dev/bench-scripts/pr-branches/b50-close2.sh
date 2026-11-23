#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
TB=$B/llama.cpp-pr-vkc/build-vk/bin; BA=$B/../IdeaProjects/llama.cpp/../llama.cpp-pr-vkc
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
SP=$SCRATCH
export GGML_VK_VISIBLE_DEVICES=1
echo "##### close2 small-bar with ballast $(date)"
for bal in 1200 1500; do
  $SP/ballast/ballast $bal 420 > $SP/ballast/b.out 2>&1 &
  while ! grep -q READY $SP/ballast/b.out; do sleep 1; done
  for env in default old; do
    echo "### ballast=$bal small-bar=$env"
    if [ $env = old ]; then export GGML_VK_ALLOW_SMALL_BAR_VIDMEM=1; else unset GGML_VK_ALLOW_SMALL_BAR_VIDMEM; fi
    $TB/llama-bench -m $M27 -ngl 99 -fa 1 -ub 256 -ctk q4_0 -ctv q4_0 -p 256 -n 32 -d 4096 -r 2 2>&1 | grep -E "^\||error|fail|alloc" | grep -v "^| model\|^| -" | cut -c1-200
  done
  wait   # ballast exits by itself
done
echo CLOSE2-DONE
