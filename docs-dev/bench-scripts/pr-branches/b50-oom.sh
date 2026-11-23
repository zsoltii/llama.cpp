#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
TB=$B/llama.cpp-pr-vkc/build-vk/bin; BASE=$B/llama.cpp-pr-vk-base/build-vk/bin
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
SP=$SCRATCH
export GGML_VK_VISIBLE_DEVICES=1
while ! grep -q CLOSE2-DONE $HOME/llama-bench-results/b50-close2.log; do sleep 10; done
echo "##### OOM sweep $(date)"
for bal in 1900 2100 2300 2500; do
  $SP/ballast/ballast $bal 300 > $SP/ballast/b.out 2>&1 &
  while ! grep -q READY $SP/ballast/b.out; do sleep 1; done
  for w in base branch; do
    d=$BASE; [ $w = branch ] && d=$TB
    echo "### ballast=$bal $w"
    $d/llama-bench -m $M27 -ngl 99 -fa 1 -ub 512 -ctk q8_0 -ctv q8_0 -p 2048 -n 8 -d 8192 -r 1 2>&1 | grep -E "^\| qwen|rror|fail|alloc|terminate|what\(\)|Abort|-2" | cut -c1-220; echo "rc=${PIPESTATUS[0]}"
  done
  wait
done
echo OOM-DONE
