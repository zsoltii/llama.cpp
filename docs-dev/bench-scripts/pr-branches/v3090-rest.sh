#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
SP=$SCRATCH
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
while ! grep -q B3090-TOPICS-DONE $R/v3090-perf.log 2>/dev/null; do sleep 20; done
echo "##### 3090 OOM sweep (Vulkan) $(date)"
git -C $VKC checkout -q --detach speedup-pr-20261119-vulkan-oom-alloc-failed && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-build-oom.log 2>&1; echo "build oom rc=$? $(git -C $VKC rev-parse --short HEAD)"
export GGML_VK_VISIBLE_DEVICES=1
for bal in 6000 6500 7000 7500 8000 8500; do
  $SP/ballast/ballast $bal 330 3090 > $SP/ballast/b.out 2>&1 &
  BP=$!
  while ! grep -q READY $SP/ballast/b.out && kill -0 $BP 2>/dev/null; do sleep 1; done
  if ! grep -q READY $SP/ballast/b.out; then echo "ballast $bal failed: $(cat $SP/ballast/b.out | head -2)"; continue; fi
  for w in base topic; do
    d=$BASE; [ $w = topic ] && d=$TB
    echo "### ballast=$bal $w"
    $d/llama-bench -m $M27 -ngl 99 -fa 1 -ub 512 -ctk q8_0 -ctv q8_0 -p 2048 -n 8 -d 16384 -r 1 > $SP/oom-run.txt 2>&1; rc=$?
    grep -E "^\| qwen|rror|fail|alloc|terminate|what\(\)|Abort| -2" $SP/oom-run.txt | cut -c1-200 | head -8; echo "rc=$rc"
  done
  wait $BP
done
git -C $VKC checkout -q --detach speedup-pr-20261119-vulkan && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-restore.log 2>&1; echo "restore rc=$?"
echo V3090-OOM-DONE
