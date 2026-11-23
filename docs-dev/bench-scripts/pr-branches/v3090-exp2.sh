#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
build() { git -C $VKC checkout -q -f --detach $1 && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp2-build.log 2>&1; local rc=$?; echo "build $1 rc=$rc $(git -C $VKC rev-parse --short HEAD)"; return $rc; }
while ! grep -q V3090-EXP-DONE $R/v3090-exp.log 2>/dev/null; do sleep 20; done
echo "##### 3090 exp2 (partial offload, interleaved A/B) $(date)"
for t in host-upload; do
  build speedup-pr-20261119-vulkan-$t
  for i in 1 2 3; do
    for w in base topic; do d=$BASE; [ $w = topic ] && d=$TB
      echo "### $w-$t 14B ngl20 round$i"; $d/llama-bench -m $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2 2>&1 | tbl
      echo "### $w-$t 27B ngl30 round$i"; $d/llama-bench -m $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 1 2>&1 | tbl
    done
  done
done
build speedup-pr-20261119-sched-input-staging
for i in 1 2 3; do
  for w in base topic; do d=$BASE; [ $w = topic ] && d=$TB
    echo "### $w-sched 14B ngl20 round$i"; $d/llama-bench -m $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2 2>&1 | tbl
  done
done
build speedup-pr-20261119-vulkan
echo V3090-EXP2-DONE
