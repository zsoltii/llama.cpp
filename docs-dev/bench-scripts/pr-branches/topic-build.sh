#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp-pr-vkc
for t in vulkan-intel-xe2-fa-decode vulkan-mla-decode-head-groups vulkan-fa-f16-scratch-large-heads; do
  git checkout -q --detach speedup-pr-20261119-$t
  nice -n 19 cmake --build build-vk -j16 --target ggml-vulkan > $HOME/llama-bench-results/topic-build-$t.log 2>&1; echo "$t rc=$? $(git rev-parse --short HEAD)"
done
git checkout -q --detach speedup-pr-20261119-vulkan
nice -n 19 cmake --build build-vk -j16 > $HOME/llama-bench-results/topic-build-restore.log 2>&1; echo "restore rc=$? HEAD=$(git rev-parse --short HEAD)"
echo TOPIC-BUILD-DONE
