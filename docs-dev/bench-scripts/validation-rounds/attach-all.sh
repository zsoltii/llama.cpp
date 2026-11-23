#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
T=docs-dev/llama-server-perf/tests/attach-test.py
VK=build-vk/bin/llama-server
for smp in default qwen qwen-dry; do
  echo "=== $(date +%T) b50-vk-$smp"
  python3 $T --name b50-vk-$smp --bin $VK --dev Vulkan2 --sampling $smp --seeds 1,2,3,4,5,6 --env LLAMA_MTP_DEFER_CATCHUP=1 2>&1 | grep -v CMD
done
echo "=== $(date +%T) b50-vk-qwen-nomtp"
python3 $T --name b50-vk-qwen-nomtp --bin $VK --dev Vulkan2 --sampling qwen --seeds 1,2,3,4,5,6 --no-mtp 2>&1 | grep -v CMD
echo "=== $(date +%T) done"
