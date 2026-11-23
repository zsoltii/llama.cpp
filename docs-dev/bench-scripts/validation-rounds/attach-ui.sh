#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
T=docs-dev/llama-server-perf/tests/attach-test.py
VK=build-vk/bin/llama-server
for smp in default qwen; do
  echo "=== $(date +%T) b50-vk-ui-$smp"
  python3 $T --name b50-vk-ui-$smp --bin $VK --dev Vulkan2 --sampling $smp --seeds 1,2,3,4,5,6 --env LLAMA_MTP_DEFER_CATCHUP=1 2>&1 | grep -v CMD
done
echo "=== $(date +%T) done"
