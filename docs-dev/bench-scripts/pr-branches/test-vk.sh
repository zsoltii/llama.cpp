#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
for op in SET_ROWS CONCAT POOL_1D ADD MUL RMS_NORM MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do
  echo "-- $op"; nice -n 19 build-vk/bin/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror|NVIDIA GeForce' | tail -6 | cut -c1-260
done
echo VK-TESTS-DONE
