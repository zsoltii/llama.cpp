#!/bin/bash
TB=$HOME/IdeaProjects/llama.cpp-pr-vkc/build-vk/bin
export GGML_VK_VISIBLE_DEVICES=1
echo "##### 3090 Vulkan tests on combined $(git -C $HOME/IdeaProjects/llama.cpp-pr-vkc rev-parse --short HEAD) $(date)"
$TB/test-backend-ops test -b Vulkan0 -o NONE_ 2>&1 | grep -E "Device|description|memory" | head -3
for op in SET_ROWS ADD MUL POOL_1D RMS_NORM CONCAT MUL_MAT_ID MUL_MAT FLASH_ATTN_EXT; do
  echo "== $op"; $TB/test-backend-ops test -b Vulkan0 -o $op 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "tests passed|FAIL|ERROR|error" | head -5
done
echo "== FA with GGML_VK_FA_KV_CHUNK=256"; GGML_VK_FA_KV_CHUNK=256 $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "tests passed|FAIL|ERROR" | head -5
echo V3090-TESTS-DONE
