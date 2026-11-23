#!/bin/bash
B=$HOME/IdeaProjects; W=$B/llama.cpp-pr-vkc; R=$HOME/llama-bench-results
H=$HOME/.cache/huggingface/hub
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
echo "##### B50 gate check $(date)"
cd $W; nice -n 19 cmake --build build-vk -j8 --target llama-bench test-backend-ops > $R/b50-gate-build.log 2>&1; rc=$?; echo "build rc=$rc"; [ $rc -ne 0 ] && exit 1
for t in FLASH_ATTN_EXT; do build-vk/bin/test-backend-ops test -b Vulkan0 -o $t 2>&1 | grep -E 'tests passed|FAIL' | head -3; done
GGML_VK_FA_KV_CHUNK=256 build-vk/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | grep -E 'tests passed|FAIL' | head -3
for kv in q8_0 q4_0; do echo "### comb gated 9B $kv"
build-vk/bin/llama-bench -m $M9 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512 -n 0 -d 16384 -r 4 2>&1 | grep -E 'pp512' | cut -c1-140; done
echo B50-GATE-DONE
