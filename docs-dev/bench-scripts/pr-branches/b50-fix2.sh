#!/bin/bash
B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
TB=$B/llama.cpp-pr-vkc/build-vk/bin
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
MG=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
echo "##### B50 fix2 $(date) tip $(git -C $B/llama.cpp-pr-vkc rev-parse --short HEAD)"
echo "== A: FLASH_ATTN_EXT tests"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "tests passed|FAIL|ERROR" | head
echo "== B: micro"; B50_PERF_ONLY=1 $TB/test-backend-ops-perf perf -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'
echo "== C: 9B d8192 p2,8 n128"
for kv in f16 q4_0 q8_0 iq4_nl; do echo "### 9B $kv"; $TB/llama-bench -m $M9 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,8 -n 128 -d 8192 -r 2 2>&1 | tbl; done
echo "== D: GLM d16384"
for kv in q8_0 iq4_nl; do echo "### GLM $kv pp512 tg64 d16384"; $TB/llama-bench -m $MG -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512 -n 64 -d 16384 -r 1 2>&1 | tbl; done
echo B50-FIX2-DONE
