#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
MG=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
while ! grep -q B50-TOPICS-DONE $R/b50-topics.log; do sleep 20; done
echo "##### B50 follow-up $(date) (combined -vulkan tip $(git -C $B/llama.cpp-pr-vkc rev-parse --short HEAD))"
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
mic() { # label bin filter [env...]
  local l=$1 bin=$2 f=$3
  echo "### mic $l"; B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed 's/  */ /g'
}
cp $BASE/test-backend-ops $TB/test-backend-ops-perf; patchelf --set-rpath '$ORIGIN' $TB/test-backend-ops-perf
echo "== A: MLA head groups on the combined branch, GGML_VK_FA_MLA_SPLIT 0 vs 1"
for s in 0 1; do GGML_VK_FA_MLA_SPLIT=$s mic "comb split=$s" $TB/test-backend-ops-perf 'hsk=576'; done
for s in 0 1; do for kv in q8_0 iq4_nl; do echo "### comb split=$s GLM $kv d16384 tg64"; GGML_VK_FA_MLA_SPLIT=$s $TB/llama-bench -m $MG -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 64 -d 16384 -r 2 2>&1 | tbl; done; done
echo "== B: MLA prefill (hsk576, kv8192, 512 rows), base vs comb x3"
for i in 1 2 3; do mic "base run$i" $BASE/test-backend-ops 'hsk=576.*kv=8192'; mic "comb run$i" $TB/test-backend-ops-perf 'hsk=576.*kv=8192'; done
echo "== C: combined branch, 9B d8192 p2,8 n128 (xe2 + cm1 together)"
for kv in f16 q4_0 q8_0 iq4_nl; do echo "### comb 9B $kv d8192 p2,8 n128"; $TB/llama-bench -m $M9 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,8 -n 128 -d 8192 -r 2 2>&1 | tbl; done
echo B50-FOLLOWUP-DONE
