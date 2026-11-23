#!/bin/bash
# RX 6900 XT: check that the MLA head-group split is ON by default on AMD (and only there) in ../llama.cpp-pr-vkc:
# GLM tg64 @d16384 f16 / q8_0 / iq4_nl: default, GGML_VK_FA_MLA_SPLIT=0 (off) and the base build, 2 interleaved reps; FA tests.
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub; BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin
ML=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
echo "##### AMD MLA default $(date) tip $(git -C $B/llama.cpp-pr-vkc rev-parse --short HEAD)"
echo "== tests"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "tests passed|FAIL" | head -3
for rep in 1 2; do for kv in f16 q8_0 iq4_nl; do a=""; [ $kv != f16 ] && a="-ctk $kv -ctv $kv"
  echo "### base GLM $kv rep$rep"; $BASE/llama-bench -m $ML -ngl 99 -fa 1 $a -p 0 -n 64 -d 16384 -r 3 2>&1 | tbl
  echo "### default GLM $kv rep$rep"; $TB/llama-bench -m $ML -ngl 99 -fa 1 $a -p 0 -n 64 -d 16384 -r 3 2>&1 | tbl
  echo "### split0 GLM $kv rep$rep"; GGML_VK_FA_MLA_SPLIT=0 $TB/llama-bench -m $ML -ngl 99 -fa 1 $a -p 0 -n 64 -d 16384 -r 3 2>&1 | tbl
done; done
echo AMD-MLA-DONE
