#!/bin/bash
# RX 6900 XT (Vulkan): check the RDNA2 hd256 decode-tile split_k fix (fa_rdna2_256) in ../llama.cpp-pr-vkc against base.
# FA tests (+KV-chunk mode), hd256 micro nb 1-8, 27B pp2/4/8 and 9B pp2/4/8 @d16384, f16 and iq4_nl KV, interleaved, -r 3.
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
echo "##### AMD rdna2 split fix $(date) tip $(git -C $B/llama.cpp-pr-vkc rev-parse --short HEAD)+worktree"
echo "== tests"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "tests passed|FAIL" | head -3
GGML_VK_FA_KV_CHUNK=256 $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "tests passed|FAIL" | head -3
echo "== micro hd256 nb1-8 (comb+fix)"; B50_PERF_ONLY=1 $TB/test-backend-ops-perf perf -b Vulkan0 -o FLASH_ATTN_EXT -p 'hsk=256.*nr23=\[(4|6),1\].*type_K=(f16|iq4_nl)' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /' | cut -c1-150
for rep in 1 2; do
  for kv in f16 iq4_nl; do
    for who in base fix; do
      [ $who = base ] && d=$BASE || d=$TB
      echo "### $who 27B $kv rep$rep"; $d/llama-bench -m $M27 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,4,8 -n 0 -d 16384 -r 3 2>&1 | tbl
      echo "### $who 9B $kv rep$rep";  $d/llama-bench -m $M9  -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,4,8 -n 0 -d 16384 -r 3 2>&1 | tbl
    done
  done
done
echo AMD-FIX-DONE
