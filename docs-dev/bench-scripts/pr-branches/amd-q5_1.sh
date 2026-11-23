#!/bin/bash
# RX 6900 XT (Vulkan): q5_1 KV in the scalar FA verify path (fa-gqa-token-share): base vs the topic, FA micro for
# K=q5_1 (also q5_0, q4_1 for comparison) hd256 g4/g6 nb 1-3 kv 20736 and 9B/27B pp2/4/8 @d16384 with q5_1 KV.
# The perf-only cases (B50_PERF_ONLY) come from tools/test-backend-ops-perf-cases.patch.
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; VKC=$B/llama.cpp-pr-vkc; TB=$VKC/build-vk/bin
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
mic() { B50_PERF_ONLY=1 $1 perf -b Vulkan0 -o FLASH_ATTN_EXT -p 'hsk=256.*kv=20736.*type_K=(q5_1|q5_0|q4_1|q8_0)' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /' | cut -c1-140; }
build() { git -C $VKC checkout -q --detach $1 || { echo "CHECKOUT FAILED $1"; return 1; }; nice -n 19 cmake --build $VKC/build-vk -j16 > $R/amd-q51-build.log 2>&1; echo "build $1 rc=$? $(git -C $VKC rev-parse --short HEAD)"; }
echo "##### AMD q5_1 $(date)"
echo "== micro base"; mic $BASE/test-backend-ops
build speedup-pr-20261119-vulkan-fa-gqa-token-share || exit 1
echo "== micro topic"; mic $TB/test-backend-ops-perf
for rep in 1 2; do for who in base topic; do [ $who = base ] && d=$BASE || d=$TB
  echo "### $who 9B q5_1 rep$rep";  $d/llama-bench -m $M9  -ngl 99 -fa 1 -ctk q5_1 -ctv q5_1 -p 2,4,8 -n 0 -d 16384 -r 3 2>&1 | tbl
  echo "### $who 27B q5_1 rep$rep"; $d/llama-bench -m $M27 -ngl 99 -fa 1 -ctk q5_1 -ctv q5_1 -p 2,4,8 -n 0 -d 16384 -r 3 2>&1 | tbl
done; done
build speedup-pr-20261119-vulkan
echo AMD-Q51-DONE
