#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
mic() { local l=$1 bin=$2 f=$3; echo "### mic $l"; B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'; }
echo "##### 3090 final check of recomposed -vulkan $(date)"
git -C $VKC checkout -q -f --detach speedup-pr-20261119-vulkan && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-final-build.log 2>&1; echo "build rc=$? $(git -C $VKC rev-parse --short HEAD)"
echo "== tests"; for op in FLASH_ATTN_EXT MUL_MAT MUL_MAT_ID SET_ROWS; do echo "$op: $($TB/test-backend-ops test -b Vulkan0 -o $op 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'tests passed|FAIL' | head -2)"; done
echo "$(GGML_VK_FA_KV_CHUNK=256 $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'tests passed|FAIL' | head -2) (FA chunk 256)"
mic "comb2" $TB/test-backend-ops-perf 'hsk=256.*kv=16384.*type_K=(f16|q8_0|iq4_nl)'
for kv in f16 q4_0 iq4_nl; do echo "### comb2 27B $kv :: -p 2,4,8 -n 32 -d 16384 -r 2"; $TB/llama-bench -m $M27 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,4,8 -n 32 -d 16384 -r 2 2>&1 | tbl; done
for kv in f16 q8_0 q4_0 iq4_nl; do echo "### comb2 9B $kv :: -p 2,4,8 -n 128 -d 16384 -r 2"; $TB/llama-bench -m $M9 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,4,8 -n 128 -d 16384 -r 2 2>&1 | tbl; done
echo V3090-FINAL-DONE
