#!/bin/bash
# Correctness and speed check of the merged speedup (build-vk-merge / build-hip-merge) on the RX 6900 XT:
# 1. test-backend-ops (FLASH_ATTN_EXT, MUL_MAT, MUL_MAT_ID, SET_ROWS, POOL_1D, CONCAT; Vulkan also with KV chunks) + test-backend-sched,
# 2. speed of newbase (upstream c212d25ad-era base build) / old speedup / merged, build ORDER ROTATING per round (drift), HIP and Vulkan.
# SKIP_TESTS=1 skips the op tests. HIP 27B uses q8_0 KV (see below). Rows: 9B/14B pp512 and 14B tg64 at d0 and d16384, 14B f16 tg64 at d32768 / d65536, Gemma-26B and GLM pp512 @d8192.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); B=$HOME/IdeaProjects; H=$HOME/.cache/huggingface/hub
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
MG=$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf | head -1)
ML=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
echo "##### merge check $(date) $(git -C $REPO rev-parse --short HEAD)"
if [ -z "$SKIP_TESTS" ]; then
echo "== tests Vulkan"
for op in FLASH_ATTN_EXT MUL_MAT MUL_MAT_ID SET_ROWS POOL_1D CONCAT; do echo "-- $op: $($REPO/build-vk-merge/bin/test-backend-ops test -b Vulkan0 -o $op 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'tests passed|FAIL' | tail -2 | tr '\n' ' ')"; done
echo "-- FA KV chunks: $(GGML_VK_FA_KV_CHUNK=256 $REPO/build-vk-merge/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'tests passed|FAIL' | tail -2 | tr '\n' ' ')"
echo "-- test-backend-sched: $($REPO/build-vk-merge/bin/test-backend-sched 2>&1 | tail -1)"
echo "== tests HIP"
for op in FLASH_ATTN_EXT MUL_MAT MUL_MAT_ID SET_ROWS POOL_1D CONCAT; do echo "-- $op: $($REPO/build-hip-merge/bin/test-backend-ops test -b ROCm0 -o $op 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'tests passed|FAIL' | tail -2 | tr '\n' ' ')"; done
fi
for s in hip vk; do
  NAMES=(newbase oldspeedup merged)
  if [ $s = hip ]; then DIRS=($B/llama.cpp-pr-hip/build-hip/bin $REPO/build-rocm/bin $REPO/build-hip-merge/bin)
  else DIRS=($B/llama.cpp-pr-vk-base/build-vk/bin $REPO/build-vk/bin $REPO/build-vk-merge/bin); fi
  echo "##### speed $s $(date)"
  for rep in 0 1 2; do for k in 0 1 2; do i=$(( (k + rep) % 3 )); n=${NAMES[$i]}; d=${DIRS[$i]}
    echo "### $s $n rep$rep 9B";  $d/llama-bench -m $M9  -ngl 99 -fa 1 -p 512,8 -n 64 -d 0,16384 -r 3 2>&1 | tbl
    echo "### $s $n rep$rep 14B"; $d/llama-bench -m $M14 -ngl 99 -fa 1 -p 512,8 -n 64 -d 0,16384 -r 3 2>&1 | tbl
    kv27=iq4_nl; [ $s = hip ] && kv27=q8_0   # the HIP base has no iq4_nl FA kernel: CPU attention, hours at depth
    echo "### $s $n rep$rep 27B $kv27"; $d/llama-bench -m $M27 -ngl 99 -fa 1 -ctk $kv27 -ctv $kv27 -p 512,8 -n 64 -d 0,16384 -r 3 2>&1 | tbl
    echo "### $s $n rep$rep 14Bdeep"; $d/llama-bench -m $M14 -ngl 99 -fa 1 -p 0 -n 64 -d 32768,65536 -r 2 2>&1 | tbl
    echo "### $s $n rep$rep gemma26"; $d/llama-bench -m $MG -ngl 99 -fa 1 -p 512 -n 64 -d 0,8192 -r 3 2>&1 | tbl
    echo "### $s $n rep$rep GLM"; $d/llama-bench -m $ML -ngl 99 -fa 1 -p 512 -n 64 -d 0,8192 -r 3 2>&1 | tbl
  done; done
done
echo MERGE-CHECK-DONE
