#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
P=speedup-pr-20261119-
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; VKC=$B/llama.cpp-pr-vkc; TB=$VKC/build-vk/bin
M14=$H/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf
MG=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
bench() { local bin=$1; shift; "$bin/llama-bench" "$@" 2>&1 | tbl; }
micro() { # label bin ops...
  local l=$1 bin=$2; shift 2
  for op in "$@"; do echo "### micro $l $op"; B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o $op 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "^ +$op\(" | sed 's/  */ /g'; done
}
echo "##### B50 per-branch round $(date)"
# model-level configs, run for a side ($1 label, $2 bin dir)
m_xe2()  { for kv in f16 q4_0 q8_0 iq4_nl; do echo "### $1 9B $kv d8192 p2,8 n128"; bench $2 -m $M9 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,8 -n 128 -d 8192 -r 2; done; }
m_mla()  { for kv in q8_0 iq4_nl; do echo "### $1 GLM $kv d16384 tg64"; bench $2 -m $MG -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 64 -d 16384 -r 2; done; }
m_mlap() { for kv in q8_0 iq4_nl; do echo "### $1 GLM $kv pp512 d8192"; bench $2 -m $MG -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512 -n 0 -d 8192 -r 2; done; }
m_bar()  { echo "### $1 14B p512 n128"; bench $2 -m $M14 -ngl 99 -fa 1 -p 512 -n 128 -r 3; echo "### $1 27B IQ4_XS p512 n64"; bench $2 -m $M27 -ngl 99 -fa 1 -p 512 -n 64 -r 2; }
m_up()   { for ngl in 24 99; do echo "### $1 14B ngl$ngl p512,2 n64"; bench $2 -m $M14 -ngl $ngl -fa 1 -p 512,2 -n 64 -r 3; done; }
m_amv()  { echo "### $1 9B f16 tg128 r5"; bench $2 -m $M9 -ngl 99 -fa 1 -p 0 -n 128 -r 5; }

echo "== BASE (origin/master)"
micro base $BASE/test-backend-ops FLASH_ATTN_EXT ADD MUL
m_bar base $BASE; m_up base $BASE; m_xe2 base $BASE; m_mla base $BASE; m_mlap base $BASE; m_amv base $BASE

topic() { # name
  cd $VKC; git checkout -q --detach $P$1 || { echo "checkout fail $1"; return 1; }
  echo "== TOPIC $1 $(git rev-parse --short HEAD)"
  nice -n 19 cmake --build build-vk -j8 --target llama-bench test-backend-ops > $R/b50-topics-build.log 2>&1; local rc=$?
  echo "build rc=$rc"; [ $rc -ne 0 ] && return 1
  cp $BASE/test-backend-ops $TB/test-backend-ops-perf; patchelf --set-rpath '$ORIGIN' $TB/test-backend-ops-perf
  return 0
}
if topic vulkan-small-bar-vidmem; then
  m_bar "topic-default" $TB
  GGML_VK_ALLOW_SMALL_BAR_VIDMEM=1 m_bar "topic-ALLOW_SMALL_BAR=1" $TB
fi
if topic vulkan-host-upload; then m_up topic $TB; fi
if topic vulkan-intel-xe2-fa-decode; then
  echo "-- test"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | grep -E 'tests passed|FAIL' | head -3
  micro topic $TB/test-backend-ops-perf FLASH_ATTN_EXT; m_xe2 topic $TB
fi
if topic vulkan-fa-gqa-token-share; then
  echo "-- test"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | grep -E 'tests passed|FAIL' | head -3
  micro topic $TB/test-backend-ops-perf FLASH_ATTN_EXT
fi
if topic vulkan-fa-cm1-token-share; then
  echo "-- test"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | grep -E 'tests passed|FAIL' | head -3
  micro topic $TB/test-backend-ops-perf FLASH_ATTN_EXT; m_xe2 topic $TB
fi
if topic vulkan-mla-decode-head-groups; then
  echo "-- test"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | grep -E 'tests passed|FAIL' | head -3
  micro topic $TB/test-backend-ops-perf FLASH_ATTN_EXT; m_mla topic $TB
fi
if topic vulkan-fa-f16-scratch-large-heads; then
  echo "-- test"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | grep -E 'tests passed|FAIL' | head -3
  micro topic $TB/test-backend-ops-perf FLASH_ATTN_EXT; m_mlap topic $TB
fi
if topic vulkan-add-mul-vec4; then
  echo "-- test"; for o in ADD MUL; do $TB/test-backend-ops test -b Vulkan0 -o $o 2>&1 | grep -E 'tests passed|FAIL' | head -2; done
  micro topic $TB/test-backend-ops-perf ADD MUL; m_amv topic $TB
fi
cd $VKC; git checkout -q --detach ${P}vulkan
nice -n 19 cmake --build build-vk -j8 > $R/b50-topics-build.log 2>&1; echo "restore rc=$? HEAD=$(git rev-parse --short HEAD)"
echo B50-TOPICS-DONE
