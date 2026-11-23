#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
MG=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
bench() { # label bindir model kvlist "bench args"
  local l=$1 d=$2 m=$3 kvs=$4; shift 4
  for kv in $kvs; do echo "### $l $kv :: $*"; $d/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv "$@" 2>&1 | tbl; done
}
mic() { echo "### mic $1"; B50_PERF_ONLY=1 $TB/test-backend-ops-perf perf -b Vulkan0 -o FLASH_ATTN_EXT -p 'hsk=576' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'; }
build() { # branch
  git -C $VKC checkout -q --detach $1 && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/final-build-$(echo $1 | tr '/' '_').log 2>&1; echo "build $1 rc=$? $(git -C $VKC rev-parse --short HEAD)"
}
set9()  { bench "$1" $2 $M9 "q4_0 q8_0 iq4_nl" -p 2,8,512 -n 128 -d 8192 -r 2; }
set14() { bench "$1" $2 $M14 "q4_0 q8_0 iq4_nl" -p 2,8,512 -n 128 -d 16384 -r 1; }
echo "##### B50 final $(date)"
echo "== BASE"; set9 "base 9B" $BASE; set14 "base 14B" $BASE
echo "== TOPIC dequant-transpose-types"
build speedup-pr-20261119-vulkan-fa-dequant-transpose-types
set9 "topic-dequant 9B" $TB; bench "topic-dequant 14B" $TB $M14 "q4_0 iq4_nl" -p 512 -n 0 -d 16384 -r 1
echo "== TOPIC intel-xe2-fa-decode"
build speedup-pr-20261119-vulkan-intel-xe2-fa-decode
set9 "topic-xe2 9B" $TB; bench "topic-xe2 14B" $TB $M14 "q4_0 q8_0 iq4_nl" -p 2,8 -n 128 -d 16384 -r 1; mic "topic-xe2"
echo "== TOPIC fa-f16-scratch-large-heads"
build speedup-pr-20261119-vulkan-fa-f16-scratch-large-heads
set9 "topic-f16scratch 9B" $TB; mic "topic-f16scratch"; bench "topic-f16scratch GLM" $TB $MG "q8_0 iq4_nl" -p 512 -n 0 -d 8192 -r 1
echo "== COMBINED new -vulkan tip"
build speedup-pr-20261119-vulkan
set9 "comb 9B" $TB; set14 "comb 14B" $TB; mic "comb"
echo B50-FINAL-DONE
