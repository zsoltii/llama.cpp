#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
export GGML_VK_VISIBLE_DEVICES=1
mic() { local l=$1 bin=$2 f=$3; echo "### mic $l"; B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'; }
build() { git -C $VKC checkout -q -f --detach $1 && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp4-build.log 2>&1; echo "build $1 rc=$? $(git -C $VKC rev-parse --short HEAD)"; }
while ! grep -q V3090-EXP3-DONE $R/v3090-exp3.log 2>/dev/null; do sleep 20; done
cp $BASE/test-backend-ops $TB/test-backend-ops-perf; patchelf --set-rpath '$ORIGIN' $TB/test-backend-ops-perf
echo "##### 3090 exp4: hd256 verify nb1-8 on base / topic / comb $(date)"
G='hsk=256.*kv=16384.*type_K=(f16|q8_0|iq4_nl)'
for i in 1 2; do mic "base run$i" $BASE/test-backend-ops "$G"; done
build speedup-pr-20261119-vulkan-fa-nvidia-hd256-decode
mic "topic-hd256 clean" $TB/test-backend-ops-perf "$G"
build speedup-pr-20261119-vulkan
mic "comb" $TB/test-backend-ops-perf "$G"
echo V3090-EXP4-DONE
