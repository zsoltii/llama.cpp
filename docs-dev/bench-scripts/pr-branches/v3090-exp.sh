#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
mic() { local l=$1 bin=$2 f=$3; echo "### mic $l"; B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'; }
bench() { local l=$1 d=$2 m=$3 kvs=$4; shift 4; for kv in $kvs; do echo "### $l $kv :: $*"; $d/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv "$@" 2>&1 | tbl; done; }
build() { git -C $VKC checkout -q -f --detach $1 && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp-build.log 2>&1; local rc=$?; echo "build $1 rc=$rc $(git -C $VKC rev-parse --short HEAD)"; return $rc; }
while ! grep -q V3090-CUDA-DONE $R/v3090-cuda.log 2>/dev/null; do sleep 20; done
cp $BASE/test-backend-ops $TB/test-backend-ops-perf; patchelf --set-rpath '$ORIGIN' $TB/test-backend-ops-perf
echo "##### 3090 experiments $(date)"
F128='hsk=128.*kv=8192,nb=512.*type_K=f16'; F256='hsk=256.*kv=8192,nb=512.*type_K=f16'
echo "== E1 noise base vs comb (prefill micro, 3 runs each)"
for i in 1 2 3; do mic "base run$i" $BASE/test-backend-ops "($F128)|($F256)"; done
build speedup-pr-20261119-vulkan
for i in 1 2 3; do mic "comb run$i" $TB/test-backend-ops-perf "($F128)|($F256)"; done
bench "base 14B pp512" $BASE $M14 "f16" -p 512 -n 0 -d 16384 -r 3
bench "comb 14B pp512" $TB $M14 "f16" -p 512 -n 0 -d 16384 -r 3
echo "== E2 bisect hd128 prefill (commits of -vulkan, oldest first)"
git -C $VKC log --reverse --format='%h %s' origin/master..speedup-pr-20261119-vulkan | cut -c1-110 > $R/v3090-vk-commits.txt
n=$(wc -l < $R/v3090-vk-commits.txt); echo "commits=$n"
for k in $(seq 1 $n); do
  sha=$(sed -n "${k}p" $R/v3090-vk-commits.txt | cut -d' ' -f1)
  if (( k % 3 == 0 || k == n )); then
    build $sha > /dev/null 2>&1 || { echo "k=$k $sha BUILD-FAILED"; continue; }
    echo "### bisect k=$k $(sed -n "${k}p" $R/v3090-vk-commits.txt)"
    for i in 1 2; do mic "bisect k=$k run$i" $TB/test-backend-ops-perf "$F128"; done
  fi
done
echo "== E3 hd256 decode row limit"
build speedup-pr-20261119-vulkan-fa-nvidia-hd256-decode
G='hsk=256.*kv=16384.*type_K=(f16|q8_0)'
mic "hd256-topic as-is" $TB/test-backend-ops-perf "$G"
for lim in 4 6; do
  sed -i "s/n_rows >= 2 \&\& n_rows <= 8;/n_rows >= 2 \&\& n_rows <= $lim;/" $VKC/ggml/src/ggml-vulkan/ggml-vulkan.cpp
  nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp-build.log 2>&1; echo "limit $lim build rc=$?"
  mic "hd256-topic limit<=$lim" $TB/test-backend-ops-perf "$G"
  bench "hd256-topic limit<=$lim 9B" $TB $M9 "f16 q8_0" -p 2,4,8 -n 128 -d 16384 -r 2
  git -C $VKC checkout -q -- ggml/src/ggml-vulkan/ggml-vulkan.cpp
done
echo "== E4 27B gqa6 verify"
bench "base 27B" $BASE $M27 "f16 q4_0 iq4_nl" -p 2,4,8 -n 32 -d 16384 -r 2
for t in fa-gqa-token-share fa-cm1-token-share; do build speedup-pr-20261119-vulkan-$t; bench "topic-$t 27B" $TB $M27 "f16 q4_0 iq4_nl" -p 2,4,8 -n 32 -d 16384 -r 2; done
build speedup-pr-20261119-vulkan; bench "comb 27B" $TB $M27 "f16 q4_0 iq4_nl" -p 2,4,8 -n 32 -d 16384 -r 2
echo V3090-EXP-DONE
