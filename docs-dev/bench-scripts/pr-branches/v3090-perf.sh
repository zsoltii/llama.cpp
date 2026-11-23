#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
SP=$SCRATCH
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
MG=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
MB=$(ls $H/models--unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/snapshots/*/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
bench() { local l=$1 d=$2 m=$3 kvs=$4; shift 4
  for kv in $kvs; do echo "### $l $kv :: $*"; $d/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv "$@" 2>&1 | tbl; done; }
benchn() { local l=$1 d=$2 m=$3; shift 3; echo "### $l :: $*"; $d/llama-bench -m $m "$@" 2>&1 | tbl; }   # no kv/ngl args
mic() { local l=$1 bin=$2 f=$3; echo "### mic $l"
  B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'; }
build() { git -C $VKC checkout -q --detach $1 && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-build-$(echo $1 | tr '/' '_').log 2>&1; local rc=$?; echo "build $1 rc=$rc $(git -C $VKC rev-parse --short HEAD)"; return $rc; }
while ! grep -q "cuda base build rc=" $R/cuda-base-build.log 2>/dev/null; do sleep 20; done
while ! grep -q V3090-TESTS-DONE $R/v3090-tests.log 2>/dev/null; do sleep 10; done
cp $BASE/test-backend-ops $TB/test-backend-ops-perf; patchelf --set-rpath '$ORIGIN' $TB/test-backend-ops-perf
set9()  { bench "$1 9B" $2 $M9 "f16 q8_0 q4_0 iq4_nl" -p 2,4,8 -n 128 -d 16384 -r 2; }
echo "##### 3090 Vulkan perf $(date)"
echo "== BASE"; set9 base $BASE; bench "base 14B" $BASE $M14 "f16 q8_0 iq4_nl" -p 2,8,512 -n 128 -d 16384 -r 1
bench "base 9B pp512" $BASE $M9 "f16 q8_0 q4_0 iq4_nl" -p 512 -n 0 -d 16384 -r 1
mic base $BASE/test-backend-ops 'hsk='
benchn "base GLM tg64 q8_0 d16384" $BASE $MG -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 64 -d 16384 -r 1
benchn "base GLM tg64 iq4_nl d16384" $BASE $MG -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512 -n 64 -d 16384 -r 1
benchn "base GLM tg64 f16 d16384" $BASE $MG -ngl 99 -fa 1 -p 512 -n 64 -d 16384 -r 1
benchn "base Bolt tg128 f16 d16384" $BASE $MB -ngl 99 -fa 1 -p 2,8,512 -n 128 -d 16384 -r 1
benchn "base 14B ngl20" $BASE $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2
benchn "base 27B ngl30" $BASE $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 1
echo "== COMBINED -vulkan tip"
build speedup-pr-20261119-vulkan
set9 comb $TB; bench "comb 14B" $TB $M14 "f16 q8_0 iq4_nl" -p 2,8,512 -n 128 -d 16384 -r 1
bench "comb 9B pp512" $TB $M9 "f16 q8_0 q4_0 iq4_nl" -p 512 -n 0 -d 16384 -r 1
mic comb $TB/test-backend-ops-perf 'hsk='
benchn "comb GLM tg64 q8_0 d16384" $TB $MG -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 64 -d 16384 -r 1
benchn "comb GLM tg64 iq4_nl d16384" $TB $MG -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512 -n 64 -d 16384 -r 1
benchn "comb GLM tg64 f16 d16384" $TB $MG -ngl 99 -fa 1 -p 512 -n 64 -d 16384 -r 1
benchn "comb Bolt tg128 f16 d16384" $TB $MB -ngl 99 -fa 1 -p 2,8,512 -n 128 -d 16384 -r 1
benchn "comb 14B ngl20" $TB $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2
benchn "comb 27B ngl30" $TB $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 1
echo B3090-COMB-DONE
t() { echo "== TOPIC $1"; build speedup-pr-20261119-vulkan-$1 || { echo "BUILD FAILED $1"; return 1; }; }
t fa-mask-barrier && { mic topic-mask $TB/test-backend-ops-perf 'nb=512'; bench "topic-mask 9B pp512" $TB $M9 "f16" -p 512 -n 0 -d 16384 -r 1; }
t nvidia-hd256-decode 2>/dev/null; t fa-nvidia-hd256-decode && { mic topic-hd256 $TB/test-backend-ops-perf 'hsk=256'; set9 topic-hd256 $TB; }
t fa-coopmat2-hd512-tiles && { mic topic-cm2hd512 $TB/test-backend-ops-perf 'hsk=5'; benchn "topic-cm2hd512 GLM tg64 q8_0 d16384" $TB $MG -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 64 -d 16384 -r 1; benchn "topic-cm2hd512 GLM tg64 f16 d16384" $TB $MG -ngl 99 -fa 1 -p 512 -n 64 -d 16384 -r 1; benchn "topic-cm2hd512 Bolt" $TB $MB -ngl 99 -fa 1 -p 2,8,512 -n 128 -d 16384 -r 1; }
t mla-decode-head-groups && { for s in 0 1; do GGML_VK_FA_MLA_SPLIT=$s mic "topic-mla split=$s" $TB/test-backend-ops-perf 'hsk=576'; for kv in q8_0 iq4_nl f16; do [ $kv = f16 ] && a="" || a="-ctk $kv -ctv $kv"; echo "### topic-mla GLM $kv split=$s"; GGML_VK_FA_MLA_SPLIT=$s $TB/llama-bench -m $MG -ngl 99 -fa 1 $a -p 512 -n 64 -d 16384 -r 1 2>&1 | tbl; done; done; }
t fa-gqa-token-share && { mic topic-gqa $TB/test-backend-ops-perf 'nb=[2-8],'; set9 topic-gqa $TB; bench "topic-gqa 14B" $TB $M14 "f16 q8_0 iq4_nl" -p 2,8,512 -n 128 -d 16384 -r 1; }
t fa-cm1-token-share && { mic topic-cm1 $TB/test-backend-ops-perf 'nb=[2-8],'; set9 topic-cm1 $TB; bench "topic-cm1 14B" $TB $M14 "f16 q8_0 iq4_nl" -p 2,8,512 -n 128 -d 16384 -r 1; }
t fa-f16-scratch-large-heads && { mic topic-f16scratch $TB/test-backend-ops-perf 'hsk=576'; benchn "topic-f16scratch GLM pp512 q8_0 d8192" $TB $MG -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 0 -d 8192 -r 1; }
t fa-dequant-transpose-types && { bench "topic-dequant 9B pp512" $TB $M9 "q4_0 iq4_nl" -p 512 -n 0 -d 16384 -r 1; bench "topic-dequant 14B pp512" $TB $M14 "q4_0 iq4_nl" -p 512 -n 0 -d 16384 -r 1; }
t sched-input-staging && { benchn "topic-sched 14B ngl20" $TB $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2; echo "### topic-sched SYNC_INPUTS=1"; GGML_SCHED_SYNC_INPUTS=1 $TB/llama-bench -m $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2 2>&1 | tbl; benchn "topic-sched 27B ngl30" $TB $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 1; echo "### topic-sched 27B SYNC_INPUTS=1"; GGML_SCHED_SYNC_INPUTS=1 $TB/llama-bench -m $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 1 2>&1 | tbl; }
t host-upload && { benchn "topic-hostup 14B ngl20" $TB $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2; benchn "topic-hostup 27B ngl30" $TB $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 1; benchn "topic-hostup 14B ngl99" $TB $M14 -ngl 99 -fa 1 -p 512,2 -n 64 -r 2; }
build speedup-pr-20261119-vulkan
echo B3090-TOPICS-DONE
