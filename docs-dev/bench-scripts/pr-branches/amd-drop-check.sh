#!/bin/bash
# RX 6900 XT (Vulkan): which of the two dropped branches (sched-input-staging, mmid-expert-tile) carried the prefill gain at depth?
# After dropping both from -vulkan the combined branch lost ~20 points of pp512 @d16384 (9B +72 % -> +41 %), while the base was unchanged.
# Per topic, base vs topic, 2 interleaved reps, -r 3, FULL offload at depth (the earlier staging test was d0 / partial offload only; at depth
# the FA mask is large): 9B/14B/27B pp512 @d16384 + pp8, Gemma-26B and GLM pp512 @d8192.
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; VKC=$B/llama.cpp-pr-vkc; TB=$VKC/build-vk/bin
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
MG=$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf | head -1)
ML=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
TOPICS=${@:-sched-input-staging mmid-expert-tile}
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
bn() { local l=$1 d=$2 m=$3; shift 3; echo "### $l"; $d/llama-bench -m $m -r 3 "$@" 2>&1 | tbl; }
build() { git -C $VKC checkout -q --detach $1 || { echo "CHECKOUT FAILED $1"; return 1; }
  nice -n 19 cmake --build $VKC/build-vk -j16 > $R/amd-dropcheck-build.log 2>&1; local rc=$?; echo "build $1 rc=$rc $(git -C $VKC rev-parse --short HEAD)"; return $rc; }
run() { # label dir
  bn "$1 9B"  $2 $M9  -ngl 99 -fa 1 -p 512,8 -n 0 -d 16384
  bn "$1 14B" $2 $M14 -ngl 99 -fa 1 -p 512,8 -n 0 -d 16384
  bn "$1 27B" $2 $M27 -ngl 99 -fa 1 -p 512,8 -n 0 -d 16384
  bn "$1 gemma26" $2 $MG -ngl 99 -fa 1 -p 512 -n 0 -d 8192
  bn "$1 GLM" $2 $ML -ngl 99 -fa 1 -p 512 -n 0 -d 8192
}
echo "##### AMD drop check $(date)"
for t in $TOPICS; do
  br=speedup-pr-20261119-vulkan-$t; git -C $VKC rev-parse -q --verify $br >/dev/null || br=speedup-pr-20261119-$t
  echo "== TOPIC $t"; build $br || continue
  for rep in 1 2; do for side in base topic; do [ $side = base ] && d=$BASE || d=$TB; run "$side-$t rep$rep" $d; done; done
done
build speedup-pr-20261119-vulkan
echo AMD-DROPCHECK-DONE
