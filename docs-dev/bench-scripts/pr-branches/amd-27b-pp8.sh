#!/bin/bash
# RX 6900 XT (Vulkan, RADV): where does the Qwen3.8-27B pp8 regression of the combined -vulkan branch come from?
# 27B IQ4_XS, pp8 (the MTP verify shape), depth 0 and 16384, f16 and iq4_nl KV, base vs combined vs candidate topic branches
# (each topic checked out and built in ../llama.cpp-pr-vkc; the combined branch is restored at the end). Interleaved, -r 3.
# Usage: amd-27b-pp8.sh [topic ...]   (default: gqa-token-share fa-rdna2-tiles mmq-rdna2-int-tile fa-f16-scratch-large-heads fa-mask-barrier)
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; VKC=$B/llama.cpp-pr-vkc; TB=$VKC/build-vk/bin
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
TOPICS=${@:-gqa-token-share fa-rdna2-tiles mmq-rdna2-int-tile fa-f16-scratch-large-heads fa-mask-barrier}
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
run() { # label bindir
  for kv in f16 iq4_nl; do echo "### $1 27B $kv"; $2/llama-bench -m $M27 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 8 -n 0 -d 0,16384 -r 3 2>&1 | tbl; done
}
build() { git -C $VKC checkout -q --detach $1 && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/amd-27b-build.log 2>&1; echo "build $1 rc=$? $(git -C $VKC rev-parse --short HEAD)"; }
echo "##### AMD 27B pp8 bisect $(date)"
COMB=$(git -C $VKC rev-parse --short HEAD)
for rep in 1 2; do run "base rep$rep" $BASE; run "comb($COMB) rep$rep" $TB; done
for t in $TOPICS; do
  echo "== TOPIC $t"; build speedup-pr-20261119-vulkan-$t || continue
  for rep in 1 2; do run "base rep$rep" $BASE; run "topic-$t rep$rep" $TB; done
done
build speedup-pr-20261119-vulkan
echo AMD-27B-PP8-DONE
