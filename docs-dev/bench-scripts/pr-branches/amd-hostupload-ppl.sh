#!/bin/bash
# RX 6900 XT: correctness check of vulkan-host-upload. Perplexity (wikitext-2, 8 chunks of 512) of Qwen3-14B Q4_K_M with
# partial offload (-ngl 20: CPU layers uploaded as unpinned host weights) and full offload (-ngl 99) on the topic build.
# Both must give the same PPL (they run the same graph; only the upload path differs). Also the combined -vulkan tip.
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub; VKC=$B/llama.cpp-pr-vkc; TB=$VKC/build-vk/bin
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
W=$R/eval/data/wiki.test.raw
ppl() { echo "### $1 ngl=$2"; $TB/llama-perplexity -m $M14 -f $W -c 512 --chunks 8 -ngl $2 -fa on 2>&1 | grep -E "Final estimate|error"; }
build() { git -C $VKC checkout -q --detach $1 || { echo "CHECKOUT FAILED $1"; return 1; }
  nice -n 19 cmake --build $VKC/build-vk -j16 --target llama-perplexity llama-bench > $R/amd-hostup-build.log 2>&1; echo "build $1 rc=$? $(git -C $VKC rev-parse --short HEAD)"; }
echo "##### AMD host-upload ppl $(date)"
build speedup-pr-20261119-vulkan-host-upload && { ppl topic-host-upload 20; ppl topic-host-upload 99; }
build speedup-pr-20261119-vulkan && { ppl comb 20; ppl comb 99; }
echo AMD-HOSTUP-DONE
