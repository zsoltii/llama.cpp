#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
MG=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
echo "##### hang test $(date)"
git -C $VKC checkout -q --detach refs/backup/pr-20261122-fix/vulkan && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/hang-build.log 2>&1; echo "build old tip rc=$? $(git -C $VKC rev-parse --short HEAD)"
echo "### old tip GLM q8_0 pp512 d16384"; date
$TB/llama-bench -m $MG -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 0 -d 16384 -r 1 2>&1 | grep -E "^\| deepseek|DeviceLost|terminate|what\(\)|rror" | cut -c1-200; echo "rc=${PIPESTATUS[0]}"; date
git -C $VKC checkout -q --detach speedup-pr-20261119-vulkan && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/hang-restore.log 2>&1; echo "restore rc=$? $(git -C $VKC rev-parse --short HEAD)"
echo HANG-DONE
