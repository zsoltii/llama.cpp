#!/bin/bash
# Builds unmodified upstream at the merge base of the fork's `speedup` branch (ede610678, 2026-11-17) in ../llama.cpp-upstream-old:
# HIP (gfx1030) and Vulkan, llama-bench only. The `speedup` branch is 139 upstream commits older than origin/master 40b7a546d (the base of the PR
# branches), so speedup-vs-PR also contains upstream changes; this build separates the two (old base vs new base vs speedup vs PR).
B=$HOME/IdeaProjects; W=$B/llama.cpp-upstream-old; R=$HOME/llama-bench-results
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
[ -d $W ] || git -C $B/llama.cpp worktree add --detach $W ede610678 || exit 1
cd $W && git log --oneline -1
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_HIP_NO_VMM=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > $R/old-upstream-hip-cfg.log 2>&1; echo "hip cfg rc=$?"
nice -n 19 cmake --build build-hip -j$(nproc) --target llama-bench > $R/old-upstream-hip-build.log 2>&1; echo "hip build rc=$?"
cmake -S . -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > $R/old-upstream-vk-cfg.log 2>&1; echo "vk cfg rc=$?"
nice -n 19 cmake --build build-vk -j$(nproc) --target llama-bench > $R/old-upstream-vk-build.log 2>&1; echo "vk build rc=$?"
echo OLD-UPSTREAM-BUILD-DONE
