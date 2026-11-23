#!/bin/bash
# build HIP (gfx1030) in the HIP topic worktree at whatever is checked out
cd $HOME/IdeaProjects/llama.cpp-pr-hip
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
[ -d build-hip ] || cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_HIP_NO_VMM=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF > /tmp/hip2-configure.log 2>&1 || echo CONFIGURE-FAILED
nice -n 19 cmake --build build-hip -j$(nproc) --target test-backend-ops llama-bench
echo BUILD-DONE rc=$?
