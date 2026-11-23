#!/bin/bash
# configure + build HIP (gfx1030) in the PR build worktree
cd $HOME/IdeaProjects/llama.cpp-pr
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_HIP_NO_VMM=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF > /tmp/hip-configure.log 2>&1 || echo CONFIGURE-FAILED
nice -n 19 cmake --build build-hip -j$(nproc) --target test-backend-ops llama-bench
echo BUILD-DONE rc=$?
