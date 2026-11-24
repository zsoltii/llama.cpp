#!/bin/bash
# Builds the merged speedup branch (main worktree, branch speedup-upstream-merge) into SEPARATE build dirs (build-vk-merge, build-hip-merge) so
# that the old speedup binaries (build-vk, build-rocm) stay available for A/B. Vulkan and HIP (gfx1030), same flags as the old builds.
# Usage: build-merge.sh [vk] [hip]
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); R=$HOME/llama-bench-results
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
T="llama-bench test-backend-ops llama-perplexity llama-server test-backend-sched"
echo "##### build merge $(date) $(git -C $REPO rev-parse --short HEAD)"
for s in ${@:-vk hip}; do case $s in
 vk)  cmake -S $REPO -B $REPO/build-vk-merge -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF > $R/merge-vk-cfg.log 2>&1; echo "vk cfg rc=$?"
      nice -n 19 cmake --build $REPO/build-vk-merge -j$(nproc) --target $T > $R/merge-vk-build.log 2>&1; echo "vk build rc=$?";;
 hip) cmake -S $REPO -B $REPO/build-hip-merge -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF > $R/merge-hip-cfg.log 2>&1; echo "hip cfg rc=$?"
      nice -n 19 cmake --build $REPO/build-hip-merge -j$(nproc) --target $T > $R/merge-hip-build.log 2>&1; echo "hip build rc=$?";;
esac; done
echo MERGE-BUILD-DONE
