#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; P=speedup-pr-20261119
echo "##### rebuild after set-rows fix $(date)"
git -C $B/llama.cpp-pr checkout -q --detach $P-full
source $HOME/anaconda3/etc/profile.d/conda.sh; conda activate llama-cuda
export CPATH=$B/llama.cpp-pr-nvml/targets/x86_64-linux/include
nice -n 19 cmake --build $B/llama.cpp-pr/build-cuda -j6 --target test-backend-ops llama-bench > $R/rebase2-cuda-build.log 2>&1; echo "cuda build rc=$?"
conda deactivate; unset CPATH
nice -n 19 cmake --build $B/llama.cpp-pr/build-hip -j6 --target test-backend-ops llama-bench > $R/rebase2-hip-build.log 2>&1; rc=$?; echo "hip build rc=$rc"
[ $rc = 0 ] || { echo HIP-BUILD-FAILED; exit 1; }
# wait for the Vulkan tests of rebase-check to leave the GPU
while pgrep -f 'llama.cpp-pr-vkc/build-vk/bin/test-backend-ops' >/dev/null; do sleep 30; done
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "-- hip test $op"; $B/llama.cpp-pr/build-hip/bin/test-backend-ops test -o $op -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220; done
echo REBUILD-GPU-DONE
