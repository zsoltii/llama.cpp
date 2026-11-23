#!/bin/bash
# Validation of the PR branches rebased onto origin/master 40b7a546d (runs after the 6900 XT benchmark queue)
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; P=speedup-pr-20261119
until grep -q AMD-RESUME-DONE $R/amd-resume.log 2>/dev/null; do sleep 60; done
export GIT_COMMITTER_NAME=zsoltii GIT_COMMITTER_EMAIL=fater.zsolt@gmail.com
t() { /usr/bin/env bash -c "$*"; }
echo "##### rebase check $(date)"
# 1. CUDA compile only (full branch), conda env
git -C $B/llama.cpp-pr checkout -q --detach $P-full
source $HOME/anaconda3/etc/profile.d/conda.sh; conda activate llama-cuda
export CPATH=$B/llama.cpp-pr-nvml/targets/x86_64-linux/include
nice -n 19 cmake --build $B/llama.cpp-pr/build-cuda -j8 --target test-backend-ops llama-bench > $R/rebase-cuda-build.log 2>&1; echo "cuda build rc=$?"
conda deactivate; unset CPATH
# 2. HIP build + tests on the 6900 XT (full)
nice -n 19 cmake --build $B/llama.cpp-pr/build-hip -j8 --target test-backend-ops llama-bench > $R/rebase-hip-build.log 2>&1; echo "hip build rc=$?"
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "-- hip test $op"; $B/llama.cpp-pr/build-hip/bin/test-backend-ops test -o $op -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220; done
# 3. Vulkan combined (vulkan-only branch) + tests on the 6900 XT
git -C $B/llama.cpp-pr-vkc checkout -q --detach $P-vulkan
nice -n 19 cmake --build $B/llama.cpp-pr-vkc/build-vk -j8 --target test-backend-ops llama-bench > $R/rebase-vkc-build.log 2>&1; echo "vkc build rc=$?"
export GGML_VK_VISIBLE_DEVICES=1
CB=$B/llama.cpp-pr-vkc/build-vk/bin
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "-- vk test $op"; $CB/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220; done
echo "-- vk test FA with KV chunks"; GGML_VK_FA_KV_CHUNK=256 $CB/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220
unset GGML_VK_VISIBLE_DEVICES
# 4. every Vulkan topic branch: compile only
for t in pool1d-reduce add-mul-vec4 mmid-expert-tile oom-alloc-failed host-upload fa-nvidia-hd256-decode fa-coopmat2-hd512-tiles fa-f16-scratch-large-heads fa-dequant-transpose-types fa-gqa-token-share fa-cm1-token-share mmvq-int-2rows-nvidia iq4xs-matvec-byte-lookup fa-scratch-kv-chunks fa-mask-barrier fa-rdna2-tiles mmq-rdna2-int-tile pascal-matmul-tile pascal-int-dot-mmid fa-pascal-split intel-xe2-fa-decode intel-iq2-iq3-matvec intel-anv-vram-budget mla-decode-head-groups small-bar-vidmem; do
  git -C $B/llama.cpp-pr-vkc checkout -q --detach $P-vulkan-$t
  nice -n 19 cmake --build $B/llama.cpp-pr-vkc/build-vk -j8 --target test-backend-ops > $R/rebase-vk-$t.log 2>&1; echo "vk topic $t build rc=$?"
done
git -C $B/llama.cpp-pr-vkc checkout -q --detach $P-vulkan
echo REBASE-CHECK-DONE
