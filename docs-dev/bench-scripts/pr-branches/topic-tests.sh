#!/bin/bash
# build and test every per-topic PR branch on its own in the build worktree (3090 = CUDA0)
source ~/anaconda3/bin/activate llama-cuda
export CPATH=$HOME/IdeaProjects/llama.cpp-pr-nvml/targets/x86_64-linux/include
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
cd $HOME/IdeaProjects/llama.cpp-pr
UP="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3"
NEW="q4_0-q4_0;iq4_nl-iq4_nl;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3"
run_branch() { # branch quants ops...
  b=$1; q=$2; shift 2
  echo "===== $b ($(git -C $HOME/IdeaProjects/llama.cpp-pr-prep rev-parse --short speedup-pr-20261119-$b))"
  git checkout -q --detach speedup-pr-20261119-$b || { echo CHECKOUT-FAILED; return; }
  cmake -S . -B build-cuda -DGGML_CUDA_FA_QUANTS="$q" > /dev/null 2>&1 || echo CONFIGURE-FAILED
  nice -n 19 cmake --build build-cuda -j$(nproc) --target test-backend-ops > /tmp/topic-build-$b.log 2>&1
  if [ $? -ne 0 ]; then echo "BUILD-FAILED (see /tmp/topic-build-$b.log)"; grep -m3 ' error' /tmp/topic-build-$b.log | cut -c1-200; return; fi
  for op in "$@"; do
    echo "-- $op"; nice -n 19 build-cuda/bin/test-backend-ops test -o $op -b CUDA0 2>&1 | grep -E 'FAIL|tests passed' | tail -3 | cut -c1-160
  done
}
run_branch cuda-set-rows-warp "$UP" SET_ROWS
run_branch cuda-mmvq-rows "$UP" MUL_MAT MUL_MAT_ID
run_branch cuda-fa-iq4nl "$NEW" FLASH_ATTN_EXT
run_branch cuda-fa-gqa-vec "$NEW" FLASH_ATTN_EXT
run_branch cuda-fa-mma-quant "$NEW" FLASH_ATTN_EXT
git checkout -q --detach speedup-pr-20261119
echo TOPIC-TESTS-DONE
