#!/bin/bash
source ~/anaconda3/bin/activate llama-cuda
export CUDA_VISIBLE_DEVICES=GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92
cd $HOME/IdeaProjects/llama.cpp-pr
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do
  echo "-- $op"; nice -n 19 build-cuda/bin/test-backend-ops test -o $op -b CUDA0 2>&1 | grep -E 'FAIL|tests passed|rror|Device|NVIDIA' | tail -6 | cut -c1-220
done
echo CUDA-TESTS-DONE
