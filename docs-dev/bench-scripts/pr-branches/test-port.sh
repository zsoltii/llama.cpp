#!/bin/bash
source ~/anaconda3/bin/activate llama-cuda
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
cd $HOME/IdeaProjects/llama.cpp-speedup-port
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do
  echo "-- $op"; nice -n 19 build-cuda/bin/test-backend-ops test -o $op -b CUDA0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -5 | cut -c1-200
done
echo PORT-TESTS-DONE
