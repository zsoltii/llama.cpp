#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do
  echo "-- $op"; nice -n 19 build-rocm/bin/test-backend-ops test -o $op -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -6 | cut -c1-220
done
echo ROCM-SPEEDUP-TESTS-DONE
