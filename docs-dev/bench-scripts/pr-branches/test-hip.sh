#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp-pr
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do
  echo "-- $op"; nice -n 19 build-hip/bin/test-backend-ops test -o $op -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror|not supported' | tail -6 | cut -c1-220
done
echo HIP-TESTS-DONE
