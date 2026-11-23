#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
cd $B/llama.cpp-pr && git checkout -q --detach speedup-pr-20261119-full && git log --oneline -1
nice -n 19 cmake --build build-hip -j$(nproc) --target test-backend-ops llama-bench llama-perplexity > $R/full-hip-build.log 2>&1; echo "HIP build rc=$?"
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do
  echo "-- $op"; nice -n 19 build-hip/bin/test-backend-ops test -o $op -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220
done
echo HIP-FULL-DONE
