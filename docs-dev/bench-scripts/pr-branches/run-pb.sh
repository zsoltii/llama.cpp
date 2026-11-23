#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
cd $HOME/IdeaProjects/llama.cpp-pr-hip
echo "-- FLASH_ATTN_EXT"; nice -n 19 build-hip/bin/test-backend-ops test -o FLASH_ATTN_EXT -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -5 | cut -c1-200
for kv in f16 q8_0; do
  $BS/pr-branches/abrun.sh pb-$kv ~/llama-bench-results/pr-hip-pb-ab-$kv.out build-hip/bin/llama-bench -m $M -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 128 -d 16384,32768 -r 3
done
echo PB-DONE
