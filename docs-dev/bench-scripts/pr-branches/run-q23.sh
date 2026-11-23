#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
$BS/pr-branches/build-hip2.sh > ~/llama-bench-results/pr-hip-q23-build.log 2>&1 || { echo BUILD-FAILED; exit 1; }
cd $HOME/IdeaProjects/llama.cpp-pr-hip
for op in MUL_MAT MUL_MAT_ID; do echo "-- $op"; nice -n 19 build-hip/bin/test-backend-ops test -o $op -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -5 | cut -c1-200; done
for q in Q2_K Q3_K_M; do
  $BS/pr-branches/abrun.sh q23$q ~/llama-bench-results/pr-hip-q23-ab-$q.out build-hip/bin/llama-bench -m ~/pr-test-models/q14-$q.gguf -ngl 99 -p 128,256,512,1024,2048 -n 0 -r 3
done
echo Q23-DONE
