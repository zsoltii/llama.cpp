#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
$BS/pr-branches/build-hip2.sh > ~/llama-bench-results/pr-hip-mmvq-build.log 2>&1 || { echo BUILD-FAILED; exit 1; }
cd $HOME/IdeaProjects/llama.cpp-pr-hip
for op in MUL_MAT MUL_MAT_ID; do echo "-- $op"; nice -n 19 build-hip/bin/test-backend-ops test -o $op -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -5 | cut -c1-200; done
$BS/pr-branches/abrun.sh mv ~/llama-bench-results/pr-hip-mmvq-ab-14b.out build-hip/bin/llama-bench -m $M1 -ngl 99 -p 0 -n 128 -r 5
$BS/pr-branches/abrun.sh mv9 ~/llama-bench-results/pr-hip-mmvq-ab-9b.out build-hip/bin/llama-bench -m $M2 -ngl 99 -p 0 -n 128 -r 5
echo MMVQ-DONE
