#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
cd $HOME/IdeaProjects/llama.cpp-pr-hip
for op in MUL_MAT MUL_MAT_ID; do echo "-- $op"; nice -n 19 build-hip/bin/test-backend-ops test -o $op -b ROCm0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -5 | cut -c1-200; done
$BS/pr-branches/abrun.sh mmq ~/llama-bench-results/pr-hip-mmq-ab-14b.out build-hip/bin/llama-bench -m $M1 -ngl 99 -p 512,2048 -n 0 -r 3
$BS/pr-branches/abrun.sh mmq9 ~/llama-bench-results/pr-hip-mmq-ab-9b.out build-hip/bin/llama-bench -m $M2 -ngl 99 -p 512,2048 -n 0 -r 3
echo MMQ-DONE
