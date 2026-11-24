#!/bin/bash
cd /home/zsoltii/IdeaProjects/llama.cpp
until grep -q ROT-AB-DONE ~/llama-bench-results/rot-ab-3090.log; do sleep 20; done
echo "=== $(date +%T) q5_1 / token-share on the 3090"
docs-dev/bench-scripts/pr-branches/amd-q5_1.sh
echo "=== $(date +%T) sched-input-staging at depth"
docs-dev/bench-scripts/pr-branches/staging-depth-3090.sh
echo CHAIN-DONE
