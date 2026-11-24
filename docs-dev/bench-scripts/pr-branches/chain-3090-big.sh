#!/bin/bash
# waits for chain-3090-rest.sh, then: full sweep of the best-commands.md models, then the big-model fusion/rotation A/B + profiles
cd /home/zsoltii/IdeaProjects/llama.cpp
until grep -q CHAIN-DONE ~/llama-bench-results/chain-3090-rest.log; do sleep 30; done
echo "=== $(date +%T) sweep of all best-commands.md models (merged build)"
docs-dev/bench-scripts/model-benchmarks/sweep-merged-3090.sh $HOME/llama-bench-results/sweep-merged-3090.txt cuda vk
echo "=== $(date +%T) big models: fusion + rotation A/B + profiles"
docs-dev/bench-scripts/gpu-profiling/bigmodels-3090.sh
