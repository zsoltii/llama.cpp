#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
S=$SCRATCH
cd $HOME/IdeaProjects/llama.cpp
rm -f ~/llama-bench-results/bestsweep2.txt
$BS/model-benchmarks/bestsweep.sh ~/llama-bench-results/bestsweep2.txt cuda vk > $S/bestsweep2.log 2>&1
BKS="cu vk" $BS/model-benchmarks/specrun.sh > ~/llama-bench-results/specrun-final.txt 2>&1
$BS/validation-rounds/val3090.sh > ~/llama-bench-results/val3090-final.txt 2>&1
echo chain-done > ~/llama-bench-results/final-chain.done
