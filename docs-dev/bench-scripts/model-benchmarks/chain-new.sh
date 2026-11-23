#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
S=$SCRATCH
until grep -q '^done' ~/llama-bench-results/bestsweep-new1.txt; do sleep 30; done
cd $HOME/IdeaProjects/llama.cpp
MODELS=$S/models-new2.txt $BS/model-benchmarks/bestsweep.sh ~/llama-bench-results/bestsweep-new2.txt cuda vk
$S/specrun-new.sh > ~/llama-bench-results/specrun-new.txt 2>&1
touch ~/llama-bench-results/chain-new.done
