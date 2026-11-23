#!/bin/bash
# usage: ab.sh <op> <grep-pattern>  - perf of the branch lib (after) and of the upstream lib (before), 3090 = CUDA0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$HOME/IdeaProjects/llama.cpp-pr/build-cuda/bin
BASE=$HOME/IdeaProjects/llama.cpp-pr-base-bin
cd $B
run() { ./test-backend-ops perf -o "$1" -b CUDA0 2>&1 | grep -E "$2" | sed -E 's/^ *//; s/:[ ]+[0-9]+ runs - +/ /; s/ - .*//' ; }
echo "== AFTER (branch)"; run "$1" "$2" > /tmp/ab-after.txt; cat /tmp/ab-after.txt
cp libggml-cuda.so.1.0.0 /tmp/ab-branch-lib.so
cp $BASE/libggml-cuda.so.1.0.0 libggml-cuda.so.1.0.0
echo "== BEFORE (upstream lib)"; run "$1" "$2" > /tmp/ab-before.txt; cat /tmp/ab-before.txt
cp /tmp/ab-branch-lib.so libggml-cuda.so.1.0.0
