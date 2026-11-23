#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# nsysdepth.sh DEPTH TAG: nsys kernel trace of llama-bench tg64 at DEPTH (decode graphs traced per node)
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
N=~/anaconda3/envs/ncu/nsight-compute-2026.3.1/host/target-linux-x64/nsys
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
$N profile -t cuda --cuda-graph-trace=node -o $S/nsys-$2 --force-overwrite true \
  build-cuda/bin/llama-bench -m $(cat $S/model.txt) -p 0 -n 64 -d $1 -ub 2048 -b 2048 -ctk iq4_nl -ctv iq4_nl -fa 1 -ngl 99 -r 1 > $S/nsys-$2.log 2>&1
grep -E "^\|" $S/nsys-$2.log | tail -2
