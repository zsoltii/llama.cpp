#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp; source ~/anaconda3/bin/activate llama-cuda
H=ggml/src/ggml-cuda/fattn-vec-exp.h
P='hsk=256,.*nr23=\[(4|6),1\],kv=(20736|33280),nb=(1|2),.*type_K=(q4_0|q8_0|iq4_nl)'
for c in ${CFGS:-64:64 64:1 64:2 64:4 1:64 2:64 1:1 2:4}; do set -- ${c/:/ }
  printf '#define FA_KQU %s\n#define FA_VU %s\n' $1 $2 > $H
  nice -n 19 cmake --build build-cuda-dev -j$(nproc) --target test-backend-ops > $SCRATCH/devbuild.log 2>&1 || { echo "$c build fail"; grep -m3 error $SCRATCH/devbuild.log; continue; }
  echo -n "kq=$1 v=$2: "; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda-dev/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b CUDA0 -p "$P" 2>&1 | grep us/run | sed -E 's/.*nr23=\[([0-9]+),1\],kv=([0-9]+),nb=([0-9]+).*type_K=([a-z0-9_]+).* - +([0-9.]+) us\/run.*/g\1\/\2\/nb\3\/\4=\5/' | sort -u | grep -v "g6/20736" | tr '\n' ' '; echo
done
