#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# qmma.sh: rebuild the dev build, perf of the quantized MMA decode FA, then the FA eval
cd $HOME/IdeaProjects/llama.cpp; source ~/anaconda3/bin/activate llama-cuda
S=$SCRATCH
nice -n 19 cmake --build build-cuda-dev -j$(nproc) --target test-backend-ops > $S/devbuild.log 2>&1 || { grep -E "error" -A6 $S/devbuild.log | head -30; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
P=${P:-'hsk=256,.*nr23=\[(4|6),1\],kv=(20736|33280),nb=(1|2),.*type_K=(q4_0|q8_0|iq4_nl)'}
for e in ${ES:-1}; do echo -n "MMA_QUANT=$e: "; GGML_CUDA_FA_MMA_QUANT=$e build-cuda-dev/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b CUDA0 -p "$P" 2>&1 | grep us/run | sed -E 's/.*nr23=\[([0-9]+),1\],kv=([0-9]+),nb=([0-9]+).*type_K=([a-z0-9_]+).* - +([0-9.]+) us\/run.*/g\1\/\2\/nb\3\/\4=\5/' | sort -u | grep -v "g6/20736" | tr '\n' ' '; echo; done
[ -n "$NOEVAL" ] || build-cuda-dev/bin/test-backend-ops test -o FLASH_ATTN_EXT -b CUDA0 2>&1 | tail -2
