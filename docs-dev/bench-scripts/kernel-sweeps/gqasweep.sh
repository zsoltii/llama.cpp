#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp; source ~/anaconda3/bin/activate llama-cuda
H=ggml/src/ggml-cuda/fattn-vec-exp.h
fa() { CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 env $1 build-cuda-dev/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b CUDA0 -p "hkv=4.*kv=33280,nb=1,.*type_K=(q4_0|q8_0|iq4_nl)" 2>&1 | grep us/run | sed -E 's/.*type_K=([a-z0-9_]+).* - +([0-9.]+) us\/run.*/\1 \2/' | tr '\n' ' '; echo; }
for cfg in ${CFGS:-"2 32" "2 8" "2 4" "6 32" "6 8" "3 8"}; do set -- $cfg
  printf '#define FA_VEC_GQA_NC %s\n#define FA_VEC_GQA_KQ %s\n' $1 $2 > $H
  nice -n 19 cmake --build build-cuda-dev -j$(nproc) --target test-backend-ops > $SCRATCH/devbuild.log 2>&1 || { echo "nc=$1 kq=$2 BUILD FAIL"; grep -m3 error $SCRATCH/devbuild.log; continue; }
  [ -z "$did_off" ] && { echo -n "off: "; fa FA_VEC_GQA_OFF=1; did_off=1; }
  echo -n "nc=$1 kq=$2: "; fa X=1
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda-dev/bin/test-backend-ops -o FLASH_ATTN_EXT -b CUDA0 -p "hkv=4.*kv=33280,nb=1,.*type_K=(q4_0|q8_0|iq4_nl)" 2>&1 | grep -E "tests passed|FAIL" | head -2
done
