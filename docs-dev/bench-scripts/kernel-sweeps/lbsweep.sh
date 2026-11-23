#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp; source ~/anaconda3/bin/activate llama-cuda
F=ggml/src/ggml-cuda/fattn-vec.cuh
P='hsk=256,.*nr23=\[(4|6),1\],kv=(20736|33280),nb=(1|2),.*type_K=(q4_0|q8_0|iq4_nl)'
for mb in ${MBS:-1 3 4}; do
  sed -i -E "s/__launch_bounds__\(ggml_cuda_fattn_vec_get_nthreads_device\(\), [^)]*\)$/__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), ncols2 > 1 ? $mb : 1)/" $F
  grep -n "__launch_bounds__" $F | head -1
  nice -n 19 cmake --build build-cuda-dev -j$(nproc) --target test-backend-ops > $SCRATCH/devbuild.log 2>&1 || { grep -m3 error $SCRATCH/devbuild.log; continue; }
  echo -n "mb=$mb: "; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda-dev/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b CUDA0 -p "$P" 2>&1 | grep us/run | sed -E 's/.*nr23=\[([0-9]+),1\],kv=([0-9]+),nb=([0-9]+).*type_K=([a-z0-9_]+).* - +([0-9.]+) us\/run.*/g\1\/nb\3\/\4=\5/' | sort -u | tr '\n' ' '; echo
done
