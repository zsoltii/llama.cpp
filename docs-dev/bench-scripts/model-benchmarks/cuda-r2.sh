#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp; source ~/anaconda3/bin/activate llama-cuda
nice -n 19 cmake --build build-cuda -j$(nproc) --target llama-server llama-bench test-backend-ops > $SCRATCH/cudabuild.log 2>&1 || { grep -m5 "error" $SCRATCH/cudabuild.log; exit 1; }
echo "== eval 3090"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda/bin/test-backend-ops -o FLASH_ATTN_EXT -b CUDA0 2>&1 | grep -E "tests passed|FAIL" | head -5
echo "== eval T1200"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 build-cuda/bin/test-backend-ops -o FLASH_ATTN_EXT -b CUDA0 -p "nb=(1|2)," 2>&1 | grep -E "tests passed|FAIL" | head -5
CFGS=own-cuda bash $SCRATCH/base3090.sh
