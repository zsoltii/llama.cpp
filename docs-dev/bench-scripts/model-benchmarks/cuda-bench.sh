#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
B=$HOME/llama-bench-results
S=$SCRATCH
OWN=$HOME/IdeaProjects/llama.cpp/build-cuda/bin
UP=$S/upstream/build-cuda/bin
M=$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/9716a636ee4bddc3fed678220b7a33dd2a4160ae/Qwen3.5-9B-UD-Q4_K_XL.gguf
MTP="-ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1"
CE="--env CUDA_DEVICE_ORDER=PCI_BUS_ID --env CUDA_VISIBLE_DEVICES=1"
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,clocks.sm,temperature.gpu --format=csv,noheader -i 1 -l 1 > $S/cuda-smi.csv &
SMI=$!
run() { echo "=== $(date +%H:%M:%S) $1"; python3 $B/bench.py --runs 2 "$@" 2>&1 | grep -E "\] (story|wiki) #1|MEDIAN|Error|error" ; }
run --name cu-up-nomtp --bin $UP/llama-server $CE -- -dev CUDA0
run --name cu-up-mtp1 --bin $UP/llama-server $CE -- -dev CUDA0 $MTP
run --name cu-own-v5 --bin $OWN/llama-server $CE --env LLAMA_MTP_DEFER_CATCHUP=1 -- -dev CUDA0 $MTP -bs
kill $SMI
for b in "$UP" "$OWN"; do
    echo "=== llama-bench $b"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $b/llama-bench -m $M -dev CUDA0 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 64 -d 0,8192 -r 2 2>&1 | grep -E "pp|tg" | awk -F'|' '{print $(NF-2), $(NF-1)}'
done
echo "=== $(date +%H:%M:%S) done"
