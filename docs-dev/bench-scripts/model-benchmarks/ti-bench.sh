#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
B=$HOME/llama-bench-results
S=$SCRATCH
OWN=$HOME/IdeaProjects/llama.cpp/build-vk/bin/llama-server
MTP="-ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used \
    --format=csv,noheader -i 1 -l 1 > $S/ti-smi.csv &
SMI=$!
run() { echo "=== $(date +%H:%M:%S) $1"; python3 $B/bench.py --runs 2 "$@" 2>&1 | grep -E "MEDIAN|VRAM|Error|error" ; }
run --name ti-ref-nomtp --env GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
run --name ti-ref-mtp1 --env GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 -- $MTP
run --name ti-own-v4 --bin $OWN --env LLAMA_MTP_DEFER_CATCHUP=1 -- $MTP -bs
kill $SMI
echo "=== $(date +%H:%M:%S) done"
