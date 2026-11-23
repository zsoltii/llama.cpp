#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# RTX 2080 Ti baseline: brew Vulkan ref, own Vulkan, upstream CUDA, own CUDA
B=$HOME/llama-bench-results
S=$SCRATCH
VK=$HOME/IdeaProjects/llama.cpp/build-vk/bin/llama-server
OWN=$HOME/IdeaProjects/llama.cpp/build-cuda/bin/llama-server
UP=$S/upstream/build-cuda/bin/llama-server
MTP="-ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1"
CE="--env CUDA_DEVICE_ORDER=PCI_BUS_ID --env CUDA_VISIBLE_DEVICES=1"
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,clocks.sm,clocks.mem,pstate,temperature.gpu,memory.used \
    --format=csv,noheader -i 1 -l 1 > $S/t-smi.csv &
SMI=$!
run() { echo "=== $(date +%H:%M:%S) $1"; python3 $B/bench.py --runs 2 "$@" 2>&1 | grep -E "MEDIAN|VRAM|offload|Error|error" ; }
for c in "$@"; do case $c in
 ref-nomtp) run --name t-ref-nomtp ;;
 ref-mtp1)  run --name t-ref-mtp1 -- $MTP ;;
 vk-own)    run --name t-vk-own --bin $VK --env LLAMA_MTP_DEFER_CATCHUP=1 -- $MTP -bs ;;
 cu-up)     run --name t-cu-up --bin $UP $CE --dev CUDA0 -- $MTP ;;
 cu-up-nomtp) run --name t-cu-up-nomtp --bin $UP $CE --dev CUDA0 ;;
 cu-own)    run --name t-cu-own --bin $OWN $CE --env LLAMA_MTP_DEFER_CATCHUP=1 --dev CUDA0 -- $MTP -bs ;;
esac; done
kill $SMI
echo "=== $(date +%H:%M:%S) done"
