#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# msweep.sh: llama-bench pp512/tg128 at depth 0 and 16k, q8_0 KV, FA on, for every model in models.txt, own vs upstream, CUDA and Vulkan
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp; U=$R/../llama.cpp-upstream
for m in $(cat $S/models.txt); do
  for cfg in "own-cu $R/build-cuda" "up-cu $U/build-cuda" "own-vk $R/build-vk" "up-vk $U/build-vk"; do
    set -- $cfg
    case $1 in *cu) E="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"; D="-dev CUDA0";; *) E="X=1"; D="-dev Vulkan1";; esac
    out=$(env $E $2/bin/llama-bench -m $m $D -p 512 -n 128 -d 0,16384 -ub 512 -b 2048 -ctk q8_0 -ctv q8_0 -fa 1 -ngl 99 -r 2 2>&1 | grep -E "^\| " | grep -vE "model|---" | awk -F'|' '{gsub(/ /,"",$(NF-2)); gsub(/^ +| +$/,"",$(NF-1)); printf "%s=%s  ", $(NF-2), $(NF-1)}')
    echo "$(basename $m .gguf) $1: $out"
  done
done
echo done
