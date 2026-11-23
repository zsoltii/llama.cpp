#!/bin/bash
# KV type sweep on RTX 2080 Ti, own builds, MTP n=1, story + wiki
B=$HOME/llama-bench-results
R=$HOME/IdeaProjects/llama.cpp
for be in cu vk; do
  for t in q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1 f16; do
    KV="-ctk $t -ctv $t -ctkd $t -ctvd $t --spec-type draft-mtp --spec-draft-n-max 1 -bs"
    if [ $be = cu ]; then
      python3 $B/bench.py --runs 1 --scenarios story,wiki --name t-kv-$be-$t --bin $R/build-cuda/bin/llama-server --env CUDA_DEVICE_ORDER=PCI_BUS_ID --env CUDA_VISIBLE_DEVICES=1 --dev CUDA0 --env LLAMA_MTP_DEFER_CATCHUP=1 -- $KV 2>&1 | grep -E "MEDIAN|rror"
    else
      python3 $B/bench.py --runs 1 --scenarios story,wiki --name t-kv-$be-$t --bin $R/build-vk/bin/llama-server --env LLAMA_MTP_DEFER_CATCHUP=1 -- $KV 2>&1 | grep -E "MEDIAN|rror"
    fi
  done
done
echo done
