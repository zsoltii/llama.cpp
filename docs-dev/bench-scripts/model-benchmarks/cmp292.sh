#!/bin/bash
# full comparison at the 292 W power cap: own vs upstream vs brew
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench/prof/model-bench.sh
echo "=== $(date +%T) standard (q8_0, d0/d8192)"
$B w292 vk rocm upvk brew uprocm
FA=0 MODELS="qwen35 gemma qwen3 oss qwen38" $B w292-nofa uprocm
echo "=== $(date +%T) Qwen3.8 iq4_nl d0/8192/32768"
KV=iq4_nl DEPTHS=0,8192,32768 REPS=2 MODELS=qwen38 $B w292-iq4 vk rocm upvk brew uprocm
echo "=== $(date +%T) done"
