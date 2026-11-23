#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
export VK_DEV=Vulkan1 VK_IDX=1
source $B/config.sh
VK=$PWD/build-vk/bin/llama-server
echo "== wikiqa qwen3.5 (MTP)"; TASKS=wikiqa $B/eval/server_eval.sh rx-vk-r3-q35 $VK "LLAMA_MTP_DEFER_CATCHUP=1" -- $MTP -bs 2>&1 | tail -2
echo "== wikiqa qwen3.8 (user cmd)"; BENCH_MODEL_HF=unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS TASKS=wikiqa $B/eval/server_eval.sh rx-vk-r3-q38 $VK "" -- -ctk iq4_nl -ctv iq4_nl --fit-target 64 -ub 256 -b 256 --no-mmproj 2>&1 | tail -2
echo "== done2"
