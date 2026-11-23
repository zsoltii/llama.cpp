#!/bin/bash
cd ~/IdeaProjects/llama.cpp
B=${1:-build-vk}
echo "== gemma-4-26B-A4B-it-UD-IQ4_NL.gguf kv=iq4_nl depth 100000"
$B/bin/llama-bench -m $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf -p 0 -n 64 -d 0,100000 -ub 256 -ctk iq4_nl -ctv iq4_nl -fa 1 -ngl 99 -dev Vulkan1 -r 1 2>&1 | grep -E '^\| [a-zA-Z]' | grep -v "^| model" | sed -E 's/ +/ /g' | awk -F'|' '{print $(NF-2), $(NF-1)}'
echo finished
