#!/bin/bash
# depth-vk.sh BUILD: tg64 at depth 0 and 100000, Vulkan1 (B50)
cd ~/IdeaProjects/llama.cpp
B=${1:-build-vk}
run() { # model kv
  echo "== $(basename $1) kv=$2"
  $B/bin/llama-bench -m $1 -p 0 -n 64 -d 0,100000 -ub 512 -ctk $2 -ctv $2 -fa 1 -ngl 99 -dev Vulkan1 -r 2 2>&1 | grep -E '^\| (qwen|gemma|gpt|llama)' | sed -E 's/ +/ /g' | awk -F'|' '{print $(NF-2), $(NF-1)}'
}
run $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/9716a636ee4bddc3fed678220b7a33dd2a4160ae/Qwen3.5-9B-UD-Q4_K_XL.gguf q8_0
run $H/models--unsloth--gemma-4-12b-it-GGUF/snapshots/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-UD-Q4_K_XL.gguf f16
run $H/models--unsloth--gpt-oss-20b-GGUF/snapshots/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4/gpt-oss-20b-UD-Q4_K_XL.gguf q8_0
run $(head -1 ~/llama-bench-results/q38path.txt) iq4_nl
echo finished
