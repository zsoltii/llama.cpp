#!/bin/bash
# depth-rocm.sh OUT: tg64 at depth 0 and 100000 for several models, ROCm0, KV q8_0, ub 512
cd ~/IdeaProjects/llama.cpp
for m in ${H}unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/9716a636ee4bddc3fed678220b7a33dd2a4160ae/Qwen3.5-9B-UD-Q4_K_XL.gguf ${H}unsloth--gemma-4-12b-it-GGUF/snapshots/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-UD-Q4_K_XL.gguf ${H}unsloth--gpt-oss-20b-GGUF/snapshots/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4/gpt-oss-20b-UD-Q4_K_XL.gguf ${H}ornith-ai--Ornith-1.5-9B-GGUF/snapshots/abdd624b12ebf020b767fff532ff44fe552b28c3/Ornith-1.5-9B-Q4_K_M.gguf; do
  for kv in q8_0 iq4_nl; do
    echo "== $(basename $m) kv=$kv"
    build-rocm/bin/llama-bench -m $m -p 0 -n 64 -d 0,100000 -ub 512 -ctk $kv -ctv $kv -fa 1 -ngl 99 -r 1 2>&1 | grep -E '^\| (qwen|gemma|gpt|llama)' | sed -E 's/ +/ /g' | awk -F'|' '{print $(NF-2), $(NF-1)}'
  done
done
echo finished
