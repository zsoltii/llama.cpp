#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
F=docs-dev/llama-server-perf/best-commands.md
OUT=$HOME/llama-bench-results/verify-new.txt; : > $OUT
grep -E '^(CUDA_DEVICE_ORDER|LLAMA_MTP)' $F | grep -E "Laguna|LFM2.5|Muse-Glimmer|Devstral|Magistral" | while read -r line; do
  bash -c "$line" > $SCRATCH/vn.log 2>&1 &
  sleep 1
  for i in $(seq 1 200); do curl -sf localhost:8080/health >/dev/null && break; pgrep -f "[l]lama-server -hf" >/dev/null || break; sleep 3; done
  r=$(curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":16}' | python3 -c 'import sys,json;d=json.load(sys.stdin);print("OK",d["choices"][0]["message"]["content"][:30].replace("\n"," "))' 2>&1 | tail -1)
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tail -1)
  echo "$(echo "$line" | grep -o -- '-hf [^ ]*') $(echo "$line" | grep -o -- '-dev [^ ]*') $(echo "$line" | grep -o -- '-c [0-9]* -ctk [a-z0-9_]*') -> $r vram=$m" >> $OUT
  pkill -f "[l]lama-server -hf"; sleep 4; pkill -9 -f "[l]lama-server -hf"; sleep 2
done
echo done >> $OUT
