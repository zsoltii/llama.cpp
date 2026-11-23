#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
V=$(ls -d /sys/class/drm/card*/device/mem_info_vram_used | while read f; do echo "$(cat $f) $f"; done | sort -n | tail -1 | cut -d' ' -f2)
while read -r line; do
  name=$(echo "$line" | grep -oE "\-hf [^ ]+" | cut -d' ' -f2)
  eval "$line" > $1.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 1 120); do curl -sf localhost:8080/health >/dev/null && ok=1 && break; kill -0 $pid 2>/dev/null || break; sleep 3; done
  if [ $ok = 1 ]; then
    r=$(curl -s localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Write a haiku about rain."}],"max_tokens":200}' )
    t=$(echo "$r" | grep -oE '"predicted_per_second":[0-9.]+' | head -1)
    echo "$name OK vram=$(( $(cat $V)/1048576 ))MiB $t reply=$(echo "$r" | grep -oE '"content":"[^"]{0,60}' | head -1)"
  else echo "$name FAIL: $(tail -3 $1.log | tr '\n' ' ')"; fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 5
done < $2
