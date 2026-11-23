#!/bin/bash
B=$HOME/IdeaProjects; W=$B/llama.cpp-pr-vkc; R=$HOME/llama-bench-results
H=$HOME/.cache/huggingface/hub
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
cd $W; TIP=speedup-pr-20261119-vulkan
mapfile -t C < <(git rev-list --reverse origin/master..$TIP)   # C[0] = first branch commit
echo "##### B50 bisect2 $(date) n=${#C[@]}"
lo=-1; hi=$((${#C[@]}-1))   # lo: last good index (-1 = master, 327), hi: first known bad (tip, 316)
while [ $((hi-lo)) -gt 1 ]; do
  mid=$(((lo+hi)/2)); c=${C[$mid]}
  echo "### test #$mid $(git log -1 --format='%h %s' $c)"
  git checkout -q --detach $c
  nice -n 19 cmake --build build-vk -j8 --target llama-bench > $R/b50-bisect2-build.log 2>&1; rc=$?
  echo "build rc=$rc"; [ $rc -ne 0 ] && { echo FAIL; break; }
  v=$(build-vk/bin/llama-bench -m $M9 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 0 -d 16384 -r 3 2>&1 | grep -E 'pp512' | awk -F'|' '{print $(NF-1)}' | awk '{print $1}')
  echo "pp512@16k q8_0 = $v"
  if awk -v v="$v" 'BEGIN{exit !(v>=322)}'; then lo=$mid; else hi=$mid; fi
done
echo "first slow commit: #$hi $(git log -1 --format='%h %s' ${C[$hi]})"
git checkout -q --detach $TIP
nice -n 19 cmake --build build-vk -j8 > $R/b50-bisect2-build.log 2>&1; echo "restore rc=$?"
echo B50-BISECT2-DONE
