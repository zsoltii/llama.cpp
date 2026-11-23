#!/bin/bash
B=$HOME/IdeaProjects; W=$B/llama.cpp-pr-vkc; R=$HOME/llama-bench-results
H=$HOME/.cache/huggingface/hub
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1 GIT_AUTHOR_NAME=zsoltii GIT_AUTHOR_EMAIL=fater.zsolt@gmail.com GIT_COMMITTER_NAME=zsoltii GIT_COMMITTER_EMAIL=fater.zsolt@gmail.com GIT_EDITOR=true
cd $W; TIP=$(git rev-parse HEAD)
echo "##### B50 bisect $(date) tip=$TIP"
for c in 820cb0682 12e64f70b 4b5eb47fe af1a666b2 9d92fb277 d88dac8ff; do
  echo "### revert $c: $(git log -1 --format=%s $c)"
  git reset -q --hard $TIP
  if ! git revert --no-commit $c >/dev/null 2>&1; then echo "revert conflict, skip"; git revert --abort 2>/dev/null; git reset -q --hard $TIP; continue; fi
  nice -n 19 cmake --build build-vk -j8 --target llama-bench > $R/b50-bisect-build.log 2>&1; rc=$?
  echo "build rc=$rc"; [ $rc -ne 0 ] && continue
  build-vk/bin/llama-bench -m $M9 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 0 -d 16384 -r 2 2>&1 | grep -E 'pp512' | cut -c1-140
done
git reset -q --hard $TIP
nice -n 19 cmake --build build-vk -j8 > $R/b50-bisect-build.log 2>&1; echo "restore build rc=$?"
echo B50-BISECT-DONE
