#!/bin/bash
# vk-topics.sh topic:OPS:PERFOP:PERFFILTER[:ENV] ...
# For every Vulkan topic branch (speedup-pr-20261119-vulkan-<topic>): check it out in $B/llama.cpp-pr, build it, run the
# op tests (OPS, space separated), optionally run them again with ENV (e.g. GGML_VK_FA_KV_CHUNK=256), then run
# `test-backend-ops perf` for PERFOP/PERFFILTER on the branch build and on the base build ($B/llama.cpp-pr-vk-base).
# Examples: see vk-topic-rounds.sh. Prints "build rc=" per branch (a failed build does NOT stop the chain: check the log)
# and VK-TOPICS-DONE at the end. VKI = GGML_VK_VISIBLE_DEVICES index of the card (default 1).
# Lesson: do not truncate the perf lines (`cut -c1-200` made the FA lines unreadable in the first rounds).
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
R=${R:-$HOME/llama-bench-results}
B=${B:-$HOME/IdeaProjects}
cfg() { [ -f $1/build-vk/CMakeCache.txt ] || cmake -S $1 -B $1/build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF > $R/vk-cfg-$(basename $1).log 2>&1; }
perf() { # dir ops filter label
  for op in $2; do
    f=(); [ -n "$3" ] && f=(-p "$3")
    echo "-- perf $op $4"; $1/build-vk/bin/test-backend-ops perf -o $op -b Vulkan0 "${f[@]}" 2>&1 | grep -E 'us/run|runs' | sed 's/^ *//'
  done
}
cfg $B/llama.cpp-pr-vk-base; cfg $B/llama.cpp-pr
if [ -z "$NO_BASE_BUILD" ]; then
  echo "### BASE build"; nice -n 19 cmake --build $B/llama.cpp-pr-vk-base/build-vk -j$(nproc) --target test-backend-ops llama-bench > $R/vk-base-build.log 2>&1; echo "base rc=$?"
fi
for spec in "$@"; do
  IFS=: read topic ops pops pfilter envx <<< "$spec"
  echo "### $topic"
  git -C $B/llama.cpp-pr checkout -q --detach speedup-pr-20261119-vulkan-$topic || { echo CHECKOUT-FAILED; continue; }
  nice -n 19 cmake --build $B/llama.cpp-pr/build-vk -j$(nproc) --target test-backend-ops llama-bench > $R/vk-$topic-build.log 2>&1; echo "build rc=$?"
  for op in $ops; do echo "-- test $op"; $B/llama.cpp-pr/build-vk/bin/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-240; done
  if [ -n "$envx" ]; then for op in $ops; do echo "-- test $op with $envx"; env $envx $B/llama.cpp-pr/build-vk/bin/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-240; done; fi
  if [ -n "$pops" ]; then
    perf $B/llama.cpp-pr "$pops" "$pfilter" "$topic branch"
    perf $B/llama.cpp-pr-vk-base "$pops" "$pfilter" "$topic base"
  fi
done
echo VK-TOPICS-DONE
