#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
for bn in "$@"; do
  sed -i "s/^#define XP_BN .*/#define XP_BN $bn/" ggml/src/ggml-vulkan/ggml-vulkan.cpp
  nice -n 19 cmake --build build-vk -j$(nproc) --target test-backend-ops > $S/vkbuild.log 2>&1 || { echo "BN $bn build failed"; grep -E " error" -A3 $S/vkbuild.log | head -5; continue; }
  echo "== XP_BN=$bn"; $BS/kernel-sweeps/moepp.sh vk | grep -vE "^  MUL_MAT_ID" | tr '\n' ';'; echo
done
