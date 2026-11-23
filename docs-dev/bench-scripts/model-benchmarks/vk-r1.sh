#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp
nice -n 19 cmake --build build-vk -j$(nproc) --target llama-server llama-bench test-backend-ops > $SCRATCH/vkbuild.log 2>&1 || { grep -m5 error $SCRATCH/vkbuild.log; exit 1; }
P='hsk=256,.*nr23=\[(4|6),1\],kv=(20736|33280),nb=1,.*type_K=(f16|q4_0|q8_0|iq4_nl)'
for d in 1 0; do echo -n "perf vk$d: "; GGML_VK_VISIBLE_DEVICES=$d build-vk/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 -p "$P" 2>&1 | grep us/run | sed -E 's/.*nr23=\[([0-9]+),1\],kv=([0-9]+).*type_K=([a-z0-9_]+).* - +([0-9.]+) us\/run.*/g\1\/\2\/\3=\4/' | sort -u | tr '\n' ' '; echo; done
echo "== eval 3090"; GGML_VK_VISIBLE_DEVICES=1 build-vk/bin/test-backend-ops -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
echo "== eval T1200"; GGML_VK_VISIBLE_DEVICES=0 build-vk/bin/test-backend-ops -o FLASH_ATTN_EXT -b Vulkan0 -p "nb=(1|2|3|4)," 2>&1 | grep -E "tests passed|FAIL" | head -5
CFGS=own-vk bash $SCRATCH/base3090.sh
