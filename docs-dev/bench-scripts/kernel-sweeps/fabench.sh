#!/bin/bash
# fabench.sh: decode FA perf on ROCm0 for the Qwen3.8 (gqa 6, kv 33280) and Qwen3.5-9B (gqa 4, kv 20736) shapes
B=~/IdeaProjects/llama.cpp/build-rocm/bin/test-backend-ops
for p in "hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=33280,nb=1," "hsk=256,hsv=256,nh=4,nr23=\[4,1\],kv=20736,nb=1,"; do
timeout 250 $B perf -b ROCm0 -o FLASH_ATTN_EXT -p "$p" 2>&1 | sed -E 's/\x1b\[[0-9;]*m//g' | grep -E 'FLASH_ATTN_EXT\(' | sed -E 's/hsk=256,hsv=256,nh=4,//; s/,mask.*type_K/ K/; s/,permute.*\):/:/; s/ runs.*- *([0-9.]+) us.*/ \1 us/; s/ +/ /g'
done
