#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
for f in "hsk=128,hsv=128,nh=8,nr23=.4,1.,kv=8704,nb=512,.*type_K=f16" "hsk=256,hsv=256,nh=4,nr23=.4,1.,kv=8704,nb=512,.*type_K=f16" "hsk=256,hsv=256,nh=4,nr23=.4,1.,kv=8704,nb=512,.*type_K=q8_0" "hsk=64,hsv=64,nh=8,nr23=.4,1.,kv=8704,nb=512,.*type_K=f16"; do
echo "$f $(GGML_VK_VISIBLE_DEVICES=0 TMP_CAUSAL=1 build-vk/bin/test-backend-ops perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | grep -o '[0-9.]* us/run' | head -2 | tr '\n' ' ')"
done
