#!/bin/bash
# mvb.sh TYPES -> rebuild test-backend-ops, perf of the Qwen3.8 decode shapes on the B50
cd $HOME/IdeaProjects/llama.cpp
cmake --build build-vk -j4 --target test-backend-ops 2>&1 | grep -E "error:" | head -3
GGML_VK_VISIBLE_DEVICES=${VKI:-1} build-vk/bin/test-backend-ops perf -b Vulkan0 -o MUL_MAT -p "type_a=($1),type_b=f32,m=(17408|5120),n=1,k=(5120|17408)," 2>&1 | grep -oE "type_a=\w+,type_b=f32,m=[0-9]+,n=1,k=[0-9]+.*us/run" | sed -E 's/,type_b=f32//; s/,bs=.*:/:/; s/ +/ /g; s/[0-9]+ runs - //' | tr '\n' ' '; echo
