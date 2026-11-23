#!/bin/bash
# rxk.sh BACKEND(vk|rocm) OP FILTER -> perf on the RX 6900 XT, compact output
cd $HOME/IdeaProjects/llama.cpp
if [ "$1" = vk ]; then B=build-vk; DEV=Vulkan0; export GGML_VK_VISIBLE_DEVICES=${VKI:-1}; else B=build-rocm; DEV=ROCm0; fi
$B/bin/test-backend-ops perf -b $DEV -o $2 -p "$3" 2>&1 | grep -E "us/run" | sed -E 's/,type_b=f32//; s/,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1//; s/ +/ /g; s/[0-9]+ runs - //; s/\): *$//'
