#!/bin/bash
# fa512.sh: hd512 gqa8 decode FA perf (gemma4 global layer shape), V view of K
cd $HOME/IdeaProjects/llama.cpp
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
${BIN:-build-cuda-dev/bin/test-backend-ops} perf -o FLASH_ATTN_EXT -b CUDA0 -p "hsk=512,hsv=512,nh=2,nr23=\[8,1\]" 2>&1 | grep -E "FLASH_ATTN_EXT" | sed -E 's/FLASH_ATTN_EXT\(hsk=512,hsv=512,nh=2,nr23=\[8,1\],//; s/mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,//; s/permute=\[0,1,2,3\],//; s/ +[0-9]+ runs - +/ /; s/\x1b\[[0-9;]*m//g' | cut -c1-170
