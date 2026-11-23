#!/bin/bash
# moe.sh cu|vk: MoE expert mat-vec GB/s (only the used experts' weights counted)
cd $HOME/IdeaProjects/llama.cpp
if [ "$1" = vk ]; then B="env GGML_VK_VISIBLE_DEVICES=1 build-vk/bin/test-backend-ops perf -b Vulkan0"; else B="env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda/bin/test-backend-ops perf -b CUDA0"; fi
$B -o MUL_MAT_ID -p "n_mats=(32|48|128|256),n_used=(4|6|8),b=0,m=(2880|1536|2048|1408|2816|1856|2688|512),n=(1|2),k=" 2>&1 | grep us/run | ~/anaconda3/bin/python3 -c "
import re,sys
bpw={'mxfp4':4.25,'q4_K':4.5,'q6_K':6.5625,'iq3_s':3.4375,'iq4_nl':4.5,'iq3_xxs':3.0625,'iq4_xs':4.25}
for ln in sys.stdin:
    m=re.search(r'type_a=(\w+),type_b=f32,n_mats=(\d+),n_used=(\d+),b=0,m=(\d+),n=(\d+),k=(\d+).*?: +\d+ runs - +([\d.]+) us/run',ln)
    if m:
        t=m.group(1); nm,nu,M,N,K=map(int,m.group(2,3,4,5,6)); us=float(m.group(7))
        print(f'{t:8s} {nm:3d}x{nu} {M:5d}x{K:<5d} n{N} {us:7.1f} us {nu*M*K*bpw[t]/8/us/1e3:5.0f} GB/s')
"
