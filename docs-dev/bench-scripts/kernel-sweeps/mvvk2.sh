#!/bin/bash
# mvvk2.sh [TYPES]: Vulkan mat-vec GB/s, n = 1 (8 matrices) and n = 2 (one matrix), 17408x5120 and 5120x17408
cd $HOME/IdeaProjects/llama.cpp
GGML_VK_VISIBLE_DEVICES=${VKI:-1} build-vk/bin/test-backend-ops perf -o MUL_MAT -b Vulkan0 -p "type_a=(${1:-iq4_xs|iq3_s|iq3_xxs|q4_K|q5_K}),type_b=f32,m=(17408|5120),n=(1|2),k=(5120|17408),bs=\[(8|1),1\]" 2>&1 | grep us/run | ~/anaconda3/bin/python3 -c "
import re,sys
bpw={'iq4_xs':4.25,'iq3_s':3.4375,'iq3_xxs':3.0625,'iq2_s':2.5625,'q4_K':4.5,'q5_K':5.5}
for ln in sys.stdin:
    m=re.search(r'type_a=(\w+),type_b=f32,m=(\d+),n=(\d+),k=(\d+),bs=\[(\d),1\].*?: +\d+ runs - +([\d.]+) us/run',ln)
    if m:
        t,M,N,K,b,us=m.group(1),int(m.group(2)),int(m.group(3)),int(m.group(4)),int(m.group(5)),float(m.group(6))
        if (N==1 and b==8) or (N==2 and b==1):
            print(f'{t} {M}x{K} n{N} {b*M*K*bpw[t]/8/us/1e3:.0f}', end='; ')
print()
"
