#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# mvcu.sh [TYPES]: rebuild the dev build, CUDA mat-vec GB/s on the Qwen3.8 shapes (8 matrices, from VRAM)
cd $HOME/IdeaProjects/llama.cpp; source ~/anaconda3/bin/activate llama-cuda
S=$SCRATCH
nice -n 19 cmake --build build-cuda-dev -j$(nproc) --target test-backend-ops > $S/devbuild.log 2>&1 || { grep -E "error" -A4 $S/devbuild.log | head -20; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
build-cuda-dev/bin/test-backend-ops perf -o MUL_MAT -b CUDA0 -p "type_a=(${1:-iq3_s|iq3_xxs|iq2_s}),type_b=f32,m=[0-9]+,n=(1|2),k=[0-9]+,bs=\[8,1\]" 2>&1 | grep us/run | ~/anaconda3/bin/python3 -c "
import re,sys
bpw={'iq4_xs':4.25,'iq3_s':3.4375,'iq3_xxs':3.0625,'iq2_s':2.5625,'iq2_xs':2.3125,'q4_K':4.5,'q5_K':5.5,'q6_K':6.5625,'q3_K':3.4375}
for ln in sys.stdin:
    m=re.search(r'type_a=(\w+),type_b=f32,m=(\d+),n=(\d+),k=(\d+).*?: +\d+ runs - +([\d.]+) us/run',ln)
    if m:
        t,M,N,K,us=m.group(1),int(m.group(2)),int(m.group(3)),int(m.group(4)),float(m.group(5))
        print(f'{t:8s} {M:6d}x{K:<6d} n{N} {us/8:6.1f} us {8*M*K*bpw[t]/8/us/1e3:4.0f} GB/s', end=' | ')
print()
"
