#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# mv8.sh vk|rocm [TYPES] -> IC-free mat-vec GB/s (8 matrices) for the Qwen3.8 shapes
S=$SCRATCH
T=${2:-iq4_xs|iq3_s|iq3_xxs|iq2_s|q4_K|q5_K}
$BS/kernel-sweeps/rxk.sh $1 MUL_MAT "type_a=($T),type_b=f32,m=[0-9]+,n=1,k=[0-9]+,bs=\[8,1\]" | python3 -c "
import re,sys
bpw={'iq4_xs':4.25,'iq3_s':3.4375,'iq3_xxs':3.0625,'iq2_s':2.5625,'q4_K':4.5,'q5_K':5.5}
for ln in sys.stdin:
    m=re.search(r'type_a=(\w+),m=(\d+),n=1,k=(\d+).*?: ([\d.]+) us/run',ln)
    if m:
        t,M,K,us=m.group(1),int(m.group(2)),int(m.group(3)),float(m.group(4))
        print(f'{t:8s} {M:6d}x{K:<6d} {us/8:7.1f} us {8*M*K*bpw[t]/8/us/1e3:5.0f} GB/s')
"
