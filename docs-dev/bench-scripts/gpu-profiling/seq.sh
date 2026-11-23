#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# seq.sh MODELKEY [N]: nsys-trace the CUDA decode of a model and print the ordered kernel sequence of one stretch (N kernels)
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp
N=~/anaconda3/envs/ncu/nsight-compute-2026.3.1/host/target-linux-x64/nsys
m=$(grep "$1" $S/models.txt | head -1); t=seq-$(echo $1 | tr -d ' /-')
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $N profile -t cuda --cuda-graph-trace=node -o $S/nsys-$t --force-overwrite true $R/build-cuda/bin/llama-bench -m $m -dev CUDA0 -p 0 -n 24 -ctk q8_0 -ctv q8_0 -fa 1 -ngl 99 -r 1 > /dev/null 2>&1
$N export --type sqlite --force-overwrite true -o $S/nsys-$t.sqlite $S/nsys-$t.nsys-rep > /dev/null 2>&1
~/anaconda3/bin/python3 - $S/nsys-$t.sqlite ${2:-70} <<'PY'
import sqlite3,sys
c=sqlite3.connect(sys.argv[1]); n=int(sys.argv[2])
rows=c.execute('select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id order by k.start').fetchall()
st=len(rows)*2//3
prev=None
for s,e,nm in rows[st:st+n]:
    gap=(s-prev)/1e3 if prev else 0
    print(f'{(e-s)/1e3:7.1f} us  gap {gap:5.1f}  {nm.split("(")[0][:80]}')
    prev=e
PY
