#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# ncustep.sh DEPTH SKIP COUNT OUT: per-kernel GPU time of COUNT launches of llama-bench decode at DEPTH, after SKIP launches
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
~/anaconda3/envs/ncu/bin/ncu --metrics gpu__time_duration.sum --launch-skip $2 --launch-count $3 build-cuda/bin/llama-bench -m $(cat $S/model.txt) -p 0 -n ${NGEN:-96} -d $1 -ub 2048 -b 2048 -ctk iq4_nl -ctv iq4_nl -fa 1 -ngl 99 -r 1 --no-warmup > $4 2>&1
~/anaconda3/bin/python3 - $4 <<'PY'
import re,sys,collections
t=collections.Counter(); n=collections.Counter(); name=None; order=[]
for ln in open(sys.argv[1], errors='replace'):
    m=re.match(r'\s+(\S.*?)\s*\(.*Context \d+, Stream \d+, Device', ln) or re.match(r'\s+(\S[^(]*)', ln) if 'Context' in ln and 'Device' in ln else None
    if m: name=re.sub(r'<.*','',m.group(1)).split('(')[0].strip(); order.append(name); continue
    m=re.search(r'gpu__time_duration\.sum\s+(\w+)\s+([\d.,]+)', ln)
    if m and name:
        v=float(m.group(2).replace('.','').replace(',','.')) if ',' in m.group(2) else float(m.group(2))
        u=m.group(1); v*= {'ns':1e-3,'us':1,'usecond':1,'ms':1e3,'msecond':1e3,'nsecond':1e-3}.get(u,1)
        t[name]+=v; n[name]+=1
tot=sum(t.values()); print(f"launches {sum(n.values())} total {tot/1e3:.2f} ms")
for k,v in t.most_common(22): print(f"{v/1e3:8.3f} ms {100*v/tot:5.1f}% {n[k]:6d}x {v/n[k]:8.1f} us  {k[:70]}")
PY
