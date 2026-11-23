#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# bestsweep.sh: per model and backend: KV type x ubatch -> pp2048, tg128, tg128@16k (llama-bench, FA on, ngl 99)
# usage: bestsweep.sh OUT [cuda|vk]   (MODELS env: file with model paths)
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp
OUT=$1; shift
BKS=${@:-cuda vk}
for m in $(cat ${MODELS:-$S/models.txt}); do
  n=$(basename $m .gguf)
  for bk in $BKS; do
    if [ $bk = cuda ]; then E="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"; D="-dev CUDA0"; B=$R/build-cuda/bin
    else E="X=1"; D="-dev Vulkan1"; B=$R/build-vk/bin; fi
    for cfg in "f16 2048" "q8_0 2048" "iq4_nl 2048" "q8_0 512" "q8_0 1024"; do
      set -- $cfg
      r=$(env $E $B/llama-bench -m $m $D -p 2048 -n 128 -d 0,16384 -ub $2 -b 2048 -ctk $1 -ctv $1 -fa 1 -ngl 99 -r 2 -o csv 2>/dev/null | ~/anaconda3/bin/python3 -c "
import csv,sys
rows=list(csv.DictReader(sys.stdin))
out={}
for r in rows:
    d=int(r.get('n_depth',0) or 0); p=int(r['n_prompt']); g=int(r['n_gen'])
    k=('pp' if p else 'tg')+('' if d==0 else '@16k')
    out[k]=float(r['avg_ts'])
print(' '.join(f'{k}={v:.1f}' for k,v in out.items()))
")
      echo "$n $bk kv=$1 ub=$2 $r" | tee -a $OUT
    done
  done
done
echo done >> $OUT
