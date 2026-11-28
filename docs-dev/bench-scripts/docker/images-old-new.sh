#!/bin/bash
# images-old-new.sh: llama-bench inside two Docker images (A = old, B = new), interleaved A B / B A, same model list, same flags.
# usage: BACKEND=<cuda|rocm|vulkan> OLD=<tag> NEW=<tag> MODELS=<file with: name path kv ub> [GPUS=0 for NVIDIA] [DEPTHS=0,16384] [NTOK=128] [PP=2048] [R=2] images-old-new.sh OUT
# the model files live in the host Hugging Face cache, mounted read-only at /root/.cache/huggingface (host path -> container path is rewritten)
REPO=zsoltiii23/llama.cpp
OUT=${1:-$HOME/llama-bench-results/images-old-new.txt}
render_gid=$(getent group render | cut -d: -f3)
case "$BACKEND" in
  cuda)   gpu=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES="${GPUS:-all}") ;;
  rocm)   gpu=(--device /dev/kfd --device /dev/dri --group-add video --group-add "$render_gid" --security-opt seccomp=unconfined) ;;
  vulkan) gpu=(--device /dev/dri --group-add video --group-add "$render_gid") ;;
  *) echo "BACKEND?"; exit 2 ;;
esac
run() { # tag model kv ub
  docker run --rm "${gpu[@]}" -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro --entrypoint /app/llama-bench $REPO:$1 \
    -m ${2/#$HOME\/.cache\/huggingface//root/.cache/huggingface} -p ${PP:-2048} -n ${NTOK:-128} -d ${DEPTHS:-0,16384} -ub $4 -b $4 -ctk $3 -ctv $3 -fa 1 -ngl 99 -r ${R:-2} -o csv 2>/dev/null | python3 -c "
import csv,sys
out={}
for r in csv.DictReader(sys.stdin):
    if not r.get('n_prompt'): continue
    d=int(r.get('n_depth',0) or 0); p=int(r['n_prompt'])
    out[('pp' if p else 'tg')+('' if d==0 else '@%dk'%(d//1024))]=float(r['avg_ts'])
print(' '.join(f'{k}={v:.2f}' for k,v in sorted(out.items())))
"
}
while read n m kv ub; do
  for o in "A B" "B A"; do for s in $o; do
    t=$OLD; [ $s = B ] && t=$NEW
    echo "$BACKEND $n $s kv=$kv ub=$ub $(run $t $m $kv $ub)" | tee -a $OUT
  done; done
done < "$MODELS"
echo IMAGES-DONE | tee -a $OUT
