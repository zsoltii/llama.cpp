#!/bin/bash
# amd-all-models.sh: RX 6900 XT, every model of the "RX 6900 XT" section of best-commands.md with the -ub / KV type of its command:
# pp2048 and tg128 at each depth of $DEPTHS (default "0,16384"). One side (A) or two interleaved sides (A B / B A) when B_BIN is set.
# A_BIN / B_BIN: bin directory of a (frozen) build, A_DEV / B_DEV: -dev value (ROCm0 or Vulkan1), A_ENV / B_ENV: extra env.
# usage: [ONLY=regex on the model name] [DEPTHS=0,16384] [NTOK=128] [PP=2048] [R=2] A_BIN=... A_DEV=ROCm0 [B_BIN=... B_DEV=...] amd-all-models.sh [OUT]
cd $(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../..
OUT=${1:-$HOME/llama-bench-results/amd-all-models.txt}
python3 - > $OUT.models <<'PY'
import re,glob,os
t=open('docs-dev/llama-server-perf/best-commands.md').read()
sec=t.split('\n## RX 6900 XT')[1].split('\n## ')[0]
for n,c in re.findall(r'^\*\*([^*\n]+)\*\*[^\n]*\n\n```\n(.+?)\n```',sec,re.S|re.M):
    m=re.search(r'-hf (\S+?)/(\S+?):(\S+)',c)
    if not m: continue
    org,repo,q=m.groups()
    fs=[f for f in glob.glob(f"{os.environ['HOME']}/.cache/huggingface/hub/models--{org}--{repo}/snapshots/*/*.gguf") if q in f and 'mmproj' not in f and os.path.exists(f)]
    if not fs: continue
    g=lambda k,d: (re.search(k+r' (\S+)',c) or [0,d])[1]
    print(n.replace(' ','_'),fs[0],g('-ctk','f16'),g('-ub','2048'))
PY
cat $OUT.models
run() { # bin dev env model kv ub
  env $3 LD_LIBRARY_PATH=$1 $1/llama-bench -m $4 -dev $2 -p ${PP:-2048} -n ${NTOK:-128} -d ${DEPTHS:-0,16384} -ub $6 -b $6 -ctk $5 -ctv $5 -fa 1 -ngl 99 -r ${R:-2} -o csv 2>/dev/null | python3 -c "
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
  [[ $n =~ ${ONLY:-.} ]] || continue
  if [ -z "$B_BIN" ]; then
    echo "$n A kv=$kv ub=$ub $(run $A_BIN $A_DEV "$A_ENV X=1" $m $kv $ub)" | tee -a $OUT
    continue
  fi
  for o in "A B" "B A"; do for s in $o; do
    if [ $s = A ]; then echo "$n A kv=$kv ub=$ub $(run $A_BIN $A_DEV "$A_ENV X=1" $m $kv $ub)" | tee -a $OUT
    else echo "$n B kv=$kv ub=$ub $(run $B_BIN ${B_DEV:-$A_DEV} "$B_ENV X=1" $m $kv $ub)" | tee -a $OUT; fi
  done; done
done < $OUT.models
echo AMD-ALL-DONE | tee -a $OUT
