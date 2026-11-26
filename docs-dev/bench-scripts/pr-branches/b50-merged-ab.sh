#!/bin/bash
# b50-merged-ab.sh: Intel Arc Pro B50 (Vulkan1), every model of the B50 section of best-commands.md with its own -ub / KV type:
# old speedup build (build-vk, 2026-11-23, A) vs merged build (build-vk-merge, B), interleaved A B / B A, pp2048 tg128 and tg128@16k.
# The model file, -ub and KV type are parsed from the server commands of the section. Output: one line per model.
# usage: [ONLY=regex on the model name] [NEW=build dir of side B] b50-merged-ab.sh [OUT]
cd $(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../..
OUT=${1:-$HOME/llama-bench-results/b50-merged-ab.txt}; H=$HOME/.cache/huggingface/hub
python3 - > $OUT.models <<'PY'
import re,glob,os
t=open('docs-dev/llama-server-perf/best-commands.md').read()
sec=t.split('\n## Intel Arc Pro B50')[1].split('\n## ')[0]
for n,c in re.findall(r'\*\*(.+?)\*\*[^\n]*\n\n```\n(.+?)\n```',sec,re.S):
    m=re.search(r'-hf (\S+?)/(\S+?):(\S+)',c)
    org,repo,q=m.groups()
    fs=[f for f in glob.glob(f"{os.environ['HOME']}/.cache/huggingface/hub/models--{org}--{repo}/snapshots/*/*.gguf") if q in f and 'mmproj' not in f]
    if not fs: continue
    g=lambda k,d: (re.search(k+r' (\S+)',c) or [0,d])[1]
    print(n.replace(' ','_'),fs[0],g('-ctk','f16'),g('-ub','2048'))
PY
cat $OUT.models
run() { # build model kv ub
  $1/bin/llama-bench -m $2 -dev Vulkan1 -p 2048 -n 128 -d 0,16384 -ub $4 -b $4 -ctk $3 -ctv $3 -fa 1 -ngl 99 -r 2 -o csv 2>/dev/null | python3 -c "
import csv,sys
out={}
for r in csv.DictReader(sys.stdin):
    d=int(r.get('n_depth',0) or 0); p=int(r['n_prompt'])
    out[('pp' if p else 'tg')+('' if d==0 else '@16k')]=float(r['avg_ts'])
print(' '.join(f'{k}={v:.2f}' for k,v in sorted(out.items())))
"
}
while read n m kv ub; do
  [[ $n =~ ${ONLY:-.} ]] || continue
  for o in "A B" "B A"; do for s in $o; do
    [ $s = A ] && b=build-vk || b=${NEW:-build-vk-merge}
    echo "$n $s kv=$kv ub=$ub $(run $b $m $kv $ub)" | tee -a $OUT
  done; done
done < $OUT.models
echo B50-AB-DONE | tee -a $OUT
