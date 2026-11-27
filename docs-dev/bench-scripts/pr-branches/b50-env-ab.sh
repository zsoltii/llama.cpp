#!/bin/bash
# b50-env-ab.sh: Intel Arc Pro B50 (Vulkan1), every model of the B50 section of best-commands.md with its own -ub / KV type:
# ONE build, two environment settings (A: $ENVA, B: $ENVB, e.g. ENVA="GGML_VK_INTEL_SHMEM_PAD=4" ENVB=""), interleaved A B / B A,
# pp2048 (depth 0) only - for shader / matmul changes that do not touch decode.
# usage: [ONLY=regex on the model name] [DEPTH=KV depth, default 0] [BUILD=build dir] [ENVA=..] [ENVB=..] b50-env-ab.sh [OUT]
cd $(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../..
OUT=${1:-$HOME/llama-bench-results/b50-env-ab.txt}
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
run() { # env model kv ub
  env $1 ${BUILD:-build-vk-merge}/bin/llama-bench -m $2 -dev Vulkan1 -p 2048 -n 0 -d ${DEPTH:-0} -ub $4 -b $4 -ctk $3 -ctv $3 -fa 1 -ngl 99 -r 2 -o csv 2>/dev/null | python3 -c "
import csv,sys
for r in csv.DictReader(sys.stdin):
    print('pp2048=%.2f' % float(r['avg_ts']))
"
}
while read n m kv ub; do
  [[ $n =~ ${ONLY:-.} ]] || continue
  for o in "A B" "B A"; do for s in $o; do
    [ $s = A ] && e="$ENVA" || e="$ENVB"
    echo "$n $s kv=$kv ub=$ub $(run "$e X=1" $m $kv $ub)" | tee -a $OUT
  done; done
done < $OUT.models
echo B50-ENV-AB-DONE | tee -a $OUT
