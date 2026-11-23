#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
export BUILDWT=$HOME/IdeaProjects/llama.cpp-pr
for kv in f16 q8_0 q4_0 iq4_nl; do
  for m in 14b:$M1 9b:$M2; do
    n=${m%%:*}; f=${m#*:}
    $BS/pr-branches/abrun.sh comb-$kv-$n ~/llama-bench-results/pr-hip-comb-ab-$kv-$n.out build-hip/bin/llama-bench -m $f -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 128 -d 16384 -r 3
  done
done
echo COMB-DONE
