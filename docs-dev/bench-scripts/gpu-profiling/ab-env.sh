#!/bin/bash
# ab-env.sh: interleaved A/B of one env switch on llama-bench (decode by default). Usage:
#   ab-env.sh <llama-bench> <model> <ENVVAR> [rounds=4] [extra llama-bench args, default "-p 0 -n 128 -fa 1 -ngl 99 -r 3"]
# Round order alternates (A B / B A) to cancel drift; prints t/s per run and the mean of each side. A = switch unset, B = switch=1.
BIN=$1; M=$2; V=$3; R=${4:-4}; shift 4 2>/dev/null; ARGS=${*:-"-p 0 -n 128 -fa 1 -ngl 99 -r 3"}
run() { if [ "$1" = B ]; then env $V=1 $BIN -m $M $ARGS 2>&1; else $BIN -m $M $ARGS 2>&1; fi | grep -E "tg|pp" | grep -oE "[0-9.]+ ± [0-9.]+" | head -1 | cut -d' ' -f1; }
sa=0; sb=0
for r in $(seq $R); do
  if [ $((r%2)) = 1 ]; then o="A B"; else o="B A"; fi
  for s in $o; do x=$(run $s); echo "round $r $s: $x"; if [ $s = A ]; then sa=$(echo "$sa+$x"|bc -l); else sb=$(echo "$sb+$x"|bc -l); fi; done
done
echo "mean A (unset): $(echo "$sa/$R"|bc -l|cut -c1-6)   mean B ($V=1): $(echo "$sb/$R"|bc -l|cut -c1-6)"
