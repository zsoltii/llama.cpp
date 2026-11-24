#!/bin/bash
# More seeds for the ROCm story loop test (Qwen sampling, prompt 2): merged build vs the old speedup build (build-rocm), same seeds,
# alternating by seed block so that drift cancels. Used to decide whether a 1/6 vs 0/6 difference is noise.
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench; R=$HOME/llama-bench-results
MTP="-ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs"
X="--temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5"
for blk in "7 8 9 10 11 12" "13 14 15 16 17 18"; do
  for be in merged old; do
    if [ $be = merged ]; then BIN=build-hip-merge/bin/llama-server; else BIN=build-rocm/bin/llama-server; fi
    n=$(echo $blk | cut -d' ' -f1)
    ONLY_P=1 MAXTOK=12000 python3 $B/loop-test/loop-test.py LX-$be-$n $BIN "LLAMA_MTP_DEFER_CATCHUP=1" "-dev ROCm0 -c 100000 $MTP $X" $blk > /dev/null 2>&1
    python3 $B/loop-test/loop-score.py $R/loop-test/loop-LX-$be-$n.txt | tail -1 | sed "s/^/$be seeds $blk: /"
  done
done
echo LX-DONE
