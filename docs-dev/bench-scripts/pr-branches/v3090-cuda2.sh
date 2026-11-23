#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
HYB=$B/llama.cpp-pr-base-bin2/test-backend-ops-hyb; BR=$B/llama.cpp-pr/build-cuda/bin/test-backend-ops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92
while ! grep -q V3090-OOM2-DONE $R/v3090-oom2.log 2>/dev/null; do sleep 20; done
echo "##### 3090 CUDA op-level perf, same test binary on base libs vs branch libs $(date)"
perf() { echo "### perf $1 $2 $4"; $3 perf -b CUDA0 -o $2 ${4:+-p "$4"} 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "^ +[A-Z_]+\(" | sed -E 's/  */ /g' | cut -c1-260; }
for i in 1 2; do for w in base branch; do b=$HYB; [ $w = branch ] && b=$BR; perf $w SET_ROWS $b "type_dst=(q8_0|q4_0|iq4_nl)"; done; done
for i in 1 2; do for w in base branch; do b=$HYB; [ $w = branch ] && b=$BR; perf $w MUL_MAT $b "type_a=(iq3_s|iq3_xxs|iq2_s|q3_K)"; done; done
echo V3090-CUDA2-DONE
