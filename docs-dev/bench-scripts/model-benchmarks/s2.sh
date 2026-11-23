#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# S2: backend sampling and threads, Qwen sampling, MTP, wiki 20.7k prompt + 1000 tokens
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp
COMMON="-c 131072 -fa on --parallel 1 -ctk iq4_nl -ctv iq4_nl --no-mmproj -ngl 99 -ub 2048 -b 2048 --spec-type draft-mtp --spec-draft-n-max 1 -ctkd iq4_nl -ctvd iq4_nl --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5"
export NTOK=1000 PROMPTS=${PROMPTS:-wiki}
for BK in ${BKS:-cu vk}; do
  if [ $BK = cu ]; then BIN=$R/build-cuda/bin/llama-server; E="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LLAMA_MTP_DEFER_CATCHUP=1"; DEV="-dev CUDA0"
  else BIN=$R/build-vk/bin/llama-server; E="LLAMA_MTP_DEFER_CATCHUP=1"; DEV="-dev Vulkan1"; fi
  ENVS="$E" $BS/model-benchmarks/cmdbench.sh s2-$BK-base $BIN -- $COMMON $DEV | head -${NL:-1}
  ENVS="$E" $BS/model-benchmarks/cmdbench.sh s2-$BK-bs $BIN -- $COMMON $DEV -bs | head -${NL:-1}
  ENVS="$E" $BS/model-benchmarks/cmdbench.sh s2-$BK-bsboth $BIN -- $COMMON $DEV -bs --spec-draft-backend-sampling | head -${NL:-1}
  ENVS="$E" $BS/model-benchmarks/cmdbench.sh s2-$BK-bsboth-t1 $BIN -- $COMMON $DEV -bs --spec-draft-backend-sampling -t 1 -tb 1 --poll 0 | head -${NL:-1}
  ENVS="$E" $BS/model-benchmarks/cmdbench.sh s2-$BK-base2 $BIN -- $COMMON $DEV | head -${NL:-1}
done
echo done
