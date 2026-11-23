#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# depth.sh TAG [extra env]: CUDA server, MTP, 115k prompt + 1500 tokens, default sampling seed 1
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp
COMMON="-c 131072 -fa on --parallel 1 -ctk iq4_nl -ctv iq4_nl --no-mmproj -ngl 99 -ub 2048 -b 2048"
MTP="--spec-type draft-mtp --spec-draft-n-max 1 -ctkd iq4_nl -ctvd iq4_nl"
TAG=$1; shift
export NTOK=${NTOK:-1500} PROMPTS=${PROMPTS:-long}
ENVS="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LLAMA_MTP_DEFER_CATCHUP=1 $*" $BS/model-benchmarks/cmdbench.sh $TAG $R/build-cuda/bin/llama-server -- $COMMON ${NOMTP:-$MTP} -dev CUDA0 | head -1
