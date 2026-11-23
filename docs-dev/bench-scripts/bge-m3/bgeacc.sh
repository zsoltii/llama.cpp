#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# bgeacc.sh TAG [env...]: encode the Fundamental Law paragraphs with the hybrid bge-m3 on the CUDA build -> $S/bgeacc-TAG.json
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp; M=$HOME/llama-bench-results/models
TAG=$1; shift
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$@" $R/build-cuda/bin/llama-server -m $M/bge-m3-hybrid-f16.gguf --embeddings --pooling cls \
    -c 32768 --parallel 64 -ub 1024 -b 1024 -ngl 99 -dev CUDA0 --port 8095 --host 127.0.0.1 > $S/bgeacc-$TAG.log 2>&1 &
SRV=$!; until curl -sf localhost:8095/health >/dev/null; do sleep 1; kill -0 $SRV || exit 1; done
python3 $R/docs-dev/bge-m3/bge-backend-cmp.py encode http://127.0.0.1:8095 $R/docs-dev/llama-server-perf/testdata/alaptorveny-2011.txt $S/bgeacc-$TAG.json 64
kill $SRV; wait $SRV 2>/dev/null
