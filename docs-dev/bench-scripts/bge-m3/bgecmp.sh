#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# bgecmp.sh TAG BIN DEV [extra server args]: encode the wiki + constitution sets on one server
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp
TAG=$1 BIN=$2 DEV=$3; shift 3
source ~/opt/openvino_2026.4.1/setupvars.sh >/dev/null
timeout 1200 $BIN/llama-server -m ~/llama-bench-results/models/bge-m3-hybrid-f16.gguf -dev $DEV --embeddings --embd-truncate 512 \
    -c 8192 -b 8192 -ub 2048 -np 16 --port 8092 "$@" > $S/bge-$TAG.srv.log 2>&1 &
pid=$!
for i in $(seq 120); do curl -sf localhost:8092/health >/dev/null && break; sleep 1; done
for set in wiki:$HOME/llama-bench-results/corpus/long-wiki.txt const:$R/docs-dev/llama-server-perf/testdata/alaptorveny-2011.txt; do
    echo -n "$TAG ${set%%:*}: "; python3 $R/docs-dev/bge-m3/bge-backend-cmp.py encode http://localhost:8092 ${set#*:} $S/bge-$TAG-${set%%:*}.json 16
done
kill $pid; wait $pid 2>/dev/null
