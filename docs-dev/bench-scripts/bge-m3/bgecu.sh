#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# bgecu.sh TAG LIB [MODEL]: CUDA bge-m3 server with libggml-cuda LIB swapped in, query 128 and index 32 load.
# The library is swapped by rename (a running process keeps its mapped inode), overwriting it in place crashes the server.
S=$SCRATCH
B=$HOME/IdeaProjects/llama.cpp/build-cuda/bin; M=$HOME/llama-bench-results/models
L=$B/libggml-cuda.so.0.29.0
swap() { cp "$1" $B/.swap.so && mv -f $B/.swap.so $L; }
cp $L $S/lib-current.so
swap "$2"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server -m $M/bge-m3-${3:-hybrid}-f16.gguf --embeddings --pooling cls -c 32768 --parallel 64 \
    -ub ${UB:-1024} -b ${UB:-1024} -ngl 99 -dev CUDA0 --port 8094 --host 127.0.0.1 > $S/bge-$1.log 2>&1 &
SRV=$!; until curl -sf localhost:8094/health >/dev/null; do sleep 1; kill -0 $SRV || break; done
swap $S/lib-current.so
(nvidia-smi dmon -i 1 -s u -c 20 > $S/dmon-$1.txt &)
echo -n "$1 "; python3 $BS/bge-m3/bgebench.py http://127.0.0.1:8094 query 128 10 2>&1 | tail -1
echo -n "$1 "; python3 $BS/bge-m3/bgebench.py http://127.0.0.1:8094 index 32 10 2>&1 | tail -1
echo "$1 gpu: $(awk 'NR>2{print $2}' $S/dmon-$1.txt | tr '\n' ' ')"
kill $SRV; wait $SRV 2>/dev/null
