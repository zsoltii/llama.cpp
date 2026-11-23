#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
for cfg in "$@"; do set -- $cfg
printf "#define MQ_NT %s\n#define MQ_OCC %s\n#define MQ_I %s\n#define MQ_J %s\n" $1 $2 $3 $4 > $S/tm.h
cmake --build build-rocm -j16 --target test-backend-ops 2>&1 | grep -E "error:" | head -3
echo "$cfg"; $BS/kernel-sweeps/rxk.sh rocm MUL_MAT "n=512,k=5120,bs=.1,1" | grep -E "m=17408" | grep -E "iq4_xs|q4_K" | grep -o "type_a=[a-z0-9_]*\|[0-9.]* TFLOPS" | paste - -
done
