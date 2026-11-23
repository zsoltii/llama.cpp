#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
for cfg in "$@"; do set -- $cfg
printf "#define TC_NT %s\n#define TC_OCC %s\n#define TC_FA %s\n#define TC_K %s\n" $1 $2 $3 $4 > $S/tc.h
cmake --build build-rocm -j16 --target test-backend-ops 2>&1 | grep -E " error|error:" | head -3
echo "$cfg $(TMP_CAUSAL=1 timeout 300 $BS/kernel-sweeps/rxk.sh rocm FLASH_ATTN_EXT 'kv=33280,nb=512.*prec=f32,type_K=f16.*permute=.0,1' | grep -o '[0-9.]* us/run')"
done
