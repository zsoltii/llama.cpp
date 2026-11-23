#!/bin/bash
# usage: mmvq-tune.sh NW RPB PF
R=$HOME/IdeaProjects/llama.cpp
F=$R/ggml/src/ggml-cuda/mmvq.cu
source ~/anaconda3/etc/profile.d/conda.sh; conda activate llama-cuda
sed -i -E "s/^#define GGML_CUDA_MMVQ_PASCAL_NW1 .*/#define GGML_CUDA_MMVQ_PASCAL_NW1 $1/; s/^#define GGML_CUDA_MMVQ_PASCAL_RPB1 .*/#define GGML_CUDA_MMVQ_PASCAL_RPB1 $2/; s/^#define GGML_CUDA_MMVQ_PASCAL_PF .*/#define GGML_CUDA_MMVQ_PASCAL_PF $3/" $F
start=$(date +%s)
cmake --build $R/build-cuda -j4 --target test-backend-ops > /dev/null 2>&1 || { echo BUILD FAIL; exit 1; }
echo "== NW=$1 RPB=$2 PF=$3 (build $(( $(date +%s)-start ))s)"
P='type_a=(q4_K|q5_K|q6_K|q8_0),type_b=f32,m=(4096|12288|248320),n=1,k=(4096|12288),'
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $R/build-cuda/bin/test-backend-ops perf -o MUL_MAT -b CUDA0 -p "$P" 2>&1 | grep "MUL_MAT(" | sed -E 's/.*type_a=([a-zA-Z0-9_]+).*m=([0-9]+),n=1,k=([0-9]+).* ([0-9.]+) us\/run.*/\1 m=\2 k=\3 \4/' | tr '\n' ';'
echo
