#!/bin/bash
# usage: mmq-sweep.sh VAR "cfg1" "cfg2" ...   (VAR in L/M; applies to both INT and INT_K)
cd $HOME/IdeaProjects/llama.cpp
var=$1; shift
pat=${PAT:-"type_a=(q4_K|q5_K|q6_K|q8_0),type_b=f32,m=4096,n=512,"}
for cfg in "$@"; do
    out=$(env GGML_VK_VISIBLE_DEVICES=2 GGML_VK_TUNE_MMQ_INT_$var="$cfg" GGML_VK_TUNE_MMQ_INT_K_$var="$cfg" timeout -s KILL 120 \
        build-vk/bin/test-backend-ops perf -o MUL_MAT -b Vulkan0 -p "$pat" 2>&1)
    res=$(echo "$out" | grep -oE "type_a=[a-z0-9_]+|[0-9.]+ us/run" | paste -sd' ' | sed -E 's/type_a=//g; s/ us\/run//g')
    printf "%-40s %s\n" "$cfg" "${res:-FAILED $(echo "$out" | grep -iE 'error|assert' | head -1)}"
done
