#!/bin/bash
# usage: env ... vk-mmv.sh LABEL  -- Vulkan2 mat-vec times (us) for the model shapes, n=1,2,3
R=$HOME/IdeaProjects/llama.cpp
P='type_a=(q4_K|q5_K|q6_K|q8_0),type_b=f32,m=(4096|12288|248320),n=[123],k=(4096|12288),'
echo -n "$1: "
$R/build-vk/bin/test-backend-ops perf -o MUL_MAT -b Vulkan2 -p "$P" 2>&1 | grep "MUL_MAT(" | sed -E 's/.*type_a=([a-zA-Z0-9_]+).*m=([0-9]+),n=([0-9]+),k=([0-9]+).* ([0-9.]+) us\/run.*/\1 \2 \3 \4 \5/' | sort -k3n -k1 -k2n -k4n | awk '{printf "%s:%sx%s/n%s=%.0f ", $1,$2,$4,$3,$5}'
echo
