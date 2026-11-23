#!/bin/bash
# moepp.sh cu|vk: MUL_MAT_ID at prefill size (n = 512) for the model shapes: type, experts x used, m, k, us, TFLOPS
cd $HOME/IdeaProjects/llama.cpp
if [ "$1" = cu ]; then B="env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda/bin/test-backend-ops perf -b CUDA0"; else B="env GGML_VK_VISIBLE_DEVICES=1 build-vk/bin/test-backend-ops perf -b Vulkan0"; fi
$B -o MUL_MAT_ID -p "n=512,k=(2880|1536|2048|2816|704|2688|1856|512)" 2>&1 | grep us/run | grep -E "n_mats=(32|128|256|48),n_used=(6|4|8)" | grep -E "type_a=(mxfp4|q4_K|q6_K|iq3_s|iq4_nl|iq3_xxs|iq4_xs)," | grep -E "m=(2880|1536|2048|1408|2816|1856|2688|512|704)," | sed -E 's/.*type_a=([a-z0-9_]+),type_b=f32,n_mats=([0-9]+),n_used=([0-9]+),b=0,m=([0-9]+),n=([0-9]+),k=([0-9]+).* - +([0-9.]+) us\/run.* ([0-9.]+) TFLOPS.*/\1 \2x\3 m\4 k\6 = \7 us \8 TFLOPS/'
