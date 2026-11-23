#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# bgerun.sh: bge-m3 dense / hybrid, CUDA / Vulkan, own vs upstream build, query and index load on the RTX 3090
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp; U=$R/../llama.cpp-upstream; M=$HOME/llama-bench-results/models
run() { # TAG BIN DEV MODEL UB [ENV]
  local tag=$1 bin=$2 dev=$3 model=$4 ub=$5; shift 5
  env "$@" $bin -m $model --embeddings --pooling cls -c 32768 --parallel 64 -ub $ub -b $ub --embd-truncate 512 \
      -ngl 99 -dev $dev --port 8094 --host 127.0.0.1 > $S/bge-$tag.log 2>&1 &
  local srv=$!
  until curl -sf localhost:8094/health >/dev/null; do sleep 1; kill -0 $srv 2>/dev/null || { echo "$tag died: $(grep -iE 'error|invalid|unknown' $S/bge-$tag.log | tail -2)"; return; }; done
  for c in 32 64; do echo -n "$tag "; python3 $BS/bge-m3/bgebench.py http://127.0.0.1:8094 query $c ${SECS:-20}; done
  echo -n "$tag "; python3 $BS/bge-m3/bgebench.py http://127.0.0.1:8094 index 32 ${SECS:-20}
  kill $srv; wait $srv 2>/dev/null
}
CU="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
for mode in dense hybrid; do
  run cu-$mode     $R/build-cuda/bin/llama-server CUDA0   $M/bge-m3-$mode-f16.gguf 1024 $CU
  run vk-$mode     $R/build-vk/bin/llama-server   Vulkan1 $M/bge-m3-$mode-f16.gguf 2048 X=1
done
run up-cu-dense $U/build-cuda/bin/llama-server CUDA0   $M/bge-m3-dense-f16.gguf 1024 $CU
run up-vk-dense $U/build-vk/bin/llama-server   Vulkan1 $M/bge-m3-dense-f16.gguf 2048 X=1
echo done
