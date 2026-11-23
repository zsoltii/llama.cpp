#!/bin/bash
source ~/anaconda3/bin/activate llama-cuda
export CUDA_VISIBLE_DEVICES=GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92
M=$HOME/.cache/huggingface/hub/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
B=$HOME/IdeaProjects
for kv in f16 q8_0 q4_0 iq4_nl; do
  for side in branch base; do
    if [ $side = branch ]; then BIN=$B/llama.cpp-pr/build-cuda/bin; else BIN=$B/llama.cpp-pr-base-bin; fi
    echo "### $kv $side"
    LD_LIBRARY_PATH=$BIN $BIN/llama-bench -m $M -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512 -n 128 -d 0,16384 -r 3 2>&1 | grep -E '^\|' 
  done
done
echo CUDA-AB-DONE
