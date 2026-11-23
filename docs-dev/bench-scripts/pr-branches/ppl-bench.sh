#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
S=$SCRATCH
B=$HOME/IdeaProjects/llama.cpp-pr/build-cuda/bin
BASE=$HOME/IdeaProjects/llama.cpp-pr-base-bin
M=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Devstral-Small-2-24B-Instruct-2512-GGUF/snapshots/*/Devstral-Small-2-24B-Instruct-2512-UD-Q4_K_XL.gguf)
cd $B
run() {
  for kv in f16 q8_0 q4_0 iq4_nl; do
    echo "## ppl kv=$kv"; ./llama-perplexity -m $M -f $S/wiki.test.raw -c 512 --chunks 40 -ngl 99 -fa on -ctk $kv -ctv $kv 2>&1 | grep -E 'Final estimate|error'
  done
  echo "## bench"; ./llama-bench -m $M -ngl 99 -fa 1 -p 512 -n 128 -d 0,16384 -ctk f16,q8_0,q4_0,iq4_nl -ctv f16,q8_0,q4_0,iq4_nl -o md 2>&1 | grep -E '^\||error'
}
echo "===== BRANCH"; run
cp libggml-cuda.so.1.0.0 /tmp/pr-branch-lib.so
cp $BASE/libggml-cuda.so.1.0.0 libggml-cuda.so.1.0.0
echo "===== UPSTREAM"; run
cp /tmp/pr-branch-lib.so libggml-cuda.so.1.0.0
echo ALL-DONE
