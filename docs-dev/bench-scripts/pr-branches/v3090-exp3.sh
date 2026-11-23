#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
CB=$B/llama.cpp-upstream/build-cuda/bin; CBR=$B/llama.cpp-pr/build-cuda/bin
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
while ! grep -q V3090-CUDA2-DONE $R/v3090-cuda2.log 2>/dev/null; do sleep 20; done
echo "##### 3090 exp3 (CUDA repeats, interleaved) $(date)"
for i in 1 2 3; do
  for w in base branch; do d=$CB; [ $w = branch ] && d=$CBR
    for kv in f16 q8_0 q4_0; do echo "### $w-cuda 14B $kv pp512 round$i"; $d/llama-bench -m $M14 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512 -n 0 -d 16384 -r 3 2>&1 | tbl; done
  done
done
for i in 1 2 3; do
  echo "### base-cuda 27B ngl30 round$i"; $CB/llama-bench -m $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 2 2>&1 | tbl
  echo "### branch-cuda 27B ngl30 round$i"; $CBR/llama-bench -m $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 2 2>&1 | tbl
  echo "### branchSYNC-cuda 27B ngl30 round$i"; GGML_SCHED_SYNC_INPUTS=1 $CBR/llama-bench -m $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 2 2>&1 | tbl
done
echo "== test-backend-sched"
source ~/anaconda3/bin/activate llama-cuda; export CPATH=$HOME/IdeaProjects/llama.cpp-pr-nvml/targets/x86_64-linux/include
(cd $B/llama.cpp-pr && nice -n 19 cmake --build build-cuda -j8 --target test-backend-sched 2>&1 | tail -2)
$CBR/test-backend-sched 2>&1 | tail -4
echo V3090-EXP3-DONE
