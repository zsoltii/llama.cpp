#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
H=$HOME/.cache/huggingface/hub
M14=$H/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf
tbl() { grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{printf "%s|%s|%s|%s|%s|%s\n",$2,$7,$8,$9,$10,$11}' | sed 's/  */ /g'; }
U=GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92
CB=$B/llama.cpp-pr/build-cuda/bin; BD=$B/llama.cpp-pr-vk-base/build-cuda/bin
echo "##### 3090 round part 2 $(date)  (base 14B f16/q8_0/q4_0 are in cuda-3090.log)"
run() { # side bin model kv args
  echo "### cuda $1 $(basename $3) $4"; CUDA_VISIBLE_DEVICES=$U $2/llama-bench -m $3 -ngl 99 -fa 1 -ctk $4 -ctv $4 ${@:5} 2>&1 | tbl; }
FULL="-p 512,2048,2 -n 128 -d 0,16384 -r 2"; SHORT="-p 512 -n 128 -r 1"
# base: iq4_nl has no CUDA FA upstream -> CPU attention, only d0 once
run base $BD $M14 iq4_nl $SHORT
for kv in f16 q8_0 q4_0; do run base $BD $M9 $kv $FULL; done
run base $BD $M9 iq4_nl $SHORT
run base $BD $M27 q8_0 -p 512,2 -n 128 -d 0,16384 -r 2
# branch
for m in $M14 $M9; do for kv in f16 q8_0 q4_0 iq4_nl; do run branch $CB $m $kv $FULL; done; done
run branch $CB $M27 q8_0 -p 512,2 -n 128 -d 0,16384 -r 2
echo "== Vulkan A/B on the 3090"
export GGML_VK_VISIBLE_DEVICES=1
VB=$B/llama.cpp-pr-vkc/build-vk/bin
for side in base comb; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-vk-base/build-vk/bin; else BIN=$VB; fi
  for m in $M14 $M9; do for kv in f16 q8_0 q4_0 iq4_nl; do
    echo "### vk $side $(basename $m) $kv"
    $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv $FULL 2>&1 | tbl
  done; done
  echo "### vk $side 27B iq4_nl"; $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
echo CUDA3090B-DONE
