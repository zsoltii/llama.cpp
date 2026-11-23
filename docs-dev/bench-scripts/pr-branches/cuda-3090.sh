#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; P=speedup-pr-20261119
S=$SCRATCH
H=$HOME/.cache/huggingface/hub
M14=$H/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf
tbl() { grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{printf "%s|%s|%s|%s|%s|%s\n",$2,$7,$8,$9,$10,$11}' | sed 's/  */ /g'; }
U=GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92
echo "##### 3090 round $(date)"
CB=$B/llama.cpp-pr/build-cuda/bin
git -C $B/llama.cpp-pr rev-parse --short HEAD
echo "== CUDA tests (full branch)"
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "-- cuda test $op"; CUDA_VISIBLE_DEVICES=$U $CB/test-backend-ops test -o $op -b CUDA0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220; done
echo "== Vulkan tests on the 3090 (combined vulkan branch)"
export GGML_VK_VISIBLE_DEVICES=1
VB=$B/llama.cpp-pr-vkc/build-vk/bin
git -C $B/llama.cpp-pr-vkc rev-parse --short HEAD
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "-- vk test $op"; $VB/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220; done
echo "-- vk test FA with KV chunks"; GGML_VK_FA_KV_CHUNK=256 $VB/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220
unset GGML_VK_VISIBLE_DEVICES
echo "== CUDA base build (origin/master)"
source $HOME/anaconda3/etc/profile.d/conda.sh; conda activate llama-cuda
export CPATH=$B/llama.cpp-pr-nvml/targets/x86_64-linux/include
BD=$B/llama.cpp-pr-vk-base/build-cuda
[ -f $BD/CMakeCache.txt ] || nice -n 19 cmake -S $B/llama.cpp-pr-vk-base -B $BD -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON -DLLAMA_CURL=OFF > $R/3090-base-cfg.log 2>&1
nice -n 19 cmake --build $BD -j8 --target llama-bench llama-perplexity > $R/3090-base-build.log 2>&1; echo "cuda base build rc=$?"
nice -n 19 cmake --build $B/llama.cpp-pr/build-cuda -j8 --target llama-perplexity > $R/3090-ppl-build.log 2>&1; echo "cuda ppl build rc=$?"
conda deactivate; unset CPATH
echo "== CUDA perplexity"
for side in base branch; do
  if [ $side = base ]; then BIN=$BD/bin; else BIN=$CB; fi
  for ngl in 99; do echo "### cuda $side ppl ngl=$ngl"; CUDA_VISIBLE_DEVICES=$U $BIN/llama-perplexity -m $M14 -f $S/ppl-corpus.txt -ngl $ngl -fa on -c 512 --chunks 20 2>&1 | grep -E 'Final estimate'; done
done
echo "== CUDA A/B"
for side in base branch; do
  if [ $side = base ]; then BIN=$BD/bin; else BIN=$CB; fi
  for m in $M14 $M9; do for kv in f16 q8_0 q4_0 iq4_nl; do
    echo "### cuda $side $(basename $m) $kv"
    CUDA_VISIBLE_DEVICES=$U $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512,2048,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
  done; done
  echo "### cuda $side 27B q8_0"; CUDA_VISIBLE_DEVICES=$U $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
echo "== Vulkan A/B on the 3090"
export GGML_VK_VISIBLE_DEVICES=1
for side in base comb; do
  if [ $side = base ]; then BIN=$B/llama.cpp-pr-vk-base/build-vk/bin; else BIN=$VB; fi
  for m in $M14 $M9; do for kv in f16 q8_0 q4_0 iq4_nl; do
    echo "### vk $side $(basename $m) $kv"
    $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512,2048,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
  done; done
  echo "### vk $side 27B iq4_nl"; $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512,2 -n 128 -d 0,16384 -r 2 2>&1 | tbl
done
echo CUDA3090-DONE
