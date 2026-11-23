#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; P=speedup-pr-20261119
H=$HOME/.cache/huggingface/hub
M14=$H/models--unsloth--Qwen3-14B-GGUF/snapshots/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q4_K_M.gguf
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf
tbl() { grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{printf "%s|%s|%s|%s|%s|%s\n",$2,$7,$8,$9,$10,$11}' | sed 's/  */ /g'; }
echo "##### B50 round $(date)"
# 1. full-branch Vulkan build (sched staging) - CPU only, before any measurement
git -C $B/llama.cpp-pr checkout -q --detach $P-full
nice -n 19 cmake --build $B/llama.cpp-pr/build-vk -j8 --target llama-bench test-backend-ops > $R/b50-full-build.log 2>&1; rc=$?; echo "full vk build rc=$rc"
[ $rc = 0 ] || exit 1
export GGML_VK_VISIBLE_DEVICES=1
BB=$B/llama.cpp-pr-vk-base/build-vk/bin; CB=$B/llama.cpp-pr-vkc/build-vk/bin; FB=$B/llama.cpp-pr/build-vk/bin
echo "== device info (anv budget / BAR): base, comb"
for x in $BB $CB; do echo "-- $x"; $x/test-backend-ops perf -o NONE -b Vulkan0 2>&1 | grep -iE 'ggml_vulkan|Device|memory|free|BAR|budget' | head -8 | cut -c1-200; done
echo "== tests (combined vulkan branch)"
for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "-- vk test $op"; $CB/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220; done
echo "-- vk test FA with KV chunks"; GGML_VK_FA_KV_CHUNK=256 $CB/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed|rror' | tail -4 | cut -c1-220
echo "== MUL_MAT perf iq2/iq3 (intel-iq2-iq3-matvec): base vs comb"
for side in base comb; do
  if [ $side = base ]; then BIN=$BB; else BIN=$CB; fi
  for t in iq2_s iq2_xs iq3_xxs iq3_s iq4_xs q4_K; do echo "### vk $side mulmat $t"; $BIN/test-backend-ops perf -o MUL_MAT -b Vulkan0 -p "type_a=$t,type_b=f32,m=4096,n=1,k=14336" 2>&1 | grep -E 'us/run|GFLOPS' | head -2 | sed 's/  */ /g' | cut -c1-160; done
done
echo "== model A/B base vs comb"
for side in base comb; do
  if [ $side = base ]; then BIN=$BB; else BIN=$CB; fi
  for m in $M14 $M9; do for kv in f16 q8_0 q4_0 iq4_nl; do
    echo "### vk $side $(basename $m) $kv"
    $BIN/llama-bench -m $m -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512,2048,2,8 -n 128 -d 0,16384 -r 2 2>&1 | tbl
  done; done
done
echo "== sched input staging: partial offload, full branch default vs GGML_SCHED_SYNC_INPUTS=1 vs base"
for v in "base $BB 0" "full-default $FB 0" "full-syncinputs $FB 1"; do set -- $v
  echo "### vk $1 14B ngl24"; GGML_SCHED_SYNC_INPUTS=$3 $2/llama-bench -m $M14 -ngl 24 -fa 1 -p 512,2 -n 64 -r 3 2>&1 | tbl
done
echo "== 27B iq4_xs (iq4xs byte lookup)"
for side in base comb; do
  if [ $side = base ]; then BIN=$BB; else BIN=$CB; fi
  echo "### vk $side 27B iq4_nl"; $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 512,2 -n 128 -d 0,8192 -r 2 2>&1 | tbl
done
echo B50-DONE
