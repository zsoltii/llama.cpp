#!/bin/bash
# RX 6900 XT (Vulkan, RADV): the remaining per-branch A/B of the Vulkan topics (base vs topic, 2 interleaved reps, -r 3):
#   mmq-rdna2-int-tile (pp512/pp2048 9B/14B/27B), mmid-expert-tile (Gemma-26B, GLM pp512/pp2048),
#   fa-gqa-token-share (9B/27B pp2/4/8 @d16384, f16/q8_0/iq4_nl), mla-decode-head-groups (GLM tg @d16384, split 0/1),
#   host-upload and sched-input-staging (partial offload; the 6900 XT has a large BAR, so the host-visible path can apply),
#   oom-alloc-failed (no benchmark: test only).
# (host-upload: also run amd-hostupload-ppl.sh, the +700 % partial-offload prefill needs a correctness check)
# Each topic is checked out and built in ../llama.cpp-pr-vkc; the combined -vulkan branch is restored at the end.
# Usage: amd-topics.sh [topic ...]
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; VKC=$B/llama.cpp-pr-vkc; TB=$VKC/build-vk/bin
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
MG=$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf | head -1)
ML=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
TOPICS=${@:-mmq-rdna2-int-tile mmid-expert-tile fa-gqa-token-share mla-decode-head-groups host-upload sched-input-staging oom-alloc-failed}
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
bn() { # label bindir model env args...
  local l=$1 d=$2 m=$3 e=$4; shift 4; echo "### $l"; env $e $d/llama-bench -m $m -r 3 "$@" 2>&1 | tbl; }
build() { git -C $VKC checkout -q --detach $1 || { echo "CHECKOUT FAILED $1"; return 1; }
  nice -n 19 cmake --build $VKC/build-vk -j16 > $R/amd-topics-build.log 2>&1; local rc=$?; echo "build $1 rc=$rc $(git -C $VKC rev-parse --short HEAD)"; return $rc; }
both() { # name fn : run fn for base then topic, twice
  for rep in 1 2; do for side in base topic; do [ $side = base ] && d=$BASE || d=$TB; $2 "$side-$1 rep$rep" $d; done; done; }
t_mmq()  { bn "$1 9B"  $2 $M9  "" -ngl 99 -fa 1 -p 512,2048 -n 0; bn "$1 14B" $2 $M14 "" -ngl 99 -fa 1 -p 512,2048 -n 0; bn "$1 27B" $2 $M27 "" -ngl 99 -fa 1 -p 512,2048 -n 0; }
t_mmid() { bn "$1 gemma26" $2 $MG "" -ngl 99 -fa 1 -p 512,2048 -n 64; bn "$1 GLM" $2 $ML "" -ngl 99 -fa 1 -p 512,2048 -n 64; }
t_gqa()  { for kv in f16 q8_0 iq4_nl; do bn "$1 9B $kv" $2 $M9 "" -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,4,8 -n 0 -d 16384; bn "$1 27B $kv" $2 $M27 "" -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,4,8 -n 0 -d 16384; done; }
t_mla()  { for kv in f16 q8_0; do a=""; [ $kv != f16 ] && a="-ctk $kv -ctv $kv"; for s in 0 1; do bn "$1 GLM $kv split=$s" $2 $ML "GGML_VK_FA_MLA_SPLIT=$s" -ngl 99 -fa 1 $a -p 0 -n 64 -d 16384; done; done; }
t_off()  { bn "$1 14B ngl20" $2 $M14 "" -ngl 20 -fa 1 -p 512,2 -n 64; bn "$1 27B ngl30" $2 $M27 "" -ngl 30 -fa 1 -p 512,2 -n 32; }
t_stg()  { t_off "$1" $2; bn "$1 14B ngl20 SYNC_INPUTS=1" $2 $M14 "GGML_SCHED_SYNC_INPUTS=1" -ngl 20 -fa 1 -p 512,2 -n 64; }
echo "##### AMD topics $(date)"; echo "== device"; $TB/test-backend-ops perf -o NONE -b Vulkan0 2>&1 | grep -iE "ggml_vulkan|BAR|budget|memory" | head -5 | cut -c1-160
for t in $TOPICS; do
  br=speedup-pr-20261119-vulkan-$t; git -C $VKC rev-parse -q --verify $br >/dev/null || br=speedup-pr-20261119-$t   # sched-input-staging has no vulkan- prefix
  echo "== TOPIC $t"; build $br || continue
  case $t in
    mmq-rdna2-int-tile) both $t t_mmq;;
    mmid-expert-tile) both $t t_mmid;;
    fa-gqa-token-share) both $t t_gqa;;
    mla-decode-head-groups) both $t t_mla;;
    host-upload) both $t t_off;;
    sched-input-staging) both $t t_stg;;
    oom-alloc-failed) for op in SET_ROWS MUL_MAT; do echo "-- test $op"; $TB/test-backend-ops test -o $op -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | tail -2; done;;
  esac
done
build speedup-pr-20261119-vulkan
echo AMD-TOPICS-DONE
