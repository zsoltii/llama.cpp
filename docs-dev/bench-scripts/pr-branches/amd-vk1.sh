#!/bin/bash
# AMD 6900 XT round, phase 1: combined -vulkan (vkc build) tests + model A/B vs base. No kills, no timeouts.
cd $HOME/IdeaProjects
export GGML_VK_VISIBLE_DEVICES=1
BASE=$HOME/IdeaProjects/llama.cpp-pr-vk-base/build-vk/bin
BR=$HOME/IdeaProjects/llama.cpp-pr-vkc/build-vk/bin
H=~/.cache/huggingface/hub
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
MG=$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf | head -1)
MGLM=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
cd $HOME/IdeaProjects/llama.cpp-pr-vkc; echo "##### vkc HEAD $(git rev-parse --short HEAD) $(date)"
echo "== tests (branch)"
for op in FLASH_ATTN_EXT MUL_MAT MUL_MAT_ID SET_ROWS; do
  $BR/test-backend-ops test -o $op 2>&1 | grep -E "tests passed|FAIL" | tail -3
done
GGML_VK_FA_KV_CHUNK=256 $BR/test-backend-ops test -o FLASH_ATTN_EXT 2>&1 | grep -E "tests passed|FAIL" | tail -2
bench() { # label bin model args...
  l=$1; b=$2; m=$3; shift 3
  echo "### $l"; $b/llama-bench -m $m -ngl 99 -r 3 -o md "$@" 2>&1 | grep -E "^\|" | tail -n +3
}
for rep in $(seq 1 ${REPS:-2}); do
 for kv in f16 iq4_nl; do
  for mm in "9B:$M9" "14B:$M14" "27B:$M27"; do
    n=${mm%%:*}; m=${mm#*:}
    for who in base branch; do
      [ $who = base ] && b=$BASE || b=$BR
      bench "$n $kv d16384 $who rep$rep" $b $m -fa 1 -ctk $kv -ctv $kv -p 512,8 -n 64 -d 16384
    done
  done
 done
 for mm in "gemma26:$MG" "GLM:$MGLM"; do
    n=${mm%%:*}; m=${mm#*:}
    for who in base branch; do
      [ $who = base ] && b=$BASE || b=$BR
      bench "$n f16 d0/d8192 $who rep$rep" $b $m -fa 1 -p 512,2048 -n 64 -d 0,8192
    done
 done
done
echo "##### done $(date)"
