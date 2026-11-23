#!/bin/bash
# The three topic lists that were run through vk-topics.sh (on the RTX 3090, 2026-11-20). Never overlap GPU jobs:
# each round starts only after the previous one printed VK-TOPICS-DONE. Run:  vk-topic-rounds.sh [1|2|3]
# Spec format: topic:OPS:PERFOP:PERFFILTER[:ENV]
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
R=${R:-$HOME/llama-bench-results}
round1() { bash $HERE/vk-topics.sh \
  "pool1d-reduce:POOL_1D:POOL_1D:" \
  "add-mul-vec4:ADD MUL:ADD MUL:" \
  "mmid-expert-tile:MUL_MAT_ID:MUL_MAT_ID:" \
  "oom-alloc-failed:SET_ROWS::" \
  "host-upload:MUL_MAT::" \
  "fa-nvidia-hd256-decode:FLASH_ATTN_EXT:FLASH_ATTN_EXT:hsk=256" > $R/vk-topics-round1.log 2>&1; }
round2() { NO_BASE_BUILD=1 bash $HERE/vk-topics.sh \
  "fa-coopmat2-hd512-tiles:FLASH_ATTN_EXT:FLASH_ATTN_EXT:hsk=(512|576)" \
  "fa-f16-scratch-large-heads:FLASH_ATTN_EXT:FLASH_ATTN_EXT:hsk=576" \
  "fa-dequant-transpose-types:FLASH_ATTN_EXT:FLASH_ATTN_EXT:type_K=(q4_0|iq4_nl)" \
  "fa-gqa-token-share:FLASH_ATTN_EXT::" \
  "fa-cm1-token-share:FLASH_ATTN_EXT::" \
  "mmvq-int-2rows-nvidia:MUL_MAT:MUL_MAT:type_a=(q4_0|q8_0|iq4_xs),type_b=f32,m=" \
  "iq4xs-matvec-byte-lookup:MUL_MAT:MUL_MAT:type_a=iq4_xs,type_b=f32,m=" > $R/vk-topics-round2.log 2>&1; }
round3() { NO_BASE_BUILD=1 bash $HERE/vk-topics.sh \
  "fa-scratch-kv-chunks:FLASH_ATTN_EXT:::GGML_VK_FA_KV_CHUNK=256" \
  "fa-mask-barrier:FLASH_ATTN_EXT:FLASH_ATTN_EXT:hsk=(128|256)" \
  "fa-rdna2-tiles:FLASH_ATTN_EXT::" \
  "mmq-rdna2-int-tile:MUL_MAT::" \
  "pascal-matmul-tile:MUL_MAT::" \
  "pascal-int-dot-mmid:MUL_MAT MUL_MAT_ID::" \
  "fa-pascal-split:FLASH_ATTN_EXT::" \
  "intel-xe2-fa-decode:FLASH_ATTN_EXT::" \
  "intel-iq2-iq3-matvec:MUL_MAT::" \
  "intel-anv-vram-budget:ADD::" \
  "mla-decode-head-groups:FLASH_ATTN_EXT:FLASH_ATTN_EXT:hsk=576:GGML_VK_FA_MLA_SPLIT=1" \
  "small-bar-vidmem:ADD MUL_MAT::" > $R/vk-topics-round3.log 2>&1; }
case ${1:-all} in 1) round1;; 2) round2;; 3) round3;; all) round1; round2; round3;; esac
