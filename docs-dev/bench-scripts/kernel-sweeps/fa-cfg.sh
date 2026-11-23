#!/bin/bash
# per-type decode/verify FA on the B50 for candidate configs (kv=20736, nb=1,2,3)
cd $HOME/IdeaProjects/llama.cpp
run() {
  for t in q8_0 q4_0 q4_1 q5_0 q5_1 iq4_nl f16; do
    env "$@" GGML_VK_VISIBLE_DEVICES=2 ./build-vk/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 -p "kv=20736,nb=[123],.*type_K=$t," 2>&1 | grep -E "kv=20736,nb=(1|2|3)," | \
      sed -E 's/.*kv=([0-9]+),nb=([0-9]+),.*type_K=([a-z0-9_]+),.*runs - +([0-9.]+) us\/run.*/\1 \2 \3 \4/' | awk -v L="$LABEL" '{ printf "%s kv=%s nb=%s %s %s\n", L, $1, $2, $3, $4 }'
  done
}
LABEL=base run X=1
LABEL=cmA run GGML_VK_FA_WG_PER_CORE=32 GGML_VK_FA_MIN_KV_SPLIT=128
LABEL=cmB run GGML_VK_FA_WG_PER_CORE=64 GGML_VK_FA_MIN_KV_SPLIT=128
LABEL=scN run GGML_VK_FA_WG_PER_CORE=16 GGML_VK_FA_MIN_KV_SPLIT=128 GGML_VK_TMP_FA_SCALAR_N=12 GGML_VK_FA_GQA_TOKENS=1
LABEL=scM run GGML_VK_FA_WG_PER_CORE=16 GGML_VK_FA_MIN_KV_SPLIT=128 GGML_VK_TMP_FA_SCALAR_N=12
LABEL=scM32 run GGML_VK_FA_WG_PER_CORE=32 GGML_VK_FA_MIN_KV_SPLIT=128 GGML_VK_TMP_FA_SCALAR_N=12
