#!/bin/bash
# sweep split-k settings for decode FA on the B50 (q8_0, q4_1; nb=1,2), base path and scalar path
cd $HOME/IdeaProjects/llama.cpp
run() { # label, then env assignments via env
  for t in q8_0 q4_1 q4_0 iq4_nl; do
    env "$@" GGML_VK_VISIBLE_DEVICES=2 ./build-vk/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 -p "kv=20736,nb=[12],.*type_K=$t," 2>&1 | grep -E "kv=20736,nb=(1|2)," | \
      sed -E 's/.*kv=([0-9]+),nb=([0-9]+),.*type_K=([a-z0-9_]+),.*runs - +([0-9.]+) us\/run.*/\1 \2 \3 \4/' | awk -v L="$LABEL" '{ printf "%s kv=%s nb=%s %s %s\n", L, $1, $2, $3, $4 }'
  done
}
for wg in 4 8 16 32 64; do for mk in 128 512; do
  LABEL=cm-w$wg-k$mk run GGML_VK_FA_WG_PER_CORE=$wg GGML_VK_FA_MIN_KV_SPLIT=$mk
  LABEL=sc-w$wg-k$mk run GGML_VK_FA_WG_PER_CORE=$wg GGML_VK_FA_MIN_KV_SPLIT=$mk GGML_VK_TMP_FA_SCALAR_N=12 GGML_VK_FA_GQA_TOKENS=1
done; done
