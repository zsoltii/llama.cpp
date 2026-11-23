#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
export GGML_VK_VISIBLE_DEVICES=1
mic() { local l=$1 bin=$2 f=$3; echo "### mic $l"; B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'; }
while ! grep -q V3090-OOM3-DONE $R/v3090-oom3.log 2>/dev/null; do sleep 20; done
echo "##### 3090 exp5: which part of hd256-decode slows nb5-8 $(date)"
git -C $VKC checkout -q -f --detach speedup-pr-20261119-vulkan-fa-nvidia-hd256-decode
F=$HOME/IdeaProjects/llama.cpp-pr-vkc/ggml/src/ggml-vulkan/ggml-vulkan.cpp
G='hsk=256.*kv=16384.*type_K=f16'
variant() { # name python-edit
  git -C $VKC checkout -q -f -- ggml/src/ggml-vulkan/ggml-vulkan.cpp
  python3 - "$F" "$2" <<'PY'
import sys
p,v=sys.argv[1],sys.argv[2]; s=open(p).read()
if v=='V1':   # fa_wg_per_core back to 2
    a="(tuning_params.path == FA_SCALAR && ggml_vk_fa_nvidia_decode_256(ctx->device, HSK, HSV, Br) && Br == N) ? 4u : 2u;"; assert a in s; s=s.replace(a,"2u;")
if v=='V2':   # no coopmat->scalar override
    a="if ((n_rows == 1 || ggml_vk_fa_nvidia_decode_256(device, hsk, hsv, n_rows)) && (path == FA_COOPMAT1 || path == FA_COOPMAT2)) {"; assert a in s; s=s.replace(a,"if (n_rows == 1 && (path == FA_COOPMAT1 || path == FA_COOPMAT2)) {")
if v=='V3':   # no tuned tile
    a="    if (ggml_vk_fa_nvidia_decode_256(device, hsk, hsv, n_rows)) {\n        vk_fa_tuning_params tuned = result;"; assert a in s; s=s.replace(a,"    if (false && ggml_vk_fa_nvidia_decode_256(device, hsk, hsv, n_rows)) {\n        vk_fa_tuning_params tuned = result;")
open(p,'w').write(s)
PY
  nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp5-build.log 2>&1; echo "variant $1 build rc=$?"
  mic "variant $1" $TB/test-backend-ops-perf "$G"
}
variant "V1-wg-per-core-2" V1
variant "V2-no-path-override" V2
variant "V3-no-tuned-tile" V3
git -C $VKC checkout -q -f -- ggml/src/ggml-vulkan/ggml-vulkan.cpp
git -C $VKC checkout -q -f --detach speedup-pr-20261119-vulkan && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp5-restore.log 2>&1; echo "restore rc=$?"
echo V3090-EXP5-DONE
