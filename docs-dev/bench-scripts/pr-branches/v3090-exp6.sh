#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results
TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
export GGML_VK_VISIBLE_DEVICES=1
mic() { local l=$1 bin=$2 f=$3; echo "### mic $l"; B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'; }
while ! grep -q V3090-EXP5-DONE $R/v3090-exp5.log 2>/dev/null; do sleep 15; done
echo "##### 3090 exp6: row limit via python patch $(date)"
git -C $VKC checkout -q -f --detach speedup-pr-20261119-vulkan-fa-nvidia-hd256-decode
F=$VKC/ggml/src/ggml-vulkan/ggml-vulkan.cpp
G='hsk=256.*kv=16384.*type_K=f16'
for lim in 4 8; do
  git -C $VKC checkout -q -f -- ggml/src/ggml-vulkan/ggml-vulkan.cpp
  python3 - $F $lim <<'PY'
import sys
p,l=sys.argv[1],sys.argv[2]; s=open(p).read()
a="hsk == 256 && hsv == 256 && n_rows >= 2 && n_rows <= 8;"; assert a in s
s=s.replace(a,"hsk == 256 && hsv == 256 && n_rows >= 2 && n_rows <= %s;"%l)
open(p,'w').write(s)
PY
  grep -n "n_rows >= 2" $F | cut -c1-160
  nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp6-build.log 2>&1; echo "limit $lim build rc=$?"
  mic "limit<=$lim" $TB/test-backend-ops-perf "$G"
done
git -C $VKC checkout -q -f -- ggml/src/ggml-vulkan/ggml-vulkan.cpp
git -C $VKC checkout -q -f --detach speedup-pr-20261119-vulkan && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp6-restore.log 2>&1; echo "restore rc=$?"
echo V3090-EXP6-DONE
