#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; TB=$B/llama.cpp-pr-vkc/build-vk/bin; VKC=$B/llama.cpp-pr-vkc
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
export GGML_VK_VISIBLE_DEVICES=1
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
mic() { local l=$1 bin=$2 f=$3; echo "### mic $l"; B50_PERF_ONLY=1 $bin perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$f" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^ +FLASH' | sed -E 's/  */ /g;s/FLASH_ATTN_EXT\(//;s/,sinks=.*type_K=/ K=/;s/,type_V=.*\): / : /'; }
echo "##### 3090 exp7: hd256 split_k fix $(date)"
git -C $VKC checkout -q -f --detach speedup-pr-20261119-vulkan-fa-nvidia-hd256-decode
F=$VKC/ggml/src/ggml-vulkan/ggml-vulkan.cpp
python3 - $F <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
a="    const uint32_t fa_wg_per_core = (tuning_params.path == FA_SCALAR && ggml_vk_fa_nvidia_decode_256(ctx->device, HSK, HSV, Br) && Br == N) ? 4u : 2u;\n"
assert a in s
s=s.replace(a,"    const bool fa_nv256 = tuning_params.path == FA_SCALAR && ggml_vk_fa_nvidia_decode_256(ctx->device, HSK, HSV, Br) && Br == N;\n    const uint32_t fa_wg_per_core = fa_nv256 ? 4u : 2u;\n")
b="    } else if (gqa_ratio > 1 && workgroups_x <= Br) {"
assert b in s
s=s.replace(b,"    } else if (gqa_ratio > 1 && (workgroups_x <= Br || fa_nv256)) {")
open(p,'w').write(s)
PY
nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp7-build.log 2>&1; echo "fix build rc=$?"
mic "hd256-fixed" $TB/test-backend-ops-perf 'hsk=256.*kv=16384.*type_K=(f16|q8_0|iq4_nl)'
echo "== correctness hd256"; $TB/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "tests passed|FAIL|ERROR" | head -5
for kv in f16 q8_0; do echo "### hd256-fixed 9B $kv :: -p 2,4,8 -n 128 -d 16384 -r 2"; $TB/llama-bench -m $M9 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,4,8 -n 128 -d 16384 -r 2 2>&1 | tbl; done
git -C $VKC diff > $R/v3090-hd256-fix.diff
git -C $VKC checkout -q -f -- ggml/src/ggml-vulkan/ggml-vulkan.cpp
git -C $VKC checkout -q -f --detach speedup-pr-20261119-vulkan && nice -n 19 cmake --build $VKC/build-vk -j16 > $R/v3090-exp7-restore.log 2>&1; echo "restore rc=$?"
echo V3090-EXP7-DONE
