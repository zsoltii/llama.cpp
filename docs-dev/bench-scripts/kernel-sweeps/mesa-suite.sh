#!/bin/bash
# mesa-suite.sh LABEL : Mesa A/B suite on the Arc Pro B50 (Vulkan1) with frozen binaries, results in ~/llama-bench-results/mesa-LABEL/
# Run it once before and once after a Mesa change; the binaries are copies in ~/llama-bench-results/frozen (not rebuilt in between).
L=${1:?label}
R=~/llama-bench-results
O=$R/mesa-$L; mkdir -p $O
H=$HOME/.cache/huggingface/hub
Q35=$H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/9716a636ee4bddc3fed678220b7a33dd2a4160ae/Qwen3.5-9B-UD-Q4_K_XL.gguf
GPT=$H/models--unsloth--gpt-oss-20b-GGUF/snapshots/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4/gpt-oss-20b-UD-Q4_K_XL.gguf
Q38=$(head -1 $R/q38path.txt)
{
  date; uname -r
  vulkaninfo --summary 2>/dev/null | grep -A12 "Arc(tm) Pro B50" | grep -E "deviceName|driverInfo|apiVersion|driverVersion"
  rpm -q mesa-vulkan-drivers 2>/dev/null
  echo "fork commit $(cat $R/frozen/fork-commit.txt), upstream commit $(cat $R/frozen/upstream-commit.txt)"
  cat /etc/fedora-release
} > $O/info.txt 2>&1
# 1. kernel level, fork build: single-token decode FA at 100k and the GLM MLA case, prefill FA, a mat-vec
P=/tmp/mesa-fa-us.py
cat > $P <<'PY'
import re,sys
for l in sys.stdin:
    if "FLASH_ATTN_EXT(" not in l and "MUL_MAT(" not in l: continue
    us=re.search(r"([\d.]+) us/run",l)
    key=re.sub(r"(max_bias|logit_softcap|prec|permute|kv_view|n_kv_max|mask|sinks)=[^,)]*,?","",l.split("(",1)[1].rsplit(")",1)[0])
    print(key.strip(), us.group(1) if us else "?")
PY
for f in "kv=99840,nb=1" "hsk=576,hsv=512,nh=1,nr23=\[20,1\],kv=32768,nb=1" "kv=20736,nb=1" "hsk=256,hsv=256,nh=4,nr23=\[4,1\],kv=8704,nb=512"; do
  LD_LIBRARY_PATH=$R/frozen/fork-bin $R/frozen/fork-bin/test-backend-ops perf -b Vulkan1 -o FLASH_ATTN_EXT -p "$f" 2>&1 | python3 $P
done > $O/fa-kernels.txt
LD_LIBRARY_PATH=$R/frozen/fork-bin $R/frozen/fork-bin/test-backend-ops perf -b Vulkan1 -o MUL_MAT -p "type_a=q4_K,type_b=f32,m=4096,n=1,k=4096" 2>&1 | python3 $P >> $O/fa-kernels.txt
LD_LIBRARY_PATH=$R/frozen/fork-bin $R/frozen/fork-bin/test-backend-ops perf -b Vulkan1 -o MUL_MAT -p "type_a=q4_K,type_b=f32,m=4096,n=512,k=4096" 2>&1 | python3 $P >> $O/fa-kernels.txt
# 2. models, fork and upstream: pp512 / pp4096 / tg128 at depth 0 and 8192
for b in fork upstream; do
  for spec in "$Q35:q8_0" "$GPT:q8_0" "$Q38:iq4_nl"; do
    m=${spec%%:*}; kv=${spec##*:}
    echo "== $b $(basename $m) kv=$kv" >> $O/models.txt
    LD_LIBRARY_PATH=$R/frozen/$b-bin $R/frozen/$b-bin/llama-bench -m $m -p 512,4096 -n 128 -d 0,8192 -ub 512 -ctk $kv -ctv $kv -fa 1 -ngl 99 -dev Vulkan1 -r 3 2>&1 | grep -E '^\| [a-zA-Z]' | grep -v "^| model" | sed -E 's/ +/ /g' | awk -F'|' '{print $(NF-3), $(NF-2), $(NF-1)}' >> $O/models.txt
  done
done
echo finished >> $O/models.txt
