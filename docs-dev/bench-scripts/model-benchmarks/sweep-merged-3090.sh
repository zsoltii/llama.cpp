#!/bin/bash
# sweep-merged-3090.sh: every model of docs-dev/llama-server-perf/best-commands.md (RTX 3090 section) on the merged speedup build, CUDA
# (build-cuda-dev) and Vulkan (build-vk-merge): f16 KV, -ub 2048 -> pp2048, tg128, tg128@16k (llama-bench, FA on, ngl 99, -r 2).
# Output lines have the format of bestsweep.sh ("<name> <backend> kv=f16 ub=2048 pp=.. tg=.. tg@16k=..") so that the table of
# best-commands.md can be compared with them; sweep-compare.py prints the change against an older sweep file.
# usage: sweep-merged-3090.sh OUT [cuda|vk ...]
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
OUT=${1:-$HOME/llama-bench-results/sweep-merged-3090.txt}; shift
BKS=${@:-cuda vk}
f() { for x in $H/models--$1/snapshots/*/$2; do [ -f "$x" ] && { echo $x; return; }; done; }  # skip dangling snapshot links
MODELS="
$(f unsloth--Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf)
$(f ornith-ai--Ornith-1.5-9B-GGUF Ornith-1.5-9B-Q4_K_M.gguf)
$(f unsloth--Phi-4-reasoning-plus-GGUF Phi-4-reasoning-plus-UD-Q4_K_XL.gguf)
$(f unsloth--gemma-4-12b-it-GGUF gemma-4-12b-it-UD-Q4_K_XL.gguf)
$(f unsloth--gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-IQ4_NL.gguf)
$(f unsloth--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS.gguf)
$(f unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf)
$(f unsloth--flint-GGUF flint-UD-Q3_K_XL.gguf)
$(f unsloth--flint-GGUF flint-UD-IQ3_XXS.gguf)
$(f unsloth--gpt-oss-20b-GGUF gpt-oss-20b-UD-Q4_K_XL.gguf)
$(f unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf)
$(f unsloth--Qwen3-14B-GGUF Qwen3-14B-Q4_K_M.gguf)
$(f unsloth--Qwen3.8-27B-GGUF Qwen3.8-27B-UD-IQ4_XS.gguf)
$(f bartowski--Laguna-XS-2.1-GGUF Laguna-XS-2.1-IQ4_NL.gguf)
$(f unsloth--LFM2.5-24B-A2B-GGUF LFM2.5-24B-A2B-UD-Q4_K_XL.gguf)
$(f unsloth--Muse-Glimmer-30B-GGUF Muse-Glimmer-30B-UD-Q4_K_XL.gguf)
$(f unsloth--Devstral-Small-2-24B-Instruct-2512-GGUF Devstral-Small-2-24B-Instruct-2512-UD-Q4_K_XL.gguf)
$(f unsloth--Magistral-Small-2509-GGUF Magistral-Small-2509-UD-Q4_K_XL.gguf)
"
for m in $MODELS; do
  [ -f "$m" ] || continue
  n=$(basename $m .gguf)
  for bk in $BKS; do
    if [ $bk = cuda ]; then E="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"; D="-dev CUDA0"; B=$REPO/build-cuda-dev/bin
    else E="GGML_VK_VISIBLE_DEVICES=1"; D="-dev Vulkan0"; B=$REPO/build-vk-merge/bin; fi
    r=$(env $E $B/llama-bench -m $m $D -p 2048 -n 128 -d 0,16384 -ub 2048 -b 2048 -ctk f16 -ctv f16 -fa 1 -ngl 99 -r 2 -o csv 2>/dev/null | ~/anaconda3/bin/python3 -c "
import csv,sys
out={}
for r in csv.DictReader(sys.stdin):
    d=int(r.get('n_depth',0) or 0); p=int(r['n_prompt'])
    out[('pp' if p else 'tg')+('' if d==0 else '@16k')]=float(r['avg_ts'])
print(' '.join(f'{k}={v:.1f}' for k,v in out.items()))
")
    echo "$n $bk kv=f16 ub=2048 $r" | tee -a $OUT
  done
done
echo done >> $OUT
