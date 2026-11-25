#!/bin/bash
# after the big-model run: the Qwen3.8-27B sweep rows (dangling snapshot link skipped them before), then the Vulkan regression check
cd /home/zsoltii/IdeaProjects/llama.cpp
# (bigmodels finished; its last line failed to parse because the script was edited while it ran)
echo "=== $(date +%T) 27B sweep rows"
H=$HOME/.cache/huggingface/hub
M=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
for bk in cuda vk; do
  if [ $bk = cuda ]; then E="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"; D="-dev CUDA0"; B=build-cuda-dev/bin; else E="GGML_VK_VISIBLE_DEVICES=1"; D="-dev Vulkan0"; B=build-vk-merge/bin; fi
  r=$(env $E $B/llama-bench -m $M $D -p 2048 -n 128 -d 0,16384 -ub 2048 -b 2048 -ctk f16 -ctv f16 -fa 1 -ngl 99 -r 2 -o csv 2>/dev/null | ~/anaconda3/bin/python3 -c "
import csv,sys
out={}
for r in csv.DictReader(sys.stdin):
    d=int(r.get('n_depth',0) or 0); p=int(r['n_prompt'])
    out[('pp' if p else 'tg')+('' if d==0 else '@16k')]=float(r['avg_ts'])
print(' '.join(f'{k}={v:.1f}' for k,v in out.items()))
")
  echo "Qwen3.8-27B-UD-IQ4_XS $bk kv=f16 ub=2048 $r" | tee -a ~/llama-bench-results/sweep-merged-3090.txt
done
echo "=== $(date +%T) Vulkan regression check"
docs-dev/bench-scripts/pr-branches/vk-regress-3090.sh
