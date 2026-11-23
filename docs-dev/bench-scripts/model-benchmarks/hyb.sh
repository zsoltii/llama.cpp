#!/bin/bash
# hybrid Qwen3.8-27B sweep: fit for 128k ctx, pp2048 / tg32
cd $HOME/IdeaProjects/llama.cpp
R=$1
Q38=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/*/Qwen3.8-27B-UD-IQ4_XS.gguf)
run() {  # name bin dev env fitt ub
    local name=$1 bin=$2 dev=$3 env=$4 fitt=$5 ub=$6
    env $env timeout 900 $bin/llama-bench -m $Q38 -dev $dev -fa 1 -ctk q8_0 -ctv q8_0 -fitt $fitt -fitc 131072 -b 2048 -ub $ub \
        -p 2048 -n 32 -r 1 -t 8 -v -o jsonl > $R/$name.jsonl 2> $R/$name.log
    local rc=$?
    echo "$name rc=$rc $(python3 -c "
import json,sys
for l in open(sys.argv[1]):
    try: r=json.loads(l)
    except ValueError: continue
    print(('pp' if r['n_prompt'] else 'tg'), round(r['avg_ts'],2), end=' ')
" $R/$name.jsonl) $(grep -m1 'FFN of\|layers in system' $R/$name.log | sed 's/.*-> //')"
}
for fitt in 512 256; do for ub in 256 512 1024; do run vk-f$fitt-u$ub build-vk/bin Vulkan2 X=1 $fitt $ub; done; done
run vkamd-f256-u512 build-vk/bin Vulkan0 GGML_VK_VISIBLE_DEVICES=2 256 512
for ub in 256 512 1024; do run rocm-f256-u$ub build-rocm/bin ROCm0 X=1 256 $ub; done
echo done
