#!/bin/bash
# RX 6900 XT Vulkan validation after the 2026-11-12 changes, sequential
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
export VK_DEV=Vulkan1 VK_IDX=1
source $B/config.sh
echo "== wikiqa qwen3.5 (MTP)"; TASKS=wikiqa $B/eval/server_eval.sh rx-vk-r3-q35 build-vk/bin/llama-server "LLAMA_MTP_DEFER_CATCHUP=1" -- $MTP -bs 2>&1 | tail -2
echo "== wikiqa qwen3.8 (user cmd)"; BENCH_MODEL_HF=unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS TASKS=wikiqa $B/eval/server_eval.sh rx-vk-r3-q38 build-vk/bin/llama-server "" -- -ctk iq4_nl -ctv iq4_nl --fit-target 64 -ub 256 -b 256 --no-mmproj 2>&1 | tail -2
echo "== loop"; SEEDS="1 2 3 4 5 6" MAXTOK=12000 ONLY_P=1 $B/loop-test/loop-run.sh vk-full vk-qwen > /dev/null 2>&1
for c in vk-full vk-qwen; do echo "$c: $(python3 $B/loop-test/loop-score.py $BENCH_OUT/loop-test/loop-L-$c.txt | tail -1)"; done
echo "== attach"; python3 docs-dev/llama-server-perf/tests/attach-test.py --name rx-vk-r3-qwen --bin build-vk/bin/llama-server --dev Vulkan1 --sampling qwen --seeds 1,2,3,4,5,6 --env LLAMA_MTP_DEFER_CATCHUP=1 2>&1 | tail -12
echo "== done"
