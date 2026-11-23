#!/bin/bash
# validation of b9fe1f552 + a2ea786f9 on the 6900 XT: Vulkan and ROCm
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
source $B/config.sh
echo "=== $(date +%T) test-backend-ops ROCm0 (full)"
build-rocm/bin/test-backend-ops -b ROCm0 > $BENCH_OUT/tbo-rocm-a2ea786f9.log 2>&1; grep -E "tests passed|backends passed" $BENCH_OUT/tbo-rocm-a2ea786f9.log | tail -2
echo "=== $(date +%T) Vulkan: validate.sh (test-backend-ops, wiki QA, speed, story loop)"
SKIP_ATTACH=1 $B/suites/validate.sh a2ea786f9
echo "=== $(date +%T) Vulkan attachment test (user's command, 6 seeds)"
python3 $B/../tests/attach-test.py --name a2ea786f9-vk-user --bin $VK_BIN/llama-server --dev $VK_DEV --sampling qwen \
  --seeds 7,8,9,10,11,12 --max-tokens 32000 --env LLAMA_MTP_DEFER_CATCHUP=1 | tail -7
for d in vk-full vk-qwen; do cp $BENCH_OUT/loop-test/loop-L-$d.txt $BENCH_OUT/loop-test/loop-L-$d-a2ea-vk.txt 2>/dev/null; done
echo "=== $(date +%T) ROCm wiki QA"
LLAMA_MTP_DEFER_CATCHUP=1 build-rocm/bin/llama-server -hf $MODEL_HF -c 128000 -fa on --parallel 1 -t 16 -tb 16 \
  -dev ROCm0 --port 8080 -ctk q8_0 -ctv q8_0 $MTP -bs > $BENCH_OUT/wikiqa-rocm-srv.log 2>&1 &
SRV=$!
until curl -sf localhost:8080/health >/dev/null; do sleep 2; kill -0 $SRV 2>/dev/null || { echo "server died"; break; }; done
python3 $BENCH/eval/wiki_qa.py --name a2ea786f9-rocm --port 8080 2>&1 | tail -1
kill $SRV; wait $SRV 2>/dev/null
echo "=== $(date +%T) ROCm story loop test (p1, 6 seeds)"
VK_BIN=$REPO/build-rocm/bin VK_DEV=ROCm0 ONLY_P=1 $B/loop-test/loop-run.sh vk-full vk-qwen > /dev/null 2>&1
python3 $B/loop-test/loop-score.py $BENCH_OUT/loop-test/loop-L-vk-full.txt | tail -1
python3 $B/loop-test/loop-score.py $BENCH_OUT/loop-test/loop-L-vk-qwen.txt | tail -1
echo "=== $(date +%T) ROCm attachment test (6 seeds)"
python3 $B/../tests/attach-test.py --name a2ea786f9-rocm-user --bin $REPO/build-rocm/bin/llama-server --dev ROCm0 --sampling qwen \
  --seeds 7,8,9,10,11,12 --max-tokens 32000 --env LLAMA_MTP_DEFER_CATCHUP=1 | tail -7
echo "=== $(date +%T) done"
