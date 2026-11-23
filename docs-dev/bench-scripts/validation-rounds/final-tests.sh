#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# final validation on the B50 after the KV-type changes
S=$SCRATCH
B=$HOME/llama-bench-results
L=$HOME/IdeaProjects/llama.cpp
VK=$L/build-vk/bin
echo "=== $(date +%T) test-backend-ops (B50, full)"
GGML_VK_VISIBLE_DEVICES=2 $VK/test-backend-ops -b Vulkan0 > $S/final-test-vk.log 2>&1; grep -E "tests passed|backends passed|FAIL" $S/final-test-vk.log | head -5
echo "=== $(date +%T) wiki QA"
LLAMA_MTP_DEFER_CATCHUP=1 $VK/llama-server -hf unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL -c 128000 -fa on --parallel 1 -t 16 -tb 16 \
  -dev Vulkan2 --port 8080 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs > $S/final-wikiqa-srv.log 2>&1 &
SRV=$!
until curl -sf localhost:8080/health >/dev/null; do sleep 2; kill -0 $SRV 2>/dev/null || { echo "server died"; break; }; done
python3 $B/eval/wiki_qa.py --name final-own --port 8080 2>&1 | tail -1
kill $SRV; wait $SRV 2>/dev/null
echo "=== $(date +%T) loop-free speed (q8_0, MTP and no MTP)"
T=b50f- $BS/../llama-server-perf/bench/suites/q-bench.sh ownv ownv-nomtp
echo "=== $(date +%T) loop test (p1, 6 seeds)"
ONLY_P=1 $B/loop-test/loop-run.sh vk-full vk-qwen > /dev/null 2>&1
python3 $B/loop-test/loop-score.py $B/loop-test/loop-L-vk-full.txt | tail -1
python3 $B/loop-test/loop-score.py $B/loop-test/loop-L-vk-qwen.txt | tail -1
echo "=== $(date +%T) done"
