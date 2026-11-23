#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# post-merge checks on the B50: speed, KLD, wiki QA (hallucination), loop test
S=$SCRATCH
B=$HOME/llama-bench-results
VK=$HOME/IdeaProjects/llama.cpp/build-vk/bin
echo "=== $(date +%T) speed"
T=b50m- $BS/../llama-server-perf/bench/suites/q-bench.sh ownv ownv-nomtp
echo "=== $(date +%T) KLD"
$B/eval/kld.sh run merge-own-q8_0 $VK/llama-perplexity q8_0
echo "=== $(date +%T) wiki QA"
LLAMA_MTP_DEFER_CATCHUP=1 $VK/llama-server -hf unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL -c 128000 -fa on --parallel 1 -t 16 -tb 16 \
  -dev Vulkan2 --port 8080 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs \
  > $S/merge-wikiqa-srv.log 2>&1 &
SRV=$!
until curl -sf localhost:8080/health >/dev/null; do sleep 2; kill -0 $SRV 2>/dev/null || { echo "server died"; break; }; done
python3 $B/eval/wiki_qa.py --name merge-own --port 8080 2>&1 | tail -4
kill $SRV; wait $SRV 2>/dev/null
echo "=== $(date +%T) loop test (p1, 6 seeds, default + Qwen sampling)"
ONLY_P=1 $B/loop-test/loop-run.sh vk-full vk-qwen 2>&1 | grep -E "LOOP=|died|Error"
python3 $B/loop-test/loop-score.py $B/loop-test/loop-L-vk-full.txt $B/loop-test/loop-L-vk-qwen.txt
echo "=== $(date +%T) done"
