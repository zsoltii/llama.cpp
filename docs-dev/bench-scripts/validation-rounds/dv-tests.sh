#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# validation of the reduced draft LM head on the B50
S=$SCRATCH
B=$HOME/llama-bench-results
L=$HOME/IdeaProjects/llama.cpp
VK=$L/build-vk/bin
echo "=== $(date +%T) default (on, no env)"
$S/dv-bench.sh default | grep MEDIAN
echo "=== $(date +%T) CPU draft sampler, n-max 3: off vs on"
for v in -1 32768; do
python3 $B/bench.py --runs 2 --scenarios story,wiki --name dv-nmax3-$v --bin $VK/llama-server --env LLAMA_MTP_DEFER_CATCHUP=1 --env LLAMA_MTP_DRAFT_VOCAB=$v -- \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 3 2>&1 | grep -E "MEDIAN|#1"
done
echo "=== $(date +%T) test-backend-ops (ops used by the draft head)"
for op in SET_ROWS GET_ROWS FILL CONCAT; do
GGML_VK_VISIBLE_DEVICES=2 $VK/test-backend-ops -b Vulkan0 -o $op 2>&1 | grep -E "tests passed|FAIL" | head -3
done
echo "=== $(date +%T) wiki QA"
LLAMA_MTP_DEFER_CATCHUP=1 $VK/llama-server -hf unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL -c 128000 -fa on --parallel 1 -t 16 -tb 16 \
  -dev Vulkan2 --port 8080 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs > $S/dv-wikiqa-srv.log 2>&1 &
SRV=$!
until curl -sf localhost:8080/health >/dev/null; do sleep 2; kill -0 $SRV 2>/dev/null || { echo "server died"; break; }; done
python3 $B/eval/wiki_qa.py --name dv-own --port 8080 2>&1 | tail -1
kill $SRV; wait $SRV 2>/dev/null
echo "=== $(date +%T) loop test (p1, 6 seeds)"
ONLY_P=1 $B/loop-test/loop-run.sh vk-full vk-qwen > /dev/null 2>&1
python3 $B/loop-test/loop-score.py $B/loop-test/loop-L-vk-full.txt | tail -1
python3 $B/loop-test/loop-score.py $B/loop-test/loop-L-vk-qwen.txt | tail -1
grep -h "draft=" $B/loop-test/loop-L-vk-qwen.txt | head -0
echo "=== $(date +%T) done"
