#!/bin/bash
# val-amd-vk.sh: validation of the Vulkan backend on the RX 6900 XT (Vulkan1; the T1200 is Vulkan0): full test-backend-ops, wiki QA
# (Qwen3.5-9B MTP), attachment test (the user's command, 6 seeds). The story loop test is val-merged-amd.sh's job (not repeated for
# changes that only move split counts, tile steps and the mat-vec choice). Build: $BUILD (default build-vk-merge).
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
R=$HOME/llama-bench-results
D=${BUILD:-build-vk-merge}/bin; DEV=Vulkan1; CTX=128000
MTP="-ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs"
BIN=$D/llama-server
echo "=== $(date +%T) full test-backend-ops"
$D/test-backend-ops test -b $DEV 2>&1 | grep -E "FAIL|tests passed|Backend $DEV" | tail -5
echo "=== $(date +%T) wiki QA"
LLAMA_MTP_DEFER_CATCHUP=1 $BIN -hf unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL -c $CTX -fa on --parallel 1 -t 16 -tb 16 \
  -dev $DEV --port 8080 -ctk q8_0 -ctv q8_0 $MTP > $R/eval/wikiqa-amd-vk-srv.log 2>&1 &
SRV=$!
until curl -sf localhost:8080/health >/dev/null; do sleep 2; kill -0 $SRV 2>/dev/null || { echo "server died"; break; }; done
python3 $B/eval/wiki_qa.py --name amd-vk --port 8080 2>&1 | tail -1
kill $SRV; wait $SRV 2>/dev/null
echo "=== $(date +%T) attachment test (user's command, 6 seeds)"
python3 docs-dev/llama-server-perf/tests/attach-test.py --name amd-vk-user --bin $BIN --dev $DEV --sampling qwen \
  --seeds 7,8,9,10,11,12 --max-tokens 32000 --env LLAMA_MTP_DEFER_CATCHUP=1 | grep -E "^ok|^BAD|not ok"
echo "=== $(date +%T) VAL-DONE"
