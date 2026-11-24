#!/bin/bash
# Validation of the merged `speedup` branch on the RX 6900 XT: ROCm (build-hip-merge) and Vulkan (build-vk-merge), sequential.
# Per backend: full test-backend-ops, wiki QA (hallucination/accuracy, Qwen3.5-9B MTP), story loop test (prompt 2, 6 seeds, default and
# Qwen sampling), attachment test (2011 Fundamental Law, user's command, 6 seeds). Compare loops with the baseline in the
# loop-test-after-speedup memory (default sampling loops 4/6 on upstream too; Qwen sampling must be 0/6).
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
R=$HOME/llama-bench-results
MTP="-ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs"
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
for be in rocm vk; do
  if [ $be = vk ]; then D=build-vk-merge/bin; DEV=Vulkan0; TB=Vulkan0; CTX=128000; else D=build-hip-merge/bin; DEV=ROCm0; TB=ROCm0; CTX=100000; fi
  BIN=$D/llama-server
  echo "=== $(date +%T) full test-backend-ops $be"
  $D/test-backend-ops test -b $TB 2>&1 | grep -E "FAIL|tests passed|Backend $TB" | tail -5
  echo "=== $(date +%T) wiki QA $be"
  LLAMA_MTP_DEFER_CATCHUP=1 $BIN -hf unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL -c $CTX -fa on --parallel 1 -t 16 -tb 16 \
    -dev $DEV --port 8080 -ctk q8_0 -ctv q8_0 $MTP > $R/eval/wikiqa-merged-$be-srv.log 2>&1 &
  SRV=$!
  until curl -sf localhost:8080/health >/dev/null; do sleep 2; kill -0 $SRV 2>/dev/null || { echo "server died"; break; }; done
  python3 $B/eval/wiki_qa.py --name merged-$be --port 8080 2>&1 | tail -1
  kill $SRV; wait $SRV 2>/dev/null
  echo "=== $(date +%T) story loop test $be (p2, 6 seeds, default + Qwen sampling)"
  for smp in full qwen; do
    X=""; [ $smp = qwen ] && X="--temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5"
    ONLY_P=1 MAXTOK=12000 python3 $B/loop-test/loop-test.py L-merged-$be-$smp $BIN "LLAMA_MTP_DEFER_CATCHUP=1" "-dev $DEV -c $CTX $MTP $X" 1 2 3 4 5 6 > /dev/null 2>&1
    python3 $B/loop-test/loop-score.py $R/loop-test/loop-L-merged-$be-$smp.txt | tail -1 | sed "s/^/$smp: /"
  done
  echo "=== $(date +%T) attachment test $be (user's command, 6 seeds)"
  python3 docs-dev/llama-server-perf/tests/attach-test.py --name merged-$be-user --bin $BIN --dev $DEV --sampling qwen \
    --seeds 7,8,9,10,11,12 --max-tokens 32000 --env LLAMA_MTP_DEFER_CATCHUP=1 | grep -E "^ok|^BAD|not ok"
done
echo "=== $(date +%T) VAL-DONE"
