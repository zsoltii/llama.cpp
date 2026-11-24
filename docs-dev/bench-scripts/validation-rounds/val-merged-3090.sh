#!/bin/bash
# Validation of the merged `speedup` branch on the RTX 3090: CUDA (build-cuda-dev, sm_86) then Vulkan (build-vk-merge), sequential.
# Per backend: full test-backend-ops, wiki QA (hallucination/accuracy, Qwen3.5-9B MTP), story loop test (prompt 2, 6 seeds, default and
# Qwen sampling), attachment test (2011 Fundamental Law, user's command, 6 seeds). Same steps as val-merged-amd.sh.
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
R=$HOME/llama-bench-results
MTP="-ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs"
export GGML_VK_VISIBLE_DEVICES=${VKI:-1} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
for be in cuda vk; do
  if [ $be = vk ]; then D=build-vk-merge/bin; DEV=Vulkan0; TB=Vulkan0; else D=build-cuda-dev/bin; DEV=CUDA0; TB=CUDA0; fi
  CTX=128000
  BIN=$D/llama-server
  echo "=== $(date +%T) full test-backend-ops $be"
  $D/test-backend-ops test -b $TB 2>&1 | grep -E "FAIL|tests passed|Backend $TB" | tail -5
  echo "=== $(date +%T) wiki QA $be"
  LLAMA_MTP_DEFER_CATCHUP=1 $BIN -hf unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL -c $CTX -fa on --parallel 1 -t 16 -tb 16 \
    -dev $DEV --port 8080 -ctk q8_0 -ctv q8_0 $MTP > $R/eval/wikiqa-merged3090-$be-srv.log 2>&1 &
  SRV=$!
  until curl -sf localhost:8080/health >/dev/null; do sleep 2; kill -0 $SRV 2>/dev/null || { echo "server died"; break; }; done
  python3 $B/eval/wiki_qa.py --name merged3090-$be --port 8080 2>&1 | tail -1
  kill $SRV; wait $SRV 2>/dev/null
  echo "=== $(date +%T) story loop test $be (p2, 6 seeds, default + Qwen sampling)"
  for smp in full qwen; do
    X=""; [ $smp = qwen ] && X="--temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5"
    ONLY_P=1 MAXTOK=12000 python3 $B/loop-test/loop-test.py L-merged3090-$be-$smp $BIN "LLAMA_MTP_DEFER_CATCHUP=1" "-dev $DEV -c $CTX $MTP $X" 1 2 3 4 5 6 > /dev/null 2>&1
    python3 $B/loop-test/loop-score.py $R/loop-test/loop-L-merged3090-$be-$smp.txt | tail -1 | sed "s/^/$smp: /"
  done
  echo "=== $(date +%T) attachment test $be (user's command, 6 seeds)"
  python3 docs-dev/llama-server-perf/tests/attach-test.py --name merged3090-$be-user --bin $BIN --dev $DEV --sampling qwen \
    --seeds 7,8,9,10,11,12 --max-tokens 32000 --env LLAMA_MTP_DEFER_CATCHUP=1 | grep -E "^ok|^BAD|not ok"
done
echo "=== $(date +%T) VAL-DONE"
