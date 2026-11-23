#!/bin/bash
# validation of the RDNA2 Vulkan FA prefill tuning and the HIP GQA vec decode on the RX 6900 XT
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
export VK_DEV=Vulkan2 VK_IDX=2
MTP="-ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs"
echo "=== $(date +%T) KLD q8_0 (vs the B50 f16 reference)"
DEV=Vulkan2 $B/eval/kld.sh run 6900-vk-q8_0 build-vk/bin/llama-perplexity q8_0
DEV=ROCm0 $B/eval/kld.sh run 6900-rocm-q8_0 build-rocm/bin/llama-perplexity q8_0
for be in vk rocm; do
  if [ $be = vk ]; then BIN=build-vk/bin/llama-server; DEV=Vulkan2; else BIN=build-rocm/bin/llama-server; DEV=ROCm0; fi
  echo "=== $(date +%T) wiki QA $be"
  LLAMA_MTP_DEFER_CATCHUP=1 $BIN -hf unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL -c 128000 -fa on --parallel 1 -t 16 -tb 16 \
    -dev $DEV --port 8080 -ctk q8_0 -ctv q8_0 $MTP > ~/llama-bench-results/eval/wikiqa-6900-$be-srv.log 2>&1 &
  SRV=$!
  until curl -sf localhost:8080/health >/dev/null; do sleep 2; kill -0 $SRV 2>/dev/null || { echo "server died"; break; }; done
  python3 $B/eval/wiki_qa.py --name 6900-$be --port 8080 2>&1 | tail -1
  kill $SRV; wait $SRV 2>/dev/null
  echo "=== $(date +%T) story loop test $be (p1, 6 seeds, default + Qwen sampling)"
  for smp in full qwen; do
    X=""; [ $smp = qwen ] && X="--temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5"
    ONLY_P=1 MAXTOK=12000 python3 $B/loop-test/loop-test.py L-6900-$be-$smp $BIN "LLAMA_MTP_DEFER_CATCHUP=1" "-dev $DEV $MTP $X" 1 2 3 4 5 6 > /dev/null 2>&1
    python3 $B/loop-test/loop-score.py ~/llama-bench-results/loop-test/loop-L-6900-$be-$smp.txt | tail -1 | sed "s/^/$smp: /"
  done
  echo "=== $(date +%T) attachment test $be (user's command, 6 seeds)"
  python3 docs-dev/llama-server-perf/tests/attach-test.py --name 6900-$be-user --bin $BIN --dev $DEV --sampling qwen \
    --seeds 7,8,9,10,11,12 --max-tokens 32000 --env LLAMA_MTP_DEFER_CATCHUP=1 | grep -E "^ok|^BAD|not ok"
done
echo "=== $(date +%T) done"
