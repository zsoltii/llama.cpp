#!/bin/bash
# RX 6900 XT validation, round 4 (prefill), Vulkan then ROCm, sequential
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
source $B/config.sh
Q38="-ctk iq4_nl -ctv iq4_nl --fit-target 64 -ub 256 -b 256 --no-mmproj"
Q38MTP="$Q38 --spec-type draft-mtp --spec-draft-n-max 1 -ctkd iq4_nl -ctvd iq4_nl"
for BK in vk rocm; do
  if [ $BK = vk ]; then export VK_BIN=$PWD/build-vk/bin VK_DEV=Vulkan1; CTX=""; else export VK_BIN=$PWD/build-rocm/bin VK_DEV=ROCm0; CTX="-c 100000"; fi
  SRV=$VK_BIN/llama-server
  echo "== $BK wikiqa qwen3.5 (MTP)"; TASKS=wikiqa $B/eval/server_eval.sh rx-$BK-r4-q35 $SRV "LLAMA_MTP_DEFER_CATCHUP=1" -- $MTP -bs 2>&1 | tail -1
  echo "== $BK wikiqa qwen3.8 (user cmd)"; BENCH_MODEL_HF=unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS TASKS=wikiqa $B/eval/server_eval.sh rx-$BK-r4-q38 $SRV "" -- $Q38 2>&1 | tail -1
  echo "== $BK wikiqa qwen3.8 (MTP cmd)"; BENCH_MODEL_HF=unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS TASKS=wikiqa $B/eval/server_eval.sh rx-$BK-r4-q38mtp $SRV "LLAMA_MTP_DEFER_CATCHUP=1" -- $Q38MTP $CTX 2>&1 | tail -1
  echo "== $BK loop"; SEEDS="1 2 3 4 5 6" MAXTOK=12000 ONLY_P=1 $B/loop-test/loop-run.sh vk-full vk-qwen > /dev/null 2>&1
  for c in vk-full vk-qwen; do echo "$BK $c: $(python3 $B/loop-test/loop-score.py $BENCH_OUT/loop-test/loop-L-$c.txt | tail -1)"; cp $BENCH_OUT/loop-test/loop-L-$c.txt $BENCH_OUT/loop-test/loop-L-$c-$BK-r4.txt; done
  echo "== $BK attach"; python3 docs-dev/llama-server-perf/tests/attach-test.py --name rx-$BK-r4-qwen --bin $SRV --dev $VK_DEV --sampling qwen --seeds 1,2,3,4,5,6 --env LLAMA_MTP_DEFER_CATCHUP=1 2>&1 | tail -7
done
echo "== vk test-backend-ops"; GGML_VK_VISIBLE_DEVICES=1 build-vk/bin/test-backend-ops -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | tail -3
echo "== rocm test-backend-ops"; build-rocm/bin/test-backend-ops -b ROCm0 2>&1 | grep -E "tests passed|FAIL" | tail -3
echo "== done"
