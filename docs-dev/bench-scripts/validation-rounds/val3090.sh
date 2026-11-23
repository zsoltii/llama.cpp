#!/bin/bash
# RTX 3090 validation: CUDA then Vulkan, sequential
cd $HOME/IdeaProjects/llama.cpp
B=docs-dev/llama-server-perf/bench
source $B/config.sh
Q38="-ctk iq4_nl -ctv iq4_nl -ub 2048 -b 2048 --no-mmproj"
Q38MTP="$Q38 --spec-type draft-mtp --spec-draft-n-max 1 -ctkd iq4_nl -ctvd iq4_nl"
for BK in cuda vk; do
  if [ $BK = cuda ]; then export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 VK_BIN=$PWD/build-cuda/bin VK_DEV=CUDA0; unset GGML_VK_VISIBLE_DEVICES
  else unset CUDA_VISIBLE_DEVICES; export VK_BIN=$PWD/build-vk/bin VK_DEV=Vulkan1; fi
  SRV=$VK_BIN/llama-server
  echo "== $BK wikiqa qwen3.5 (MTP)"; TASKS=wikiqa $B/eval/server_eval.sh r3090-$BK-q35 $SRV "LLAMA_MTP_DEFER_CATCHUP=1" -- $MTP -bs 2>&1 | tail -1
  echo "== $BK wikiqa qwen3.8 (iq4_nl)"; BENCH_MODEL_HF=unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS TASKS=wikiqa $B/eval/server_eval.sh r3090-$BK-q38 $SRV "" -- $Q38 2>&1 | tail -1
  echo "== $BK wikiqa qwen3.8 (MTP)"; BENCH_MODEL_HF=unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS TASKS=wikiqa $B/eval/server_eval.sh r3090-$BK-q38mtp $SRV "LLAMA_MTP_DEFER_CATCHUP=1" -- $Q38MTP 2>&1 | tail -1
  echo "== $BK loop"; SEEDS="1 2 3 4 5 6" MAXTOK=12000 ONLY_P=1 $B/loop-test/loop-run.sh vk-full vk-qwen > /dev/null 2>&1
  for c in vk-full vk-qwen; do echo "$BK $c: $(python3 $B/loop-test/loop-score.py $BENCH_OUT/loop-test/loop-L-$c.txt | tail -1)"; cp $BENCH_OUT/loop-test/loop-L-$c.txt $BENCH_OUT/loop-test/loop-L-$c-$BK-3090.txt; done
  echo "== $BK attach"; python3 docs-dev/llama-server-perf/tests/attach-test.py --name r3090-$BK-qwen --bin $SRV --dev $VK_DEV --sampling qwen --seeds 1,2,3,4,5,6 --env LLAMA_MTP_DEFER_CATCHUP=1 2>&1 | tail -7
done
unset CUDA_VISIBLE_DEVICES
echo "== cuda test-backend-ops"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda/bin/test-backend-ops -b CUDA0 2>&1 | grep -E "tests passed|FAIL" | tail -3
echo "== vk test-backend-ops"; GGML_VK_VISIBLE_DEVICES=1 build-vk/bin/test-backend-ops -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | tail -3
echo "== done"
