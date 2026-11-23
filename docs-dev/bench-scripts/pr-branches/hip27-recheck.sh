#!/bin/bash
B=$HOME/IdeaProjects; M27=$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf
for rep in 1 2; do for side in base branch; do
 if [ $side = base ]; then BIN=$B/llama.cpp-pr-hip/build-hip/bin; else BIN=$B/llama.cpp-pr/build-hip/bin; fi
 echo "### hip $side 27B q8_0 rep$rep"; $BIN/llama-bench -m $M27 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,2048 -n 0 -d 0,16384 -r 3 2>&1 | grep -E '^\|' | grep -vE 'model|---' | awk -F'|' '{print $8,$9,$10,$11}' | sed 's/  */ /g'
done; done
echo RECHECK-DONE
