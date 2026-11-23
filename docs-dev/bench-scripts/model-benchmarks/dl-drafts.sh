#!/bin/bash
# draft / MTP companions (GGUF) of the test models
for spec in "unsloth/gemma-4-12b-it-GGUF MTP/mtp-gemma-4-12b-it-Q8_0.gguf" \
            "z-lab/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q8_0.gguf" \
            "EntityDeletr/gpt-oss-20b-DFlash-GGUF gpt-oss-20b-DFlash.gguf" \
            "williamliao/Qwen3-14B-EAGLE3-Speculator-GGUF Qwen3-14B-speculator.eagle3-Q8_0.gguf"; do
  set -- $spec; echo "== $1 $2"; nice -n 19 hf download $1 $2 2>&1 | tail -1
done
