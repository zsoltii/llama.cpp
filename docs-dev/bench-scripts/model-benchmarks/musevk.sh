#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# usage: musevk.sh label "extra args"
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
bash -c "exec env LLAMA_MTP_DEFER_CATCHUP=1 build-vk/bin/llama-server -hf unsloth/Muse-Glimmer-30B-GGUF:UD-Q4_K_XL -dev Vulkan1 -ngl 99 -fa on -ctk iq4_nl -ctv iq4_nl -ub 256 --parallel 1 --no-mmproj --host 127.0.0.1 --port 8080 $2" > $S/musevk-$1.log 2>&1 &
pid=$!
for i in $(seq 1 150); do curl -sf localhost:8080/health >/dev/null && break; kill -0 $pid 2>/dev/null || { echo "$1 FAIL: $(grep -iE 'error|failed' $S/musevk-$1.log | head -3)"; exit; }; sleep 3; done
for p in "Write a Python function that parses an ISO 8601 date string without libraries, with tests." "Tell a 300 word story about a lighthouse keeper and a storm." "Explain how TCP congestion control works, step by step."; do
  curl -s localhost:8080/completion -d "{\"prompt\":\"$p\",\"n_predict\":400,\"temperature\":0,\"seed\":1}" | python3 -c "import sys,json;t=json.load(sys.stdin)['timings'];print('$1 tg %.1f draft_n %s acc %s'%(t['predicted_per_second'],t.get('draft_n'),t.get('draft_n_accepted')))"
done
kill $pid; wait $pid 2>/dev/null; sleep 8
