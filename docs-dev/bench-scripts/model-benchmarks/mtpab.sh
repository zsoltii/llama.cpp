#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# usage: mtpab.sh label ctx draft.gguf
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
V=/sys/class/drm/card0/device/mem_info_vram_used
LLAMA_MTP_DEFER_CATCHUP=1 build-rocm/bin/llama-server -hf unsloth/gemma-4-26B-A4B-it-GGUF:UD-IQ4_NL -dev ROCm0 -ngl 99 -fa on -c $2 -ctk f16 -ctv f16 -ub 256 --parallel 1 --no-mmproj --host 127.0.0.1 --port 8080 -md $3 --spec-type draft-mtp -ctkd q8_0 -ctvd q8_0 > $S/mtpab-$1.log 2>&1 &
pid=$!
for i in $(seq 1 120); do curl -sf localhost:8080/health >/dev/null && break; kill -0 $pid 2>/dev/null || { echo "$1 FAIL"; tail -3 $S/mtpab-$1.log; exit; }; sleep 3; done
for p in "Write a Python function that parses an ISO 8601 date string without libraries, with tests." "Tell a 300 word story about a lighthouse keeper and a storm." "Explain how TCP congestion control works, step by step."; do
  curl -s localhost:8080/completion -d "{\"prompt\":\"$p\",\"n_predict\":400,\"temperature\":0,\"seed\":1}" | python3 -c "import sys,json;t=json.load(sys.stdin)['timings'];print('$1 tg %.1f draft_n %s accepted %s'%(t['predicted_per_second'],t.get('draft_n'),t.get('draft_n_accepted')))"
done
echo "$1 vram=$(( $(cat $V)/1048576 ))MiB"
kill $pid; wait $pid 2>/dev/null; sleep 8
