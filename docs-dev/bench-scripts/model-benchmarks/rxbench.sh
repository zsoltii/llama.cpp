#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# rxbench.sh vk|rocm TAG [env...]: Qwen3.8-27B on the RX 6900 XT, 128k ctx, iq4_nl KV; short + 20.7k wiki prompt, 512 generated tokens
cd $HOME/IdeaProjects/llama.cpp
BK=$1; TAG=$2; shift 2
if [ $BK = vk ]; then B=build-vk; D=${DEV:-Vulkan1}; else B=build-rocm; D=ROCm0; fi
S=$SCRATCH
env "$@" $B/bin/llama-server -hf unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS -c 128000 -fa on --parallel 1 --port 8093 -ctk iq4_nl -ctv iq4_nl --fit-target 64 -ub ${UB:-256} -b ${UB:-256} --no-mmproj -dev $D > $S/rx-$BK-$TAG.log 2>&1 &
SRV=$!; until curl -sf localhost:8093/health >/dev/null; do sleep 3; kill -0 $SRV 2>/dev/null || { echo died; exit 1; }; done
python3 - "$BK-$TAG" <<'PY'
import json, sys, hashlib, urllib.request
B="docs-dev/llama-server-perf/bench/corpus/"
for name, p, n, reps in [("short", "Írj egy hosszú mesét egy rókáról.", 512, 1),
                   ("wiki", open(B+"long-wiki.txt").read()+"\n\n"+open(B+"analysis-question.txt").read(), 512, 2)]:
    for rep in range(reps):
        body={"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0,"top_k":1,"cache_prompt":False,"ignore_eos":True,
              "chat_template_kwargs":{"enable_thinking":False}}
        r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8093/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=3600))
        t=r["timings"]; c=r["choices"][0]["message"]["content"]
        print(sys.argv[1], name, "n_prompt", t["prompt_n"], "pp", round(t["prompt_per_second"],1), "tg", round(t["predicted_per_second"],2), "n", t["predicted_n"], "hash", hashlib.md5(c.encode()).hexdigest()[:8], flush=True)
PY
kill $SRV; wait $SRV 2>/dev/null
grep -E "offload|CPU_Mapped|model buffer size|KV buffer" $S/rx-$BK-$TAG.log | head -8
