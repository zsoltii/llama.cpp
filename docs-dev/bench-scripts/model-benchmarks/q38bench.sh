#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# q38bench.sh TAG [env...]: Qwen3.8-27B on the B50, user's 128k command, short + wiki prompt, 2 runs each
cd $HOME/IdeaProjects/llama.cpp
TAG=$1; shift
env "$@" build-vk/bin/llama-server -hf unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS -c 128000 -fa on --parallel 1 --port 8093 -ctk iq4_nl -ctv iq4_nl --fit-target 64 -ub 256 -b 256 --no-mmproj -dev ${DEV:-Vulkan1} > $SCRATCH/q38-$TAG.log 2>&1 &
SRV=$!; until curl -sf localhost:8093/health >/dev/null; do sleep 3; kill -0 $SRV 2>/dev/null || { echo died; exit 1; }; done
python3 - "$TAG" <<'PY'
import json, sys, hashlib, urllib.request
B="docs-dev/llama-server-perf/bench/corpus/"
for name, p, n in [("short", "Írj egy rövid mesét egy rókáról.", 200),
                   ("wiki", open(B+"long-wiki.txt").read()+"\n\n"+open(B+"analysis-question.txt").read(), 128)]:
    for rep in range(2):
        body={"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0,"top_k":1,"cache_prompt":False,
              "chat_template_kwargs":{"enable_thinking":False}}
        r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8093/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=3600))
        t=r["timings"]; c=r["choices"][0]["message"]["content"]
        print(sys.argv[1], name, "pp", round(t["prompt_per_second"],1), "tg", round(t["predicted_per_second"],2), "hash", hashlib.md5(c.encode()).hexdigest()[:8])
PY
kill $SRV; wait $SRV 2>/dev/null
