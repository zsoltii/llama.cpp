#!/bin/bash
export SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# cmdbench.sh TAG BIN -- server args...: 20.7k wiki and ~17k code prompt, default sampling, seed 1, up to NTOK tokens
cd $HOME/IdeaProjects/llama.cpp
S=$SCRATCH
TAG=$1; BIN=$2; shift 3
env $ENVS $BIN -hf unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS --port 8093 "$@" > $S/cb-$TAG.log 2>&1 &
SRV=$!; until curl -sf localhost:8093/health >/dev/null; do sleep 3; kill -0 $SRV 2>/dev/null || { echo "$TAG died: $(grep -i -E 'error|fail|out of' $S/cb-$TAG.log | tail -2)"; exit 1; }; done
python3 - "$TAG" <<'PY'
import json, sys, os, urllib.request
B="docs-dev/llama-server-perf/bench/corpus/"; S=os.environ.get("SCRATCH","/tmp/bench-scratch")+"/"
NT=int(os.environ.get("NTOK",3500))
P={"wiki": open(B+"long-wiki.txt").read()+"\n\n"+open(B+"analysis-question.txt").read(),
   "code": open(S+"code-ctx.txt").read()+"\n\n"+open(S+"code-task.txt").read()}
for name in os.environ.get("PROMPTS","wiki code").split():
    body={"messages":[{"role":"user","content":P[name]}],"max_tokens":NT,"seed":1,"cache_prompt":False}
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8093/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=7200))
    t=r["timings"]
    acc = t.get("draft_n_accepted",0)/t["draft_n"] if t.get("draft_n") else 0
    print(f'{sys.argv[1]:28s} {name:5s} n_prompt {t["prompt_n"]} pp {t["prompt_per_second"]:.1f} tg {t["predicted_per_second"]:.2f} n {t["predicted_n"]} acc {acc:.2f} finish {r["choices"][0]["finish_reason"]}', flush=True)
PY
kill $SRV; wait $SRV 2>/dev/null
grep -E "will leave|projected to use|offloaded|compute buffer size" $S/cb-$TAG.log | grep -v Host | sed 's/^[0-9.]* I //' | head -4
