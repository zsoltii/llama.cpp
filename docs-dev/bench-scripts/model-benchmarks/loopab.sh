#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp; cd $R
G=~/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/c099eb48e663fd284577b04978a94ffccb261841
OUT=~/llama-bench-results/loopab.txt; : > $OUT
run() { tag=$1; shift
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LLAMA_MTP_DEFER_CATCHUP=1 build-cuda/bin/llama-server -m $G/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf -dev CUDA0 -ngl 99 -fa on -c 131072 -ub 2048 --parallel 1 --no-mmproj --port 8081 "$@" > $S/loopab-$tag.log 2>&1 &
  srv=$!
  until curl -sf localhost:8081/health >/dev/null; do sleep 3; kill -0 $srv 2>/dev/null || { echo "$tag died" >> $OUT; return; }; done
  python3 - $tag >> $OUT <<'PY'
import json,sys,urllib.request,zlib,collections
R="/home/zsoltii/IdeaProjects/llama.cpp/ggml/src/ggml-cuda/"
code="".join(f"\n=== {n} ===\n"+open(R+n).read() for n in ["fattn-common.cuh","fattn-mma-f16.cuh","fattn.cu"])
q="You are reviewing this CUDA flash attention code. Think carefully and thoroughly, then list every correctness bug or risk you find, with line references."
for seed in (1,2,3):
    body={"messages":[{"role":"user","content":code+"\n\n"+q}],"max_tokens":6000,"seed":seed,"cache_prompt":False,"chat_template_kwargs":{"enable_thinking":True}}
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=3600))
    m=r["choices"][0]["message"]; t=(m.get("reasoning_content") or "")+(m.get("content") or "")
    tm=r["timings"]; lines=[l.strip() for l in t.split("\n") if len(l.strip())>20]
    c=collections.Counter(lines); top=c.most_common(1)[0][1] if c else 0
    w=t.split(); sh=collections.Counter(" ".join(w[i:i+8]) for i in range(len(w)-8)); rep=sum(v-1 for v in sh.values() if v>1)/max(1,len(w))
    print(f'{sys.argv[1]:10s} seed {seed} n_prompt {tm["prompt_n"]} n_gen {tm["predicted_n"]} finish {r["choices"][0]["finish_reason"]} zlib_ratio {len(zlib.compress(t.encode()))/max(1,len(t.encode())):.3f} repeated8gram_frac {rep:.3f} top_line_repeats {top} content_chars {len(m.get("content") or "")}',flush=True)
PY
  kill $srv; wait $srv 2>/dev/null; sleep 3
}
run f16        -ctk f16  -ctv f16
run q8         -ctk q8_0 -ctv q8_0
run q8mtp      -ctk q8_0 -ctv q8_0 -md $G/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --spec-type draft-mtp -ctkd q8_0 -ctvd q8_0
echo done >> $OUT
