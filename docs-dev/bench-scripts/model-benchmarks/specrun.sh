#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# specrun.sh: server tg with and without speculative decoding, wiki 20.7k prompt + 800 tokens, q8_0 KV, default sampling seed 1
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp
run() { # TAG BACKEND MODEL ARGS...
  local tag=$1 bk=$2 m=$3; shift 3
  if [ $bk = cu ]; then E="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LLAMA_MTP_DEFER_CATCHUP=1"; BIN=$R/build-cuda/bin/llama-server; D="-dev CUDA0"; else E="LLAMA_MTP_DEFER_CATCHUP=1"; BIN=$R/build-vk/bin/llama-server; D="-dev Vulkan1"; fi
  env $E $BIN -m $m $D -ngl 99 -fa on -c 32768 --parallel 1 -ctk q8_0 -ctv q8_0 --no-mmproj --port 8096 --host 127.0.0.1 "$@" > $S/spec-$tag.log 2>&1 &
  local srv=$!
  until curl -sf localhost:8096/health >/dev/null; do sleep 2; kill -0 $srv 2>/dev/null || { echo "$tag died: $(grep -iE 'error|fail|unknown' $S/spec-$tag.log | tail -2)"; return; }; done
  python3 - "$tag" <<'PY'
import json, sys, urllib.request
B="/home/zsoltii/IdeaProjects/llama.cpp/docs-dev/llama-server-perf/bench/corpus/"
for name, p in [("wiki", open(B+"long-wiki.txt").read()+"\n\n"+open(B+"analysis-question.txt").read()), ("story", open(B+"story.txt").read())]:
    body={"messages":[{"role":"user","content":p}],"max_tokens":800,"seed":1,"cache_prompt":False}
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8096/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=3600))
    t=r["timings"]; acc=t.get("draft_n_accepted",0)/t["draft_n"] if t.get("draft_n") else 0
    print(f'{sys.argv[1]:26s} {name:5s} n_prompt {t["prompt_n"]:6d} pp {t["prompt_per_second"]:7.1f} tg {t["predicted_per_second"]:6.2f} acc {acc:.2f}', flush=True)
PY
  kill $srv; wait $srv 2>/dev/null
}
MTPKV="-ctkd q8_0 -ctvd q8_0"
for bk in ${BKS:-cu vk}; do
  run q35-$bk-none  $bk $(f unsloth--Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf)
  run q35-$bk-mtp1  $bk $(f unsloth--Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf) --spec-type draft-mtp --spec-draft-n-max 1 $MTPKV
  run q35-$bk-mtp2  $bk $(f unsloth--Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf) --spec-type draft-mtp --spec-draft-n-max 2 $MTPKV
  run orn-$bk-none  $bk $(f ornith-ai--Ornith-1.5-9B-GGUF Ornith-1.5-9B-Q4_K_M.gguf)
  run orn-$bk-mtp1  $bk $(f ornith-ai--Ornith-1.5-9B-GGUF Ornith-1.5-9B-Q4_K_M.gguf) --spec-type draft-mtp --spec-draft-n-max 1 $MTPKV
  run g12-$bk-none  $bk $(f unsloth--gemma-4-12b-it-GGUF gemma-4-12b-it-UD-Q4_K_XL.gguf)
  run g12-$bk-mtp   $bk $(f unsloth--gemma-4-12b-it-GGUF gemma-4-12b-it-UD-Q4_K_XL.gguf) -md $(f unsloth--gemma-4-12b-it-GGUF MTP/mtp-gemma-4-12b-it-Q8_0.gguf) --spec-type draft-mtp $MTPKV
  run g26-$bk-none  $bk $(f unsloth--gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-IQ4_NL.gguf)
  run g26-$bk-mtp   $bk $(f unsloth--gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-IQ4_NL.gguf) -md $(f unsloth--gemma-4-26B-A4B-it-GGUF MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf) --spec-type draft-mtp $MTPKV
  run q14-$bk-none  $bk $(f unsloth--Qwen3-14B-GGUF Qwen3-14B-Q4_K_M.gguf)
  run q14-$bk-eagle $bk $(f unsloth--Qwen3-14B-GGUF Qwen3-14B-Q4_K_M.gguf) -md $(f williamliao--Qwen3-14B-EAGLE3-Speculator-GGUF Qwen3-14B-speculator.eagle3-Q8_0.gguf) --spec-type draft-eagle3 $MTPKV
  run oss-$bk-none  $bk $(f unsloth--gpt-oss-20b-GGUF gpt-oss-20b-UD-Q4_K_XL.gguf)
  run oss-$bk-dfl   $bk $(f unsloth--gpt-oss-20b-GGUF gpt-oss-20b-UD-Q4_K_XL.gguf) -md $(f EntityDeletr--gpt-oss-20b-DFlash-GGUF gpt-oss-20b-DFlash.gguf) --spec-type draft-dflash $MTPKV
  run bolt-$bk-none $bk $(f unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf)
  run bolt-$bk-dfl  $bk $(f unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf) -md $(f unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf) --spec-type draft-dflash $MTPKV
  run nl-$bk-none   $bk $(f unsloth--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS.gguf)
  run nl-$bk-mtp1   $bk $(f unsloth--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS.gguf) --spec-type draft-mtp --spec-draft-n-max 1 $MTPKV
done
echo done
