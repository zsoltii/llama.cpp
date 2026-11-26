#!/bin/bash
# cmds-start-check.sh BACKEND(CUDA|Vulkan) [BINDIR]: starts every command of the "Commands: <BACKEND>" section of
# docs-dev/llama-server-perf/best-commands.md (port replaced by 8199, build dir replaced by BINDIR, default build-cuda-dev / build-vk-merge),
# waits for /health, runs one 64-token chat completion (draft/MTP active when the command has it), prints the server's pp/tg/draft
# acceptance, then stops the server with SIGTERM. One line per model: OK or the failure reason.
# SECTION env: instead of "### Commands: BACKEND" use the card section whose heading starts with it, e.g. SECTION="## Intel Arc Pro B50" (its Vulkan1 is the B50)
# Vulkan: do not set GGML_VK_VISIBLE_DEVICES, the commands use -dev Vulkan1 (the 3090 behind the T1200)
cd $(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../..
BK=${1:-CUDA}; DEFBIN=build-cuda-dev; [ $BK = Vulkan ] && DEFBIN=build-vk-merge; BD=${2:-$DEFBIN}
R=$HOME/llama-bench-results/cmds-check${SECTION:+-card}; mkdir -p $R
python3 - "$BK" "$BD" "$R" "$SECTION" <<'PY'
import re,sys
bk,bd,R,section=sys.argv[1:5]
t=open('docs-dev/llama-server-perf/best-commands.md').read()
if section: sec=t.split('\n'+section)[1].split('\n## ')[0]
else: sec=t.split('### Commands: '+bk)[1].split('### Commands:')[0].split('\n## ')[0]
for i,(n,c) in enumerate(re.findall(r'\*\*(.+?)\*\*[^\n]*\n\n```\n(.+?)\n```',sec,re.S)):
    c=re.sub(r'build-[a-z0-9-]+/bin/',bd+'/bin/',c); c=re.sub(r'--port \d+','--port 8199',c)
    open(f'{R}/{bk}-{i:02d}.cmd','w').write(c); open(f'{R}/{bk}-{i:02d}.name','w').write(n)
PY
for f in $R/$BK-*.cmd; do
  b=${f%.cmd}; n=$(cat $b.name)
  bash -c "exec env $(cat $f)" > $b.log 2>&1 &
  SRV=$!
  ok=0
  for t in $(seq 1 200); do
    curl -sf localhost:8199/health >/dev/null && { ok=1; break; }
    kill -0 $SRV 2>/dev/null || break
    sleep 3
  done
  if [ $ok = 1 ]; then
    r=$(python3 - <<'PY'
import json,urllib.request
body={"messages":[{"role":"user","content":"Write a short story about a lighthouse keeper, about 200 words."}],"max_tokens":64,"seed":1,"cache_prompt":False}
try:
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8199/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600))
    t=r["timings"]; a=t.get("draft_n_accepted",0)/t["draft_n"] if t.get("draft_n") else 0
    print(f'OK pp {t["prompt_per_second"]:.0f} tg {t["predicted_per_second"]:.1f} draft_acc {a:.2f} n {t["predicted_n"]}')
except Exception as e: print("REQUEST FAILED", e)
PY
)
    echo "$n: $r"
  else
    echo "$n: FAILED TO START: $(grep -iE 'error|fail|out of|abort' $b.log | tail -2 | tr '\n' ' ' | cut -c1-200)"
  fi
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
  sleep 5
done
echo CMDS-DONE
