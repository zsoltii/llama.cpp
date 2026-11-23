import re
f="/home/zsoltii/IdeaProjects/llama.cpp/docs-dev/llama-server-perf/best-commands.md"
old=open(f).read()
perf=old[old.index("## Per model"):old.index("## Context length guidance")].replace("## Per model","### Measured speed (f16 KV, `-ub 2048`)",1)
BIN={"cuda":"/home/zsoltii/IdeaProjects/llama.cpp/build-cuda/bin/llama-server","vk":"/home/zsoltii/IdeaProjects/llama.cpp/build-vk/bin/llama-server"}
ENV={"cuda":"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LLAMA_MTP_DEFER_CATCHUP=1","vk":"LLAMA_MTP_DEFER_CATCHUP=1"}
DEV={"cuda":"-dev CUDA0","vk":"-dev Vulkan1"}
C="/home/zsoltii/.cache/huggingface/hub/models--unsloth--"
MTP="--spec-type draft-mtp -ctkd q8_0 -ctvd q8_0"
G12=C+"gemma-4-12b-it-GGUF/snapshots/fc034cfff751157913579611efad8462ac1be606/MTP/mtp-gemma-4-12b-it-Q8_0.gguf"
G26=C+"gemma-4-26B-A4B-it-GGUF/snapshots/c099eb48e663fd284577b04978a94ffccb261841/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
# name, hf, extra args (per backend may differ), cuda (kv, ctx, ub), vk (kv, ctx, ub)
M=[
("Qwen3.5-9B (MTP)","unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL",f"--spec-type draft-mtp --spec-draft-n-max 2 -ctkd q8_0 -ctvd q8_0",("f16",262144,2048),("f16",262144,2048)),
("Ornith-1.5-9B (MTP)","ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M","--spec-type draft-mtp --spec-draft-n-max 1 -ctkd q8_0 -ctvd q8_0",("f16",262144,2048),("f16",262144,2048)),
("Phi-4-reasoning-plus","unsloth/Phi-4-reasoning-plus-GGUF:UD-Q4_K_XL","",("f16",32768,2048),("f16",32768,2048)),
("gemma-4-12b (MTP)","unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL",f"-md {G12} {MTP}",("f16",262144,2048),("f16",262144,2048)),
("gemma-4-26B-A4B (MTP)","unsloth/gemma-4-26B-A4B-it-GGUF:UD-IQ4_NL",f"-md {G26} {MTP}",("q8_0",262144,2048),("f16",262144,2048)),
("Nemotron-3.5-Lightning-30B-A3B (MTP)","unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:UD-IQ3_XXS","--spec-type draft-mtp --spec-draft-n-max 1 -ctkd q8_0 -ctvd q8_0",("iq4_nl",622336,2048),("q8_0",1048576,2048)),
("Nemotron-3.5-Bolt-E4B","unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF:UD-Q4_K_XL","",("f16",131072,1024),("f16",131072,1024)),
("flint UD-Q3_K_XL","unsloth/flint-GGUF:UD-Q3_K_XL","",("iq4_nl",262144,2048),("iq4_nl",262144,2048)),
("flint UD-IQ3_XXS","unsloth/flint-GGUF:UD-IQ3_XXS","",("q8_0",262144,2048),("q8_0",262144,2048)),
("gpt-oss-20b","unsloth/gpt-oss-20b-GGUF:UD-Q4_K_XL","",("f16",131072,2048),("f16",131072,2048)),
("GLM-4.7-Flash-REAP-23B-A3B","unsloth/GLM-4.7-Flash-REAP-23B-A3B-GGUF:UD-Q4_K_XL","",("q8_0",202752,2048),("q8_0",202752,2048)),
("Qwen3-14B","unsloth/Qwen3-14B-GGUF:Q4_K_M","",("f16",40960,2048),("f16",40960,2048)),
("Qwen3.8-27B","unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS","",("iq4_nl",262144,2048),("iq4_nl",262144,2048)),
]
out=["""# Best llama-server commands per card and model

Every command is a single line that works with copy and paste (run it from any directory; the binaries are addressed by absolute path).
Speed numbers are tokens/s from `llama-bench` / `llama-server` runs (see `bestsweep2.txt`, `specrun-final.txt` in `~/llama-bench-results`).

## Rules for writing a section for a new card

1. **Only models that fit the card's memory get a command.** A model fits when its weights plus a usable context
   (at least 32k tokens, or the model maximum if that is smaller) fit in the card's VRAM with about 2 GiB free.
   Check with `llama-fit-params -m MODEL.gguf -dev DEV -fa on -ctk q8_0 -ctv q8_0 -ub 2048 --parallel 1 -fitt 2048`
   (no `-ngl`; it prints the largest `-c` that fits). Models that need CPU offload are left out.
2. **The goal is the largest context.** `-c` is the model maximum; if f16 KV does not reach it, use `-ctk q8_0 -ctv q8_0`,
   and if q8_0 does not reach it, `-ctk iq4_nl -ctv iq4_nl` (on CUDA 1-4 % slower decode than f16, on Vulkan 5-15 %). If even
   iq4_nl does not reach the maximum, `-c` is the value `llama-fit-params` printed for iq4_nl. Run `llama-fit-params` once per KV type and per
   backend and take the first KV type that reaches the maximum.
3. Draft models (MTP): keep `-ctkd q8_0 -ctvd q8_0`; their KV is small, the 2 GiB margin covers it. If a draft does not fit, drop it before
   shrinking the main context.
4. `-ub 2048`, except Nemotron Bolt (`-ub 1024`, +12 % prefill on CUDA, +5 % on Vulkan).
5. Verify each line: start it, wait for `/health`, send one request, and record the VRAM used.
6. Use the card's own device selection: CUDA `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<index>` and `-dev CUDA0`; Vulkan `-dev Vulkan<N>`; HIP `-dev ROCm0`.
   Build with `build-cuda` / `build-vk` (and the HIP build for AMD).

## RTX 3090 (24 GB)

""",perf,"\nCommands below use the context and KV type from the rules (smallest KV quantization that reaches the model maximum). "
"Prefill and decode are a few percent slower than the f16 numbers above where the KV is quantized; the f16 line is the fastest choice if you need less context.\n"]
def cmd(bk,m):
    name,hf,extra,cu,vk=m
    kv,c,ub=cu if bk=="cuda" else vk
    return f"{ENV[bk]} {BIN[bk]} -hf {hf} {DEV[bk]} -ngl 99 -fa on -c {c} -ctk {kv} -ctv {kv} -ub {ub} --parallel 1 --no-mmproj --host 127.0.0.1 --port 8080 {extra}".replace("  "," ").strip()
for bk,title in (("cuda","CUDA (`-dev CUDA0`)"),("vk","Vulkan (`-dev Vulkan1`)")):
    out.append(f"\n### Commands: {title}\n")
    for m in M:
        out.append(f"**{m[0]}**\n\n```\n{cmd(bk,m)}\n```\n")
out.append("""
## Other cards

Add one section per card with the same layout (rules above, then speed table and the CUDA / Vulkan / HIP command blocks).
Cards to do: RX 6900 XT (16 GB, HIP and Vulkan; with MTP it needs `-c 100000`, see `rx6900xt-results.md`), RTX 2080 Ti (11 GB), GTX 1080 Ti (11 GB),
Intel Arc Pro B50 (16 GB, Vulkan), T1200 is not a target. For 11-16 GB cards most of the 20-30B MoE models above no longer fit; start from the fit check in rule 1.
""")
open(f,"w").write("\n".join(out))
