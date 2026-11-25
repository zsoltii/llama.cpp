# Model-level benchmarks

Model-level speed: `llama-bench` and server runs per card, depth, KV type and model; the sweeps that produced `docs-dev/llama-server-perf/best-commands.md`. The maintained generic server bench is `docs-dev/llama-server-perf/bench/bench.py`; these scripts are the per-card chains around it. `models.txt` (one GGUF path per line) is read from `$SCRATCH`.

## Server speed per card

| Script | What it is for / what it measures |
|---|---|
| `ti-bench.sh` | RTX 2080 Ti (`Ti`) server run with an nvidia-smi logger: own Vulkan build, MTP n=1. |
| `t-bench.sh` | 2080 Ti baseline: brew Vulkan reference, own Vulkan, upstream CUDA, own CUDA (story + wiki). |
| `t-kv.sh` | KV type sweep on the 2080 Ti, own CUDA and Vulkan builds, MTP n=1, story + wiki. |
| `cuda-bench.sh` | Own CUDA vs upstream CUDA server speed (9B MTP). |
| `cuda-builds.sh` | Configures and builds the upstream and own CUDA trees side by side (Ninja, conda env) for the A/B above. |
| `build3090.sh` | Builds the upstream CUDA (sm_86) and Vulkan trees for the RTX 3090 baseline. |
| `base3090.sh` | `CFGS=... DEPTHS=... base3090.sh`: llama-bench baseline on the 3090, own vs upstream, CUDA and Vulkan (pp2048, tg128, d0/16k/64k). |
| `step2.sh` | Second step of the 3090 baseline (q4_0 KV, FA micro on own CUDA). |
| `cuda-r1.sh` | 3090 CUDA round 1: rebuild, FA tests on 3090 and T1200, `base3090.sh` with own build. |
| `cuda-r2.sh` | 3090 CUDA round 2 (same recipe after the next set of changes). |
| `vk-r1.sh` | 3090 Vulkan round 1: rebuild, hd256 FA decode perf on Vulkan0/1, FA tests. |
| `r3-full.sh` | 3090 round 3: full recipe (rebuild, tests, base3090, FA micro) after the third batch of changes. |
| `srv3090-ub.sh` | Prefill ubatch sweep on the ~100k-token prompt, CUDA and Vulkan, no MTP, short generation. |
| `s2.sh` | `S2`: backend sampling and thread count, Qwen sampling, MTP, wiki 20.7k prompt + 1000 tokens. |
| `depth.sh` | `depth.sh TAG [env]`: CUDA server, MTP, 115k-token prompt + 1500 tokens, default sampling seed 1 (long-context decode speed). |
| `specrun.sh` | Server tg with and without speculative decoding (MTP/draft/EAGLE/DFlash), wiki 20.7k prompt + 800 tokens, q8_0 KV. |
| `mtpab.sh` | `mtpab.sh label ctx draft.gguf`: MTP draft model A/B: three short prompts (code, story, explanation), 400 tokens, temp 0; prints tg and draft acceptance plus VRAM used (sysfs). |
| `musevk.sh` | Muse-Glimmer-30B on Vulkan1 with extra args (fit / offload experiments). |
| `hyb.sh` | Hybrid GPU+CPU Qwen3.8-27B sweep (fit for 128k ctx, pp2048/tg32) across bins/devs/ub. |
| `q38bench.sh` | Qwen3.8-27B on the B50 with the user's 128k command; short + wiki prompt, 2 runs each. |
| `rxbench.sh` | `rxbench.sh vk\|rocm TAG [env]`: Qwen3.8-27B on the 6900 XT, 128k ctx, iq4_nl KV; short + 20.7k wiki prompt, 512 tokens. |
| `cmdbench.sh` | `cmdbench.sh TAG BIN -- server args`: the user's real command line on a 20.7k wiki and a ~17k code prompt (default sampling, seed 1, up to NTOK tokens). |
| `cmp292.sh` | Full comparison at the 292 W power cap: own vs upstream vs brew on all models. |

## Model sweeps

| Script | What it is for / what it measures |
|---|---|
| `msweep.sh` | llama-bench pp512/tg128 at d0 and 16k (q8_0 KV, FA) for every model in `models.txt`, own vs upstream, CUDA and Vulkan. |
| `bestsweep.sh` | `bestsweep.sh OUT [cuda\|vk]`: per model and backend KV type x ubatch -> pp2048, tg128, tg128@16k. Source of the `best-commands.md` numbers. |
| `final-chain.sh` | Runs `bestsweep.sh` for CUDA and Vulkan back to back. |
| `chain-new.sh` | Waits for a sweep to finish, then runs `bestsweep.sh` for the newly added models. |
| `verify.sh` | Runs every command line of `best-commands.md` and checks that the server starts, fits VRAM and answers. |
| `verify-new.sh` | Same for the newly added models (Laguna, LFM2.5, Muse-Glimmer, Devstral, Magistral). |
| `fit.sh` | `fit.sh`: reads `models.txt` lines `name\|hf\|maxctx`; finds the largest context that fits per KV type. |
| `fit2.sh` | Same with ub/b variants (`iq4_nl 128 256`, ...). |
| `depth-rocm.sh` | tg64 at depth 0 and 100000 for several models on ROCm0 (KV q8_0/iq4_nl, ub 512). |
| `depth-vk.sh` | tg64 at depth 0 and 100000 on Vulkan1 (B50) for a build dir. |
| `depth-vk-big.sh` | Large models at the deepest depth that fits, Vulkan1 (B50), iq4_nl KV, ub 256. |
| `depth-vk-g26.sh` | Gemma-4-26B-A4B IQ4_NL at depth 100000 on Vulkan. |
| `base-rocm-all.sh` | pp2048 + tg128 (d0) for every model that fits the 16 GB 6900 XT on ROCm0 (q8_0 KV, ub 512); baseline of the AMD rounds. |
| `loopab.sh` | Repetition A/B on Gemma-26B: the prompt is the source of the CUDA FA files (code review request), 3 seeds; reports zlib compression ratio and the share of repeated 8-grams (loop detector) per build/config. |
| `dl-drafts.sh` | Downloads the draft/MTP companion GGUFs (Gemma MTP, Qwen3.8 DFlash2, gpt-oss DFlash/EAGLE3). |
| `gen.py` | Regenerates the measured-speed table of `docs-dev/llama-server-perf/best-commands.md` from sweep output. |
| `tab.py` | Summarises a directory of `*.jsonl` run logs into one table. |
| `sweep-merged-3090.sh` | Every best-commands.md model (RTX 3090 section) on the merged build, CUDA and Vulkan: f16 KV, `-ub 2048`, pp2048 / tg128 / @16k in the `bestsweep.sh` line format (2026-11-25 results: `~/llama-bench-results/sweep-merged-3090.txt`). |
| `sweep-compare.py` | `sweep-compare.py NEW OLD`: percentage change per model/backend/column between two sweep files (e.g. merged sweep vs `bestsweep2.txt`). |
