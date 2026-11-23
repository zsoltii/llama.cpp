# Measurement scripts

All the throw-away measurement, A/B, sweep and validation scripts of the fork work, kept so that a new round (a new card, a new rebase, a new topic branch) starts from a working chain instead of a rewrite. They are **snapshots of what was run**, not a polished suite: the maintained, generic tools are in `../llama-server-perf/bench/` (server bench, loop test, KLD/MC/wiki-QA eval, Vulkan profile, `validate.sh`). The scripts here were recovered from the session transcripts on 2026-11-23, so a few small ones that were never written to a file (one-line `for` loops) are not included.

| Directory | Content |
|---|---|
| [`pr-branches/`](pr-branches/README.md) | Build, test and base-vs-branch A/B of the `speedup-pr-20261119-*` upstream-PR branches; one family of scripts per card (3090 `v3090-*`, B50 `b50-*`, 6900 XT `amd-*`, HIP/CUDA `run-*`/`cuda-*`) |
| [`kernel-sweeps/`](kernel-sweeps/README.md) | `test-backend-ops perf` micro-benchmarks (mat-vec, MMQ, MoE, flash attention) and tile/knob sweeps |
| [`gpu-profiling/`](gpu-profiling/README.md) | Perf-logger parsers, Nsight wrappers, GPU/CPU utilisation sampling |
| [`model-benchmarks/`](model-benchmarks/README.md) | `llama-bench`/server speed per card, depth, KV type, model; `best-commands.md` sweeps |
| [`validation-rounds/`](validation-rounds/README.md) | Per-card accuracy + speed + robustness chains, cancel/cache fuzzers |
| [`bge-m3/`](bge-m3/README.md) | Embedding load tests and accuracy comparisons |
| [`tools/`](tools/README.md) | VRAM ballast, the perf-only test-case patch, result parsers |

Every directory has a README with one row per script: what it is for and what it measures.

## Conventions the scripts rely on

- **Where things live** (all next to the repo, under `~/IdeaProjects/`):
  - worktrees `llama.cpp-upstream` (origin/master, CUDA base), `llama.cpp-pr-vk-base` (Vulkan base + the perf patch), `llama.cpp-pr-hip` (HIP base + topic builds), `llama.cpp-pr` (CUDA/HIP branch builds), `llama.cpp-pr-vkc` (per-topic Vulkan builds), `llama.cpp-pr-prep` (rebase/compose, detached HEAD);
  - results go to `~/llama-bench-results/` (logs named after the script, e.g. `v3090-perf.log`); models in `~/.cache/huggingface/hub` (and `~/pr-test-models` for requantized files).
- **Scratch dir:** the scripts write temporary files, build logs, `models.txt`, the ballast binary and similar to `$SCRATCH` (default `/tmp/bench-scratch`). Inputs expected there by some scripts:
  - `models.txt`: one GGUF path per line (`msweep.sh`, `util.sh`, `mvvar.sh`, `seq.sh`);
  - `model.txt`: a single GGUF path (`base3090.sh`, `nsysdepth.sh`);
  - `ppl-corpus.txt`, `wiki.test.raw`: plain text for `llama-perplexity` (wikitext excerpt);
  - `code-ctx.txt`, `code-task.txt`: the ~17k-token code prompt of `cmdbench.sh`;
  - `ballast/ballast`: built from `tools/ballast.c`.
- **Cross references** between scripts use `$BS/<directory>/<script>`; `BS` is set at the top of each script that needs it, so the tree can be moved. Paths to the user's home use `$HOME`. The Python files still contain absolute `/home/zsoltii/...` paths.
- **Card selection:**
  - Vulkan: `GGML_VK_VISIBLE_DEVICES=<index>` (the card then appears as `Vulkan0`); the index changes with the eGPU in the slot (check with `llama-bench --list-devices`: 3090 and 6900 XT = 1, B50 = 1 or 2).
  - CUDA: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<index|UUID>`; the 3090 is `GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92`.
  - HIP: `ROCm0`. Conda env `llama-cuda` for CUDA builds (`source ~/anaconda3/bin/activate llama-cuda`, `CPATH` = NVML headers in `../llama.cpp-pr-nvml`).
- **Interleave** base and branch runs and repeat: first runs and prefill micro-benchmarks are noisy (3090 +-10-20 %). Every "regression" that was later found to be noise came from a single sequential run.
- **Chains wait for each other** with `until grep -q SOMETHING-DONE log; do sleep ..; done`. Never overlap GPU jobs.

## Rules that cost us a card or a day

- **Never kill, `timeout` or `TaskStop` a running GPU job on the eGPUs** (RX 6900 XT, B50): the card can fall off the bus; the user has to replug it. Narrow tests with an exact `-p` filter instead, and wait.
- The 6900 XT Vulkan `MUL_MAT_ID` `iq4_nl` case `m=2816,n=512,k=704` hangs RADV: do not run it.
- After every recomposition of a combined branch, **compile it** (an auto-merge once produced a duplicate declaration), and always HIP-build CUDA topics (the CUDA build does not catch host/device overload mistakes).
- `llama-bench` results of the first run after a card swap or after a build are not reliable; the scripts therefore run `-r 2/3` and are repeated.
- Do not use `pkill -f <pattern>` in a script that contains the pattern itself (it kills the shell).
