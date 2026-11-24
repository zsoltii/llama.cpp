# Profiling and utilisation

Profiling and analysis helpers: Vulkan perf-logger parsers (the maintained `vkprof.sh/py/step.py` are in `docs-dev/llama-server-perf/bench/prof/`), Nsight Compute/Systems wrappers (conda env `ncu`), GPU/CPU utilisation sampling and a coopmat query tool.

## Perf-logger analysis

| Script | What it is for / what it measures |
|---|---|
| `opsum.py` | Sums `GGML_VK_PERF_LOGGER` blocks per op over all decode graphs (blocks without n>=16 matmuls). |
| `opclass.py` | Classifies the decode time of a perf-logger log into mat-vec (with achieved GB/s from bits-per-weight), attention, norm/elementwise; prints dispatch count and bytes. |
| `lastblk.py` | Prints the ops of one perf-logger block (default: the last) sorted by time. |
| `prof-merged-rocm.sh` | `prof-merged-rocm.sh [model...]`: `GGML_CUDA_OP_PROF=1` per-op/type/batch-class tables of the merged `speedup` HIP build (`build-hip-merge`) at depth 0 and 8192, decode and prefill. Only unfused nodes show up (fused groups are not timed); `GGML_CUDA_OP_PROF_SHAPES=1` adds the matmul shapes. |
| `hip-decode-switches.sh` | A/B of the HIP decode switches (`GGML_CUDA_DISABLE_FUSION`, `..._GRAPHS`, `..._ROPE_CONCAT`, ...) on the decode models. |
| `fusion-switches-summary.sh` | tg128/pp512 with the Gemma-era fusion switches OFF vs ON (interleaved) on the HIP and Vulkan merge builds for Gemma-4-26B, GLM-4.7-Flash REAP and Qwen3-14B. Usage `[hip] [vk] [cuda]`. Result 2026-11-24: Gemma tg +4.8 % HIP / +3.6 % Vulkan / +3.5 % CUDA (3090: 144.3 -> 149.4), GLM +2.2 % on CUDA and unchanged elsewhere, Qwen3-14B unchanged (see `~/llama-bench-results/fusion-switches-summary.log`). |
| `ab-env.sh` | `ab-env.sh <llama-bench> <model> <ENVVAR> [rounds] [llama-bench args]`: interleaved (A B / B A) A/B of one env switch, prints every run and the mean of each side. Used for all the Gemma fusion switches (`GGML_CUDA_DISABLE_NORM_SCALAR_FUSION`, `GGML_VK_DISABLE_RMS_NORM_SCALE_MUL`, ...). Keep rounds * (-r) small: a call longer than 10 minutes is moved to the background by the harness. |
| `prof-models-rocm.sh` | `prof-models-rocm.sh [model...]`: `GGML_CUDA_OP_PROF=1` per-op breakdown for pp512 and tg64 of each model on ROCm0. |

## GPU/CPU utilisation

| Script | What it is for / what it measures |
|---|---|
| `util.sh` | Per model and backend: GPU SM %, memory-controller %, power and process CPU % during pp and tg (via `nvidia-smi dmon`), plus t/s. Answers 'is the GPU busy?' (see the TODO about GPU underuse). |
| `bw.py` | Host memory-bandwidth test (numpy, multiple processes with a barrier): the ceiling for CPU-offloaded layers. |

## Nsight (CUDA)

| Script | What it is for / what it measures |
|---|---|
| `ncustall.sh` | `ncustall.sh FILTER`: ncu stall-reason shares of the FA kernel (warp-state sampling). |
| `ncufull.sh` | `ncufull.sh FILTER OUT`: full ncu profile of one FA launch; greps DRAM throughput, IPC, issue slots, occupancy, registers, smem. |
| `ncustep.sh` | `ncustep.sh DEPTH SKIP COUNT OUT`: per-kernel GPU time of COUNT launches of llama-bench decode at DEPTH. |
| `nsysdepth.sh` | `nsysdepth.sh DEPTH TAG`: nsys kernel trace of llama-bench tg64 at DEPTH, summarised per kernel. |
| `seq.sh` | `seq.sh MODELKEY [N]`: nsys trace of a model's CUDA decode, prints the ordered kernel sequence of one stretch (launch-gap / fusion analysis). |

## Device queries

| Script | What it is for / what it measures |
|---|---|
| `q.c` | Small Vulkan program that lists the cooperative-matrix (coopmat) shapes/types of the device (what the driver exposes for FA/MMQ). |
