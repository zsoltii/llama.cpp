# Profiling and utilisation

Profiling and analysis helpers: Vulkan perf-logger parsers (the maintained `vkprof.sh/py/step.py` are in `docs-dev/llama-server-perf/bench/prof/`), Nsight Compute/Systems wrappers (conda env `ncu`), GPU/CPU utilisation sampling and a coopmat query tool.

## Perf-logger analysis

| Script | What it is for / what it measures |
|---|---|
| `opsum.py` | Sums `GGML_VK_PERF_LOGGER` blocks per op over all decode graphs (blocks without n>=16 matmuls). |
| `opclass.py` | Classifies the decode time of a perf-logger log into mat-vec (with achieved GB/s from bits-per-weight), attention, norm/elementwise; prints dispatch count and bytes. |
| `lastblk.py` | Prints the ops of one perf-logger block (default: the last) sorted by time. |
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
