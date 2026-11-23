# Kernel micro-benchmarks and tuning sweeps

Op-level micro-benchmarks and tuning sweeps (`test-backend-ops perf`), mostly from the per-card speedup rounds (Oct-Nov 2026). The sweep scripts either pass env knobs (`GGML_VK_TUNE_*`, `GGML_VK_FA_SCALAR_TUNE`) or **edit a source header/define and rebuild** (`gqasweep`, `lbsweep`, `unrollsweep`, `tcsweep`, `mqsweep`, `bnsweep`, `mmvq-tune`, `mvvar`): run them in a scratch worktree, they leave the file modified. Bandwidth scripts use 8 matrices so that the L2 cache does not hide the DRAM speed.

## Mat-vec / matmul micro-benchmarks

| Script | What it is for / what it measures |
|---|---|
| `vk-mmv.sh` | `env ... vk-mmv.sh LABEL`: Vulkan mat-vec times (us) for the model shapes (q4_K/q5_K/q6_K/q8_0; n=1,2,3) of the B50-era builds; used to compare env tuning knobs. |
| `mvb.sh` | `mvb.sh TYPES`: rebuilds `test-backend-ops`, then perf of the Qwen3.8 decode shapes (17408x5120, 5120x17408, n=1) for the given quant types (B50). |
| `mvvk.sh` | `mvvk.sh [TYPES] [N]`: Vulkan mat-vec GB/s on the Qwen3.8 shapes (8 matrices from VRAM so the cache does not help), reports achieved bandwidth vs bytes/weight. RTX 3090. |
| `mvvk2.sh` | `mvvk2.sh [TYPES]`: Vulkan mat-vec GB/s for n=1 (8 matrices) and n=2 (one matrix) on 17408x5120 and 5120x17408. |
| `mvcu.sh` | `mvcu.sh [TYPES]`: rebuilds the CUDA dev build and prints CUDA mat-vec GB/s on the Qwen3.8 shapes. |
| `mv8.sh` | `mv8.sh vk\|rocm [TYPES]`: cache-free mat-vec GB/s (8 matrices) for the Qwen3.8 shapes on the 6900 XT (uses `rxk.sh`). |
| `mvbw.py` | Converts the per-op times of a Vulkan perf-logger log (`vkprof.py decode1`) into GB/s per quant type using bits-per-weight. |
| `rxk.sh` | `rxk.sh vk\|rocm OP FILTER`: compact `test-backend-ops perf` on the 6900 XT (Vulkan1 or ROCm0); strips the noise columns. Base helper of several sweeps. |
| `mvvar.sh` | `mvvar.sh VAR...`: rebuilds the CUDA dev build with `MMVQ_XP_VAR=VAR` and measures tg of four models for each variant (MMVQ kernel variants). |
| `mmvq-tune.sh` | `mmvq-tune.sh NW RPB PF`: edits the Pascal MMVQ defines in `mmvq.cu`, rebuilds and measures (warps, rows per block, prefetch). |
| `mmq-sweep.sh` | `mmq-sweep.sh VAR cfg...`: sweeps the Vulkan MMQ tile spec-constants (`GGML_VK_TUNE_MMQ_INT_*`) on MUL_MAT q4_K/q5_K/q6_K/q8_0 at m=4096,n=512 (RDNA2/B50 tuning). |
| `mqsweep.sh` | `mqsweep.sh "NT OCC I J" ...`: ROCm MMQ tile sweep (threads, occupancy, I, J) by regenerating a header and rebuilding; prints TFLOPS for iq4_xs/q4_K at n=512. |
| `bnsweep.sh` | `bnsweep.sh BN...`: sweeps the experimental `XP_BN` tile column count in the Vulkan source, rebuilds and measures. |
| `moe.sh` | `moe.sh cu\|vk`: MoE expert mat-vec GB/s (MUL_MAT_ID, decode, only used experts' weights counted) for the shapes of GPT-OSS/Gemma/GLM/Nemotron. |
| `moepp.sh` | `moepp.sh cu\|vk`: MUL_MAT_ID at prefill size (n=512) for the model shapes: type, experts x used, m, k, us, TFLOPS. |
| `vk-mmvq-types.sh` | tg128 per quant type on Vulkan1 with MMVQ default vs `GGML_VK_DISABLE_MMVQ=1` (RDNA2 rule for n=1). |
| `quant-types-rocm.sh` | `quant-types-rocm.sh OUT [BIN] [TYPES]`: pp512+tg128 per quantization type on ROCm0 (requantized 14B, speed only). |

## Flash-attention sweeps

| Script | What it is for / what it measures |
|---|---|
| `fa-sweep.sh` | B50: split-k settings for decode FA (q8_0/q4_1/q4_0/iq4_nl; nb=1,2), base and scalar path, through env knobs. |
| `fa-cfg.sh` | B50: per KV type decode/verify FA (kv=20736, nb=1,2,3) for candidate configs; prints label, nb, type, us. |
| `fa-sweep-amd.sh` | `fa-sweep-amd.sh FILTER`: RDNA2 FA prefill tile sweep (`GGML_VK_FA_SCALAR_TUNE=Br,Bc,rows,wg,occ`) per K type on the 6900 XT. |
| `fabench.sh` | Decode FA on ROCm0 for the Qwen3.8 (gqa 6, kv 33280) and Qwen3.5-9B (gqa 4, kv 20736) shapes. |
| `fa512.sh` | hd512 gqa8 decode FA perf (Gemma-4 global-layer shape) on CUDA. |
| `fa-us.py` | Filter: turns `FLASH_ATTN_EXT(...)` perf lines on stdin into `hsk kv nb type us` rows. |
| `gqasweep.sh` | CUDA vec FA GQA mode sweep: regenerates `fattn-vec-exp.h` with `FA_VEC_GQA_NC`/`FA_VEC_GQA_KQ` pairs, rebuilds, measures hkv=4 kv=33280 nb=1. |
| `lbsweep.sh` | CUDA vec FA `__launch_bounds__` min-blocks sweep (1,3,4) via sed on `fattn-vec.cuh`. |
| `unrollsweep.sh` | CUDA vec FA KQ/V unroll factor sweep (`FA_KQU:FA_VU` pairs). |
| `tcsweep.sh` | ROCm FA tile sweep (`TC_NT,TC_OCC,TC_FA,TC_K` header + rebuild) for the causal f16 prefill case. |
| `qmma.sh` | Rebuilds the CUDA dev build, runs the perf of the quantized-MMA decode FA, then the FA tests. |
| `t1200fa.sh` | Prefill FA micro (hd64/128/256, f16/q8_0) on the T1200 (Vulkan0, causal), to compare Turing numbers. |

## Mesa / driver A/B

| Script | What it is for / what it measures |
|---|---|
| `mesa-suite.sh` | `mesa-suite.sh LABEL`: Mesa A/B on the B50 with FROZEN binaries (copies in `~/llama-bench-results/frozen`); run once before and once after a Mesa upgrade; results in `mesa-LABEL/`. |
