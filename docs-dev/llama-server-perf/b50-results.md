# Intel Arc Pro B50 (Vulkan2) — llama-server speedup, Qwen3.5-9B-MTP

## Environment

- GPU: Intel Arc Pro B50 (BMG G21, Xe2), 16 GB, Mesa ANV + xe kernel driver (Fedora 44).
- **Thunderbolt eGPU**: the B50 sits in a TB dock (PCIe 3.0 x4 to the dock).
  There is **no ReBAR**; the host-visible VRAM window is 256 MiB, and its heap budget has ~2 MiB free at startup.
- CPU: i7-11850H (16 threads), 31 GB RAM. Other GPUs: Intel UHD (Vulkan0), NVIDIA T1200 (Vulkan1).
- Reference: brew `llama-server` 0.7.0 (build 11669, Vulkan).
- Model: `unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL` (+ mmproj), 128k ctx, q8_0 KV, FA on.
- Coopmat shapes on the B50: only **M=8 N=16 K=16** (f16/bf16), int8: 8x16x32.

## Measurement protocol

- `~/llama-bench-results/bench.py`:
  - server restart per config, warm-up, temp=0, `cache_prompt=false`, thinking off, medians;
  - output hash (determinism);
  - a 1 s monitor: GPU busy % from the xe fdinfo cycles, GPU MHz, VRAM, process and system CPU.
- Corpus (`~/llama-bench-results/corpus/`):
  - `story` = a short Hungarian story request, 1024 generated tokens;
  - `wiki` = the Roman Empire Wikipedia article (99.7 KB, 20 726 tokens) + an analysis request, 512 tokens.
- Kernel level: `~/llama-bench-results/kbench.py` and `test-backend-ops perf` (Qwen3.5 shapes).

## Reference (brew)

| config | story pp | story tg | wiki pp | wiki tg | acceptance (story/wiki) |
|---|---|---|---|---|---|
| no MTP | 306 | 25.6 | 423 | 18.3 | – |
| MTP n=1 | 238 | **27.6** | 376 | **19.6** | 0.58 / 0.73 |
| MTP n=2 | 234 | 27.6 | 376 | 16.9 | 0.47 / 0.55 |
| MTP n=3 | 234 | 24.5 | 377 | 16.8 | 0.34 / 0.46 |
| MTP n=4 | 213 | 19.9 | 375 | 11.5 | 0.25 / 0.39 |

All with `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`; without it, MTP gives **2.5 tok/s** (see below).
Reference command: the user's command + `--spec-type draft-mtp --spec-draft-n-max 1 -ctkd q8_0 -ctvd q8_0`.

## Findings and fixes

1. **Small BAR → compute buffers in system memory.**
   - The backend asked for the device-local + host-visible type; the window filled up and the driver put the rest into sysmem.
   - The GPU then read it over TB (mat-vec 2–5 GFLOPS).
   - Fix (`ggml-vulkan.cpp`): if the host-visible device-local heap is < VRAM/2, use device-local memory only. `GGML_VK_ALLOW_SMALL_BAR_VIDMEM` switches this off.
   - 10× with MTP.
2. **Deferred MTP catch-up** (`LLAMA_MTP_DEFER_CATCHUP=1`, existing): one decode fewer per step, ~+5%.
3. **Backend sampling** (`-bs`): no 2 MB logit readback over TB.
   - post_decode 3.5 → 0.75 ms, ~+9% tg, output bitwise identical.
   - The pp of short prompts drops (238 → 167) — to be investigated.
4. **FA split-k** (decode/verify):
   - The old heuristic gave ~2 WG per core, i.e. 32 workgroups on the B50: latency-bound (q8_0 KV 20k: 24 GB/s).
   - New, vendor-neutral: 16 WG per core, but each split gets at least 256 keys (`GGML_VK_FA_WG_PER_CORE`, `GGML_VK_FA_MIN_KV_SPLIT`).
   - FA nb=1/2/3: 2.1× / 2.3× / 3.1×.
5. **FA coopmat1 with 8x16x16**: the shader only knew 16x16x16, so prefill FA ran on the scalar path on Intel Xe2.
   - The shader now takes the M size from the device through the `FaCmM` spec constant (16 = unchanged NVIDIA/AMD code).
   - Prefill FA (512 × 8.7k): f16 65 → 21.6 ms, q8_0 80 → 29 ms.
   - `test-backend-ops -o FLASH_ATTN_EXT`: 5368/5368 OK.
6. Diagnostics: `GGML_VK_FA_DEBUG=1` (FA path/split, coopmat shapes); the perf logger also prints the shape of GET_ROWS/ARGSORT/TOP_K.
7. **`-bs` + short prompt (pp 238 → 175).**
   - Cause: every request calls `llama_set_sampler` (reset: nullptr, new task: a new chain).
     That triggers a full `sched_reserve()`: 63 ms, 3 graph_reserves + a new scheduler, and graph reuse is lost too.
   - Fix (`src/llama-context.cpp`): swapping the sampler only requests a check. It reallocates only when the structure of the chains (seq → sampler names) differs from the last allocated one.
   - The graph is rebuilt anyway because of the new sampler pointer (`can_reuse` compares pointers).
8. **Prompt checkpoint (recurrent state, 50 MiB) 106 ms → 39 ms.**
   - 64 ms of it was the page faulting of a fresh 50 MiB `std::vector`.
   - Fix (`common/common.cpp`): checkpoint buffers go back into a pool (max 512 MiB), and `update_tgt/dft` take from there.
   - The remaining 39 ms is the 48 readbacks over TB.
   - 7+8 together: story pp **175 → 294 tok/s** (ref 238).
9. **Uploading graph inputs (scheduler).**
   - Every user input (tokens, positions, mask, indices, s_copy …) and the output of the CPU split (token embedding) was a separate, blocking upload.
     That is 9 per draft = 1.7 ms and 12 per verify = 2.7 ms per step, while the GPU idles.
   - Fix (`ggml/src/ggml-backend.cpp`, backend-neutral): one sync per split; the inputs are copied into the backend's pinned host buffer and go up with `set_tensor_async`.
     On Vulkan this is a copy in the command stream, on CUDA an async pinned memcpy.
   - 2.6–2.8 ms → 0.3–0.4 ms per step. Can be switched off with `GGML_SCHED_SYNC_INPUTS=1`.
10. Did not work out:
    - Br=32 in the coopmat1 FA (more queries per workgroup for K/V reuse): slower on Xe2 (f16 21 → 38 ms, occupancy);
    - n=2/3 drafts (the draft LM head costs 4.3 ms per step).

## KV types — FA kernel (µs, B50, after finding 4, before 5)

| type | decode nb=1 | nb=2 | nb=3 | prefill 512@8.7k |
|---|---|---|---|---|
| f16 | 584 | 1280 | 1839 | 64 995 |
| q8_0 | 978 | 1533 | 2301 | 80 457 |
| q5_1 | 642 | 1230 | 1824 | 80 761 |
| q5_0 | 946 | 1637 | 2295 | 96 656 |
| q4_1 | **538** | **1015** | **1499** | 69 181 |
| q4_0 | 733 | 1193 | 1736 | 76 791 |
| iq4_nl | 767 | 1405 | 2230 | 94 772 |

Hardware paths:
- decode: q4_0/q4_1/q5_0/q5_1/q8_0 K → int8 dot (DP4A);
- prefill: XMX coopmat (after finding 5);
- iq4_nl: LUT, no acceleration.

There is no q6 KV type in llama.cpp.

## Own build — best so far (MTP n=1, q8_0 KV, defer + `-bs`, up to finding 4)

| | ref | own | |
|---|---|---|---|
| story tg | 27.6 | 32.9 | +19% |
| wiki tg | 19.6 | 25.5 | +30% |
| wiki pp | 376 | 386 | +3% (before finding 5) |

## Own build v3 (findings 1–5, MTP n=1, defer + `-bs`) — KV type grid (server)

| KV (target+draft) | story pp | story tg | wiki pp | wiki tg | acceptance story/wiki | peak VRAM |
|---|---|---|---|---|---|---|
| q8_0 | 175 | 32.3 | **604** | 26.7 | 0.59 / 0.72 | 9.5 GB |
| f16 | 171 | 33.1 | **605** | **31.5** | 0.58 / 0.76 | 11.5 GB |
| q4_1 | 181 | 32.8 | 579 | 27.8 | 0.62 / 0.74 | 8.4 GB |
| q4_0 | 166 | 33.0 | 568 | 28.3 | 0.63 / 0.78 | 8.3 GB |
| q5_1 | 170 | 32.7 | 542 | 27.6 | 0.62 / 0.77 | 8.7 GB |
| iq4_nl | 177 | 33.4 | 553 | 27.8 | 0.65 / 0.78 | 8.3 GB |

- Every run is deterministic (2/2 identical hashes). GPU load: story ~82%, wiki ~91%.
- The KV type makes little speed difference: in tg the q4 types are ~+5% over q8_0, in pp −4…−10%.
- **f16 is the fastest at long context** (wiki tg +18% over q8_0), at the cost of +2 GB VRAM.
- The quality cost (KLD) is still to be measured.

## Own build v4 (findings 1–9, q8_0 KV, MTP n=1, defer + `-bs`)

| | ref (brew) | v3 | **v4** | v4 vs ref |
|---|---|---|---|---|
| story pp | 238 | 175 | **294** | +24% |
| story tg | 27.6 | 32.3 | **33.5** | +21% |
| wiki pp | 376 | 604 | **598** | +59% |
| wiki tg | 19.6 | 26.7 | **27.2** | +39% |

- The output is bitwise identical to v3 (story and wiki hashes). GPU load: story 82 → 89%, wiki 93%.
- One MTP step (story): draft 8.2 ms + verify 38.1 ms + other ~1.3 ms = 47.6 ms, 1.6 tokens per step.
- MTP n=2: 31.7 / 26.9, n=3: 28.8 / 23.8 (story / wiki tg) → n=1 stays.

## Accuracy level 1 — KL divergence (wikitext-2, 6×4096 tokens)

Reference: brew, f16 KV (PPL 6.6991 ± 0.151). Every run uses the same 24k tokens, `-fa on`, B50 (`~/llama-bench-results/eval/kld.sh`).

| build / KV | PPL | Mean KLD | 99.9% KLD | Max KLD | RMS Δp | same top-1 |
|---|---|---|---|---|---|---|
| brew q8_0 | 6.6972 | 0.00040 | 0.0113 | 0.52 | 0.62% | 99.03% |
| **own q8_0** | 6.6911 | 0.00044 | 0.0189 | 0.26 | 0.67% | 98.67% |
| own f16 | 6.6928 | 0.00042 | 0.0155 | 0.37 | 0.63% | 98.93% |
| own q5_1 | 6.7028 | 0.00329 | 0.0845 | 12.8 | 1.58% | 98.21% |
| own q4_0 | 6.7102 | 0.00510 | 0.397 | 6.9 | 1.96% | 96.92% |
| own q4_1 | 6.7158 | 0.00510 | 0.266 | 15.1 | 1.97% | 97.06% |
| own iq4_nl | 6.7094 | 0.00584 | 0.260 | 17.9 | 2.00% | 97.34% |

- The own build (XMX coopmat FA, split-k, input staging) is **as accurate as brew**.
  The difference between own f16 and brew f16 (KLD 0.0004) comes from a different floating-point summation order; it is as large as the whole cost of q8_0 KV.
- KV quantization:
  - q8_0 is practically lossless;
  - q5_1 has ~8× and the 4-bit types ~12–14× larger KLD, plus rare but large single deviations (max KLD 7–18). These can steer the output during long generations.
  - Recommendation: q8_0, or f16 if VRAM allows (see the v3 table: f16 is the fastest at long context).

## Accuracy level 2 — multiple choice (llama-perplexity, log-likelihood)

The same task set (fixed seed) for every run (`~/llama-bench-results/eval/mc.sh`).
The server cannot measure this (it does not return prompt-token logprobs), but the compute path (FA, matmul, KV quantization) is the same ggml/Vulkan code.

Note: `llama-perplexity` allocates an n_ctx × n_vocab float buffer. With the 248k vocabulary `-c 2048 -np 16` = 32 GB → OOM.
So tasks with more than 4 answers (TruthfulQA, ARC) run with `-c 256 -np 16`.

| | HellaSwag (400) | Winogrande (600) | TruthfulQA mc1 (300) | ARC-C (299) | MMLU (300) |
|---|---|---|---|---|---|
| brew q8_0 | 78.0 | 72.0 | 32.3 | 50.5 | 42.7 |
| **own q8_0** | 78.0 | 72.3 | 32.3 | 50.5 | 43.0 |
| own q4_1 | 78.5 | 72.2 | 31.7 | 50.2 | 43.7 |

Statistical error ±1.8–2.9 points → no measurable difference.

## Accuracy level 3 — generative, with the real server config (MTP n=1, q8_0 KV, 128k, thinking off)

Tools:
- `~/llama-bench-results/eval/server_eval.sh`: lm-eval 0.4.13, `llama-eval` conda env, local-chat-completions, temp 0.
- `wiki_qa.py`: the full Roman Empire article in context.
  - 25 questions answerable from the article;
  - 5 that the article cannot answer (expected: NOT_IN_TEXT → hallucination test).

| | wiki QA | wiki: does not invent an answer | NQ-open (300, 5-shot) | GSM8K (150, 5-shot) flex/strict | IFEval (150) prompt strict/loose |
|---|---|---|---|---|---|
| brew ref | 25/25 | 5/5 | 23.0 | 86.0 / 83.3 | 85.3 / 89.3 |
| **own v4** | 25/25 | 5/5 | 22.7 | 85.3 / 83.3 | 85.3 / 88.7 |

Paired comparison (same tasks):

| task | identical output | result flips |
|---|---|---|
| NQ-open | 288/300 | 1 |
| GSM8K | 99/150 | 5 (3 for brew, 2 for own) |
| IFEval | 32/150 (long answers) | 6 (3–3) |

- The flips are symmetric: greedy decoding diverges on single near-tie tokens (KLD ~0.0004). There is no quality loss.
- The wiki QA takes 55 s on the own build vs 96 s (faster pp + tg).

Note: NQ-open 0-shot in chat mode scores 0 points, because the model answers in full sentences and exact match fails.
So it runs 5-shot multiturn with a short-answer system prompt.

## Tests

- `test-backend-ops -o FLASH_ATTN_EXT` (B50, v4): 5368/5368 OK.
- `test-llama-context` (`GGML_SCHED_DEBUG_REALLOC=1`, Vulkan) and `test-backend-sampler` (`get_sub_batch`) **fail the same way on the unmodified HEAD**, so the changes do not cause them.

## NVIDIA GTX 1080 Ti (Pascal, Thunderbolt, Vulkan2) — 2026-10-27

Driver: 580.178.04 closed module (RPM Fusion `580xx`). The 615 branch only ships the open module, which cannot handle Pascal without GSP.
Device: fp16: 0, matrix cores: none, int dot: 1, 48 KB shmem, BAR 246 MiB → the small-BAR detection (finding 1) kicks in here too.

Fixes (bugs in the original llama.cpp, they also show up on the unmodified HEAD):

11. **Scalar FA GPU fault (Xid 13, `SKEDCHECK18_L1_CONFIG_TOO_SMALL`) → the process waits forever.**
    - On NVIDIA, K/V shmem staging is always on for hsk < 256. Without fp16 (fp32 FLOAT_TYPE) the tile is 50 KB > 48 KB at hsk=192.
    - The size check does not even run for decode, and it only halves block_rows (the tile depends on Bc).
    - Fix: if it does not fit, staging is switched off (it reads from global memory). Unchanged on fp16 devices.
12. **block_rows halved from 1 to 0** (n_rows=1, n_kv ≥ 1024, does not fit) → `wg_denoms > 0` assert. Now it only halves when > 1.
13. `GGML_VK_PERF_LOGGER` + input staging (finding 9): assert, because compute_ctx already contains the async uploads.
    Instead of the assert, the first timestamp now goes in after the uploads.

`test-backend-ops` (full, 1080 Ti): 21161/21161 OK.

| | story pp | story tg | wiki pp | wiki tg | acceptance |
|---|---|---|---|---|---|
| brew, no MTP | 137 | 42.3 | 275 | 32.8 | – |
| brew, MTP n=1 (ref) | 180 | 39.6 | 253 | 32.1 | 0.57 |
| **own v4** (defer + `-bs`) | 163 | **42.7** | 256 | **38.2** | 0.60 |

- GPU 97% busy, average 178 W (max 278 W), max 78 °C, 1911 MHz.
- Pascal is compute-bound: with MTP brew is slower than without it. The own build's wiki tg is +19% over the ref.
- llama-bench: pp512 374, pp512@d8192 291, tg64 44.9.
- pp512 breakdown: 98% is MUL_MAT (MMQ, q8_1 + DP4A) at q4_K 6.7 and q5_K/q6_K 4.3–5.0 TOPS, a fraction of the int8 peak (~45 TOPS).

14. **Int MMQ tile on NVIDIA without tensor cores.**
    - The default `l` tile has 128 threads with 64–128 accumulators each → few active warps.
    - After a sweep: 512 threads, WM=WN=32, WMITER=2, TM=2, TN=1 (`l_warptile_mmq_int(_k)`, only for `NVIDIA && !coopmat_support`).
    - MUL_MAT 4096×512×14336: q4_K 11.1 → 5.6 ms, q8_0 12.1 → 7.3, q5_K 14.0 → 6.6, q6_K 13.6 → 6.7 ms. MUL_MAT test 2275/2275 OK.
15. **Scalar FA prefill without fp16.**
    - With fp32 FLOAT_TYPE the Br×Bc=16×32 tile spills registers.
    - Fix: for `!fp16 && n_rows > 8`, use a 16×16 tile, row_split 4, 128 threads (if the shmem fits).
    - 512 q × 8.7k keys: hsk=256 f16 48.5 → 21.4 ms, q8_0 56 → 25.5; hsk=128 q8_0 39 → 28; hsk=64 q8_0 37 → 15.5 ms.
    - In decode (1 row) Bc does not matter (64/32/16 ±3%), so it is unchanged.
    - The int8 MMQ FA path (without dequant) is slower here (59 vs 48 ms), so dequant stays.
    - FA test 5368/5368 OK.

llama-bench v5: pp512 **656** (374), pp512@d8192 **536** (291), pp512@d16384 449, tg64 45.0 / 42.2 / 38.9.

| 1080 Ti | story pp | story tg | wiki pp | wiki tg | acceptance |
|---|---|---|---|---|---|
| brew, MTP n=1 (ref) | 180 | 39.6 | 253 | 32.1 | 0.57 / 0.73 |
| own v4 | 163 | 42.7 | 256 | 38.2 | 0.60 / 0.73 |
| **own v5** (findings 14–15) | **307** | **43.7** | **467** | **38.4** | 0.62 / 0.73 |
| v5 vs ref | +71% | +10% | +85% | +20% | |

- story pp: the value of the 2nd run; the 1st run gave 104 because of warm-up.
- GPU 95%, average 232 W, max 295 W, max 79 °C.
- KLD against the B50 brew f16 reference, measured on the 1080 Ti: own v5 q8_0 0.0022, brew q8_0 0.0026 → same accuracy.
  The ~0.002 comes from the two devices' different compute paths: int8 MMQ vs coopmat.

## CUDA — GTX 1080 Ti (sm_61)

Toolchain: conda env `llama-cuda`:
- CUDA 12.9: version 13 no longer supports sm_61.
- GCC 14: nvcc 12 does not accept the system GCC 16.

Build: `build-cuda`, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="61;75;86"` (1080 Ti, 2080 Ti/T1200, 3090).
Comparison: upstream `de5122d87` CUDA build. `test-backend-ops` (CUDA0): 19051/19051 OK.

llama-bench (q8_0 KV), upstream / own: pp512 980 / 966, pp512@d8192 778 / 764, tg64 41.0 / 41.0.
1–4 token batches (own): CUDA pp1 40.7, pp2 76, pp3 106, pp4 127 t/s vs Vulkan 45, 69, 83, 92 → the CUDA verify batch is cheap.

16. **The user's command + MTP on CUDA: `-fit` only puts 31/34 layers on the GPU** (34/34 without MTP or on Vulkan).
    - Cause: the CUDA FA allocates the f16 copy of the quantized K/V in the compute buffer (`ggml_cuda_flash_attn_ext_get_alloc_size`, for the TILE/MMA kernels), for the whole context: ~0.5 GB per context at 128k.
    - Compute buffer CUDA vs Vulkan: main 689 vs 229 MiB, MTP 681 vs 171 MiB.
    - With the default 1 GB fit margin, 3 layers (weights + recurrent state) go to the CPU → CPU splits, 13 spinning CPU threads, story tg 34 (40 without MTP).
    - It actually fits: full offload is 10.46 / 11.26 GB.
    - `-fitt 512` → 34/34; `-ctkd f16 -ctvd f16` → MTP compute 681 → 169 MiB, but only 33/34.
17. **Fix: chunked K/V f16 conversion in the CUDA FA** (`fattn-common.cuh`, `fattn.cu`).
    - How it works:
      - The TILE and VEC kernels (parallel_blocks, no stream-k) convert and process the quantized KV in 64 MiB chunks (Qwen3.5-9B: 16384 rows).
      - Every chunk runs with ≥2 parallel blocks.
      - A new `flash_attn_combine_kv_chunk` kernel merges the partial results (VKQ, KQ max/sum) into the running result in dst; the last chunk normalizes.
      - The sinks only apply to the first chunk, and the mask is shifted per chunk.
    - Result:
      - The compute buffer only reserves one chunk of f16 space: CUDA0 compute 689 → 253 MiB.
      - The fit projects 8284 MiB against 11017 MiB free → **the user's command gets 34/34 unchanged**.
    - The MMA (Turing+, stream-k) and sparse paths are unchanged (still to do for the 2080 Ti/3090).
    - `GGML_CUDA_FA_KV_CHUNK_MB` overrides the chunk size (0 = off).
    - Correctness: `test-backend-ops` full CUDA 19051/19051; FLASH_ATTN_EXT with 256-row chunks (`GGML_CUDA_FA_KV_CHUNK_MB=0.0001`) 4040/4040.
    - Cost (FA prefill, kv=8704, nb=512, q8_0, us/run; no chunks / 8 MiB / 2 MiB):
      - hsk256 16612 / 17981 / 22013;
      - hsk128 14793 / 17247 / 22699.
      That is ~0.3 ms fixed cost per chunk; with 64 MiB chunks (≥16k rows) ~1%. No change with f16 KV (no conversion).

| CUDA 1080 Ti, MTP n=1, `-fitt 512` | story pp | story tg | wiki pp | wiki tg |
|---|---|---|---|---|
| upstream | 472 | 49.7 | 667 | 42.3 |
| own (defer + `-bs`) | 499 | 51.9 | 662 | 44.2 |
| own + chunked FA, default fit (34/34, without `-fitt`) | 501 | 52.1 | 663 | 43.5 |
| + Pascal mmvq (18) | 505 | 53.7 | 666 | 44.5 |
| **+ Pascal FA GQA (19), final** | **506** | **53.2** | **677** | **45.1** |
| (default fit, 31/34 layers) upstream / own | 231 / 220 | 31.7 / 34.0 | 507 / 505 | 25.1 / 26.0 |
| (no MTP, upstream) | 525 | 40.0 | 726 | 35.9 |

18. **Pascal mmvq parameters** (`mmvq.cu`, new `MMVQ_PARAMETERS_PASCAL` table, sm_60–69).
    - Settings: 4 warps / 2 rows per block for ncols_dst=1; 4 rows for 2–4 columns (MTP verify).
    - llama-bench tg128 41.1 → 42.1, pp2 76.8 → 77.9.
    - In an isolated kernel 4 rows per block is best (q6_K −9%), but on the fused gate/up path it is slower (tg 40.5), hence 2.
    - The L2 prefetch (after the DGX Spark pattern) is +15..+70% slower on Pascal.
    - `-DGGML_CUDA_MMVQ_PASCAL_{NW1,RPB1,RPB_SMALL}` overrides it.
19. **Pascal FA: GQA optimization at a GQA ratio of 4 in prefill too** (`fattn-tile.cuh`).
    - Until now it was off on Pascal for gqa ≤ 4 and more than 16 Q rows.
    - Measured: every [4,1] perf case −5..−10% (e.g. hsk256 kv8704 nb512 q8_0 16.3 → 15.1 ms); the rest unchanged.
    - gqa ≤ 2 and pre-Pascal keep the old behaviour.
    - pp2048@d16384 625 → 644 (upstream: 625).
    - KLD (wikitext, q8_0 KV) is bitwise identical to upstream CUDA. On short server prompts the KV split differs, so the greedy output may diverge.
20. **Under CUDA the GeForce runs in the P2 state: memory 5005 MHz vs Vulkan P0 5508 MHz** (−10% bandwidth).
    - This is most of the Vulkan 45 vs CUDA 42 tg gap; the kernels' efficiency relative to peak is similar (q4_K 12288×4096: CUDA 61%, Vulkan 66%).
    - No override on Pascal:
      - `nvidia-smi --cuda-clocks` / `-lmc` are Volta+ only;
      - tried as root (driver 580.178): `-lgc 1936,1936`, `-lmc 5505,5505` and `-ac 5505,1936` are all "not supported";
      - with `-pm 1` it still stays in P2 under load: SM 1911 MHz, memory 5005 MHz (tg256 42.8).
    - The Coolbits memory offset of `nvidia-settings` needs an X server (here: Wayland + headless eGPU), and it applies to the top P-state, not to P2.
    - For generation without MTP, Vulkan is the faster backend on Pascal.
      With MTP CUDA still wins, because the 2–3 token verify is cheap (pp2 78 vs Vulkan 69).
    - MTP draft length: n=1 is best (n=2: story 52.4 / wiki 44.8; n=3: 43.7 / 42.7).
    - `-ub 1024/2048` does not speed up prefill (945 / 944 / 928).

The outputs are bitwise identical (story/wiki sha upstream = own).
On Pascal CUDA is the faster backend (Vulkan v5: 307 / 43.7 / 467 / 38.4).

## NVIDIA RTX 2080 Ti (Turing, sm_75, Thunderbolt) — 2026-10-29

Same command, MTP n=1, defer + `-bs`.
- Vulkan: `-dev Vulkan2` (NV_coopmat2).
- CUDA: `CUDA_VISIBLE_DEVICES=1 -dev CUDA0`. Under CUDA it runs in P2 with 6800 MHz memory (Vulkan: P0 / 7000 MHz), only −3%.

| 2080 Ti | story pp | story tg | wiki pp | wiki tg |
|---|---|---|---|---|
| brew Vulkan, no MTP | 360 | 61.6 | 2061 | 54.6 |
| brew Vulkan, MTP n=1 (ref) | 562 | 69.2 ¹ | 1796 | 53.6 |
| own Vulkan v5 | 341 | 64.2 | 1827 | 58.8 |
| **own Vulkan (22–23)** | **690** | **74.1** | **1821** | **65.4** |
| upstream CUDA, no MTP | 1018 | 74.7 | 1949 | 65.5 |
| upstream CUDA, MTP n=1 (29/34 layers) | 187 | 19.3 | 723 | 16.6 |
| own CUDA + MMA chunking (34/34) | 973 | 95.3 | 1786 | 61.6 |
| **own CUDA + vec verify (21)** | **910–939** | **96.5–97.2** | **1773–1794** | **83.9–84.2** |

¹ In the story scenario brew generates different text (acceptance 0.91, repetitive text), so its story tg is not comparable.
In the quick test (acceptance 0.56 vs 0.62) brew gives 56.8 vs own 61.9.

21. **CUDA chunked FA on the MMA (stream-k) path too** (`fattn-mma-f16.cuh`, `fattn-common.cuh`, `fattn.cu`).
    - In chunk mode the kernel runs one block per tile.
      It writes the unnormalized tile + the KQ max/rowsum pair through the existing `needs_fixup` path.
    - `kv_chunk_mode` = meta buffer present + gridDim.x == number of tiles, which never happens in a normal launch.
    - The new `flash_attn_combine_kv_chunk_tiles` merges the chunks. The sparse variant (op_params[4] > 0) does not chunk.
    - 2080 Ti: target compute buffer 964 → 253 MiB, draft 681 → 245 MiB, 29/34 → 34/34 layers.
    - FA 4376/4376 (normal and with 256-row chunks).
    - ~0.1 ms per chunk (kv=8704, 256-row chunks: 2.99 → 6.78 ms; negligible at 64 MiB).
    - **Quantized KV + 2-token verify uses the vec kernel on Turing/Ampere too** (until now Ada+ only).
      The MMA path converts the whole KV to f16 on every call.
      FA kv=20736 nb=2 q8_0: 1266 → 279 us; pp2@d20480 83 → 120 t/s.
22. **CUDA FA iq4_nl K/V**: it was not supported until now (FA fell back to the CPU).
    - New: `vec_dot_fattn_vec_KQ_iq4_nl`, `dequantize_V_iq4_nl`, the f16 conversion (`dequantize_iq4_nl_pair`) and vec instances.
    - The default of `GGML_CUDA_FA_QUANTS` now contains every same-type KV pair (q4_0, q4_1, q5_0, q5_1, iq4_nl, q8_0, f16, bf16).
      Before, q4_1/q5_x got a slow f16 fallback.
    - FA (kv=20736, us, nb=1 / 2): f16 159/161, q8_0 219/287, q4_0 227/314, q4_1 203/311, q5_0 344/421, q5_1 313/407, iq4_nl 415/517.
    - (q6_0 is not an existing KV type.)
23. **Vulkan, NVIDIA Turing+ mat-vec**:
    - With 2–3 columns (verify) the fp K-quant shader with 4 rows is faster than MMVQ (`kq_batch_rm` = 4 by default).
      n=2: q4_K 12288×4096 108 → 76 us, q5_K 121 → 87, q6_K 248320×4096 1620 → 1476.
    - With 1 column and k > 4096 the fp shader is used too (q4_K 4096×12288 MMVQ 70 → 60 us).
    - **q4_K/q5_K shader** (vendor-neutral): the B sums of the min term are computed once instead of per row.
      q4_K n=2 −6..−10%, n=3 −5..−8%, n=1 −2..−3%; q5_K −1..−3%.
    - llama-bench pp2 101 → 129–135, tg128 68.6 → 70.4–70.8.
    - Vulkan FA: nb=2 ≈ 2× nb=1, because the GQA merge only merged the heads; separate workgroups read the whole KV for each token.
      kv=20736 q8_0 215 vs 418 us. → finding 24.
    - Vulkan pp2@d20480 GPU time is 21 ms: mat-vec ~12.9 ms, FA 3.3 ms, small ops (ADD/CPY/RMS_NORM/SCALE, 5–8 us each) ~4 ms.

24. **Vulkan FA: tokens × GQA heads in one workgroup** (`flash_attn.comp`, `ggml_vk_flash_attn`).
    - In the scalar shader, row r maps to token r / gqa and head r % gqa.
    - A workgroup handles gqa_T tokens (gqa_T·gqa ≤ the block's rows), so the tokens read the KV once.
    - Q, the mask, the output and the split_k partial results use per-row addressing; gqa_T = 1 keeps the old behaviour.
    - On by default (`GGML_VK_FA_GQA_TOKENS`, 1 = off), except coopmat1 (not measured) and sparse.
    - kv=20736, 2 tokens, us: f16 395 → 219, q4_0 415 → 245, q8_0 409 → 305, q4_1 462 → 302, q5_0 511 → 372, q5_1 492 → 473, iq4_nl 619 → 583.
      With 3 tokens iq4_nl goes 872 → 947; the others get faster.
    - FA 5368/5368, full Vulkan 21371/21371.
    - Server (MTP n=1): q8_0 story 76.3 → 79.2, wiki 66.4 → 73.4; q4_0 wiki 68.4 → 72.9.

KV types on the server (2080 Ti, MTP n=1, after findings 21–24; t/s story / wiki tg):

| KV | CUDA | Vulkan (before 24) |
|---|---|---|
| q8_0 | 97.9 / 85.3 | 76.3 / 66.4 |
| q4_0 | 95.6 / 84.7 | 74.4 / 68.4 |
| q4_1 | 96.3 / 84.3 | 79.1 / 67.2 |
| iq4_nl | 94.7 / 75.5 | 75.6 / 64.6 |
| q5_0 | 95.2 / 76.0 | 75.3 / 63.6 |
| q5_1 | 95.4 / 79.0 | 77.4 / 67.1 |
| f16 | 11 / 9 (does not fit: fit puts layers on the CPU) | did not start |

On Vulkan the first run with a new KV type spends ~5 s compiling shaders (story pp ~20 t/s); after that the driver loads them from its cache.
q6_0 is not an existing KV type.

## Accuracy level 4: repetition loops (infinite token repetition), 2026-10-29

**Why:** the user often got infinite repetition on long Hungarian stories, on both Vulkan and CUDA. Two patterns:
- "épp csak épp csak …";
- paragraph-sized blocks repeated over and over.

The question was whether the speedups (FA chunking, vec verify, Vulkan GQA merge, MTP defer, `-bs`) hurt the numerics or the sampling.

**What was done:** a dedicated test (`~/llama-bench-results/loop-test/`).
- `loop-test.py` starts the server with a given config, 128k context, q8_0 KV.
- It sends the user's two prompts with streaming, fixed seeds (1–6), up to 12000 tokens, with default sampling.
- It detects short-period loops on the fly and aborts the generation.
- `loop-score.py` scores afterwards: a run loops if the last 200 characters of the output occur at least 3 times in the last 12000 characters. This also catches paragraph-sized (~1100 character) periods.
- `loop-run.sh` runs the configs: cu-full, cu-mtp, cu-nomtp, up-nomtp, up-mtp, vk-full.

Prompts (Hungarian, verbatim from the user):
- p0: "tervezz meg egy 10000 szavas gyerekenek szóló mesét, amit később meg kell írnod" (plan a 10000-word children's story that you will write later)
- p1: "csinálj 10000 szavas mesét avgy hosszabbat" (make a story of 10000 words or longer)

**Result (2080 Ti, CUDA, loops / 6 runs):**

| config | sampling | p0 | p1 | p1 tg (t/s) |
|---|---|---|---|---|
| own CUDA, MTP n=1, defer + `-bs` | default (temp 0.8, top_k 40, top_p 0.95, min_p 0.05, no penalties) | 0/6 | 4/6 | ~99–106 |
| **unmodified upstream CUDA, no MTP** | default | 0/6 | **4/6** | ~72 |
| own CUDA, MTP n=1, defer + `-bs` | Qwen recommendation: `--temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5` | – | **0/6** | ~82 |

- The changes do not cause the repetition: the unmodified upstream without MTP loops just as often.
- It is the behaviour of the 9B Q4 model on long Hungarian text with penalty-free sampling.
  The upstream loops look just like the user's examples, e.g. "A toll a toll volt. A toll a toll volt. …".
- During loops the draft acceptance is high (~0.87 instead of the usual ~0.7), so tg is higher too (~105 t/s).
  This can distort bench numbers (see the ¹ note on the brew story result).
- Presence penalty 1.5 removes the loops and the text stays sensible. It also runs on the GPU with `-bs` (the penalties sampler supports the backend).
- Cost: the higher temperature and the penalty drop acceptance to ~0.6, and tg goes ~100 → ~82 t/s. Still faster than upstream without MTP (~72).
- **Recommendation:** add `--temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5` to the server command.
  If the web UI has its own sampling values set, set Presence penalty to 1.5 there.

**Speed with the loop-free sampling** (2080 Ti, 2026-10-29).
Measured with `bench.py` and `BENCH_SAMPLING=server`, using the Qwen recommendation above; median of 3 runs, seed = 1 + run, thinking off. t/s.

| | story pp | story tg | wiki pp | wiki tg |
|---|---|---|---|---|
| brew Vulkan, no MTP | 696 | 59.8 | 2055 | 54.6 |
| brew Vulkan, MTP n=1 | 582 | 52.0 | 1801 | 49.8 |
| original code, own Vulkan build, no MTP | 718 | 59.0 | 2123 | 54.2 |
| original code, own Vulkan build, MTP n=1 | 591 | 52.0 | 1856 | 51.1 |
| original code, CUDA, no MTP | 1035 | 70.6 | 1969 | 63.1 |
| original code, CUDA, MTP n=1 (does not fit, puts layers on the CPU) | 208 | 18.4 | 737 | 16.6 |
| own Vulkan, no MTP | 767 | **63.8** | 2062 | 57.5 |
| own Vulkan, MTP n=1, defer + `-bs` | 683 | 61.7 | 1821 | **58.4** |
| own CUDA, no MTP | 1100 | 70.6 | 1983 | 62.9 |
| **own CUDA, MTP n=1, defer + `-bs`** | 1034 | **77.6** | 1798 | **71.2** |

- In the original code MTP slows things down with this sampling (Vulkan: 59 → 52 tg).
- In the own build:
  - On CUDA MTP helps: +10% story, +13% wiki compared to running without MTP.
  - On Vulkan MTP gives no speedup: 61.7 / 58.4 with MTP, 63.8 / 57.5 without. pp is higher without MTP too, so on Vulkan with this sampling running without MTP is recommended.
- Without MTP:
  - On CUDA the own and the original code are identical (70.6 / 62.9 vs 70.6 / 63.1), because the CUDA changes target the MTP verify step.
  - On Vulkan the own build gives +8% story and +6% wiki tg, thanks to the Turing mat-vec settings (finding 23).
- wiki pp is ~10% lower with MTP than without, because the draft head also processes the prompt. The original code behaves the same (2123 → 1856).
- Compared with the greedy measurements (above: CUDA 97/85, Vulkan 79/73), tg is ~20% lower because the draft acceptance is ~0.6.

### Intel Arc Pro B50 with the loop-free sampling (evening of 2026-10-29)

The B50 is back in the eGPU slot (Vulkan2). The only CUDA device left is the laptop's T1200 (4 GB), which cannot hold the
~6 GB model, so there is no CUDA measurement.

Setup:
- Same protocol as on the 2080 Ti: `bench.py`, `BENCH_SAMPLING=server`, Qwen-recommended sampling, median of 3, thinking off.
- "Original code" = `master` at the fork's merge base (`63b4b303b`), built with Vulkan.
- "Workaround" = `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`. It is not needed by the own build (finding 1).

| B50, t/s | story pp | story tg | wiki pp | wiki tg | peak VRAM |
|---|---|---|---|---|---|
| brew, no MTP, as is | – | – | **crash** ² | **crash** ² | – |
| brew, no MTP, workaround | 345 | 27.0 | 424 | 19.1 | 8.8 GB |
| brew, MTP n=1, workaround | 301 | 29.7 | 380 | 20.0 | 9.6 GB |
| original code, no MTP, as is | 362 | 27.1 | **crash** ² | **crash** ² | 8.8 GB |
| original code, MTP n=1, as is | 83 | **3.1** | 155 | **3.2** | 9.3 GB |
| original code, no MTP, workaround | 351 | 27.2 | 438 | 19.1 | 8.8 GB |
| original code, MTP n=1, workaround | 321 | 29.4 | 391 | 19.7 | 9.6 GB |
| own, no MTP | 356 | 26.5 | **679** | 22.1 | 8.8 GB |
| **own, MTP n=1, defer + `-bs`** | 334 | **29.4** | 612 | **24.9** | 9.5 GB |

² **GPU job timeout → `ErrorDeviceLost`, the server aborts.**
- Symptoms:
  - It happens on the 20k-token wiki prompt, without MTP.
  - The kernel log shows `xe ... GT0: Timedout job ... in llama-server`, then `vk::DeviceLostError` from `waitForFences`.
  - It hits at the last 2048-token chunk of the prompt (brew: at 18–20k, original code: at 4–6k).
- Cause:
  - Without the workaround, the original code keeps the compute buffers in host-visible memory.
  - On a small-BAR eGPU that is mostly system RAM behind Thunderbolt (finding 1).
  - One prefill submit, the FA over the full context, then runs longer than the xe driver's job timeout, and the kernel kills the context.
- With MTP the original code does not crash, but it is ~9× slower (3 t/s) for the same reason.
- Both disappear with the workaround, and the own build is not affected (finding 1 detects small BAR and uses device-local memory).
- Raising the xe job timeout (sysfs, root) would only hide the symptom; the slowness stays.

Conclusions:
- **Long context:** the own build is clearly faster.
  - With MTP: wiki tg +24…+26% and wiki pp +57…+61% over brew/original with the workaround.
  - Without MTP: wiki tg +16%, pp +55…+60%.
  - This comes from the B50 FA fixes (findings 4–5) and the input staging (finding 9).
- **Short prompt (story):** own, brew and original code are on par (29.4–29.7 tg with MTP, 26.5–27.2 without).
  - With this sampling the draft acceptance is ~0.6, so the MTP gain on short context is only ~+10% everywhere.
  - Under greedy sampling (v4 table above) the own build was +21% on story tg; that gain came from the accepted drafts.
- **MTP pays off on the B50 with this sampling too** (own: story +11%, wiki +12% tg over no MTP), unlike on the 2080 Ti Vulkan.
  It costs ~10% wiki pp (the draft head processes the prompt as well).
- **As-is user experience:** the original code / brew without the workaround either crashes on long prompts or runs at 3 t/s with MTP. The own build needs no env var.

Recommended B50 command (loop-free sampling):
```bash
LLAMA_MTP_DEFER_CATCHUP=1 ./build-vk/bin/llama-server \
  -hf unsloth/Qwen3.5-9B-MTP-GGUF:UD-Q4_K_XL -c 128000 -fa on --parallel 1 -t 16 -tb 16 \
  -dev Vulkan2 --port 8080 -ctk q8_0 -ctv q8_0 \
  -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 1 -bs \
  --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5
```

### Upstream merge check on the B50 (2026-10-29 night)

`origin/master` (79 upstream commits, through `418f905a4`) merged into `speedup` without conflicts (merge `15acaa296`;
pre-merge state on branch `speedup-pre-merge-20261029`). Results on the B50:

| check | before merge | after merge |
|---|---|---|
| test-backend-ops (Vulkan0 = B50, full) | – | 21632/21632 |
| own MTP, loop-free sampling: story pp / tg, wiki pp / tg | 334 / 29.4, 612 / 24.9 | 337 / 29.5, 612 / 24.9 |
| own no MTP: story pp / tg, wiki pp / tg | 356 / 26.5, 679 / 22.1 | 356 / 26.5, 679 / 22.1 |
| KLD q8_0 (mean / same top-1 / PPL) | 0.00044 / 98.67% / 6.6911 | 0.000443 / 98.665% / 6.6911 |
| wiki QA (answerable / abstained) | 25/25, 5/5 | 25/25, 5/5 |
| loop test p1 (6 seeds), default sampling | – | 5/6 not ok |
| loop test p1 (6 seeds), Qwen sampling | – | 0/6 |

The loop scorer (`loop-score.py`) was fixed:
- Runs that never leave the thinking phase were missed, because their tail contained the empty-content separator.
- Runs aborted on the fly were not counted.
- It now scores reasoning and content separately and also reports RUNAWAY runs (token limit without exact repetition).

With default sampling, 3 of the 5 B50 failures loop inside the thinking phase ("Wait, I will ensure the story is …").

### B50 profile (2026-10-30, q8_0 KV, MTP n=1, greedy)

Tools: `GGML_VK_PERF_LOGGER=1` (per-op GPU time) + `LLAMA_SERVER_TIMING=1`.
The logger does not flush exactly once per graph, so the decode numbers are the totals over the whole generation divided by the number of MTP steps.

Story (short context): wall step 55.7 ms = draft 8.0 + verify 47.1 ms; GPU time 42.9 ms per step.

| op (per step) | ms | share | effective bandwidth |
|---|---|---|---|
| weight mat-vecs n=2 (all) | ~31 | ~72% | q4_K ~185 GB/s, q6_K ~170, q5_K ~167, **q8_0 ~128** |
| LM head q6_K 248320×4096, verify (n=2) + draft (n=1) | 4.6 + 4.5 | 21% | ~185 GB/s |
| small ops (RMS_NORM, ADD, CPY, GDN, …) | ~3 | ~7% | |

Wiki (20k context): GPU 59 ms per step. **FA of the 2-token verify: 12.4 ms per step (21%)**, 1.64 ms per call, against ~0.2 ms to read the q8_0 K/V once at 224 GB/s.
In the 20k prefill, FA is ~39% and the q4_K GEMM ~27% of the GPU time.

~~Not GPU work: the verify decode takes 47 ms wall against ~37 ms of GPU.~~
**Correction:** that gap was the perf logger's own cost (per-op timestamps).
- Without the logger the story step is 46.4 ms = verify 38.0 + draft 7.6 + ~0.8 ms other, and the verify wall time equals its GPU time.
- The step is GPU-bound.

The q8_0 mat-vec "57% of bandwidth" is a cold-read effect of the small 4096×4096 matrices in the real run:
- the MMVQ kernel itself streams 4096×8192 q8_0 at ~200 GB/s;
- on the B50 MMVQ beats the fp shader for every shape and n (by 25–74%);
- more rows per workgroup (`GGML_VK_KQ_BATCH_RM=4`) is 24–48% slower.

So the mat-vec defaults stay.

Order of attack (plan-b50-kv.md):
1. decode/verify FA per KV type (finding 25);
2. prefill FA (finding 26);
3. the draft LM head (4.5 ms of the 7.6 ms draft; needs a reduced-vocabulary head, larger project).

### 25. B50 decode/verify FA per KV type (2026-10-30)

Two findings on Intel Xe2:
- With GQA the decode/verify FA has n_rows = 4 (the 4 heads of a KV group). So it does not take the "scalar for one row" shortcut and runs on **coopmat1 with a 16-row tile** (75% of the tile idle).
- Every path is far from bandwidth: q8_0, 1 token, kv=20736 takes 731 us for ~45 MB of K/V (~60 GB/s of 224).

Experiments (`test-backend-ops perf`, kv=20736, head 256, GQA 4):
- Enabling subgroup ops for the scalar shader on Intel: ±1%, no effect.
- Token merge (finding 24) on Intel: helps q5_1, but q8_0 2 tokens go 1.4 → 3.4 ms. Kept off on Intel.
- Split sweep (workgroups per core 4–64, minimum keys per split 128/512): shorter splits help every type.
  coopmat1 also wants 32 workgroups per core.
- The scalar shader instead of coopmat1 helps K types f16, q4_0, q4_1 and q5_1. It hurts q8_0, q5_0 and iq4_nl.

Change (`ggml-vulkan.cpp`, Intel Xe2 only; the other vendors are unchanged):
- for n_rows ≤ 4 and K in {f16, q4_0, q4_1, q5_1}: scalar path instead of coopmat1;
- split: at least 128 keys per split (was 256), and 32 workgroups per core on coopmat1 (was 16);
- token merge off on Intel.

The env overrides `GGML_VK_FA_WG_PER_CORE` / `GGML_VK_FA_MIN_KV_SPLIT` still apply.

| FA us (kv=20736), 1 / 2 / 3 tokens | before | after |
|---|---|---|
| f16 | 702 / 1312 / 1793 | 588 / 1007 / 1399 (−16…−23%) |
| q8_0 | 731 / 1361 / 2021 | 660 / 1200 / 1777 (−10…−12%) |
| q4_0 | 711 / 1333 / 1937 | 677 / 1134 / 1553 (−5…−20%) |
| q4_1 | 682 / 1278 / 1846 | 538 / 908 / 1279 (−21…−31%) |
| q5_0 | 870 / 1666 / 2394 | 784 / 1494 / 2183 (−9…−10%) |
| q5_1 | 773 / 1466 / 2104 | 650 / 1185 / 1836 (−13…−19%) |
| iq4_nl | 741 / 1395 / 2122 | 663 / 1231 / 1807 (−11…−15%) |

Prefill FA (512 × 8704) is unchanged.

Server (B50, MTP n=1, greedy, story + wiki, 2 runs):
- The outputs are not bit-identical to before: the new split changes the summation order, and greedy decoding diverges at near-tie tokens.
  So the draft acceptance moves by up to ±0.06, which dominates raw tg. Normalized to MTP steps per second (tg / (1 + acceptance)), wiki (20k):

| KV | wiki tg before → after | acceptance before → after | steps/s |
|---|---|---|---|
| q8_0 | 27.5 → 28.3 | 0.71 → 0.74 | +1.1% |
| q4_0 | 29.3 → 28.4 | 0.78 → 0.72 | +0.3% |
| q4_1 | 28.9 → 29.9 | 0.73 → 0.71 | +4.8% |
| q5_0 | 26.8 → 27.6 | 0.73 → 0.76 | +1.0% |
| q5_1 | 28.7 → 29.3 | 0.77 → 0.71 | +5.7% |
| iq4_nl | 28.9 → 28.6 | 0.78 → 0.74 | +1.4% |

- Story (short context) is unchanged within noise (pp 335–341, tg 33.2–34.9 for all types).
- The gain grows with context length: FA is 21% of the step at 20k.
- Tests: FLASH_ATTN_EXT on the B50 passes. KLD is unchanged (q8_0 0.000443, q4_1 0.0051): perplexity runs the prefill path, which did not change.

KV types on the B50 after this change (MTP n=1, greedy, t/s):

| KV | story pp / tg | wiki pp / tg |
|---|---|---|
| q8_0 | 337 / 34.2 | 612 / 28.3 |
| q4_0 | 340 / 34.9 | 573 / 28.4 |
| q4_1 | 340 / 34.6 | 585 / 29.9 |
| q5_0 | 339 / 33.2 | 521 / 27.6 |
| q5_1 | 339 / 34.3 | 559 / 29.3 |
| iq4_nl | 335 / 34.7 | 564 / 28.6 |

Every requested type was already implemented on Vulkan (no CPU fallback in the graph). wiki pp differs by type (q5_0 521 vs q8_0 612): that is the prefill FA dequant, the next item.

### 26. Prefill FA: dequant + transpose to an f16 scratch for every KV type (2026-10-30)

For batches of ≥ 64 queries with a dense quantized KV cache, coopmat1 FA can dequantize K/V once into an f16 scratch and then run the f16 kernel (upstream #25494).
- That shader (`dequant_q8_0_transpose`) only existed for q8_0.
- The other types dequantized inside the FA inner loop on every tile. For example, 512 × 8704, head 256, q5_0 took 35.6 ms vs ~21.6 ms with f16.

Change:
- `dequant_head.glsl` gets `dequant_block_dst()`: the scratch index of a 32-element block, transposed under `DEQUANT_TRANSPOSE`.
- q4_0, q4_1, q5_0, q5_1, iq4_nl and q8_0 use it.
- The generator builds `dequant_<type>_transpose` for all six, and the device creates the pipelines.
- The selection logic (`use_dequant_kv`) is unchanged, so it applies to every vendor where q8_0 already used it (not coopmat2, not Intel Xe1).
- New test cases: dense, permuted quantized KV, 75 queries, head 64/128/256, all six types. The existing FA tests used non-dense KV views, so they never reached this path. B50: 27/27 pass, `dequant_kv=1` confirmed for every type.

Server (B50, MTP n=1, greedy, wiki 20k prompt):

| KV | wiki pp before → after |
|---|---|
| q5_0 | 521 → 608 (+16.7%) |
| q5_1 | 559 → 609 (+8.9%) |
| iq4_nl | 564 → 610 (+8.2%) |
| q4_0 | 573 → 607 (+6.0%) |
| q4_1 | 585 → 607 (+3.8%) |
| q8_0 | 612 → 612 (already used it) |

- Story (short prompt) and tg are unchanged.
- KLD is unchanged: q4_0 0.00510, q4_1 0.00510, q5_0 0.00269, q5_1 0.00329, iq4_nl 0.00584. The in-shader dequant also produced f16, so the values are identical.

### Validation after findings 25–26 (B50, 2026-10-30)

| check | result |
|---|---|
| test-backend-ops (B50, full, incl. the new dense-KV FA cases) | 21650/21650 |
| wiki QA (answerable / abstained) | 25/25, 5/5 |
| loop-free sampling, q8_0, MTP: story pp / tg, wiki pp / tg | 339 / 29.7, 612 / 25.4 (was 337 / 29.5, 612 / 24.9) |
| loop-free sampling, q8_0, no MTP | 356 / 26.3, 680 / 22.4 |
| loop test p1, default sampling (6 seeds) | 6/6 not ok (before: 5/6) |
| loop test p1, Qwen sampling (12 seeds) | 2/12 not ok (before: 0/6) |
| loop test p1, Qwen sampling + DRY (6 seeds) | 0/6 exact loops, 1 paraphrase runaway |

Notes:
- **The two Qwen-sampling loops** repeat whole paragraphs with a period of ~1500 characters (~400 tokens).
  - The presence penalty only covers `--repeat-last-n` (default 64 tokens), so it cannot see such a cycle.
  - Whether one forms depends on the trajectory. The FA change only moves the summation order (for q8_0 it only changes the split length), so it gives a different trajectory but not a systematic change.
  - Seeds 7–12 had 0/6.
- **DRY** (`--dry-multiplier 0.8 --dry-penalty-last-n 16384`):
  - It removes the exact repetition. One run still ended in a paraphrased cycle ("Hol van itt most?" / "Most már itt vagyunk?" with small variations), a limit of the 9B Q4 model for a 10 000-word Hungarian story.
  - DRY runs on the CPU, so the backend sampling chain is cut: tg ~29.5 vs ~31.5 t/s (−6%).
- **One GPU device-lost during the night run (03:24).**
  - The kernel log shows ~10 s of GuC timeouts (`Timed out wait for G2H`, `GuC PC query task state failed`), then a job timeout for a job that had **not started**, then a GT reset.
  - This points to the GuC firmware or the Thunderbolt link rather than a long-running shader.
  - It did not reproduce in the next 18 runs (~2.5 hours of generation).
  - The devcoredump (`/sys/class/drm/card2/device/devcoredump/data`) is root-only; reading it needs the user.
  - The earlier `Timedout job` lines of the night all came from `test-backend-ops perf` runs of experimental FA configurations (very long single submits).

**Validation rule from now on:** after every speedup, run this loop test next to the accuracy and hallucination tests (levels 1–3).
Run it on every affected backend, with the same sampling as upstream.
- A speedup is only acceptable if its loop rate is not worse than upstream's (p1: 4/6 with default sampling, 0/6 with the Qwen recommendation).
- Run: `~/llama-bench-results/loop-test/loop-run.sh cu-full vk-full up-nomtp`.
- p1 only: `ONLY_P=1`.
- Known issue: the `UP` path in `loop-run.sh` points to a temporary directory; if it is missing, the upstream build has to be rebuilt.

### 27. Reduced vocabulary for the MTP draft LM head (2026-10-30)

The draft step runs the full LM head (248320×4096 q6_K, 834 MB): ~4.5 ms of the 7.6 ms draft step on the B50.
The draft only has to propose a likely token, and the target verifies it over the full vocabulary. Restricting the draft to a subset of tokens therefore cannot change the output. It can only lower the acceptance when the right token is outside the subset.

How the subset is chosen:
- **The id prefix alone is not enough for Hungarian.** Story output tokenized with the Qwen3.5 tokenizer:
  - ids < 32768 cover 76% of the tokens;
  - ids < 151643 cover 87%;
  - the rest are in the extended range (151k–248k).
  - For English wiki text, ids < 32768 cover 90%.
- **Prefix + the tokens already seen in the context** cover 93% of the Hungarian story (offline estimate).
  - Adding a Hungarian seed text brings it to 97.7%.

Implementation (`src/llama-draft-vocab.{h,cpp}`, `llm_graph_context::build_draft_lm_head`):
- **Static part:** ids `[0, n_static)` are scored through a view of the LM head rows, with no copy.
- **Dynamic part:**
  - an F16 head `[n_embd, n_dyn+1]` lives on the LM head's device;
  - every ctx_dft ubatch assigns rows to its new tokens;
  - the same graph copies their LM head rows in with `get_rows` + `set_rows`;
  - only the used rows are scored, rounded up to 1024, so the graph only changes when a chunk fills.
- **Full-size logits:** the unscored tokens get −INF (fill + concat + set_rows scatter), so the samplers, backend sampling and the p_min check are unchanged.
- **Control tokens** (`<|im_end|>`, `</think>`, ...) are added at start.
- **Scope:** used by every MTP head that ends in `build_lora_mm(head_w, cur, head_s)` (qwen35, qwen35moe, qwen3next, deepseek2/32, glm*, mimo2, hy-v3, nemotron-h-moe), and not when the head has a scale tensor.
- **Env:**
  - `LLAMA_MTP_DRAFT_VOCAB=n_static` (default 32768; `-1` disables it);
  - `LLAMA_MTP_DRAFT_VOCAB_DYN` (default 16384 rows, 128 MiB);
  - `LLAMA_MTP_DRAFT_VOCAB_SEED=<text file>`: its tokens are added at start. Recommended for non-English chats.

Server, B50, q8_0 KV, MTP n=1, defer + `-bs`, greedy (2 runs, median):

| config | story tg | wiki tg | accept story / wiki |
|---|---|---|---|
| full vocab | 34.27 | 28.37 | 0.60 / 0.74 |
| 32k + seen | 37.10 (+8.3%) | 29.64 (+4.5%) | 0.55→0.62 / 0.64→0.76 |
| 32k + seen + Hungarian seed | 37.43 (+9.2%) | 30.03 (+5.9%) | 0.58→0.60 / 0.69→0.75 |
| 16k + seed / 64k + seed | 37.59 / 36.96 | 30.08 / 29.88 | |
| default (32k, no env) | 37.45 | 29.67 | |
| n-max 3, CPU draft sampler: full → 32k | 26.79 → 31.48 (+17.5%) | 23.89 → 25.95 (+8.6%) | 0.31 / 0.46 both |

- The output hash is identical in every configuration; only the speed changes.
- The two accept values are the first and the second run of the same server. The dynamic set keeps growing across requests, so the second run has the Hungarian words of the first.
- The wiki prompt is English but the answer is Hungarian, which is why the first run loses acceptance without a seed.
- With n-max 3 the draft head runs three times per step, so the gain is the largest.

Validation:
- test-backend-ops SET_ROWS / GET_ROWS / FILL / CONCAT on the B50: all pass.
- Wiki QA: 25/25, 5/5.
- Loop test p1 (6 seeds):
  - default sampling 6/6, Qwen sampling 2/6. The same seeds loop with the same token counts as before, because the output is unchanged.
  - Loop-test tg under Qwen sampling: 31.2–33.4 → 33.2–36.2 t/s.
- The CUDA build compiles. It is not measured, because no CUDA card is attached.

### Attachment test: Hungarian Fundamental Law (B50, 2026-10-30)

The user reported a thinking-phase loop on Vulkan. To reproduce it, I added a new test (`tests/attach-test.py`, see `tests/README.md`):
- the 2011 Fundamental Law (`testdata/alaptorveny-2011.txt`, 41 366 prompt tokens) is attached the way the web UI does it;
- the prompt is "foglald össze a magyar alaptörvényt";
- each run reprocesses the prompt.

Build b298513ba, q8_0 KV, 128k context, 6 seeds per row:

| config | pp t/s | tg t/s | accept | not ok |
|---|---|---|---|---|
| MTP n=1 + `-bs`, default sampling | 446 | 24.7 | 0.79 | 0/6 |
| MTP, Qwen sampling | 446 | 22.6 | 0.71 | 0/6 |
| MTP, Qwen + DRY | 446 | 22.2 | 0.69 | 0/6 |
| no MTP, Qwen sampling | 501 | 19.6 | – | 0/6 |
| MTP, default sampling + web UI fields (`reasoning_control` ...) | 446 | 23.9 | 0.79 | 0/6 |
| MTP, Qwen sampling + web UI fields | 446 | 22.6 | 0.71 | 0/6 |

- **No loop reproduced in 36 runs.** The thinking is 6–11k characters and the answer 4–6k; every run finished with `stop`.
- **The web UI fields** give the same tokens. `reasoning_control` arms a CPU sampler, which costs ~3% tg with default sampling.
- **The user's exact command** (Qwen sampling, MTP n=1, `-bs`, `LLAMA_MTP_DEFER_CATCHUP=1`; the `LLAMA_MTP_DRAFT_VOCAB_SEED` file did not exist, so it ran without a seed text) with web UI fields, seeds 7–30, max 32000 tokens:
  - 0/24 loops.
  - pp 446, tg 22.1–22.9, accept 0.68–0.73.
  - The thinking was 4.8–10.5k characters.
- **Still open:** the user's looping run is not reproduced after 36 runs with its settings (60 runs in total).
  - The web UI sends no seed, so every request takes a different trajectory.
  - The server log or text of the looping run, or the conversation (multi-turn?), is needed.
- **To do:** run this test on the other GPUs as well (speed and loops).

### 28. Coopmat1 FA: tokens of the MTP verify share one tile (2026-11-11)

First a check of the second-round commits (RX 6900 XT, b9fe1f552…955d8d945) on the B50, at 900edbd36:
- test-backend-ops: 22297/22297 passed.
- Wiki QA: 25/25 answered, 5/5 abstained.
- Attachment test (the user's command, 24 seeds): 0/24 loops.
- Loop test p1:
  - default sampling 6/6, Qwen sampling 2/6;
  - every seed stops at the same token count as before, so the output did not change.
- Qwen sampling, MTP:
  - story 334.6 / 32.91 t/s (was 339 / 29.7);
  - wiki 624.6 / 27.43 t/s (was 612 / 25.4).

Profile after that (wiki, 20k context, per MTP step):
- The 2-token verify FA costs 12.2 ms of 55 ms (1.57 ms per call).
- The mat-vecs run at 80–85% of the bandwidth.
- `test-backend-ops perf` shows that the FA time grows linearly with the token count:
  - q8_0 662 / 1201 / 1782 us for 1 / 2 / 3 tokens;
  - the cause: every token has its own workgroups, so each token reads the whole KV cache;
  - the coopmat1 tile has 16 rows, and the 4 GQA heads of one token leave 12 of them empty.

Change:
- The token merge of finding 24, which had been scalar only, now also works in `flash_attn_cm1.comp`:
  - row r = token gqa_iq1*gqa_T + r/gqa_ratio, head iq2 + r%gqa_ratio;
  - Q, mask rows, outputs and split_k partials are addressed per row.
- The host uses it on Intel Xe2 when the merged rows pick coopmat1: up to 16/gqa_ratio tokens.
  - With 2 tokens it gives 8 rows, so f16/q4_0/q4_1/q5_1 also move from the separate scalar tokens to coopmat1.
  - `GGML_VK_FA_GQA_TOKENS=1` disables it.
  - Other vendors are unchanged.

| FA us, kv=20736, head 256, GQA 4 | 2 tokens before → after | 3 tokens before → after |
|---|---|---|
| q8_0 | 1220 → 722 (−41%) | 1805 → 743 (−59%) |
| q4_0 | 1247 → 698 (−44%) | 1689 → 724 (−57%) |
| q4_1 | 1020 → 666 (−35%) | 1526 → 682 (−55%) |
| q5_0 | 1449 → 837 (−42%) | 2206 → 860 (−61%) |
| q5_1 | 1168 → 764 (−35%) | 1843 → 783 (−58%) |
| iq4_nl | 1211 → 727 (−40%) | 1837 → 744 (−59%) |

1 token and prefill (512×8704) are unchanged (±1%).

Server, Qwen sampling, MTP n=1, q8_0:

| | story pp / tg | wiki pp / tg |
|---|---|---|
| before (900edbd36) | 334.6 / 32.91 | 624.6 / 27.43 |
| after | 332.5 / 32.98 | 625.3 / **30.78 (+12%)** |

Validation:
- test-backend-ops: 22297/22297 passed.
- Wiki QA: 25/25 answered, 5/5 abstained.
- Loop test p1: default sampling 6/6 (as before), Qwen sampling 0/6 (was 2/6). The FA sum order changed, so the trajectories differ.
- Attachment test: 0/24 loops.
- KLD was not re-run. `llama-perplexity` evaluates 512-token batches and never takes this path.

The bench script fix `suites/fa-bench.sh`: `grep -m1` closed the `tee` pipe, so the script printed no rows.

Next, from this profile:
- The story step is mostly mat-vecs at 80–85% bandwidth, with the q8_0 4096×4096 mat-vec at ~136 GB/s.
- The LM head is q6_K 4.6 ms.
- The small ops are ~3 ms.
- With verify FA cheaper at depth, MTP n-max 2 may pay off on the B50 for long contexts; measure it.

### 29. Free VRAM on Intel: the Mesa ANV budget keeps ~10% back (2026-11-11)

The user's command (Qwen3.8-27B UD-IQ4_XS, `-c 128000`, iq4_nl KV, `-ub 512`) fits on the RX 6900 XT. On the B50 the fit put the FFN of 11 layers on the CPU, and tg was 5.0 t/s.

Cause: the B50 reports 14219 MiB free, the RX 6900 XT ~16 GB.
- Mesa ANV sets `heapBudget` to usage + ~90% of the available VRAM.
- A probe that allocates 256 MiB blocks:
  - 62 blocks = 15872 MiB could be allocated;
  - the 63rd failed (no silent overcommit to system memory);
  - at start the driver budget was 14212 MiB.
- The model needs 15875 MiB at `-ub 512` (12821 model + 2403 KV + 650 compute). The MTP tensors of the new GGUF (`blk.64.nextn.*`) are not loaded; the old file without them needs 15780 MiB.

Change (`ggml_backend_vk_get_device_memory`):
- On a discrete GPU with the Mesa Intel driver, free = (budget − usage) / 0.9, capped at heap size − usage.
- B50: 14219 → 15798 MiB free.
- `GGML_VK_DRIVER_BUDGET=1` keeps the driver's value.
- Other drivers and integrated GPUs are unchanged.

Result:
- `-c 128000 -ub 256 -b 256 --fit-target 64`: all on the GPU (15550 MiB projected).
  - short prompt tg 8.49 t/s (was 5.0 with the CPU split);
  - 20.7k prompt pp 215 / tg 7.9.
- `-c 120000 -ub 256 --fit-target 256` also fits.
- `-ub 512` at 128k still needs one FFN on the CPU.
- Check for slowdown when VRAM is full: a 24k context under the driver budget runs at the same speed (8.74 / 7.89 t/s).

### 30. Qwen3.8-27B UD-IQ4_XS on the B50: iq4_xs mat-vec lookup table (2026-11-11)

Command: `-c 128000 -fa on -ctk iq4_nl -ctv iq4_nl -ub 256 -b 256 --fit-target 64`, everything on the GPU (finding 29).
The B50 is `Vulkan1` now: with Thunderbolt BIOS Assist Mode the iGPU is no longer listed.

Decode profile (short context, 117 ms GPU per token):
- iq4_xs mat-vecs ~50% of the time, at ~130 GB/s. q4_K of the same size runs at ~205 GB/s, and the q5_K LM head at 212 GB/s.
- iq3_s / iq3_xxs ~120 GB/s. iq2_s ~47 GB/s (5 calls, 3.3 ms).
- `GGML_VK_FORCE_MMVQ` does not help iq4_xs (378 → 403 us).

The cause in the iq4_xs shader is the 16-entry `kvalues_iq4nl` table in shared memory, one lookup per nibble.
Without the lookup (wrong values, timing only) 17408×5120 takes 245 us instead of 378, the q4_K speed.

Attempts (17408×5120, us):

| variant | us |
|---|---|
| before (16-entry shared table) | 378 |
| table in registers (2 selects + `bitfieldExtract`) | 478 (ALU-bound) |
| **256-entry shared table byte → (kv lo, kv hi), one lookup per byte** | **319** |
| the same as packed f16 | 322 |
| + more rows per workgroup (`GGML_VK_RM_KQ=4`) | 310 (not changed) |

Change (`mul_mat_vec_iq4_xs.comp`, all vendors): the 256-entry pair table.
- 5120×17408: 359 → 306 us; 10240×5120: 226 → 180 us; 6144×5120: 116 → 101 us.

Server, greedy, 2 runs each (t/s):

| | short pp / tg | wiki 20.7k pp / tg |
|---|---|---|
| before | 29.7 / 8.75 | 216 / 7.88 |
| after | 29.8 / **9.58 (+9.5%)** | 215 / **8.59 (+9%)** |

The output is the same (same hash of the greedy text).

Validation:
- test-backend-ops: 22297/22297 passed (MUL_MAT iq4_xs 50/50).
- Wiki QA on Qwen3.8: 25/25 answered, 5/5 abstained.

Not changed (measured):
- Decode FA at 20k context (GQA 6: 24 Q heads on 4 KV heads, n=1) costs ~855 us per call, ~11% of a step.
  - f16, q8_0, q4_0 and iq4_nl all take 660–785 us. The cost is the kernel, not the K/V reads (~35 GB/s).
  - The scalar path is slower (1120–1200 us).
  - The time scales with the number of parallel workgroups. 32 workgroups per core and at least 128 keys per split are already the best settings.
  - A faster decode FA needs a kernel rewrite (one 32-key block costs ~31 us per workgroup).
- Prefill at 20k: FA 37% (already ~11 TFLOPS), iq4_xs GEMM 30%.

### 31. iq2_s / iq2_xs / iq3_xxs mat-vec on Intel; iq4_nl paths checked (2026-11-11)

Timing-only experiments (wrong results), Arc Pro B50, 17408×5120 / 5120×17408, us:

| | iq3_s | iq2_s |
|---|---|---|
| as is | 324 / 319 | 594 / 374 |
| no sign selects | 279 / 288 | 395 / 247 |
| no grid lookup | 289 / 288 | 249 / 257 |

Two changes:
1. **Workgroup size.**
   - Above m = 8192 the mat-vec uses one subgroup per workgroup.
   - Every workgroup copies the grid table into shared memory first: 8 KB for iq2_s, 4 KB for iq2_xs.
   - On Intel, iq2_s and iq2_xs now always use the large workgroup.
   - iq2_s 17408×5120: 593 → 398 us. iq2_xs 17408×5120: 350 → 293 us.
   - iq2_xxs, iq3_s, iq3_xxs and iq4_xs get 2–4% slower with it, so they keep the old choice.
2. **Packed signs** (iq2_s, iq3_xxs). The 4 sign bits are spread to the bytes of the grid word (x * 0x00204081, no carries), and 4 values are negated at once ((g ^ 0xFF) + 1).
   - iq2_s: 398 / 369 → 310 / 292 us.
   - iq3_xxs: 279 / 283 → 272 / 275 us.
   - On iq3_s it does not help (324 → 320), so iq3_s keeps the selects.
   - On the NVIDIA T1200 it is 10–17% slower for iq2_s (3 A/B runs). A spec constant (`PACKED_SIGNS`, constant_id 3) turns it on for Intel only. On the T1200 the times are back to the old ones.

iq2_s in total: 593 / 374 → 310 / 292 us (−48% / −22%).

Other attempts on iq3_s, both no change:
- 16 threads per block instead of 8: 323 / 313.
- The large workgroup: 337.

Server, Qwen3.8-27B (same command as finding 30):
- short tg 9.58 → 9.76 t/s (+2%);
- wiki tg 8.59 → 8.73 (+1.6%).

The greedy text changed, because the larger workgroup sums iq2_s in another order. Wiki QA: 25/25, 5/5.

iq4_nl paths with an iq4_nl KV cache. None of them has an iq4_nl-specific cost, so nothing was changed:
- Decode FA (GQA 6, kv=20736): 681 us, against 678 for q8_0 and 659 for q4_0. The kernel is the limit (finding 30).
- Prefill FA with the f16 dequant scratch (512×8704): 30.0 ms, against 29.3 for q8_0 (+2.5%).
- KV write (SET_ROWS f32 → iq4_nl): 0.9 ms per 256-token batch in the 20k prefill (0.1% of the GPU time).

Validation:
- test-backend-ops on the B50: 22297/22297 passed.
- MUL_MAT iq2_s/iq3_xxs and MUL_MAT_ID: passed on the B50 and the T1200.

### 32. Decode at long context on every model that fits 16 GB (2026-11-16)

Goal: token generation must not fall at 100k+ context. B50 is `Vulkan1` (free VRAM 15798 MiB). `llama-bench -p 0 -n 64 -d 0,DEPTH -r 1`, scripts `depth-vk.sh`, `depth-vk-big.sh`.

tg d0 -> deep, t/s, Mesa 26.2.6 (Fedora 44). "upstream" is ggml-org master `202c1a229` (`build-vk`), "fork before" the fork without the GLM MLA fix
(`b50-depth-base.txt`, `b50-depth-big-*.txt`), "fork after" the fork with it (c993d2335). The fork code that the MLA fix touches is used only by models
with more heads per KV head than a 16-row block (GLM); for every other model "fork after" is the same as "fork before" (checked: the
`mesa-before` suite re-measured Qwen3.5-9B / gpt-oss / Qwen3.8 on the new build, tg128 28.9 / 43.1 / 9.8 at depth 0).

| model | KV | depth | upstream | fork before | fork after |
|---|---|---|---|---|---|
| Qwen3.5-9B | q8_0 | 100k | 28.66 -> 9.40 | 29.09 -> 15.39 | same |
| gemma-4-12b | f16 | 100k | 21.61 -> no result (see below) | 21.93 -> 14.29 | same |
| gpt-oss-20b | q8_0 | 100k | 42.84 -> 6.83 | 43.01 -> 20.44 | same |
| Qwen3.8-27B | iq4_nl | 100k | 8.75 -> 3.78 | 9.77 -> 6.31 | same |
| gemma-4-26B-A4B | iq4_nl | 100k | 34.59 -> no result | 36.72 -> 18.46 | same |
| GLM-4.7-Flash | iq4_nl | 32k | 45.27 -> no result | 44.95 -> 5.44 | 44.02 -> **10.42** |
| Devstral-Small-2 | iq4_nl | 32k | 11.85 -> 4.86 | 12.02 -> 8.36 | same |
| Magistral-Small | iq4_nl | 32k | 12.02 -> 4.91 | 12.35 -> 8.44 | same |
| flint IQ3_XXS | iq4_nl | 32k | 44.71 -> 18.05 | 51.51 -> 36.23 | same |
| LFM2.5-24B-A2B | iq4_nl | 32k | 77.81 -> 47.43 | 78.83 -> 52.97 | same |
| Muse-Glimmer-30B | iq4_nl | 32k | 12.04 -> 5.92 | 12.07 -> 11.21 | same |

"no result": the upstream `llama-bench` printed no deep-depth row for those three runs (gemma-4 hd512 at 100k, GLM MLA at 32k); the scripts filter the output, so the error text was not kept. The cause is not determined: a repeat of upstream gemma-4-12b f16 at depth 65536 (`-p 0 -n 8`) printed neither a result nor an error within 15 minutes (the limit of the check). The device-lost explanation of finding 1 (small BAR eGPU, long prompts) is a guess, not verified.

Qwen3.5-9B with f16 KV (fork, not in the table): 29.18 -> 15.87 @100k.

Single-token decode FA, `test-backend-ops perf` at kv 99840 (hd256 gqa 4 / 6, hd512 gqa 16, hd64 gqa 8), us per layer:
f16 2465 / 2853 / 2328 / 1944, q8_0 2983 / 3022 / 2617 / 1805, iq4_nl 3065 / 3079 / 2486 / 1702.
The bandwidth bound at 224 GB/s is 1820 (hd256 f16), 970 (q8_0), 510 (iq4_nl) us: f16 is at 74 % of it, the quantized types are 3-6x above it.
A 100k f16 cache costs ~14.6 ms per token just to read, so f16 KV is no cure; the quantized FA kernel is the lever.

**GLM MLA decode read the cache once per head (fixed, c993d2335).** 20 heads on one KV head are more than the 16-row coopmat1 block, so
no GQA block formed (`gqa=1`, `wg=(1,20,1)`) and the whole K was read 20 times: 37.7 MB x 20 = 754 MB = 3.4 ms at 224 GB/s, the
measured 3.05 ms. The heads are now split into the fewest groups that fit a block (2 x 10 rows), each a virtual KV head (stride 0).
kv 32768, us: f16 3051 -> 1297, q8_0 2816 -> 1863, iq4_nl 3397 -> 1685; GLM tg64 @ d32768 5.44 -> 10.42. More groups are slower
(4: 2.1-3.2 ms, 5: 2.7-3.9 ms), so the cost is the K read per group. `GGML_VK_FA_MLA_SPLIT=0/1` switches it (default on for Xe2 only).
FLASH_ATTN_EXT 5820/5820 on the B50.

Dead ends (kernel level, hd256 gqa 4 kv 99840, q8_0 / iq4_nl us, baseline 2979 / 3067):
- split-k count: 8 / 16 / 32 / 64 workgroups per core 4659 / 3230 / 2989 / 2946: flat from 32 up; min keys per split 128 vs 512 the same.
- scalar shader for q8_0 / iq4_nl: 4115 / 3811; with the RDNA2/NVIDIA decode tile (rows = n_rows, 128 threads, d_split 16) at Bc 16 / 32 / 64: 4745 / 3599 / 3217 (q8_0), 4013 / 3295 / 2994 (iq4_nl): no gain.
- full K tile staging in shared memory (`SHMEM_STAGING=1`, one barrier per tile instead of two per 16 dims): 6419 / 5590, the larger shared memory costs occupancy.
- The coopmat1 shader stages a quantized K in 16-dim chunks with two barriers each (32 barriers per 32-key block); a fix needs a new decode kernel, not a tuning knob.

### 33. Fedora 44 -> 45 (Mesa 26.2.6 both times): no speed difference (2026-11-16)

The upgrade did not change the Mesa version: `mesa-vulkan-drivers-26.2.6-1.fc44` before, `-1.fc45` after (a rebuild of the same version); the kernel is 7.3.3 in both
(`-200.fc44`, `-300.fc45`). `mesa-suite.sh` (frozen binaries of the fork `04196d4dd` and upstream `202c1a229`, `-r 3`) before and after, folders `mesa-before` and `mesa-after-fc45`
in `~/llama-bench-results`:
- Kernel level (34 cases: single-token decode FA at kv 99840, the GLM MLA case, decode FA at kv 20736 and prefill FA, q4_K mat-vec), time after / before: mean 0.992, median 0.999, range 0.88-1.01.
  The outliers are small q4_1 / q5_1 FA cases that became 8-12 % faster; nothing got slower than 1.4 %.
- Models (Qwen3.5-9B q8_0, gpt-oss-20b q8_0, Qwen3.8-27B iq4_nl; fork and upstream; pp512, pp4096, tg128 at depth 0 and 8192): all within +-1.1 %,
  except one run: fork Qwen3.8 tg128 9.76 -> 8.94 (-8 %). A repeat (`-r 3`, twice) gave 9.85 and 9.76, i.e. the same as before: a transient, not a driver effect (upstream 8.74 / 8.72 in both).
So the Fedora 45 package build and kernel make no measurable difference to the B50 Vulkan speed. A real Mesa version comparison needs a separately built ANV
(the Mesa source is in `~/IdeaProjects/vulkan-refs/mesa`, 27.0.0-devel) selected with `VK_ICD_FILENAMES`; it has not been done.

## Remaining work

- FA prefill (coopmat1, Xe2): ~3.5 TFLOPS, about a third of the wiki pp.
  Br=32 does not help; the kernel structure (small tiles, shmem softmax, many barriers) is the limit. It would need a deeper rewrite.
- Draft LM head: done (finding 27). Next options: persist the learned set across restarts, or a Q8_0 dynamic head.
  Measure it on CUDA when a card is attached.
- Measure the Vulkan FA token merge on coopmat1 (Intel B50, RDNA3); slow iq4_nl/q5_1 dequant in the scalar FA.
- Fuse the small Vulkan ops (~4 ms per verify step on the 2080 Ti).
- Finding 23 was measured on Turing; check it on Ampere (3090).
- Pascal FA prefill: the fp32 Q tile of the TILE kernel sits at the 48 KB shared memory limit (hsk=256); it would need a deeper rewrite.
- Verify CPU recording ~7 ms per step (mostly overlapped with the GPU).
- Accuracy: done (levels 1–4 above). The own build is as accurate as brew and does not loop more often than upstream.
  Re-run all four levels after every new speedup.
- Loop test on Vulkan (`vk-full`) too: on the 2080 Ti only CUDA was measured, while the user saw it on both.
  The B50 has not been loop-tested either.
- B50 short-prompt tg is on par with brew under the recommended sampling.
  The remaining cost there is the MTP step (draft LM head 4.3 ms, verify ~38 ms); see the draft-head item above.
- Upstream report candidate: on small-BAR eGPUs the original Vulkan backend can hit the xe job timeout (`ErrorDeviceLost`)
  on long prompts. Finding 1 fixes it; it could be proposed upstream.
- Measure an intermediate sampling: only `--presence-penalty 1.5` with the old temp 0.8 (or DRY, `--dry-multiplier 0.8`).
  Goal: keep ~100 t/s without loops, since the Qwen recommendation loses ~18% through draft acceptance.
- Run the attachment test standard run (`tests/README.md`, the user's command, 24 seeds) on every GPU and after every speedup.
  - The B50 baseline is 0/24 loops at tg 22.1–22.9.
- Extend the loop test to the other KV types (q4_0, q4_1, q5_x, iq4_nl) and to MTP n=2.
- Redesign the Vulkan mat-vec for n=2 (~400 GB/s, ~510 on CUDA).
  Fuse small ops on both backends (~700 ops, ~5 µs each; e.g. RMS_NORM+SCALE in the GDN l2 norm).
- Speed up the iq4_nl/q5_x FA dequant on CUDA and Vulkan.
- Hardware: RTX 3090 (Ampere), RX 6900 XT (ROCm and Vulkan; the packages and groups need sudo from the user).
- For stable measurements: `sudo nvidia-smi -i 1 -lgc 1800,1800` (the user has to run it); the noise is ±10–15% now.

## Finding 34: upstream Intel Xe FA prefill kernel (#29357) ported (B50)

Upstream `a963f6595` adds `flash_attn_prefill.comp` (f16 K/V, mask, no sparse/softcap/ALiBi) for Intel Xe. The latest upstream build (6b01a4767) was faster than the fork at depth, so the commit was cherry-picked and merged with the fork's KV-chunk path, MLA wrapper and `virtual_kv_heads` gate (commit 7433212b8).

Qwen3.5-9B Q4_K_XL, f16 KV, Vulkan1, `-ub 512`, tokens/s:

| test | fork before | after port | upstream latest |
|---|---|---|---|
| pp512 | 1048 | 1037 | 1026 |
| pp4096 | 986 | 978 | 972 |
| pp512 @ d16384 | 572 | 634 | 637 |
| pp4096 @ d16384 | 545 | 612 | 615 |
| tg64 @ d16384 | 25.35 | 25.38 | - |

gemma-4-12B f16 and gpt-oss-20b (f16 / q8_0 KV) prefill at depth 8192 are unchanged (not eligible for the new kernel). FLASH_ATTN_EXT 5820/5820 on Vulkan1. The other recent upstream Vulkan commits (narrow-N matmul, CM2 dequantized KV) are coopmat2-only, the UMA copy change targets iGPUs; none applies to the B50.

Dead end: replacing the two workgroup barriers per 16-wide quantized K chunk in `flash_attn_cm1.comp` by subgroup-scope barriers (per-subgroup staging) did not change the 100k decode time (q8_0 2983 -> 2992 us, iq4_nl 3065 -> 3041 us).

## Finding 35: int8 coopmat MMQ on Xe2 (dead end for now) and matmul tile sweep

Vulkan 1.4.354 on the B50 (Mesa 26.2.6) exposes cooperative matrix shapes f16/bf16 8x16x16 and s8/u8 8x16x32 (queried with `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`; no fp8, no coopmat2), `VK_KHR_shader_bfloat16`, `VK_KHR_shader_subgroup_rotate`, `VK_EXT_descriptor_heap`; `integerDotProduct8BitSignedAccelerated` is false. The fork already contains an int8 coopmat MMQ kernel (`mul_mmq_cm1.comp`), enabled only on RDNA3/4. It was ported to Xe2 (accumulator row = element index, no magic bias, subgroup 16, TM/TN/TK 8/16/32, own tile denominators, no q3_K/q6_K/nvfp4 because the 32-deep MMA cannot apply 16-wide scales). It passed MUL_MAT 2555/2555 and MUL_MAT_ID 1137/1137, but is 2-3x slower than the f16 dequant path: 4096x512x14336 q4_0 8.2 ms (7.4 TFLOPS) vs 2.95 ms (20.4 TFLOPS), Qwen3.5-9B pp512 479 vs 1036 t/s. Dropping the float rescale only gains 9%, so the cost is shared-memory traffic of the 32x32 warp tile and the unpack, not the scaling. Reverted.

Pitfall found on the way: Intel's integer-dot large tile uses wg_denoms 128x256; a kernel with a 128x128 tile must not reuse it (half of the column tiles are then never dispatched).

Matmul tile sweep on the existing f16 coopmat path (q4_K 4096x512x14336, TFLOPS): current 512 threads 128x256 / 32x32 warp tile 18.9; 256 threads 128x128 17.1; 512 threads 256x128 16.3; 128 threads 64x128 13.2; 64x64 warp tiles 1.5-7 (register spills). The B50 f16 peak is ~85 TFLOPS, f16 A (no dequant) reaches only 15.7, so the kernel structure, not the dequant, limits prefill at ~20 TFLOPS.

## Finding 36: build against the newest Vulkan headers (368) - no change

`~/IdeaProjects/vulkan-refs/Vulkan-Headers` (header version 368, 2026-11-13; the system has 350) builds the Vulkan backend without changes (`-DVulkan_INCLUDE_DIR`, `-isystem`, build dir `build-vk368`) and FLASH_ATTN_EXT passes 5820/5820. Qwen3.5-9B f16 KV, tokens/s, system headers vs 368: pp512 1037 vs 1018, pp4096 981 vs 966, tg64 29.3 vs 29.1, pp512 @ d16384 639 vs 635, tg64 @ d16384 25.37 vs 25.36, i.e. no gain (the header version does not change the shaders or the driver). The device extensions that are new on the B50 driver (VK_KHR_shader_bfloat16, shader_fma, shader_subgroup_rotate, descriptor_heap, copy_memory_indirect, untyped pointers) were reviewed in the specs and none targets the matmul / FA limits found so far.

## Finding 37: where the quantized-KV decode time goes (B50, hd256 gqa4, kv 99840, us)

Replacing the dequantize in `flash_attn_cm1.comp` by a constant (timing probes, wrong results): q8_0/q8_0 2943 -> 2314 with K const, 2295 with V const; skipping the per-vec4 scale load changes nothing (3003). So dequant plus its global loads costs ~650 us on each of K and V, and the rest (~2300 us, close to the f16 time of 2440) is the coopmat FA block structure itself. Even a free dequant would stay far above the quantized bandwidth bound (970 us). Mixed K/V types are slower than either pure type (K f16 / V q8_0 3683, K q8_0 / V f16 3238), because they fall into a different path.

Dead ends (reverted): subgroup-scope barriers for the K staging (no change); register prefetch of K_PF dequantized K chunks ahead of the staging barrier: K_PF 1/2/4 gives q8_0 3012/3097/3299 us, i.e. more prefetch is monotonically slower (register pressure / occupancy, not load latency). The remaining lever is a different decode kernel structure (the plain scalar decode tile was 3.2-4.7 ms, also a dead end), not the K/V staging details.

## Finding 38: where the Xe2 prefill matmul time goes (q4_K 4096x512x14336, 2912 us, 20.6 TFLOPS)

Timing probes in `mul_mm.comp` (coopmat1 path, results wrong, shader-only rebuilds):
- global loads + dequant of A/B only for the first K block: 2088 us (28.8 TFLOPS), so loading/dequant/shared-store costs ~830 us (28 %);
- MMA only on half of the K steps (fragment loads of the other half dead): 2445 us, so the MMA + shared-fragment-load core is ~940 us (the f16 XMX peak would be ~330 us);
- the remaining ~1100 us is barriers, epilogue, scheduling and exposed load latency (no register or shared-memory double buffering: the loop is load -> store to shared -> barrier -> MMA -> barrier).
Loading each B fragment once per K step and reusing it for all A row fragments (instead of once per A row) changes nothing (2912 -> 2936 us; q6_K 3461 -> 3308 us), the compiler already hoisted it. BK 16/32/64 with 128x128 or 128x256 tiles and 256/512 threads are not better (BK 64 with 512 threads: 8.7 TFLOPS, shared memory 54 KB > 48 KB limit at 128x256).
Shared-memory budget: A 128 rows x (BK/2+4) x 4 B + B 256 cols likewise = 30 KB at BK 32, so shared double buffering does not fit in 48 KB; the only overlap route is register prefetch of the next block (as `mul_mmq_cm1.comp` does with `block_a_prefetch`) for the f16 coopmat kernel, which is a per-quant-type rewrite. Expected prize: up to ~25 % of the matmul time if the load part is fully hidden.

## Finding 39: Xe2 prefill matmul, further probes (all reverted)

q4_K 4096x512x14336, baseline measured in the same session 3150 us (the card runs ~8 % slower than at finding 38, always compare in one session):
- skipping only the A load/dequant/shared store after the first block: 2385 us (-770); skipping only the B (f16 copy) load/store: 2600 us (-550); so even the plain f16 B copy is expensive, while removing the q4_K scale decode (constant d/m) only gains 5 % (3000 us): the cost is load/store/barrier traffic, not ALU;
- touching the next B block early (software prefetch, consumed after the loop): 3340 us, slower;
- loading the B fragments straight from global memory with coopMatLoad (no shared copy, aligned f16 B): 12.2 ms, 4x slower (no 2D block load, per-lane gathers).
Conclusion: the shared-memory staging structure of `mul_mm.comp` cannot be fixed with local edits; a real gain needs a kernel that issues 2D block loads for both operands or a register-staged, software-pipelined main loop, which needs ISA-level profiling (not available here) to guide it.

## Finding 40: Mesa 27.0.0-devel ANV vs Mesa 26.2.6 on the B50 (frozen binaries)

Mesa 27.0.0-devel (git 4fac8318e4, 2026-11-10) built from `~/IdeaProjects/vulkan-refs/mesa` with only the Intel Vulkan driver (`meson setup -Dvulkan-drivers=intel -Dgallium-drivers= -Dplatforms= -Dllvm=enabled -Dbuildtype=release`), loaded through `VK_ICD_FILENAMES=~/mesa27-anv/intel_icd.json` (the B50 is then the only device, so `mesa-suite-v0.sh` uses Vulkan0). Same frozen fork (04196d4dd) and upstream (202c1a229) binaries, same kernel 7.3.3, same session type as `mesa-before` (26.2.6); results in `~/llama-bench-results/mesa-mesa27/`.

Kernel level (34 cases, time 27 / 26.2.6): mean 0.842, median 0.855, range 0.62-1.09. Single-token decode FA at kv 99840: hd256 gqa4 f16 2472 -> 2039 us, q8_0 2989 -> 2229, hd64 gqa8 f16 1945 -> 1344, hd512 q8_0 2615 -> 1988; prefill FA (kv 8704, 512 rows) quantized K/V 29-36 ms -> 19-22 ms (ratio 0.62-0.71), f16 0.91; kv 20736 decode 0.70-0.96. Exceptions: the GLM MLA case (576/512, 20 heads) f16 1301 -> 1418 us (+9 %), q8_0 / iq4_nl +0-3 %.

Models (fork binary, tokens/s, 26.2.6 -> 27): Qwen3.5-9B q8_0 KV pp512 1018 -> 1117 (+9.7 %), pp4096 +9.4 %, tg128 28.9 -> 28.2 (-2.4 %), at depth 8192 pp +9 %, tg unchanged; gpt-oss-20b pp512 1061 -> 1557 (+47 %), pp4096 +43 %, tg128 43.1 -> 48.4 (+12 %), at depth 8192 pp +34 % / tg +13 %; Qwen3.8-27B iq4_nl pp +1-4 %, tg +2 %. Upstream binary: Qwen3.5 +8-9 % pp, gpt-oss pp512 +38 %, tg +12-22 %, but Qwen3.8 pp4096 -6 % and at depth 8192 -15 % (the fork's own kernels do not regress there).

Conclusion: the Mesa version matters a lot, unlike the Fedora 44 -> 45 repackaging (finding 33). The newer ANV compiler speeds up the quantized FA and the gpt-oss path by up to 47 %. Mesa 27 is not released (devel snapshot, locally built); a distro update to 27 should bring these gains for free, and the fork's tunings (`GGML_VK_FA_WG_PER_CORE`, min KV split, MLA head groups) should be re-checked against it once it ships (the GLM MLA f16 case is the one that got slower).

## Finding 41: bge-m3 on the B50 (Vulkan), vec4 ADD / MUL

`llama-bench -embd 1 -ub 2048 -fa 1` on `bge-m3-{dense,hybrid}-f16.gguf`. The profile (`GGML_VK_PERF_LOGGER`, pp512, 46 ms) showed 244 bias / residual ADDs at 36.7 us and 49 norm-weight MULs at 30 us per 1024 x 512 f32 tensor (2x the bandwidth bound: the generic binary shader computes four-dimensional indices per element), 20 % of the encode time. New `binary_vec4.comp` (contiguous f32, src1 of the same shape or one repeated row, four elements per thread, used by `ggml_vk_add` / `ggml_vk_mul`): ADD 9.7 us, MUL 6.9 us (3.8x / 4.4x), encode 46.0 -> 37.0 ms. Tokens/s, before -> after:

| model | pp128 | pp512 | pp2048 |
|---|---|---|---|
| dense | 6949 -> 7734 | 9940 -> 12289 (+24 %) | 7591 -> 8711 |
| hybrid | 6684 -> 7502 | 9683 -> 11905 (+23 %) | 7577 -> 8578 |

The hybrid head costs ~3 % against dense. FA off is 15-40 % slower at pp2048 (4.6k vs 7.6k t/s), so keep it on. Qwen3.5-9B pp512 / tg64 unchanged (1036 / 29.3 vs 1032 / 29.3). Accuracy against the CPU backend (68 texts of `corpus/long-wiki.txt`, hybrid f16): dense cos min 0.999973, sparse rel. L1 0.40 %, top-1 dense 1.0 / sparse 0.985, top-5 1.0; `test-backend-ops` ADD,MUL 210/210. Remaining 37 ms: matmul 23.5 ms (12-16 TFLOPS, the shared-staging limit of findings 38/39), FA 6.7 ms (3.8 TFLOPS), ADD 2.4, GELU 1.5, PAD+CPY 1.7 (K/V pad of the no-cache encoder is a no-op copy when the token count is a multiple of 256; skipping it would change the graph the OpenVINO backend caches), NORM 0.9.

## Finding 42: validation of the origin/master merge, vec4 ADD/MUL, Intel prefill FA, MLA split (B50, Vulkan1, Qwen3.5-9B UD-Q4_K_XL)

`bench/suites/validate.sh merge-20261117` on commit e783ba23e (build-vk, Mesa 26.2.6):
- `test-backend-ops` full on Vulkan1: 22678/22678 passed.
- Wiki QA (hallucination): answerable 25/25, abstained 5/5.
- Speed, Qwen sampling, median of the wiki/story prompts: MTP pp 628-341 / tg 30.9-33.4 t/s, no MTP tg 23.5-27.8 t/s.
- Attachment test (the user's command, 24 seeds, 41366-token prompt): 0/24 loops, 24/24 finished with `stop`, none stuck in thinking, pp 455 t/s, tg 27.4-28.8 t/s (baseline of 2026-10-30: 0/24, tg 22.1-22.9), MTP acceptance 0.66-0.74 (baseline 0.68-0.73).
- Story loop test (prompt 2, 6 seeds, 12000 tokens), fork vs unmodified upstream Vulkan (202c1a229, new configs `upv-full` / `upv-qwen` in `loop-run.sh`): default sampling 6/6 vs 6/6 (as in the earlier baselines, both loop); Qwen sampling fork 2/6 "not ok" vs upstream 0/6. The two fork runs are seed 3 (LOOP score 0) and seed 5 (score 26, threshold 300): both ran into the 12000-token cap while still writing a story without repeating (the upstream runs ended with `stop` after 5-10k tokens), so no repetition loop by the detector; the earlier B50 loop baseline of the fork was 2/12 with ~400-token paragraph cycles. Fork tg in this test 35-43 t/s vs 29-32 t/s for upstream.

## Finding 43: Xe2 prefill matmul, ISA read with `INTEL_DEBUG=cs`; shared stride pad 0 and a real K loop (+5..13 % kernel, +3..27 % pp)

The shader ISA is available after all: `MESA_SHADER_CACHE_DISABLE=true INTEL_DEBUG=cs test-backend-ops perf -o MUL_MAT -b Vulkan1 -p "type_a=q4_K.*m=4096,n=512,k=14336"` prints the disassembly of every compiled pipeline (the mul_mm coopmat one is the SIMD16 shader with 128 GRF, 0 spills, one loop). What it shows (q4_K, 128x256 tile, 32x32 warp tile, BK 32):
- per K block 368 instructions but only 16 `dpas.8x8`; the A fragment (8x16, RowMajor) is loaded with 4 scalar `load.slm.d32` per fragment (32 per block), the B fragment (ColumnMajor, K contiguous per column) with 2 vector `d32x4` loads; the compiler hoists all fragment loads of both K steps (64 GRF) before the first `dpas`, and the accumulators ping-pong (dst != src0);
- Mesa's lowering (`brw_nir_lower_cooperative_matrix.c`) makes A loads one dword per lane per row pair, so an A fragment is always 4 messages, B 2.

Changes (all measured in one session, same binary, env toggles; `test-backend-ops perf -o MUL_MAT`, 4096x512x14336, TFLOPS old -> new):
1. `SHMEM_STRIDE_PAD` 0 instead of 4 on every Intel coopmat device (it was 0 only for the proprietary Windows driver): row stride 16 dwords = whole 64 B GRFs. q4_K 18.4 -> 19.7, other types +3..8 %. The blocked "A reshape" layout is not needed on Mesa (same speed with pad 0); pads 1..8 are all slower than 0. `GGML_VK_INTEL_SHMEM_PAD` overrides.
2. `K_LOOP` spec constant (id 16): the K-step loop of the coopmat matmul is a `[[dont_unroll]]` loop (one 8x16x16 step per iteration) for quantized A; fewer live fragments, accumulators in place, no spill for the LUT types. q4_K 19.7 -> 20.8, q4_0 19.9 -> 22.5, q6_K 16.2 -> 17.8, iq4_xs 18.4 -> 20.5, iq2_xs 11.8 -> 20.2 (+72 %). f16 / bf16 A loses 2 % with the loop, so it stays unrolled there (they only get the pad). Written as `if (K_LOOP) {loop} else {unrolled loop}` with a spec constant, so other vendors compile exactly the old code. `GGML_VK_INTEL_MM_KLOOP=0` disables.
Total q4_K 18.4 -> 20.8 TFLOPS (+13 %), full `test-backend-ops` MUL_MAT + MUL_MAT_ID 3943/3943.

Models (`b50-env-ab.sh`, llama-bench pp2048, interleaved A B / B A, r=2, old = pad 4 + no K loop, tokens/s): Qwen3.5-9B 975 -> 1025, Ornith-9B 987 -> 1041, Phi-4 601 -> 640, Qwen3-14B 619 -> 661, gemma-12b 596 -> 628, gemma-26B 568 -> 603, Nemotron-Bolt 2376 -> 2494, flint 212 -> 218, gpt-oss 807 -> 840, GLM 241 -> 259, LFM2.5 730 -> 924 (+27 %), Muse 333 -> 357, Devstral 207.5 -> 223.9, Magistral 208.0 -> 224.7, Qwen3.8-27B (-ub 256) 295.6 -> 310.2. No model slower; the two runs of each side agree within 0.3 %.

Dead ends in this round (all reverted):
- Double-buffered shared tiles with one barrier per K block (128x128 tile, 256 threads, since 128x256 does not fit twice in 48 KB): 17.55 -> 15.84 TFLOPS. Patch kept outside the tree.
- Register prefetch of the next block (B only, and A+B for f16 A) issued before the MMAs of the current block: B only +0.7 % (noise), A+B 17.7 -> 14.9 TFLOPS. The kernel is not limited by the global load latency.
- Other warp tiles with the K loop (32x48, 32x64, 48x32, 64x32, 16x64, 64x16, 8x128 and other BM/BN/thread counts): 32x32 with 128x256 / 512 threads stays best (16x64 and 64x16 are equal, which fits an SLM bytes-per-MMA limit; larger tiles run out of the 128 GRF).

## Finding 44: GATED_DELTA_NET prefill on Xe2 (17 % of Qwen3.5-9B pp2048): 8 lanes per column, packed rows

`GGML_VK_PERF_LOGGER=1` on Qwen3.5-9B pp2048 (after finding 43): matmuls 62 %, GATED_DELTA_NET 334 ms = 17 % (24 layers x 13.9 ms; the chunked coopmat GDN path is not available on the B50: Mesa has no cooperative_matrix_maintenance1 and the shader is 16x16x16 only), FLASH_ATTN_EXT 186 ms (2.96 TFLOPS), GLU 50 ms, SSM_CONV 29 ms. The sequential scan used 16 lanes per column with strided rows (16 scalar loads of k/q per token). Sweep on `test-backend-ops perf -o GATED_DELTA_NET` (32 heads, 128, 512 tokens, us): lanes 16 unpacked 3123 (old), 16 packed 2155, 8 unpacked 1931, **8 packed 1522**, 4 packed 1777, 2 packed 3076. Now Xe2 uses 8 lanes per column (two columns per SIMD16 subgroup, clustered reduction) and four adjacent rows per lane (vec4 loads): 64 tokens 248 -> 144 us, kda 326 -> 198, one token 9.5 -> 6.6 us; GATED_DELTA_NET 88/88. `GGML_VK_DISABLE_GDN_XE2=1` restores the old setting. Software-pipelining the next token's loads in the shader was slower (1901 us) and reverted: at full occupancy the scan is issue-bound, not latency-bound.
Models (llama-bench, interleaved A B / B A, r=2, A = old): Qwen3.5-9B pp2048 1029 -> 1058, @d8192 791 -> 809; Ornith-9B 1033 -> 1069, @d8192 793 -> 813; Qwen3.8-27B (-ub 2048) 310 -> 318; tg unchanged (29.1, 30.5, 9.8).

## Finding 45: Xe prefill FA on Xe2 spilled 177 GRF; p_per_iter 16 and Q mostly in shared memory (+2.2x kernel, pp at depth up to +38 %)

Per-layer profile of Phi-4 pp2048 (f16 KV): FLASH_ATTN_EXT was 27 % of the prefill time (40 x 23.2 ms, 3.7 TFLOPS counted non-causal); matmul runs at 20, so the attention kernel was the biggest dense-model target. `INTEL_DEBUG=cs` ISA header of the Xe prefill kernel (`flash_attn_prefill.comp`, hd128): `SIMD16 shader: 3394 instructions ... 177:177 spills:fills ... GRF registers: 128`: with 32 key columns per step (`p_per_iter`) and 128 Q elements per row in registers the kernel does not fit the 128 GRF of an Xe2 thread. Sweep (`test-backend-ops perf -o FLASH_ATTN_EXT`, hsk=hsv=128, nh=8, nr23=[4,1], kv=4096, nb=4096, f16 KV, TFLOPS): upstream (p 32, q_in_reg 128) 5.28; p 16 9.87; p 16 + q_in_reg 96/64/32/16: 10.4 / 11.0 / 11.2 / **11.7** (spills 177 -> 23-49); p 64 4.71; output_div 4 8.2, 1 4.7; acc_count 1 or 4 no gain; q_in_reg 0 falls back (4.75). FLASH_ATTN_EXT 5790/5790 with the new parameters.
Now on Xe2 for head size <= 256: `p_per_iter` 16, `q_in_reg` 16 (head size 576 / GLM MLA keeps the old values: -6 % pp with the override). With them the Xe kernel on the f16 scratch of a quantized cache also wins at hd128, so that exclusion (added for the upstream parameters) is gone on Xe2. `GGML_VK_XE2_FA_LEGACY=1` restores the old parameters and the exclusion.
Models (`b50-env-ab.sh`, pp2048, interleaved, two runs per side, legacy -> new): at depth 0: Ornith 1076 -> 1103, gemma-12b 630 -> 688 (+9 %), Bolt 2496 -> 2561, Phi-4 640 -> 651, Qwen3-14B 661 -> 672, Muse 357 -> 368, Devstral 224 -> 228, gpt-oss 840 -> 847, gemma-26B 604 -> 609, LFM 924 -> 929; at depth 16384: Phi-4 250 -> 342 (+37 %), Qwen3-14B 254 -> 352 (+38 %), Devstral 132.2 -> 155.3 (+18 %), Magistral 132.2 -> 155.3, Muse 271 -> 312 (+15 %), Ornith 667 -> 758 (+14 %), flint 181 -> 193 (+7 %), gemma-12b 364 -> 392 (+8 %), LFM 729 -> 763 (+5 %), gpt-oss 593 -> 617 (+4 %), gemma-26B 421 -> 433 (+3 %), Bolt 1406 -> 1446 (+3 %), GLM 65.2 -> 65.2. No model slower; decode (neq1 <= 8) is not touched.
Validation (`val-fa-b50` chain): `test-backend-ops` full 23772/23772, wiki QA 25/25 + 5/5, attachment test (the user's command, 41366-token prompt, 6 seeds) 0/6 loops, all `stop`, pp 535 -> 632 t/s (+18 %), tg unchanged.
