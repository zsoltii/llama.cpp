# RX 6900 XT results (Vulkan and ROCm)

Test setup:
- **Machine:** the laptop (i7-11850H), with an AMD Radeon RX 6900 XT (RDNA2, gfx1030, 16 GB) on Thunderbolt as `Vulkan2` / `ROCm0`.
- **Drivers:** RADV (Mesa) and ROCm 7.1.1 (Fedora 44 packages).
- **Builds:**
  - `build-vk`;
  - `build-rocm`, configured with `HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -B build-rocm -DGGML_HIP=ON -DGPU_TARGETS=gfx1030`;
  - upstream master `17701e48d` in `../llama.cpp-upstream/build-rocm`.

Models:
- the Qwen3.5-9B-MTP UD-Q4_K_XL;
- the models of the R720 hybrid work (`hybrid-gpu-cpu-results.md`): gemma-4-12b-it UD-Q4_K_XL, Qwen3-14B Q4_K_M, gpt-oss-20b UD-Q4_K_XL, Qwen3.8-27B UD-IQ4_XS;
- bge-m3, converted to the hybrid f16 GGUF.

The measurements use `bench/prof/model-bench.sh`:
- llama-bench, FA on, q8_0 KV, `-ngl 99`;
- pp512 and tg128 at depth 0 and 8192;
- 3 repetitions.

## Findings

1. **ROCm aborted in every FA prompt with head size <= 128** on gfx1030: `GGML_ASSERT(max_blocks_per_sm > 0)` in `launch_fattn`.
   - **Cause:** `hipOccupancyMaxActiveBlocksPerMultiprocessor` limits a block to `regsPerBlock` = 32768 registers, which is one SIMD. The 256-thread tile kernel for hd128 uses 220 VGPRs (57k registers per block), so the query returns 0, but the kernel runs fine. Upstream master aborts the same way.
   - **Fix:** take at least 1 block per SM on HIP. `test-backend-ops` ROCm0: 20088/20088.
2. **ROCm FA decode is 3-5x slower than Vulkan** with a quantized KV cache.
   - `test-backend-ops perf`, single token, us:

     | shape | ROCm | Vulkan |
     |---|---|---|
     | Qwen3-14B hd128 gqa5 kv8704, q8_0 | 230 | 66 |
     | gpt-oss hd64 gqa8, q8_0 | 145 | 45 |
     | Qwen3.5 hd256 gqa4 kv20736, q8_0 | 494 | 102 |

   - In the model this is the tg drop with depth: Qwen3-14B 45.1 -> 33.3 t/s on ROCm (d0 -> d8192), 43.0 -> 38.8 on Vulkan.
   - **Kernel choice:** the vec kernel computes every Q head in its own block. The tile kernel needs an f16 copy of the cache.
   - **GQA variant of the vec kernel** (several Q heads of a K/V head per block, `ncols2`):
     - it helps only at hd256 with 4 heads per block: Qwen3.5 494 -> 362 us;
     - it is slower for hd128 gqa5 (230 -> 359), hd64 gqa8 (145 -> 267) and hd256 gqa6 (211 -> 285);
     - it is therefore enabled only for hd256 with a GQA ratio divisible by 4, on HIP.
   - The remaining gap needs a different decode kernel; it is still open.
3. **Vulkan FA prefill on RDNA2 was 2x slower than ROCm** at depth.
   - Qwen3-14B hd128 gqa5, 512 rows, kv 8704: f16 10.2 ms vs 5.2 ms.
   - A sweep of the scalar FA tile (block rows/cols, row split, workgroup size, occupancy limit) on the shapes of every model found 128-thread workgroups without row split.
   - The sweep has to drop the configs where a thread gets no KV columns (`Bc * D_split * row_split < workgroup size`), or a row group is not whole subgroups. Those compute garbage quickly: `test-backend-ops perf` does not check results.
   - Results, ms, f16 / q8_0:

     | shape | config | before | after |
     |---|---|---|---|
     | hd64 gqa8 kv8704 | Br 8, Bc 64 | 8.3 / 11.0 | 6.5 / 8.1 |
     | hd128 gqa5 kv8704 | Br 8, Bc 64 | 10.2 / 11.9 | 6.1 / 7.1 |
     | hd256 gqa4 kv8704, quantized KV only | Br 8, Bc 32 | q8_0 6.4, q4_0..iq4_nl 8.2-10.7 | 5.0, 5.9-7.0 |

     With f16 KV, hd256 is 3% slower with this config. hd512 (gemma-4 global layers) has no better valid config.

## Model benchmarks (t/s, before -> after the two speedups)

| backend | model | pp512 d0 | tg128 d0 | pp512 d8192 | tg128 d8192 |
|---|---|---|---|---|---|
| Vulkan | Qwen3.5-9B | 1666 | 56.2 | 1331 -> 1340 | 54.8 -> 55.1 |
| Vulkan | gemma-4-12b | 1185 | 41.1 | 788 | 39.2 |
| Vulkan | Qwen3-14B | 1074 | 43.0 | **661 -> 777 (+17.6%)** | 38.8 |
| Vulkan | gpt-oss-20b | 2831 | 110.7 | **2059 -> 2163 (+5.1%)** | 103.4 -> 105.1 |
| Vulkan | Qwen3.8-27B | 539 -> 559 | 24.5 | 440 | 24.1 |
| ROCm | Qwen3.5-9B | 1622 | 62.7 | 1466 | **55.7 -> 58.4 (+4.8%)** |
| ROCm | gemma-4-12b | 1096 | 43.8 | 926 | 41.3 |
| ROCm | Qwen3-14B | 945 | 45.1 | 687 | 33.3 -> 33.5 |
| ROCm | gpt-oss-20b | 3130 | 118.1 | 2175 | 107.6 |
| ROCm | Qwen3.8-27B | 623 | 25.9 | 561 | 23.2 |

Embeddings, bge-m3 f16, `-embd 1`, Vulkan: pp512 12.1k, pp2048 13.2k -> 13.9k t/s. ROCm: pp2048 13.5k t/s (its pp512 has a large run-to-run spread).

## Comparison with brew and upstream (first round, 325 W)

Builds compared:
- **brew:** llama.cpp b11669 (`620d2225c`), Vulkan only.
- **upstream:** master `17701e48d`, Vulkan and ROCm.
- **own:** `speedup` with the fixes above (`tuned1`).

All builds were run with `model-bench.sh` on the same card.

On upstream ROCm, FA aborts (`max_blocks_per_sm > 0`) on every model except gpt-oss. The usable upstream ROCm configuration is therefore FA off with an f16 KV cache (`FA=0`, tag `cmp-nofa`). Own ROCm with FA off gives the same numbers as upstream with FA off.

bge-m3 does not load on brew or upstream: the hybrid GGUF needs this fork.

t/s, pp512 / tg128:

| model | depth | brew Vulkan | upstream Vulkan | upstream ROCm | own Vulkan | own ROCm |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 0 | 1450 / 52.5 | 1499 / 56.4 | 1566 / 62.4 (no FA) | 1664 / 56.4 | 1623 / 62.0 |
| Qwen3.5-9B | 8192 | 1055 / 51.3 | 1080 / 54.4 | 950 / 53.2 (no FA) | 1340 / 55.1 | 1465 / 58.4 |
| gemma-4-12b | 0 | 1060 / 33.1 | 1079 / 41.6 | 955 / 44.5 (no FA) | 1185 / 41.3 | 1096 / 43.8 |
| gemma-4-12b | 8192 | 690 / 31.5 | 706 / 39.2 | 777 / 33.0 (no FA) | 787 / 39.1 | 926 / 41.1 |
| Qwen3-14B | 0 | 943 / 42.6 | 989 / 43.3 | 871 / 43.5 (no FA) | 1078 / 42.8 | 945 / 45.4 |
| Qwen3-14B | 8192 | 586 / 38.0 | 599 / 38.5 | 158 / 21.0 (no FA) | 777 / 38.9 | 688 / 33.5 |
| gpt-oss-20b | 0 | 2412 / 112.5 | 2482 / 117.6 | 3117 / 114.8 | 2833 / 110.6 | 3116 / 118.2 |
| gpt-oss-20b | 8192 | 1585 / 104.5 | 1641 / 108.8 | 2190 / 104.9 | 2163 / 105.1 | 2179 / 107.9 |
| Qwen3.8-27B | 0 | 485 / 24.5 | 545 / 24.6 | 611 / 25.9 (no FA) | 559 / 24.5 | 630 / 25.9 |
| Qwen3.8-27B | 8192 | 380 / 24.0 | 418 / 24.2 | 364 / 21.9 (no FA) | 440 / 24.1 | 561 / 23.2 |

Own ROCm against upstream ROCm:
- **Prefill at depth 8192:**
  - Qwen3.5-9B: +54%;
  - gemma-4-12b: +19%;
  - Qwen3-14B: 4.3x;
  - Qwen3.8-27B: +54%.
- **Decode at depth 8192:**
  - Qwen3.5-9B: +10%;
  - gemma-4-12b: +25%;
  - Qwen3-14B: +60%;
  - Qwen3.8-27B: +6%.
- **Why:** FA works on gfx1030, so a q8_0 KV cache is usable.
- **gpt-oss:** pp is the same; tg is +3%.

Own ROCm against brew:
- **Faster:**
  - prefill: +0-30% at depth 0 and +17-48% at 8k;
  - decode: +5-32%.
- **Slower:** decode at 8k on Qwen3-14B (-12%) and Qwen3.8-27B (-3%). This is the ROCm decode FA gap below.

Own Vulkan against upstream Vulkan:
- **Prefill:** +3-14% at depth 0, +5-32% at 8k.
- **Decode:** the same, except gpt-oss, which is 6% / 3.4% slower (110.6 vs 117.6 t/s). That is a regression in the branch and is still open.

## Second round: transfers, concat, GQA decode, KV scratch (292 W)

The card's power cap was lowered from 325 W to 292 W for this round, so its numbers are not directly comparable with the tables above.

Changes:
- **`b9fe1f552` tiled concat (Vulkan, CUDA/HIP).** The delta-net conv input concat of Qwen3.5/3.8 has a transposed src1, so the plain kernel reads it uncoalesced. A 32x32 shared-memory tile: 409 -> 82 us on Vulkan, 316 -> 47 us on ROCm. pp +1.7-2.8% on Qwen3.5/3.8; KLD bit-identical.
- **`a2ea786f9` Vulkan host uploads.**
  - The scheduler input staging used `set_tensor_async`, which on RADV with ReBAR cost a queue wait per copy. Small inputs are now copied by the CPU when the backend is idle and the destination is host-coherent. gpt-oss tg d0 110.6 -> 117.3 (upstream 117.6), d8k 105.1 -> 110.0.
  - Unpinned host weights (a multi-device instance disables host-memory import on AMD) went through a CPU memcpy into ReBAR VRAM at 0.2 GB/s over Thunderbolt. They now use staged DMA at 1.4-1.9 GB/s. Hybrid Qwen3.8-27B (fit for 128k ctx) pp512: 49 -> 276 t/s at d0, 48 -> 242 at d8k.
- **`e92ee173b` HIP FA vec GQA decode.** 2 Q heads per block for every even GQA ratio (q5_0/q5_1 only above GQA 4), 2 threads per K row for q8_0/iq4_nl and 4 for the others; it replaces the 4-head variant, which register pressure made slower. Qwen3.8-27B iq4_nl tg: d8k 23.5 -> 25.0, d32k 18.6 -> 23.3; Qwen3.5-9B q8_0 tg d8k 57.4 -> 60.8.
- **`955d8d945` Vulkan quantized KV prefill on RDNA2.** The f16 dequant scratch path is about 2.7x slower in real models than in `test-backend-ops` with the same dispatch parameters (cause unknown, data dependent). The direct quantized path is now used at head size >= 256 on AMD RDNA2; the scratch path still wins at hd64/hd128. pp512 d8k / d32k: Qwen3.8 iq4_nl 434 / 234 -> 474 / 327, Qwen3.5 q8_0 1346 / 729 -> 1494 / 1099, gemma-4 q8_0 767 / 365 -> 941 / 616.

Tests: ROCm `test-backend-ops` 20099/20099; FA ROCm 4682/4682, Vulkan 5702/5702; CONCAT on both backends.

### Comparison at 292 W

Same builds as the first round (brew b11669, upstream master `17701e48d`), against `speedup` at `955d8d945`. Tag `w292`, q8_0 KV, FA on. Upstream ROCm still aborts in FA except on gpt-oss, so its column is FA off with an f16 KV cache (`w292-nofa`).

t/s, pp512 / tg128:

| model | depth | brew Vulkan | upstream Vulkan | upstream ROCm | own Vulkan | own ROCm |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 0 | 1202 / 57.0 | 1502 / 57.4 | 1541 / 62.9 (no FA) | 1674 / 57.3 | 1621 / 63.1 |
| Qwen3.5-9B | 8192 | 916 / 55.3 | 1087 / 55.7 | 940 / 53.0 (no FA) | 1500 / 55.1 | 1465 / 60.9 |
| gemma-4-12b | 0 | 933 / 42.1 | 1072 / 42.4 | 940 / 45.6 (no FA) | 1168 / 42.3 | 1076 / 45.5 |
| gemma-4-12b | 8192 | 634 / 40.0 | 699 / 40.2 | 763 / 33.5 (no FA) | 943 / 40.1 | 910 / 42.8 |
| Qwen3-14B | 0 | 817 / 43.3 | 963 / 43.7 | 854 / 44.2 (no FA) | 1046 / 43.7 | 927 / 45.2 |
| Qwen3-14B | 8192 | 527 / 38.8 | 587 / 39.1 | 156 / 21.1 (no FA) | 757 / 39.6 | 676 / 33.5 |
| gpt-oss-20b | 0 | 1937 / 116.1 | 2433 / 117.4 | 3011 / 114.5 | 2780 / 117.4 | 3027 / 118.2 |
| gpt-oss-20b | 8192 | 1383 / 109.7 | 1628 / 111.2 | 2149 / 104.8 | 2137 / 110.8 | 2140 / 107.8 |
| Qwen3.8-27B | 0 | 474 / 24.7 | 532 / 24.8 | 597 / 26.0 (no FA) | 555 / 24.7 | 626 / 26.1 |
| Qwen3.8-27B | 8192 | 373 / 24.3 | 409 / 24.4 | 361 / 22.0 (no FA) | 498 / 24.3 | 557 / 25.3 |

Qwen3.8-27B with an iq4_nl KV cache (the user's long-context setting, `KV=iq4_nl DEPTHS=0,8192,32768`, tag `w292-iq4`):

| depth | brew Vulkan | upstream Vulkan | upstream ROCm | own Vulkan | own ROCm |
|---|---|---|---|---|---|
| 0 | 472 / 24.7 | 528 / 24.7 | 136 / 22.3 | 553 / 24.6 | 626 / 25.7 |
| 8192 | 376 / 24.0 | 412 / 24.2 | 5.0 / 3.5 | 473 / 24.0 | 556 / 25.0 |
| 32768 | 235 / 22.5 | 248 / 22.7 | 1.3 / 1.0 | 326 / 22.1 | 415 / 23.3 |

Upstream ROCm has no FA kernel for iq4_nl KV on gfx1030, so its FA falls back to the CPU and collapses.

Own Vulkan:
- **Against upstream Vulkan:** prefill +4-14% at depth 0 and +22-38% at 8k; Qwen3.8 iq4_nl at 32k +31%. Decode is the same within 1%, except Qwen3.8 iq4_nl at 32k (-2.4%).
- **Against brew:** prefill +17-44% at depth 0, +34-64% at 8k, +39% on Qwen3.8 iq4_nl at 32k. Decode is the same or up to +2%, except Qwen3.8 iq4_nl at 32k (-1.7%).
- The gpt-oss decode regression of the first round is gone (117.4 = upstream).

Own ROCm:
- **Against upstream ROCm (no FA):** prefill at 8k +56% Qwen3.5, +19% gemma-4, 4.3x Qwen3-14B, +55% Qwen3.8; decode at 8k +15%, +28%, +59%, +15%. gpt-oss (FA works upstream): pp the same, tg +3%.
- **Against brew:** prefill +13-56% at depth 0, +28-60% at 8k; decode +4-10% at 8k, except Qwen3-14B (-14%) and gpt-oss (-2%).
- **Against the best upstream build at 32k** (Qwen3.8 iq4_nl): pp 415 vs 248 (+67%), tg 23.3 vs 22.7 (+3%).

### Hybrid GPU + CPU (Qwen3.8-27B, fit for 128k ctx)

With the server's default fit margin and the mmproj loaded, part of the FFN runs on the CPU; the laptop's RAM reads about 20 GB/s and the CPU FFN already uses 18 GB/s, so more threads do not help (`-t 16` is slower than 6). pp2048 / tg32:

| fit target, ubatch | Vulkan | ROCm |
|---|---|---|
| 1024, 512 (server default) | 240 / 5.8 | 271 / 5.5 |
| 256, 512 | 295 / 7.9 | 334 / 6.8 |
| 256, 256 | 220 / 8.8 | 251 / 8.1 |
| 256, 1024 | 324 / 5.7 | 392 / 5.7 |

With `--no-mmproj` and an iq4_nl or q4_1 KV cache the model fits on the GPU at 128k ctx: about 24.8 t/s tg on ROCm. On Vulkan, `GGML_VK_VISIBLE_DEVICES=<AMD index>` lets host memory be imported for the AMD card (fit 256, ub 512: pp 295 -> 316).

## Third round: Qwen3.8-27B for agentic use (300 W, 2026-11-12)

Target: the user's command, Qwen3.8-27B UD-IQ4_XS, 128k ctx, iq4_nl K and V, `--fit-target 64 -ub 256 -b 256 --no-mmproj`, with 15-20k-token prompts and long answers. The card is `Vulkan1` / `ROCm0` now (the T1200 is `Vulkan0`).

Baseline, 20.7k-token wiki prompt, 512 generated tokens:

| backend | pp t/s | tg t/s |
|---|---|---|
| Vulkan | 430 | 22.4 |
| ROCm | 519 | 23.6 |

Weights per decoded token: 13.45 GB (iq4_xs 61%, q5_K 14% with the LM head, iq3_s 9%, q4_K 7%, iq3_xxs 4.5%). At 512 GB/s that is about 26 ms, against 44.7 ms measured on Vulkan.

### Findings

1. **Mat-vec microbenchmarks lie on RDNA2.** A single 17408x5120 iq4_xs matrix (47 MB) stays in the 128 MB Infinity Cache, and `test-backend-ops` reports 1.3 TB/s.
   - New perf cases use 8 different matrices (`bs=[8,1]`), so the weights come from VRAM.
   - With them, every type used by the model runs at 485-500 GB/s on Vulkan (95-97% of peak). ROCm is the same, except iq2_s (395-411), iq3_xxs (432-470) and iq3_s (455-472).
   - In the model, the Vulkan mat-vecs reach 410 GB/s on average (GGML_VK_PERF_LOGGER). The difference is a fixed cost of about 5-9 us per dependent dispatch, the same as the floor of the small ops (ADD, GLU, MUL: 5.8 us each).
   - Not the cause:
     - MMVQ (`GGML_VK_DISABLE_MMVQ`: +2%; the IQ types do not use it);
     - rows per workgroup (`GGML_VK_RM_KQ` 1 and 4 are slower);
     - the clocks (MCLK 1000 MHz, SCLK ~2.6 GHz, 265 W during decode).
2. **Decode step on Vulkan, 20.7k context:** 44.3 ms of GPU time, made of:
   - mat-vec 32.8 ms;
   - FA 3.3 ms (117 GB/s);
   - about 1300 small ops, 8.3 ms.
3. **Vulkan decode FA (hd256, GQA rows 4-8).**
   - Before, the scalar path used row_split 4 with 8 rows, so every K/V value was dequantized by 4 row groups, and 2 of the 8 rows were padding at GQA 6.
   - The new config is one row group of 128 threads with exactly n_rows rows, Bc 32 and D_split 16.
   - RX 6900 XT, kv 20736, us:

     | gqa | f16 | q8_0 | iq4_nl |
     |---|---|---|---|
     | 6 | 111 -> 83 | 121 -> 82 | 189 -> 101 |
     | 4 | 203 -> 78 | 104 -> 68 | 167 -> 85 |

   - kv 33280, gqa 6: f16 233 -> 171, q8_0 175 -> 119, iq4_nl 271 -> 145 us. Multi-token decode (nb 2, 3) is also faster for every type.
   - Qwen3.8 wiki tg 22.37 -> 22.92.
4. **Vulkan prefill MMQ tiles on RDNA2.**
   - Without coopmat, AMD had the large tile disabled, so prefill ran on the 128-thread 64x64 tile.
   - The large integer dot tile is now enabled on RDNA2 for the MMQ path only, with 4 waves: 64x64 warp tiles, or 128x32 for the K-quant layout. q5_K gets 8 waves of 32x64.
   - 17408 x 512 x 5120, TFLOPS:

     | type | before | after | ROCm |
     |---|---|---|---|
     | iq4_xs | 32.6 | 33.9 | 37.7 |
     | iq3_s | 29.6 | 32.0 | 35.4 |
     | q4_K | 31.8 | 35.8 | |
     | q5_K | 23.8 | 30.4 | 26.1 |
     | q3_K | 26.0 | 28.5 | |

   - Qwen3.8 wiki pp 431 -> 449.
5. **The f16 KV scratch prefill mystery is not memory placement.**
   - With iq4_nl KV, `test-backend-ops` (kv 16384, 256 rows) gives:
     - scratch 7.2 ms;
     - direct 10.5 ms.
   - In the model, with the same dispatch parameters (`GGML_VK_FA_DEBUG`: Br 16, Bc 32, split_k 3), the scratch path takes 15.9 ms per call and the direct path 9.9 ms.
   - The scratch time grows superlinearly with depth: 1.23 ms at 2k keys, 7.4 at 8k, 15.9 at 16k.
   - The direct path grows linearly.
   - The scratch path is just as slow with `-c 32768`, where VRAM is free, and with only the AMD device visible.
   - So the direct path stays for hd256 on RDNA2.
6. **Prefill FA tile sweep** (quantized KV, 256 rows): no config beats the current one (Br 8, Bc 32, 128 threads). The dequant per row block is the cost.
7. **ROCm decode FA** is compute bound in the GQA vec kernel: about 180 us at kv 20736 for q8_0 and iq4_nl alike. None of these helped:
   - 3 heads per block: 459 us, from register pressure;
   - 4 threads per K row for iq4_nl: 273 us;
   - more parallel blocks: the HIP occupancy query returns 1 block per SM, so only 120 blocks run, but up to 8 blocks per SM only help f16 (307 -> 137 us).

   A faster ROCm decode needs a new kernel.
8. **Other ROCm paths:**
   - the FFN gate/up/GLU mat-vec fusion already exists in the CUDA backend;
   - MMQ prefill is 10-15% ahead of Vulkan;
   - no ROCm code was changed in this round.

### Result, 20.7k-token prompt, 512 generated tokens

| backend | pp t/s | tg t/s |
|---|---|---|
| Vulkan, before | 430 | 22.4 |
| Vulkan, after | 449 | 22.9 |
| ROCm (unchanged) | 519 | 23.6 |

Validation (Vulkan, RX 6900 XT):
- `test-backend-ops`: 22297/22297.
- Wiki QA: Qwen3.5-9B-MTP and Qwen3.8-27B (user command) both 25/25 answered, 5/5 abstained.
- Story loop test, p1, 6 seeds (Qwen3.5): default sampling 5/6 not ok, Qwen sampling 1/6, the same as the second-round baseline.
- Attachment test, Qwen sampling, 6 seeds: 0/6 loops; pp ~1160 t/s (41k tokens), tg ~64.4 t/s.

## Fourth round: prefill, and the fastest server command (2026-11-12)

Same card, model and use case as the third round (Qwen3.8-27B UD-IQ4_XS, iq4_nl K/V, 15-20k-token prompts, 3-4k
generated tokens). Prefill profile (Vulkan, pp512 at d16384, 1170 ms per ubatch): MUL_MAT 68%, FLASH_ATTN_EXT 27%,
GATED_DELTA_NET 1.4%, the rest small ops.

### Findings

1. **The FA prefill "f16 scratch mystery" (third round, finding 5) was the causal mask.**
   - `test-backend-ops` fills the mask with random values. A model mask is all zero except the causal triangle, so
     the scalar shader skips the mask load (`MASK_OPT_ALL_ZERO`) in almost every block.
   - That load had the only barrier of the KV loop. Without K/V staging in shared memory, the subgroups of a
     workgroup then drift apart and read K/V on their own.
   - f16 KV, hd256, gqa 6, kv 33280, 512 rows: 26 ms with a random mask, 77 ms with a causal one.
   - Fix: a barrier in the all-zero branch when there is no staging: 77 -> 24 ms. On the T1200 it is neutral
     (q8_0 hd256 99 -> 91 ms).
2. **With that fixed, the f16 scratch beats the direct quantized path on RDNA2 for every head size.** So the RDNA2
   hd >= 256 exception is gone.
   - hd256 f16 prefill has its own tile now: Br 16, Bc 32, row split 2, 128 threads, 23.7 -> 19.9 ms.
   - iq4_nl prefill FA, kv 33280: 38 -> 21 ms (ROCm: 24.9 ms).
   - pp512 @ d32768, q8_0 / iq4_nl KV:
     - Qwen3.5-9B: 1020 / 893 -> 1054 / 1062;
     - gemma-4-12b: 606 / 464 -> 673 / 663.
   - Qwen3.8 pp1024 @ d16384, ub 1024: 427 -> 495 (ROCm 505).
3. **The scratch is not part of the scheduler's reservation.** With the MTP draft on a full card (~90 MiB free at
   128k), the growing scratch over-committed VRAM: the driver paged buffers out, with 3-7 s stalls per ubatch after
   8k tokens and pp 77 t/s.
   - The scratch now grows only while the device has room, in 64 MiB steps.
   - Otherwise the scalar FA runs in KV chunks. Each chunk is dequantized into the scratch, and the O/L/M state
     goes from chunk to chunk through two split_k slots.
   - 8k-key chunks cost nothing (kv 33280: 24.5 ms whole, 24.0 chunked), 1k chunks 6%.
   - MTP server pp: 77 -> 451 t/s.
4. **ROCm MMQ on RDNA2:** J 128 tiles for q4_K and q5_K, 27.9 -> 31.2 and 26.2 -> 30.7 TFLOPS.
   - The IQ types lose 10-18% with J 128.
   - Other I / J / thread counts, and the FA tile configs (also 64 columns per block for hd256), were not faster.
   - ROCm pp +2%.
5. **MTP works with the Qwen3.8 GGUF** (it has the nextn layer) and is the biggest win for long answers.
   - `--spec-draft-n-max 1` is best: tg 22.8 -> 33-35 t/s (acceptance 0.75-0.80). With n-max 2 it is 25-26, with
     n-max 3 it is 22.
   - The draft KV must be iq4_nl (`-ctkd iq4_nl -ctvd iq4_nl`). With q8_0, `--fit` moves an FFN to the CPU.
   - Larger ubatches do not fit with MTP.
6. **ROCm has less free VRAM than Vulkan** (16196 vs 16351 MiB at start, compute buffer 176 vs 138 MiB), and its
   memory pool (MMQ src1, FA f16 K/V) is outside `--fit`.
   - With MTP at 128k, the fit offloads 2 FFNs (tg only 23-27).
   - At 116k it fits, but the first ubatch fails with out of memory in the pool.
   - 100k works.
7. **Without MTP, larger ubatches help prefill.**

   | backend | ub 256 | ub 512 | ub 1024 |
   |---|---|---|---|
   | Vulkan | 477 | 515 | 528 |
   | ROCm | 520 | 544 | 549 |

   - Wiki 20.7k pp, t/s.
   - At ub 2048, Vulkan offloads a layer.

### Fastest command, 20.7k wiki / 15.8k code prompt, 3500 generated tokens (default sampling, seed 1)

| backend | command | pp t/s | tg t/s | time for 20.7k + 3500 |
|---|---|---|---|---|
| Vulkan | user (ub 256) | 477 / 489 | 22.8 / 23.1 | 197 s |
| Vulkan | ub 1024 | 528 / 538 | 23.0 / 23.1 | 192 s |
| Vulkan | MTP, ub 256, 128k | 451 / 462 | 33.4 / 34.6 | 151 s |
| ROCm | user (ub 256) | 520 / 517 | 23.7 / 23.9 | 188 s |
| ROCm | ub 1024 | 549 / 568 | 23.6 / 23.9 | 186 s |
| ROCm | MTP, ub 256, 100k | 496 / 511 | 32.0 / 35.3 | 151 s |

Vulkan:

```
LLAMA_MTP_DEFER_CATCHUP=1 llama-server -hf unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS -c 128000 -fa on --parallel 1 \
  -ctk iq4_nl -ctv iq4_nl --fit-target 64 -ub 256 -b 256 --no-mmproj -dev Vulkan1 \
  --spec-type draft-mtp --spec-draft-n-max 1 -ctkd iq4_nl -ctvd iq4_nl
```

ROCm: the same with `-c 100000 -dev ROCm0`. Without MTP, `-ub 1024 -b 1024` is the fastest on both backends.

Validation (RX 6900 XT, after both commits):

| test | Vulkan | ROCm |
|---|---|---|
| `test-backend-ops` | 22303/22303 | 20127/20127 |
| wiki QA: Qwen3.5-9B-MTP, Qwen3.8 user command, Qwen3.8 MTP command | 25/25 + 5/5 for each | 25/25 + 5/5 for each |
| story loop, p1 6 seeds, default / Qwen sampling (Qwen3.5) | 5/6 / 1/6 not ok | 6/6 / 0/6 not ok |
| attachment test, 6 seeds (Qwen3.5) | 0/6 loops, pp ~1205, tg ~64 | 0/6 loops, pp ~1174, tg ~61 |

The loop results are the same as the earlier baselines. The FA tests also pass on the T1200, with and without
`GGML_VK_FA_KV_CHUNK=256`.

## Validation (Qwen3.5-9B-MTP, the user's server command)

| test | Vulkan | ROCm |
|---|---|---|
| KLD, q8_0 KV vs the B50 f16 reference | mean 0.0029, 99.9% 0.183, same top p 98.1% | mean 0.0018, 99.9% 0.124, same top p 98.1% |
| wiki QA | 25/25 answered, 5/5 abstained | 25/25 answered, 5/5 abstained |
| story loop test, p1 6 seeds, default / Qwen sampling | 5/6 / 1/6 not ok | 6/6 / 0/6 not ok |
| attachment test, 6 seeds | 0/6 loops; pp ~827, tg ~63 t/s | 0/6 loops; pp ~1127, tg ~58.8 t/s |

Notes:
- **Vulkan max KLD:** it is 12.3, but upstream Vulkan on this card also shows single outliers (max 4.76, 99.9% 0.326). It is one token, not a shift in the distribution.
- **Story loop with default sampling:** it loops on every backend; the Qwen sampling settings are what matter.

During the brew Qwen3.8-27B run the eGPU dropped off the Thunderbolt bus once (`amdgpu: device lost from bus`), which froze the machine. The rerun went through.

## Remaining gaps

- **ROCm decode FA with q4_0 KV.** The GQA vec kernel is still slow for q4_0 (906 us at GQA 6, against 266 for iq4_nl); Qwen3-14B q8_0 still loses 26% tg at 8k, versus 10% on Vulkan.
- **ROCm FA prefill memory:** the f16 K/V conversion and the MMQ buffers come from the pool, outside `--fit`.
  - On a full card (MTP draft, 116k+ ctx) the first ubatch fails with out of memory.
  - A KV-chunked conversion like the Vulkan one would fix it.
- **ROCm hd256 FA prefill** stays at about 17 TFLOPS (tile kernel), against 21 on Vulkan now.
- **Vulkan prefill at depth is below ROCm** on Qwen3.8 (326 vs 415 t/s at 32k), and Vulkan decode at 32k is 2% below upstream.
- **Vulkan tg at short context is 4-12% below ROCm** on most models: mat-vec and small-op launch overhead (about 19% of a decode step).
- The second-round commits still need the story loop, attachment and wiki QA validation runs.

## Fifth round (2026-11-15): token generation at 100k context on ROCm

Goal: generation speed must not fall off at 100k+ context. RX 6900 XT, ROCm0, llama-bench tg64 at depth 0 / 100000, `-ub 512`.
Single llama-bench runs are disturbed by clock ramp (Qwen3.5-9B q8_0 @100k read 30.3 once, 47.17 +- 0.13 with `-r 4`): use `-r 3` or more.
`test-backend-ops` FLASH_ATTN_EXT needs a kv length that is a multiple of 256 (the vec kernel needs `K->ne[1] % 256 == 0`; 100000 silently goes to the tile kernel), so the decode cases use 99840.

Changes (commits 79ae27493, 93b7ffbf3):
- iq4_nl KQ dot with one table lookup for both nibble halves, partial unroll (2 / 8) in the GQA vec kernel, now also on HIP. Qwen3.8 shape (hd256, gqa 6, kv 33280), us per layer: iq4_nl 267 -> 153, q4_1 275 -> 170, q5_0 312 -> 217, q5_1 288 -> 220, q4_0 913 -> 222 (3 heads), q8_0 269 -> 228 (3 heads). Qwen3.8-27B tg at 100k 19.45 -> 21.48 t/s (depth 0: 25.3 -> 25.6; the drop 23% -> 16%).
- 3 heads per block (gqa 6) only for q8_0 and q4_0: iq4_nl 153 -> 320, q4_1 170 -> 357, q5 220 -> 540-650 with 3 heads.
- Multi-head GQA vec path for head sizes 64 and 128 on HIP (gpt-oss-20b: hd64, gqa 8, sinks), kv 99840: q8_0 1551 -> 431 us (f16: 484), iq4_nl 699 -> 662. gpt-oss q8_0 tg at 100k 52.6 -> 65.0 (depth 0: 114.4). The gate is HIP only; CUDA is untested.
- Build fixes for HIP: `__shfl_down_sync` macro, host-callable `flash_attn_ext_f16_quant_row_bytes`.

Dead ends (per layer, us): 4 K threads for iq4_nl at gqa 6 (153 -> 170); 4 heads per block for hd64 (431 -> 826); vec kernel for hd512 with 2 / 3 / 4 heads (f16 898 -> 4000 / 4000 / 13000, q8_0 1543 -> 1603 / 1602 / 2259).

Decode at 100k, tg64 at depth 0 -> 100000 (t/s):

| model | KV | now |
|---|---|---|
| Qwen3.8-27B IQ4_XS | iq4_nl | 25.6 -> 21.5 |
| Qwen3.5-9B Q4_K_XL | q8_0 | 62.6 -> 47.2 |
| gpt-oss-20b | q8_0 | 114.4 -> 65.0 |
| gemma-4-12b | f16 | 48.0 -> 33.9 |
| gemma-4-12b | q8_0 | 45.9 -> 28.5 |

For gemma-4-12b the global layers (hd512, 1 KV head, gqa 16) run on the tile kernel: f16 898 us per layer (bound about 400), q8_0 1543 (the cache is converted to f16 first), iq4_nl 1369. On 16 GB the f16 KV fits at 262k, so f16 is the better choice there.

Open: a quantized K/V tile load for the hd512 tile kernel; the remaining attention gap at 100k (hd256 iq4_nl is at about 50% of the bandwidth bound); gpt-oss iq4_nl hd64 (662 us against 431 for q8_0); CUDA check of the hd64 / hd128 multi-head path on the RTX 3090.

### Fifth round, part 2: more parallel blocks for decode (commit 7ea10527d)

The HIP occupancy query is forced to 1 block per CU, so `launch_fattn` sized the grid for one wave of blocks and single-token decode was latency bound. It now uses at least nsm/2 blocks per output tile and 4*nsm in total when `Q->ne[1] == 1`.
- A parallel-block sweep at kv 99840 (us, default -> best): hd256 gqa 4 iq4_nl 453 -> 264, q8_0 594 -> 461; hd64 gqa 8 iq4_nl 658 -> 388, q8_0 401 -> 335; hd512 gqa 16 f16 898 -> 534 (80 blocks), q8_0 1539 -> 1308 (40), iq4_nl 1365 -> 1148 (40); hd256 gqa 6 kv 33280 q8_0 228 -> 115. f16 hd256 at gqa 6 (tile kernel) 310 -> 195.
- All 184 single-token FLASH_ATTN_EXT cases of `test-backend-ops perf`: mean time x0.78, 134 cases more than 5% faster, 3 slower (at most 7%: hd64 kv 7680-8704 q8_0, hd512 kv 16384 f16).
- tg64 at depth 0 -> 100000, `-r 3`: Qwen3.8-27B iq4_nl 25.6 -> 21.7, Qwen3.5-9B q8_0 62.8 -> 50.3, gemma-4-12b f16 48.1 -> 37.5, gpt-oss-20b q8_0 115.2 -> 64.8.

Validation on this state (ROCm0, Qwen3.5-9B MTP, q8_0 KV, `-c 100000`): FLASH_ATTN_EXT 4828/4828; attachment test 0/6 loops (seeds 7-12, qwen sampling, pp 1175, tg 58.4-59.7, acceptance 0.69-0.72); wikiqa 25/25, abstention 5/5. `loop-run.sh` has no ROCm config, so the story loop test was not run.

Remaining decode gaps at 100k (share of the depth-0 speed lost): gpt-oss 44%, gemma-4-12b 22%, Qwen3.5-9B 20%, Qwen3.8-27B 15%. For gpt-oss the full-attention layers cost about 0.34-0.43 ms each; for Qwen3.8 the iq4_nl kernel (gqa 6) is compute bound in the dequant, about 2x above the bandwidth bound.

## Sixth round (2026-11-17): prefill and decode per quantization type, merge validation

The 6900 XT was power limited to 292 W for this round (reference numbers below were all re-measured in the same session).

**Merge validation (ROCm0, origin/master b12466 merged, Qwen3.5-9B MTP, q8_0 KV, `-c 100000`):** test-backend-ops 21048/21048; wiki QA 25/25, 5/5; attach test 0/24 loops (24/24 `stop`, pp 1172-1176, tg 64.5-66.4, acceptance 0.70-0.75). tg at depth 0 -> 100000, `-r 1` (t/s): Qwen3.5-9B q8_0 63.0 -> 50.6, iq4_nl 62.2 -> 53.6; gpt-oss q8_0 116 -> 72.7; Ornith q8_0 65.0 -> 51.9; gemma-4-12b q8_0 45.8 -> 29.0. A single `-r 1` run can read low after the clock ramp (gpt-oss q8_0 depth 0 read 82.7 once, 116.1-116.2 with `-r 3`).

**Where the prefill time goes.** `GGML_CUDA_OP_PROF=1` (new, CUDA/HIP backend) prints the GPU time per op / quantization type / batch class at exit (graphs are disabled while it is on, every node is synchronized, so per-op times include about 10-13 us of event overhead and the shares are what matters). `GGML_CUDA_OP_PROF_SHAPES=1` adds the tensor name and shape for non-q4_K matmuls. The "MUL_MAT f32/bf16 n>8" rows with 2 calls of 80-90 ms are the one-time rocBLAS initialisation of the first call, not steady-state cost. Prefill is q4_K/q5_K/q6_K/iq4_xs matmul (62-92 %) plus flash attention (2-9 %) in every dense model; decode is mat-vec (50-70 %), FA (5-13 %), and 14-17 us small ops (SET_ROWS, ADD, MUL, ROPE, GET_ROWS, CONCAT).

**Validation after the MMQ/mat-vec/BLAS changes (commit c78c81973):** wiki QA 25/25, 5/5; attach test 0/24 loops, 24/24 `stop`, pp 1200-1217 (1172-1176 before), tg 64.0-66.6, acceptance 0.67-0.75; test-backend-ops MUL_MAT 2721/2721 and MUL_MAT_ID 1069/1069 (ROCm0).

**MMQ per type, MUL_MAT 4096x512x14336 (TFLOPS):**

| type | before | now |
|---|---|---|
| q4_K | 24.9 | 30.0 |
| q5_K | 25.0 | 26.8 |
| q6_K | 21.4 | 21.4 |
| q3_K | 24.4 | 24.4 |
| q2_K | 18.1 | 18.1 |
| iq4_nl / iq4_xs / q8_0 | 35.4 / 35.4 / 35.2 | unchanged |
| iq3_xxs / iq3_s / iq2_xxs / iq2_xs / iq2_s | 33.8 / 32.7 / 33.5 / 30.0 / 29.8 | unchanged |

- **q4_K / q5_K dp4a MMQ (commit c2f03d599).** The loader stores one half2 (d*scale, -dmin*min) per row and 32-value sub-block (row stride 9 half2) and, for q4_K, the nibbles unpacked into bytes; the dot product is 8 dp4a plus two FMAs per sub-block. The J=128 tile is dropped (J=64 is faster with the bigger x tile: q4_K 24.8 at J=128 against 30.1 at J=64). Real models, pp2048: Qwen3.5-9B 1675 -> 1777 (+6 %), Qwen3-14B 953 -> 1009 (+6 %), Magistral 597 -> 623 (+4 %); the share of q6_K/attention keeps the model gain below the kernel gain.
- **Dead ends:** hoisting the nibble unpack and the scale products per row only (17.9 TFLOPS: the y operands are re-read per row block); unpacked nibbles with the old scale handling (21.8 at J=128, 25.6 at J=64). q6_K already stores bytes; the extra cost is the integer scale multiplies (4x the `v_mad` count of q4_K in the ISA) and a precombined-scale rewrite saves about one of six epilogue ops, so it was not done.
- **Mat-vec, 4 warps for iq4_nl, iq4_xs, q4_K, q5_K at one column (commit 3be28c63f).** Model tg128 (Qwen3-14B requantized to each type): iq4_nl 49.4 -> 50.8, q5_K 41.9 -> 43.1, q4_K 49.7 -> 50.5, iq4_xs 53.1 -> 53.5. The generic parameter table loses on the heavy types (iq3_s -13 %, q3_K -3 %, q2_K -2 %), 2 or 4 rows per block for iq3_s/q3_K gives +0.5 % / -5 %: dead end. Decode efficiency (share of 512 GB/s): q8_0 92 %, q6_K 93 %, q5_K 83 %, iq4_xs 82 %, q4_K 81 %, iq4_nl 81 %, q3_K 78 %, q2_K 72 %; the rest is the 14-17 us small ops between the matrices.
- **q2_K / q3_K use dequantization + hipBLAS at large batches on RDNA2 (commit c78c81973).** A 14B model runs at about 950 t/s through hipBLAS whatever the type. Qwen3-14B llama-quantize default Q2_K: pp2048 731 -> 929 (ub 512), 752 -> 935 (ub 2048); Q3_K_M 937 -> 1036 at ub 2048 (equal at ub 512). Thresholds ne11 >= 256 (q2_K) and >= 1024 (q3_K); dense only. **q6_K stays on MMQ:** hipBLAS is +13 % on a pure q6_K file (812 -> 913 at ub 512) but 7-9 % slower in Q4_K models (Magistral 622 -> 569, Qwen3.5-9B 1777 -> 1646; the q6_K matmuls there are 4278 against 2540 us per call), so the pure-type benchmark does not transfer to mixed models.

Reproduce: `~/llama-bench-results/quant-types-rocm.sh` (per-type models from `llama-quantize --pure --allow-requantize`; IQ2_XXS/IQ3_XXS need an imatrix), `prof-models-rocm.sh` (op profile of ten models), `base-rocm-all.sh` (pp2048/tg128 of every model that fits).

Baseline pp2048 / tg128 of every model that fits 16 GB (ROCm0, q8_0 KV, ub 512, 292 W): Qwen3.5-9B 1651 / 63.3, Nemotron Bolt 3956 / 69.7, Ornith 9B 1564 / 65.8, gemma-4-12b 1100 / 45.9, Phi-4 990 / 45.1, Qwen3-14B 953 / 45.3, gpt-oss-20b 2942 / 116.3, gemma-4-26B 2698 / 74.2, Devstral 621 / 28.9 (pp512), flint IQ3_XXS 2224 / 75.0, GLM-4.7-Flash 1696 / 68.1, LFM2.5-24B 3466 / 131.6, Magistral 603 / 29.6, Qwen3.8-27B 646 / 26.0, Muse 510 / 26.5.

Open: decode small-op overhead (SET_ROWS for K and V separately, ADD/MUL/ROPE/GET_ROWS at 14-17 us each in profile mode; fusing K+V SET_ROWS would remove about 4-7 % of the decode step in the profile), q6_K/q2_K/q3_K MMQ epilogues, MoE MUL_MAT_ID prefill (gpt-oss mxfp4 1589 us/call, 37 % of its pp), gemma-4 hd512 quantized tile load. A device-lost event (amdgpu SDMA page fault in llama-bench at 17:58, bus loss at 18:25 after a killed test-backend-ops) happened twice during the session; power was lowered afterwards and it did not recur.

### Sixth round, Vulkan on the 6900 XT (RADV, 2026-11-18)

Baseline pp2048 / tg128 of every model that fits (Vulkan1, q8_0 KV, ub 512, build at 18283f93a; `base-vk-all-20261117.txt`), with the ROCm numbers of the same session in brackets: Qwen3.5-9B 1799 / 57.6 (1651 / 63.3), Nemotron Bolt 4062 / 69.8 (3956 / 69.7), Ornith 1871 / 59.2 (1564 / 65.8), gemma-4-12b 1181 / 42.3 (1100 / 45.9), Phi-4 1089 / 43.3 (990 / 45.1), Qwen3-14B 1133 / 43.7 (953 / 45.3), gpt-oss-20b 2721 / 117.4 (2942 / 116.3), gemma-4-26B 1854 / 72.5 (2698 / 74.2), Devstral 650 / 27.0 (621 / 28.9), flint IQ3_XXS 1608 / 67.9 (2224 / 75.0), GLM-4.7-Flash 1700 / 71.3 (1696 / 68.1), LFM2.5-24B 2866 / 116.8 (3466 / 131.6), Magistral 652 / 28.8 (603 / 29.6), Qwen3.8-27B 586 / 24.7 (646 / 26.0), Muse 615 / 25.5 (510 / 26.5). Vulkan prefill is 7-20 % faster than ROCm on the dense models (the ROCm numbers before the MMQ work of this round), but 17-31 % slower on the MoE models (gemma-26B, flint, LFM), and decode is 4-11 % slower on most models.

- **The Vulkan perf logger (`GGML_VK_PERF_LOGGER=1`) mis-attributes time between concurrently running ops** (Q/K/V matmuls in one group): the same group shows a 15 us "200 TFLOPS" matmul next to a 3.3 ms "1.6 TFLOPS" one, while the isolated shapes run at 16-25 TFLOPS. Read the sum over the ops, not single rows.
- **MoE prefill matmul, isolated (MUL_MAT_ID, n = 512), Vulkan vs ROCm:** mxfp4 gpt-oss 1809 vs 1508 us, q4_K GLM gate/up 867 vs 590, q6_K GLM down 955 vs 814, iq3_s gemma gate/up 3146 vs 1865 (10.3 vs 17.4 TFLOPS). The gap is the `mul_mm_id` shader itself, i.e. the matmul redesign item, not a selection problem.
- **Integer-dot (q8_1 activation) matmul on or off, pp2048 (switch removed again):** on is better on dense models (Q8_0 1044 vs 871, Q4_K_M 1201 vs 809, Q6_K 894 vs 693, Bolt 4111 vs 3489, LFM 2877 vs lower); off helps only gemma-26B (+4.3 % with q8_0 dense and iq3_s/iq4_nl ID off), so no per-type change was made.
- **MoE tile size (commit below).** The ID tile was chosen from the whole batch (n = 512). With many experts only a few tokens land on each (flint: 256 experts, 6 used, 12 per expert). Forcing the small tile: flint 1610 -> 1699, gemma-26B (32 per expert) -9 %, gpt-oss (64 per expert) -21 %, LFM -22 %. Rule now: fewer than 16 tokens per expert -> the selector sees n = 16 (small tile). Flint pp2048 1609 -> 1698 (+5.5 %), gemma-26B, GLM and the others unchanged; MUL_MAT_ID 1190/1190.
- **Do not run** `test-backend-ops perf -b Vulkan0 -o MUL_MAT_ID -p type_a=iq4_nl,type_b=f32,n_mats=128,n_used=8,b=0,m=2816,n=512,k=704` on the 6900 XT: the process spins at 100 % CPU with the GPU idle and the card then falls off the bus (twice, requires a reboot). The same op runs fine inside gemma-4-26B; the cause is not found. The other MoE perf cases ran fine. `tests/test-backend-ops.cpp` has new dense perf cases for the gemma-26B q8_0 shapes (m x k: 2048x2816, 4096x2816, 2112x2816, 2816x2112, 2816x4096, 8192x2816, 2816x8192 at n = 512; Vulkan 16-25 TFLOPS).
- **Vulkan mat-vec (MMVQ, q8_1 activation) on or off at n = 1, per type (tg128, Qwen3-14B requantized per type, Vulkan1, -r 3, `GGML_VK_DISABLE_MMVQ=1`; `vk-mmvq-types-20261118.txt`):** Q4_0 48.08 -> 50.08 (+4.2 %), Q5_K 41.56 -> 43.11 (+3.7 %), Q4_K 48.90 -> 50.16 (+2.6 %), Q3_K_S 57.58 -> 58.82 (+2.2 %), IQ4_XS 49.75 -> 50.76 (+2.0 %); IQ4_NL, IQ3_S, Q2_K, Q6_K, Q8_0 unchanged (+-0.2 %). The rule in `ggml_vk_should_use_mmvq` (AMD RDNA2, n = 1, those five types off) is **not written yet**.

### Open list (state at the end of 2026-11-18; the eGPU fell off the bus again at 20:22, after the benchmark script had finished)

1. Vulkan: write the per-type MMVQ rule above, re-measure tg on Qwen3.5-9B / Qwen3-14B / Qwen3.8, run `test-backend-ops MUL_MAT` and `MUL_MAT_ID`, a quick accuracy check, commit.
2. All models that fit in 16 GB, prefill and decode, ROCm and Vulkan: re-measure, find and fix the gaps. Known gaps: MoE prefill on Vulkan (`mul_mm_id` shader, 10 vs 17 TFLOPS on iq3_s), MoE MUL_MAT_ID prefill on ROCm (gpt-oss mxfp4 37 % of pp), q6_K / q3_K / q2_K MMQ epilogues, decode small ops (K and V SET_ROWS fusion, ADD/MUL/ROPE/GET_ROWS), gemma-4 hd512 quantized tile load, gpt-oss iq4_nl hd64 decode FA.
3. Vulkan `MUL_MAT_ID` iq4_nl hang (gemma-26B down projection shape, see "Do not run" above): find the cause by reading the shader and dispatch code; do not run it on the card.
4. `best-commands.md`: add the RX 6900 XT section (per-model best command, fit and verified).
5. Accuracy runs for the sixth-round changes (wiki QA, attach test, story loop) on ROCm and Vulkan after the last code change.
6. Validate the HIP/CUDA changes of rounds 5 and 6 on the RTX 3090 and the Arc Pro B50 (the MMQ changes are `GGML_USE_HIP` only; the mat-vec `calc_nwarps` change is RDNA2 only).
7. Push the local commits (the user decides). Later, all vendors: the matmul redesign.
