# AMD Radeon RX 6900 XT: pp and tg of all 15 models, before and after the 2026-11-27/28 speedup commits (Vulkan and ROCm)

Measured 2026-11-27/28 on the RX 6900 XT (gfx1030, Vulkan1 / ROCm0, 325 W, Mesa RADV), `llama-bench`, `-r 2`, each model with the `-ub` and KV cache type of its command
in `best-commands.md` (section "RX 6900 XT"). Script: `docs-dev/bench-scripts/pr-branches/amd-all-models.sh` (`pp2048`, `tg128`, both also at `-d 16384`).
All numbers are tokens/s. Same layout as `b50-speedup-attribution-2026-11-27.md`.

## What is compared with what

- **Baseline (A), Vulkan: commit `e7fcfd7f7`** (binary `~/frozen/vk-base`, `llama-bench` reports `commit e7fcfd7f7`). The Vulkan code of `7216293af` and `ddf671ec8`
  on top of it is identical (documentation only).
- **Baseline (A), ROCm: commit `7216293af`** (binary `~/frozen/hip-base`); the HIP code is the same as in `e7fcfd7f7`.
- **New (B): `73dc9aea2`** (HIP) / `bd18242f0` (Vulkan); binaries `~/frozen/hip-new` (`commit 29115b58e` + the `set-rows.cu` change, built before it was committed as `73dc9aea2`)
  and `build-vk-merge` (Vulkan code of `bd18242f0`; the commits after it are documentation and test tooling).
- The baseline is the state at the start of this round, **not** the state before the upstream merge (`673fbbae8`, the baseline of the B50 document):
  that older state was not built or measured on this card.
- ROCm: A and B were measured **interleaved** (A B / B A, four runs per model). Vulkan: the old and new tables are two complete sequential runs (old binary first,
  then the new one); the single-commit effects in the commit table were each measured interleaved against the previous state.

## Which commit caused what

| commit | backend | change | effect on the RX 6900 XT |
|---|---|---|---|
| `6df218405` | Vulkan | MUL_MAT_ID integer-dot matmul (`mul_mmq.comp`): `BK_STEP` 4 instead of 1 for the K-quant and iq3_s ID tiles (one barrier pair per 4 K blocks) | pp: gemma-4-26B +6 % (1489 -> 1579), GLM +13 % (873 -> 984); other models unchanged (they do not use these ID tiles) |
| `90b5c4c36` | Vulkan | RDNA2 one-column mat-vec without MMVQ for Q4_0, Q4_K, Q5_K, Q3_K, IQ4_XS | tg: Qwen3.5-9B +3.5 %, Ornith +4.5 %, Phi-4 +3.5 %, gemma-12b +7.7 %, Qwen3-14B +3.1 %, Qwen3.8 +2.2 % |
| `bd18242f0` | Vulkan | RDNA2 single-token decode FA: 1 split workgroup per CU for f16 caches and MLA (head size 576), 4 for quantized caches with head size <= 128 (was 2) | tg@16k: GLM +8..10 %, LFM2.5 +9 %, Qwen3-14B +6 %, Muse +5 %, gemma-12b +10 %; tg at depth 0 unchanged |
| `73dc9aea2` | ROCm | one-warp-per-block quantized `SET_ROWS` (q4_0, q8_0, iq4_nl) enabled on HIP (was gated off as untested); the iq4_nl K/V cache write of one decode token is 33 us per call with the one-thread-per-block kernel and 15 us with the warp kernel (`GGML_CUDA_OP_PROF`) | tg and tg@16k with iq4_nl KV: flint +9 %, GLM +5 / +3 %, LFM2.5 +3 %, Devstral +3 %, Magistral +3 %, Qwen3.8-27B +1 %; q8_0 and f16 KV models unchanged; pp unchanged |
| `1934b56e3` | tests | `test-backend-ops`: line-buffered stdout, `TEST_ARG_PROGRESS=1` progress log, test data generation and quantization on all CPU cores | no effect on speed (tooling) |

Not a speed commit but part of the round: `87ff167e5`, `29115b58e` (documentation, `hip-kernel-resources.py`, `val-amd-vk.sh`).

## Final result, ROCm: `7216293af` -> `73dc9aea2`

| model | pp2048 old | new | change | pp@16k old | new | change | tg128 old | new | change | tg@16k old | new | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (MTP) (f16, ub 2048) | 1805 | 1820 | +0.8 % | 1496 | 1496 | -0.0 % | 64.8 | 64.8 | -0.1 % | 60.4 | 60.3 | -0.1 % |
| Ornith-1.5-9B (MTP) (f16, ub 2048) | 1864 | 1863 | -0.1 % | 1493 | 1494 | +0.1 % | 67.7 | 67.7 | -0.1 % | 62.9 | 62.7 | -0.3 % |
| Phi-4-reasoning-plus (q8_0, ub 2048) | 1049 | 1042 | -0.7 % | 534 | 541 | +1.4 % | 45.8 | 45.8 | -0.1 % | 39.2 | 39.1 | -0.4 % |
| gemma-4-12b (MTP) (f16, ub 2048) | 1207 | 1212 | +0.4 % | 852 | 870 | +2.1 % | 48.8 | 48.8 | +0.0 % | 44.0 | 44.0 | -0.0 % |
| Nemotron-3.5-Bolt-E4B (f16, ub 1024) | 4301 | 4296 | -0.1 % | 3207 | 3028 | **-6 %** | 74.7 | 74.7 | +0.0 % | 67.6 | 67.5 | -0.0 % |
| gpt-oss-20b (q8_0, ub 2048) | 3482 | 3476 | -0.2 % | 1825 | 1824 | -0.0 % | 116.9 | 117.0 | +0.1 % | 108.7 | 108.7 | +0.0 % |
| Qwen3-14B (q8_0, ub 2048) | 1035 | 1035 | +0.1 % | 539 | 517 | **-4 %** | 45.5 | 45.6 | +0.1 % | 37.9 | 38.0 | +0.2 % |
| Qwen3.8-27B (iq4_nl, ub 256) | 628 | 630 | +0.2 % | 499 | 499 | +0.0 % | 26.1 | 26.4 | +1.3 % | 25.4 | 25.7 | +1.0 % |
| gemma-4-26B-A4B (MTP, IQ4 NL draft) (f16, ub 256) | 2206 | 2206 | -0.0 % | 1614 | 1613 | -0.0 % | 82.1 | 82.0 | -0.1 % | 72.3 | 72.3 | +0.0 % |
| flint UD-IQ3 XXS (iq4_nl, ub 128) | 1164 | 1181 | +1.5 % | 915 | 923 | +0.9 % | 71.6 | 78.3 | **+9 %** | 67.6 | 73.6 | **+9 %** |
| GLM-4.7-Flash-REAP-23B-A3B (iq4_nl, ub 128) | 1229 | 1238 | +0.8 % | 389 | 390 | +0.2 % | 74.1 | 77.5 | **+5 %** | 52.1 | 53.7 | **+3 %** |
| LFM2.5-24B-A2B (iq4_nl, ub 256) | 2827 | 2833 | +0.2 % | 2083 | 2086 | +0.1 % | 127.4 | 131.5 | **+3 %** | 122.9 | 126.7 | **+3 %** |
| Muse-Glimmer-30B (q8_0, ub 256) | 533 | 533 | +0.2 % | 468 | 468 | +0.0 % | 26.6 | 26.6 | +0.1 % | 26.0 | 26.0 | +0.1 % |
| Devstral-Small-2-24B (iq4_nl, ub 128) | 566 | 569 | +0.6 % | 391 | 393 | +0.4 % | 28.8 | 29.7 | +2.9 % | 27.3 | 28.0 | +2.7 % |
| Magistral-Small-2509 (24B) (iq4_nl, ub 128) | 568 | 571 | +0.5 % | 392 | 393 | +0.3 % | 29.4 | 30.3 | +2.9 % | 27.8 | 28.6 | +2.7 % |

Token generation with an iq4_nl KV cache is faster in all six models that use one (+1 .. +9 %); everything else is within run-to-run noise
(+-1 % for tg, +-3 % for pp at depth 0, up to +-6 % for a single pp@16k reading). The two cells marked **-6 %** (Nemotron pp@16k) and **-4 %** (Qwen3-14B pp@16k)
were measured again, interleaved, 2 x A B / B A with `-r 3`: Nemotron 3208 (A) against 3209 (B), Qwen3-14B 543.9 (A) against 538.7 (B, -1 %), so they are noise
(the first Nemotron B run had one 2851 outlier, `~/llama-bench-results/recheck-q14.txt`). The patch only touches the cache write, which Nemotron (f16 KV) does not use.

## Final result, Vulkan: `e7fcfd7f7` -> `bd18242f0`

| model | pp2048 old | new | change | pp@16k old | new | change | tg128 old | new | change | tg@16k old | new | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (MTP) (f16, ub 2048) | 1963 | 1980 | +0.9 % | 1554 | 1588 | +2.2 % | 58.2 | 60.3 | **+3 %** | 53.7 | 55.9 | **+4 %** |
| Ornith-1.5-9B (MTP) (f16, ub 2048) | 2049 | 2056 | +0.3 % | 1617 | 1649 | +2.0 % | 59.8 | 62.3 | **+4 %** | 55.3 | 57.8 | **+4 %** |
| Phi-4-reasoning-plus (q8_0, ub 2048) | 1118 | 1123 | +0.4 % | 604 | 610 | +0.9 % | 43.1 | 44.8 | **+4 %** | 36.0 | 37.1 | **+3 %** |
| gemma-4-12b (MTP) (f16, ub 2048) | 1355 | 1358 | +0.2 % | 951 | 977 | +2.7 % | 45.2 | 48.7 | **+8 %** | 40.8 | 44.7 | **+10 %** |
| Nemotron-3.5-Bolt-E4B (f16, ub 1024) | 4072 | 4112 | +1.0 % | 2912 | 2895 | -0.6 % | 74.7 | 78.6 | **+5 %** | 64.1 | 68.0 | **+6 %** |
| gpt-oss-20b (q8_0, ub 2048) | 3464 | 3457 | -0.2 % | 1871 | 1908 | +2.0 % | 117.6 | 119.0 | +1.2 % | 103.5 | 108.3 | **+5 %** |
| Qwen3-14B (q8_0, ub 2048) | 1185 | 1186 | +0.0 % | 626 | 630 | +0.6 % | 43.7 | 45.1 | **+3 %** | 35.6 | 38.1 | **+7 %** |
| Qwen3.8-27B (iq4_nl, ub 256) | 545 | 546 | +0.0 % | 443 | 451 | +1.8 % | 24.5 | 25.0 | +2.1 % | 23.9 | 24.4 | +2.1 % |
| gemma-4-26B-A4B (MTP, IQ4 NL draft) (f16, ub 256) | 1489 | 1579 | **+6 %** | 1038 | 1162 | **+12 %** | 78.7 | 78.8 | +0.2 % | 68.0 | 70.3 | **+4 %** |
| flint UD-IQ3 XXS (iq4_nl, ub 128) | 790 | 791 | +0.2 % | 639 | 649 | +1.5 % | 65.6 | 65.5 | -0.1 % | 59.0 | 59.4 | +0.6 % |
| GLM-4.7-Flash-REAP-23B-A3B (iq4_nl, ub 128) | 873 | 984 | **+13 %** | 366 | 390 | **+7 %** | 65.5 | 71.3 | **+9 %** | 33.4 | 36.9 | **+11 %** |
| LFM2.5-24B-A2B (iq4_nl, ub 256) | 1977 | 1967 | -0.5 % | 1546 | 1532 | -0.9 % | 115.3 | 125.0 | **+8 %** | 106.3 | 116.6 | **+10 %** |
| Muse-Glimmer-30B (q8_0, ub 256) | 532 | 532 | -0.0 % | 467 | 469 | +0.4 % | 25.5 | 26.3 | **+3 %** | 24.0 | 25.3 | **+5 %** |
| Devstral-Small-2-24B (iq4_nl, ub 128) | 552 | 552 | +0.1 % | 360 | 360 | +0.1 % | 26.6 | 27.4 | **+3 %** | 23.5 | 24.5 | **+4 %** |
| Magistral-Small-2509 (24B) (iq4_nl, ub 128) | 555 | 555 | +0.0 % | 361 | 362 | +0.1 % | 28.2 | 29.1 | **+3 %** | 24.9 | 25.8 | **+4 %** |

Nothing is slower beyond noise (LFM2.5 pp -0.5 %, Nemotron pp@16k -0.6 %). The MoE prefill commit lifts gemma-26B and GLM; the mat-vec and decode FA commits lift tg of almost every model,
most at depth.

## Where the two backends stand now (new binaries)

Vulkan relative to ROCm: dense models Vulkan +6 .. +16 % in prefill and -8 .. 0 % in decode; MoE models Vulkan -20 .. -32 % in prefill
(flint -32 %, gemma-26B -28 %, LFM2.5 -30 %, GLM -20 %), GLM tg@16k -29 %. The open items behind these gaps are in `rx6900xt-round-2026-11-27.md` (Vulkan MUL_MAT_ID with few tokens per expert,
Vulkan quantized decode FA dequantization).

## Findings of the ROCm bottleneck search (no code change)

- **Decode mat-vec is at the DRAM limit for the big matrices:** `test-backend-ops perf` (8 matrices at once, so they do not fit the 128 MB Infinity Cache): q6_K 5120x6144 483 GB/s,
  q6_K 248320x4096 (output head) 494 GB/s, of 512 GB/s. The small single matrices run at 1000-1400 GB/s only because they sit in the cache. A larger `nwarps` for q6_K/q8_0/q4_0 cannot help.
- **What is left in decode is launch overhead:** a token of LFM2.5 runs about 440 kernels; with HIP graphs 131 t/s, without 103 t/s, i.e. about 4.8 us saved per kernel by the graph.
  Fusing the remaining small ops (K and V `SET_ROWS`, the short-conv chain of LFM2.5, GET_ROWS/CPY/CONCAT of the Qwen3.5/3.8 delta-net layers) could give a few percent; not done.
- **q6_K MMQ epilogue:** at most +2.5 % pp (scale multiplies about 7 ALU ops per 8 dp4a), not done.

## Validation

`test-backend-ops` `SET_ROWS` and `CPY` on ROCm0 pass with the warp kernel; the Vulkan commits were validated in the earlier part of the round
(`test-backend-ops` 23777/23777, wiki QA 25/25 and 5/5, attach test 0/6 loops). Raw data: `~/llama-bench-results/rocm-final2.txt` (ROCm A/B), `amd-base-vk.txt` / `amd-final-vk.txt` (Vulkan),
`ab-setrows.txt` (first `SET_ROWS` A/B), `recheck-q14.txt`, `prof-tg-all.txt` (per-op decode profile of all models).
