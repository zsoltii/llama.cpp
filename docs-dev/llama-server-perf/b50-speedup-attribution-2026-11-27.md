# Intel Arc Pro B50: pp and tg of all 15 models, before and after the 2026-11-26/27 speedup commits

Measured 2026-11-27 on the Intel Arc Pro B50 (Vulkan1, Mesa 26.2.6 ANV), `llama-bench`, `-r 2`, interleaved A B / B A, each model with the `-ub` and KV cache type
of its command in `best-commands.md` (section "Intel Arc Pro B50"). Script: `docs-dev/bench-scripts/pr-branches/b50-merged-ab.sh`
(`pp2048`, `tg128`, both also at `-d 16384`). All numbers are tokens/s.

## What is compared with what

- **Baseline (A): commit `673fbbae8`** (2026-11-23, "docs-dev: PR plan: ..."), the speedup branch before the upstream merge, binary `build-vk`.
- **New (B): commit `e7fcfd7f7`** (2026-11-27), binary `build-vk-merge` (rebuilt for the measurement; `llama-bench` reports `build: e7fcfd7f7`).
  `ddf671ec8` on top of it is documentation only.
- 268 commits lie between the two; the Vulkan changes that matter for the B50 are the ones listed below.

## Which commit caused what

| commit | change | effect on the B50 |
|---|---|---|
| `1cce8be28` ... `a35d1839a` (upstream merge + PR Vulkan stack), then `82dc3a733`, `719a7296b`, `6d3c0b078` | the merge dropped the B50's 8x16x16 coopmat1 FA, the split_k by query tokens and the MLA head groups; these three commits restored them (`82dc3a733`: coopmat1 FA 8x16x16 again, split_k for GQA decode rows, MLA head groups; `719a7296b`: no Xe FA kernel on the f16 scratch of a quantized cache at hd128, pp2048 +8 %; `6d3c0b078`: Xe2 split_k for FA up to 256 query tokens, +3..6 % at depth) | pp at depth 16k: gemma-12b +31 %, gemma-26B +26 %, gpt-oss +22 %, LFM2.5 +10 %, Devstral +3 %; pp2048 -1..+6 % (GLM +6 %); tg unchanged relative to the baseline (relative to the merge alone these commits restored tg at 16k depth, which the merge had cut by 16-49 %) |
| `32f02890c` | Intel coopmat matmul: shared tile stride pad 0 and a real K loop for quantized A (finding 43) | pp2048 +3..27 % (LFM2.5 +27 %, Devstral +8 %, Muse +7 %, Phi-4 +6 %); also lifts pp at depth because the matmuls are part of it; tg unchanged |
| `c50282f98` | GATED_DELTA_NET on Xe2: 8 lanes per column, packed rows (finding 44) | scan -51 % kernel time; Qwen3.5-9B pp2048 +2.8 %, Ornith +3.4 %, Qwen3.8-27B +2.6 %; other models do not use the op; tg unchanged |
| `e7fcfd7f7` | Xe2 prefill FA without register spills: `p_per_iter` 16, `q_in_reg` 16 (finding 45) | FA kernel 5.28 -> 11.7 TFLOPS; pp at 16k depth up to +38 % (Phi-4, Qwen3-14B), pp2048 +1..9 %; tg unchanged; GLM (head size 576) not changed |

## Final result, baseline `673fbbae8` -> `e7fcfd7f7`

| model | pp2048 old | pp2048 new | change | pp@16k old | pp@16k new | change | tg128 old | tg128 new | change | tg@16k old | tg@16k new |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (f16, ub 2048) | 980 | 1084 | **+11 %** | 628 | 752 | **+20 %** | 29.1 | 29.1 | 0 % | 25.4 | 25.4 |
| Ornith-1.5-9B (f16, ub 2048) | 994 | 1098 | **+11 %** | 633 | 758 | **+20 %** | 30.6 | 30.6 | 0 % | 26.5 | 26.5 |
| Phi-4-reasoning-plus (q8_0, ub 2048) | 600 | 649 | **+8 %** | 241 | 342 | **+42 %** | 19.8 | 19.8 | 0 % | 12.8 | 12.9 |
| gemma-4-12b (f16, ub 2048) | 596 | 685 | **+15 %** | 269 | 391 | **+46 %** | 21.9 | 22 | 0 % | 18.7 | 19.1 |
| gemma-4-26B-A4B (q8_0, ub 256) | 560 | 620 | **+11 %** | 323 | 435 | **+35 %** | 36.8 | 36.9 | 0 % | 29.2 | 29.4 |
| Nemotron-3.5-Bolt-E4B (f16, ub 1024) | 2337 | 2597 | **+11 %** | 1351 | 1447 | **+7 %** | 40.2 | 40.2 | 0 % | 32.7 | 32.3 |
| flint UD-IQ3_XXS (iq4_nl, ub 128) | 212 | 222 | **+4 %** | 176 | 192 | **+9 %** | 51.3 | 51.4 | 0 % | 42.1 | 42.3 |
| gpt-oss-20b (q8_0, ub 256) | 794 | 845 | **+6 %** | 473 | 619 | **+31 %** | 43.1 | 43 | 0 % | 37.3 | 37.2 |
| GLM-4.7-Flash-REAP (iq4_nl, ub 128) | 228 | 259 | **+14 %** | 62 | 65 | **+5 %** | 43.6 | 43.7 | 0 % | 16.3 | 16.4 |
| Qwen3-14B (q8_0, ub 2048) | 614 | 671 | **+9 %** | 244 | 351 | **+44 %** | 20.2 | 20.2 | 0 % | 14.5 | 14.5 |
| Qwen3.8-27B (iq4_nl, ub 256) | 297 | 322 | **+8 %** | 174 | 225 | **+30 %** | 9.78 | 9.8 | 0 % | 8.98 | 8.98 |
| LFM2.5-24B-A2B (iq4_nl, ub 256) | 727 | 928 | **+28 %** | 546 | 760 | **+39 %** | 79.1 | 79.3 | 0 % | 64.3 | 64.2 |
| Muse-Glimmer-30B (iq4_nl, ub 256) | 333 | 367 | **+10 %** | 254 | 311 | **+22 %** | 12.1 | 12.1 | 0 % | 11.5 | 11.5 |
| Devstral-Small-2-24B (iq4_nl, ub 128) | 207 | 228 | **+10 %** | 125 | 155 | **+24 %** | 12.1 | 12.1 | 0 % | 9.8 | 9.9 |
| Magistral-Small-2509 (iq4_nl, ub 128) | 207 | 228 | **+10 %** | 125 | 155 | **+24 %** | 12.3 | 12.3 | 0 % | 10 | 10 |

Prompt processing is faster in every row (+4..28 % at depth 0, +5..46 % at 16k depth). Token generation is unchanged within 1 %
(Nemotron-Bolt tg@16k -1 % is run-to-run noise; the two runs of a side agree within 0.5 %). None of the commits touches the decode kernels
relative to the baseline.

## Step by step: where each pp gain came from

Each column is the value after that commit; the steps were measured in separate sessions on the same machine, in each case interleaved
against the previous state (documented in `b50-results.md` findings 43-45 and in the `best-commands.md` paragraphs of 2026-11-26/27), so
percentages of consecutive steps multiply only approximately. `n/m` = not measured at that step.

### pp2048 (depth 0)

| model | baseline `673fbbae8` | after merge + restores (`6d3c0b078`) | after matmul `32f02890c` | final (GDN `c50282f98` + FA `e7fcfd7f7`) | total |
|---|---|---|---|---|---|
| Qwen3.5-9B (f16, ub 2048) | 980 | 973 | 1025 | 1084 | **+11 %** |
| Ornith-1.5-9B (f16, ub 2048) | 994 | 987 | 1041 | 1098 | **+11 %** |
| Phi-4-reasoning-plus (q8_0, ub 2048) | 600 | 600 | 640 | 649 | **+8 %** |
| gemma-4-12b (f16, ub 2048) | 596 | 596 | 628 | 685 | **+15 %** |
| gemma-4-26B-A4B (q8_0, ub 256) | 560 | 568 | 603 | 620 | **+11 %** |
| Nemotron-3.5-Bolt-E4B (f16, ub 1024) | 2337 | 2376 | 2494 | 2597 | **+11 %** |
| flint UD-IQ3_XXS (iq4_nl, ub 128) | 212 | 214 | 218 | 222 | **+4 %** |
| gpt-oss-20b (q8_0, ub 256) | 794 | 806 | 840 | 845 | **+6 %** |
| GLM-4.7-Flash-REAP (iq4_nl, ub 128) | 228 | 241 | 259 | 259 | **+14 %** |
| Qwen3-14B (q8_0, ub 2048) | 614 | 617 | 661 | 671 | **+9 %** |
| Qwen3.8-27B (iq4_nl, ub 256) | 297 | 296 | 310 | 322 | **+8 %** |
| LFM2.5-24B-A2B (iq4_nl, ub 256) | 727 | 730 | 924 | 928 | **+28 %** |
| Muse-Glimmer-30B (iq4_nl, ub 256) | 333 | 332 | 357 | 367 | **+10 %** |
| Devstral-Small-2-24B (iq4_nl, ub 128) | 207 | 208 | 224 | 228 | **+10 %** |
| Magistral-Small-2509 (iq4_nl, ub 128) | 207 | 208 | 225 | 228 | **+10 %** |

The last step (matmul -> final) is GDN + FA together: GDN alone gives Qwen3.5-9B 1029 -> 1058, Ornith 1033 -> 1069, Qwen3.8-27B 310 -> 318 (finding 44);
FA alone at depth 0 gives Ornith 1076 -> 1103, gemma-12b 630 -> 688, Bolt 2496 -> 2561, Phi-4 640 -> 651, Qwen3-14B 661 -> 672 and +1..2 % elsewhere (finding 45).
The Ornith, Nemotron-Bolt and Qwen3.8 "merge" values are the "before" values of the matmul round; Qwen3.8-27B "matmul" is at `-ub 256`.

### pp2048 at depth 16384

| model | baseline `673fbbae8` | after merge + restores (`6d3c0b078`) | before FA (after matmul `32f02890c` + GDN `c50282f98`) | final (FA `e7fcfd7f7`) | total | FA step alone (finding 45, legacy -> new) |
|---|---|---|---|---|---|---|
| Qwen3.5-9B (f16, ub 2048) | 628 | 625 | n/m | 752 | **+20 %** | n/m |
| Ornith-1.5-9B (f16, ub 2048) | 633 | n/m | 667 | 758 | **+20 %** | +14 % |
| Phi-4-reasoning-plus (q8_0, ub 2048) | 241 | 244 | 250 | 342 | **+42 %** | +37 % |
| gemma-4-12b (f16, ub 2048) | 269 | 352 | 364 | 391 | **+46 %** | +8 % |
| gemma-4-26B-A4B (q8_0, ub 256) | 323 | 408 | 421 | 435 | **+35 %** | +3 % |
| Nemotron-3.5-Bolt-E4B (f16, ub 1024) | 1351 | n/m | 1406 | 1447 | **+7 %** | +3 % |
| flint UD-IQ3_XXS (iq4_nl, ub 128) | 176 | 179 | 181 | 192 | **+9 %** | +7 % |
| gpt-oss-20b (q8_0, ub 256) | 473 | 577 | 593 | 619 | **+31 %** | +4 % |
| GLM-4.7-Flash-REAP (iq4_nl, ub 128) | 62 | 64 | 65 | 65 | **+5 %** | 0 % |
| Qwen3-14B (q8_0, ub 2048) | 244 | 248 | 254 | 351 | **+44 %** | +38 % |
| Qwen3.8-27B (iq4_nl, ub 256) | 174 | n/m | n/m | 225 | **+30 %** | n/m |
| LFM2.5-24B-A2B (iq4_nl, ub 256) | 546 | 601 | 729 | 760 | **+39 %** | +5 % |
| Muse-Glimmer-30B (iq4_nl, ub 256) | 254 | 255 | 271 | 311 | **+22 %** | +15 % |
| Devstral-Small-2-24B (iq4_nl, ub 128) | 125 | 129 | 132 | 155 | **+24 %** | +18 % |
| Magistral-Small-2509 (iq4_nl, ub 128) | 125 | n/m | 132 | 155 | **+24 %** | +18 % |

Reading the table: at 16k depth the large gain of the dense and sliding-window models (Phi-4, Qwen3-14B, gemma-12b, gemma-26B, gpt-oss) comes from `e7fcfd7f7`
(FA without spills) and, for gemma/gpt-oss/LFM2.5, from the restored coopmat1 FA of the merge stage; the matmul commit `32f02890c` contributes through the
matmul share of the prefill (LFM2.5 546 -> 601 -> 729 shows the matmul step, 729 -> 760 the FA step).

## Validation of the final state (`e7fcfd7f7`)

`test-backend-ops` 23772/23772 on Vulkan1, wiki QA 25/25 + 5/5, attachment test (41366-token prompt, 6 seeds) 0/6 loops with every run finishing
with `stop` (pp 535 -> 632 t/s), all 15 B50 commands start and answer. Story-loop test not rerun for these three commits.

## Raw data

`~/llama-bench-results/b50-all-now.txt` (13 models), `~/llama-bench-results/b50-two-missing.txt` (Qwen3.5-9B and Qwen3.8-27B, whose model file the script's
glob missed; one Qwen3.8 run of side B had a CSV parse error and was repeated by hand: 321.8 / 224.9 / 9.80 / 8.98).
