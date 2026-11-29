# Docker images: old against new, speed of `llama-bench` inside the containers, 2026-11-28

Measured 2026-11-28 with `docs-dev/bench-scripts/docker/images-old-new.sh` (`llama-bench -r 2` inside `docker run`, interleaved old new / new old, the host Hugging Face cache mounted
read-only, `-fa 1 -ngl 99`, each model with the `-ub` and KV cache type of its command in `best-commands.md`). All numbers are tokens/s. The three images were pushed to Docker Hub on 2026-11-29 (`cuda`, `vulkan`, `rocm`: stamped tag + `-latest`; `cuda12` unchanged).

## Images

| backend | old image (tag, built from) | new image (tag, built from) | size old -> new |
|---|---|---|---|
| CUDA 13.0.2 | `cuda-20261119-0129` (`68e096513`, 2026-11-19, "-dirty") | `cuda-20261128-0137` (`cac7b0df3`, 2026-11-28) | 3.51 GB -> 3.54 GB |
| Vulkan (Fedora 45, Mesa) | `vulkan-20261119-0001` (`066920c9d`, 2026-11-18, "-dirty") | `vulkan-20261128-0137` (`cac7b0df3`) | 1.11 GB -> 1.11 GB |
| ROCm (`rocm/dev-ubuntu` complete) | `rocm-20261118-2101` (`7b7f1bc37`, 2026-11-18) | `rocm-20261128-0137` (`cac7b0df3`) | 23.04 GB -> 23.08 GB |

`cuda12` (CUDA 12.8.1) was not rebuilt. The new images contain 303-307 more commits than the old ones: the upstream merge, the PR stack, the B50, RTX 3090 and RX 6900 XT rounds
(see `b50-speedup-attribution-2026-11-27.md`, `rx6900xt-speedup-attribution-2026-11-28.md`). The speed differences below are the sum of all of them.

Two build problems showed up and are fixed in the tree (not in the images' behavior):

- `05364f349` the fork Dockerfiles' web stage did not copy `ui/lib/ui` and `ui/lib/voice` any more (the UI build needs them since the upstream merge): `npm run build` failed;
- `cac7b0df3` the quantized MMA flash attention instances for head size 512 did not compile for `sm_75` (Docker builds `61;75;86;...`, the local dev build only `sm_86`, so it was never seen before).

## Tests of the new images (`build-images.sh test`, level 0 and level 1)

All three PASS: every `/app` binary and library resolves, `llama-server --list-devices` sees the GPU, `llama-bench` runs `-hf unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M --offline`
and the server answers a chat completion. CUDA on the T1200 (pp512 1197, tg128 135.6), Vulkan on the RX 6900 XT (RADV, tg128 200.4), ROCm on the RX 6900 XT (tg128 226.6).
Not tested here (card not plugged in): RTX 3090, Arc Pro B50, 1080 Ti / 2080 Ti.

## ROCm, RX 6900 XT: `rocm-20261118-2101` -> `rocm-20261128-0137`

| model | pp old | new | change | pp@16k old | new | change | tg old | new | change | tg@16k old | new | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (MTP) (f16, ub 2048) | 1893 | 1890 | -0.2 % | 1502 | 1500 | -0.2 % | 64.9 | 64.9 | -0.0 % | 60.3 | 60.4 | +0.1 % |
| Qwen3-14B (q8_0, ub 2048) | 1034 | 1034 | +0.0 % | 546 | 546 | -0.0 % | 45.5 | 45.4 | -0.2 % | 36.7 | 37.8 | **+3 %** |
| gemma-4-26B-A4B (MTP, IQ4 NL draft) (f16, ub 256) | 2190 | 2204 | +0.6 % | 1608 | 1612 | +0.2 % | 75.3 | 78.7 | **+5 %** | 66.7 | 72.2 | **+8 %** |
| flint UD-IQ3 XXS (iq4_nl, ub 128) | 1159 | 1178 | +1.6 % | 912 | 922 | +1.1 % | 68.1 | 78.2 | **+15 %** | 65.1 | 73.6 | **+13 %** |
| GLM-4.7-Flash-REAP-23B-A3B (iq4_nl, ub 128) | 1204 | 1233 | +2.4 % | 386 | 389 | +0.7 % | 66.2 | 77.5 | **+17 %** | 48.0 | 53.7 | **+12 %** |
| LFM2.5-24B-A2B (iq4_nl, ub 256) | 2836 | 2833 | -0.1 % | 2087 | 2085 | -0.1 % | 127.0 | 131.4 | **+3 %** | 122.4 | 126.5 | **+3 %** |

## Vulkan, RX 6900 XT: `vulkan-20261119-0001` -> `vulkan-20261128-0137`

| model | pp old | new | change | pp@16k old | new | change | tg old | new | change | tg@16k old | new | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (MTP) (f16, ub 2048) | 1976 | 1973 | -0.1 % | 1618 | 1616 | -0.1 % | 58.4 | 60.6 | **+4 %** | 53.8 | 55.8 | **+4 %** |
| Qwen3-14B (q8_0, ub 2048) | 1188 | 1189 | +0.1 % | 631 | 635 | +0.7 % | 43.7 | 45.2 | **+3 %** | 36.0 | 37.9 | **+5 %** |
| gemma-4-26B-A4B (MTP, IQ4 NL draft) (f16, ub 256) | 1501 | 1607 | **+7 %** | 1207 | 1198 | -0.8 % | 77.6 | 79.6 | +2.5 % | 66.9 | 70.7 | **+6 %** |
| flint UD-IQ3 XXS (iq4_nl, ub 128) | 805 | 810 | +0.6 % | 662 | 662 | -0.0 % | 65.6 | 66.1 | +0.7 % | 58.4 | 59.0 | +1.0 % |
| GLM-4.7-Flash-REAP-23B-A3B (iq4_nl, ub 128) | 859 | 999 | **+16 %** | 359 | 393 | **+9 %** | 66.2 | 71.8 | **+8 %** | 33.5 | 36.2 | **+8 %** |
| LFM2.5-24B-A2B (iq4_nl, ub 256) | 2025 | 2013 | -0.6 % | 1588 | 1581 | -0.4 % | 115.8 | 125.7 | **+9 %** | 107.7 | 117.1 | **+9 %** |

## CUDA, NVIDIA T1200 Laptop GPU (4 GB, sm_75): `cuda-20261119-0129` -> `cuda-20261128-0137`

Only a small model fits (Qwen3.5-0.8B, depth 4096, `-p 512`).

| model | pp old | new | change | pp@4k old | new | change | tg old | new | change | tg@4k old | new | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (f16, ub 512) | 1195 | 1182 | -1.1 % | 865 | 875 | +1.1 % | 136.5 | 135.4 | -0.8 % | 123.7 | 123.5 | -0.2 % |

## Reading

- **ROCm:** token generation is faster in every model whose KV cache is quantized or whose MoE decode was launch-bound: flint +15 %, GLM +17 % (tg@16k +12 %), gemma-4-26B +5 % / +8 %,
  LFM2.5 +3 %; prefill is unchanged within noise (GLM +2 %, flint +2 %). Most of it is `73dc9aea2` (iq4_nl `SET_ROWS`) plus the earlier decode work (HIP FA and mat-vec rounds) the old image did not have.
- **Vulkan:** GLM pp +16 % and tg +8 %, gemma-4-26B pp +7 %, LFM2.5 tg +9 %, Qwen3.5-9B / Qwen3-14B tg +3..4 %, tg@16k +4..8 % (commits `6df218405`, `90b5c4c36`, `bd18242f0` and the merge-time Vulkan work).
  flint (+0.7 %) and the prefill of the dense models do not change.
- **CUDA on the T1200:** equal within noise (pp -1 / +1 %, tg -0.8 %); the T1200 test model is too small to show kernel changes, the 3090 numbers of the CUDA rounds
  (`rtx3090-results.md`) are what apply to the CUDA image; the new image should be re-measured on the 3090 before it is pushed.
- Nothing is slower beyond run-to-run noise (+-1 % for tg, +-1..3 % for pp).

Raw data: `~/llama-bench-results/images-rocm.txt`, `images-vulkan.txt`, `images-cuda.txt`, test log `docker-test-new.log`.
