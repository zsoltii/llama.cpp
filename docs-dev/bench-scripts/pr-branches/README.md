# Upstream PR branches (build, test, A/B per card)

Scripts of the upstream-PR work (`speedup-pr-20261119-*` branches, plan in `docs-dev/pr/20261122/pr-plan.md`). Every script here is a snapshot of what was run, per card and per round; copy and adapt the model list or topic list rather than writing a new chain.

Typical order for a new card or a new rebase:
1. **Build** the base (`cuda-base-build.sh`, or `vk-topics.sh` builds the Vulkan base itself) and the branch (`build-cuda.sh`, `build-hip.sh`, `topic-build.sh`).
2. **Correctness**: `test-*.sh`, `topic-tests.sh`, `rebase-check.sh` (op tests incl. `GGML_VK_FA_KV_CHUNK=256`).
3. **Per-branch A/B**: `vk-topics.sh` (op level, every Vulkan topic) or the card scripts (`v3090-*`, `b50-*`, `amd-*`; model level, base vs branch, interleaved repeats).
4. Update `pr-plan.md` with the numbers (only that file).

Binaries: base builds `../llama.cpp-pr-vk-base/build-vk`, `../llama.cpp-upstream/build-cuda`, `../llama.cpp-pr-hip/build-hip`; branch builds `../llama.cpp-pr/build-{cuda,hip}`, `../llama.cpp-pr-vkc/build-vk`. Many micro-benchmarks use the perf-only cases of `tools/test-backend-ops-perf-cases.patch` (`B50_PERF_ONLY=1`).

## Builds

| Script | What it is for / what it measures |
|---|---|
| `build-at.sh` | Checks out one commit in the PR worktree (`llama.cpp-pr`) and rebuilds the CUDA build (keeps going on errors). Argument: commit. |
| `build-cuda.sh` | CUDA (sm_86) build of the PR worktree with the NVML include path; used before the CUDA tests/A-B. |
| `cfg-cuda.sh` | Configure + build CUDA (sm_86 only, Ninja, tests on) in the PR worktree. |
| `cuda-base-build.sh` | Builds the unmodified upstream CUDA base (`llama.cpp-upstream`, origin/master) that all A/B runs compare against. |
| `build-port.sh` | CUDA build of the temporary `llama.cpp-speedup-port` worktree (used while porting fork commits to topic branches). |
| `build-hip.sh` | Configure + build HIP (gfx1030, no VMM) in the PR worktree. |
| `build-hip2.sh` | Same for the HIP topic worktree `llama.cpp-pr-hip` at whatever commit is checked out. |
| `build-rocm-speedup.sh` | Rebuilds `test-backend-ops` of the `speedup` branch (`build-rocm` in the main worktree). |
| `topic-build.sh` | Loops over a list of Vulkan topic branches in `llama.cpp-pr-vkc`, checks each out and builds it (compile check). |
| `rebuild-gpu.sh` | Waits for running Vulkan tests to leave the GPU, then rebuilds the full branch (CUDA + HIP) after a fix. Logs `build rc=`. |

## Correctness

| Script | What it is for / what it measures |
|---|---|
| `test-cuda.sh` | `test-backend-ops test` for SET_ROWS, MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT on the 3090 (CUDA0, selected by UUID). |
| `test-port.sh` | Same op tests in the `llama.cpp-speedup-port` worktree. |
| `test-hip.sh` | Same op tests on the 6900 XT (ROCm0) in the PR worktree. |
| `test-rocm-speedup.sh` | Same op tests for the `speedup` branch's `build-rocm`. |
| `test-vk.sh` | Vulkan op tests (SET_ROWS, CONCAT, POOL_1D, ADD, MUL, RMS_NORM, MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT) on `Vulkan0`. |
| `topic-tests.sh` | Builds and tests EVERY per-topic CUDA/HIP branch on its own (one checkout + build + op tests per branch). Catches topics that only compile together with others. |
| `full-check.sh` | Sanity pass of the combined Vulkan and CUDA branches: ADD/MUL_MAT tests, partial-offload pp512, and perplexity (ngl 99 and 24, `ppl-corpus.txt`) to see that the host-upload/staging code does not change results. |
| `rebase-check.sh` | Validation after rebasing the branches onto a new origin/master: (1) CUDA compile of `-full`, (2) HIP build + op tests on the 6900 XT, (3) combined Vulkan tests incl. `GGML_VK_FA_KV_CHUNK=256`, (4) compile of every Vulkan topic branch. |
| `hip-full.sh` | Checks out `-full`, builds HIP and runs the op tests on the 6900 XT. |
| `v3090-tests.sh` | RTX 3090 Vulkan tests on the combined `-vulkan` branch (FLASH_ATTN_EXT, MUL_MAT, MUL_MAT_ID, SET_ROWS, FA with KV chunks). |

## A/B CUDA/HIP

| Script | What it is for / what it measures |
|---|---|
| `ab.sh` | `ab.sh <op> <pattern>`: `test-backend-ops perf` with the branch lib (after) and the upstream lib (before) on the same binary, 3090. Used for op-level numbers (SET_ROWS, MUL_MAT...). |
| `abrun.sh` | `abrun.sh <label> <out> <cmd...>`: runs a command in `$BUILDWT` with the branch `libggml-hip.so` and then with the upstream base lib swapped in (HIP topic A/B). Restores the library on exit. |
| `run-pb.sh` | HIP A/B of the parallel-blocks decode FA topic (FA tests, then f16/q8_0 tg at depth). Result: slower than upstream, topic dropped. |
| `run-mmq.sh` | HIP A/B of `hip-mmq-q4k-q5k`: MUL_MAT tests, then Qwen3-14B Q4_K_M and Qwen3.5-9B pp512/pp2048 branch vs base. |
| `run-mmvq.sh` | HIP A/B of `hip-mmvq-rdna2-warps`: build, MUL_MAT tests, tg128 branch vs base. |
| `run-q23.sh` | HIP A/B of `hip-q23k-hipblas`: build, tests, Q2_K/Q3_K_M (requantized 14B in `~/pr-test-models`) pp256/pp512/pp2048 branch vs base. |
| `run-comb-ab.sh` | HIP A/B of the combined CUDA topics: 14B and 9B, KV f16/q8_0/q4_0/iq4_nl, tg at depth 16384. |
| `cuda-comb-ab.sh` | 3090 CUDA A/B of the combined branch (Qwen3-14B, per KV type, depth). |
| `cuda-base-ab.sh` | Same run on the upstream base build (the 'before' side of `cuda-comb-ab.sh`). |
| `ppl-bench.sh` | Per KV type perplexity (wikitext, 40 chunks) and llama-bench (pp512/tg128 at d0/d16384), branch vs upstream, 3090 CUDA. Checks that the KV-type kernels do not change quality. |
| `hip27-recheck.sh` | Interleaved repeats of Qwen3.8-27B q8_0 pp512/pp2048 at d0/d16384, HIP base vs branch, on the 6900 XT. Used to separate noise from a real 27B regression. |
| `cuda-3090.sh` | First full 3090 round: CUDA tests, Vulkan tests on the 3090, base build, CUDA perplexity, CUDA and Vulkan llama-bench A/B (14B, 9B, 27B, per KV type). |
| `cuda-3090b.sh` | Part 2 of the round: branch-only `iq4_nl` runs (the base has no CUDA FA for `iq4_nl`, so base runs only at d0) and the Vulkan A/B. |
| `recheck-3090.sh` | 5-repeat re-measurement of the 14B numbers (CUDA f16, Vulkan f16/q8_0) to settle a suspected regression (it was noise). |
| `ab-new-base.sh` | A/B against the NEW base after the rebase onto origin/master 40b7a546d: HIP and Vulkan on the 6900 XT, 14B/9B per KV type plus 27B. |
| `v3090-cuda.sh` | 3090 CUDA round with the final branch libs: tests, SET_ROWS and MUL_MAT perf (base vs branch), Nemotron IQ3_XXS tg, 14B per KV type, sched-input-staging (with and without `GGML_SCHED_SYNC_INPUTS=1`). |
| `v3090-cuda2.sh` | Op-level CUDA perf with the SAME test binary on base libs vs branch libs (hybrid binary `test-backend-ops-hyb`), so new perf cases exist on both sides. |
| `v3090-exp3.sh` | CUDA repeats, interleaved base/branch/branch+SYNC_INPUTS, plus `test-backend-sched`. Settled that sched-input-staging is neutral on CUDA. |

## Vulkan per-branch A/B

| Script | What it is for / what it measures |
|---|---|
| `vk-topics.sh` | `vk-topics.sh topic:OPS:PERFOP:PERFFILTER[:ENV] ...`: for each Vulkan topic branch: checkout, build, op tests (optionally again with an env such as `GGML_VK_FA_KV_CHUNK=256`), then `test-backend-ops perf` of the branch vs the base build. Merges the former `vk-topics-env.sh` (5th field = env). Prints `VK-TOPICS-DONE`. |
| `vk-topic-rounds.sh` | The three topic lists that were run through `vk-topics.sh` (round 1 = the SET_ROWS/vec/concat family, round 2 = FA/MMVQ topics, round 3 = RDNA2/Pascal/Intel/small-bar topics with env variants). Reference for the exact `topic:ops:perf-op:filter` strings. |
| `vk-final.sh` | Final check of the combined `-vulkan` branch on the 3090: all op tests, tests with KV chunks, llama-bench per model (base vs combined), sched staging with partial offload, perplexity. |
| `v3090-perf.sh` | The big 3090 Vulkan round: base vs combined on 9B/14B/27B/GLM/Bolt (pp2/pp4/pp8/pp512, tg, depth 16384, per KV type) and FA micro-benchmarks; then every Vulkan topic branch alone (mask-barrier, hd256-decode, coopmat2-hd512, MLA split 0/1, gqa/cm1 token share, f16-scratch, dequant-transpose, sched-input-staging, host-upload). Needs the perf-only `test-backend-ops` patch (see `tools/`). |
| `v3090-rest.sh` | 3090 OOM sweep: starts `ballast` to fill VRAM, then runs base vs branch for oom-alloc-failed (50 MiB steps near the limit). |
| `v3090-exp.sh` | Experiment series on the 3090: E1 noise of base vs combined (3 runs), E2 bisect of the hd128 prefill difference over the `-vulkan` commits, E3 hd256 decode row limit, E4 27B gqa6 verify (pp2/4/8). |
| `v3090-exp2.sh` | Interleaved 3-round A/B for partial offload (14B ngl20, 27B ngl30): base vs host-upload vs sched-input-staging. Result: neutral without ReBAR. |
| `v3090-exp4.sh` | hd256 verify micro (nb 1-8) on base / topic / combined; found the 5-8 token slowdown of `fa-nvidia-hd256-decode`. |
| `v3090-exp5.sh` | Which part of the hd256-decode topic slows nb 5-8 (tile rows vs workgroups per core vs split_k). |
| `v3090-exp6.sh` | Row-limit experiment through a python patch of the source; showed that the limit was not the cause (N = gqa_ratio under GQA packing). |
| `v3090-exp7.sh` | Verifies the hd256 split_k fix: micro nb 1-8 (f16/q8_0/iq4_nl), FLASH_ATTN_EXT tests, 9B pp2/4/8 f16/q8_0. |
| `v3090-final.sh` | Final check of the recomposed `-vulkan`: tests, hd256 micro, 27B and 9B pp2/4/8 per KV type. |
| `amd-vk1.sh` | RX 6900 XT, phase 1 (2026-11-23): combined `-vulkan` tests incl. KV-chunk mode, then base vs branch llama-bench on 9B/14B/27B (f16 and iq4_nl KV, d16384) and Gemma-26B/GLM MoE, `REPS` (default 2) interleaved reps. Also used as the final check of a recomposed branch (`REPS=1`). |
| `amd-27b-pp8.sh` | RX 6900 XT bisect of the Qwen3.8-27B pp8 @d16384 regression (f16 and iq4_nl KV): base vs combined vs each candidate topic branch (checkout + build in `llama.cpp-pr-vkc`, interleaved, -r 3). Found `fa-rdna2-tiles` (-8 % / -12 %). Pitfall: `build()` returns the rc of `echo`, so a failed checkout (wrong branch name) silently re-measures the previous tip. |
| `amd-rdna2-split-fix.sh` | Verifies the RDNA2 hd256 decode-tile split_k fix (`fa_rdna2_256`) on the 6900 XT: FA tests (also KV-chunk), hd256 micro nb 1-8, 27B and 9B pp2/4/8 @d16384, f16 and iq4_nl, base vs fixed build, 2 interleaved reps. |
| `amd-topics.sh` | RX 6900 XT per-branch A/B (base vs topic, 2 interleaved reps, -r 3) of `mmq-rdna2-int-tile` (pp512/2048 9B/14B/27B), `mmid-expert-tile` (Gemma-26B, GLM), `fa-gqa-token-share` (9B/27B pp2/4/8 @d16384 per KV type), `mla-decode-head-groups` (GLM tg @d16384, `GGML_VK_FA_MLA_SPLIT` 0/1), `host-upload` and `sched-input-staging` (partial offload), `oom-alloc-failed` (tests). Falls back to the branch name without the `vulkan-` prefix. Parse with a script that reads `### base\|topic-<name> repN <label>` headers. |
| `amd-hostupload-ppl.sh` | Correctness check of `vulkan-host-upload` on the 6900 XT: perplexity of 14B with `-ngl 20` and `-ngl 99` on the topic build and on the combined tip must match (the +700 % partial-offload prefill must not change results). |
| `amd-mla-default.sh` | Checks that the MLA head-group split is on by default on AMD only: GLM tg64 @d16384 f16/q8_0/iq4_nl, default vs `GGML_VK_FA_MLA_SPLIT=0` vs base, FA tests. |
| `amd-q5_1.sh` | `q5_1` KV in the scalar FA verify path on the 6900 XT: FA micro for q5_1/q5_0/q4_1/q8_0 (hd256 g4, nb 1-3) and 9B/27B pp2/4/8 @d16384, base vs `fa-gqa-token-share`. Showed that q5_1 gets faster on AMD; the NVIDIA slowdown is a coopmat2-replacement effect. |
| `amd-oom-inject.sh` | Fault-injection test of `vulkan-oom-alloc-failed`: applies the DEV-only injector (`tools/vk-oom-inject.py`), builds, compiles `tools/oom-inject-test.cpp` and runs it with `GGML_VK_FAIL_ALLOC_NTH` = 1, 2, 3. Expected: first decode returns -2, process alive, the same context decodes normally afterwards (OOM-INJECT-PASS). Restores the worktree at the end. |
| `amd-drop-check.sh` | Depth check of `sched-input-staging` and `mmid-expert-tile` on the 6900 XT: full offload, pp512/pp8 @d16384 (9B/14B/27B) and pp512 @d8192 (Gemma-26B, GLM), base vs topic, 2 reps. Showed that staging gives +5..15 % at depth (the earlier d0/partial-offload test missed it) and mmid is +-0. |
| `amd-queue.sh` | First AMD queue (2026-11-21): HIP A/B of `-full` vs upstream, then Vulkan combined vs base on the 6900 XT (tests, tests with KV chunks, per-model benches). |
| `amd-27b.sh` | 27B-only follow-up of the AMD queue (Vulkan iq4_nl KV and HIP q8_0 KV). |
| `amd-resume.sh` | Resume script after the AMD queue was interrupted: Vulkan RDNA2 benches only (tests had already passed). |

## HIP / CUDA A/B

| Script | What it is for / what it measures |
|---|---|
| `hip-q23-sweep.sh` | HIP q2_K/q3_K MMQ vs dequantization + hipBLAS crossover on the 6900 XT: applies `tools/hip-q23-dev-patch.py` to `../llama.cpp-pr`, rebuilds the HIP library, `llama-bench -p 64..2048 -ub 2048` with `GGML_HIP_Q23_MODE` 1/2/unset on the requantized 14B Q2_K and Q3_K_M. Restores the file at the end. |

## Intel B50 round

| Script | What it is for / what it measures |
|---|---|
| `b50.sh` | First B50 round on the combined Vulkan branch: device info (ANV budget/BAR), op tests, MUL_MAT iq2/iq3 perf (`intel-iq2-iq3-matvec`), model A/B, sched-input-staging with partial offload, 27B iq4_xs byte lookup. |
| `b50-topics.sh` | Per-branch round: base once, then each Vulkan topic checked out and built; micro-benchmarks and model-level configs per topic (xe2 decode, MLA, MLA prefill, small-bar, host-upload, anv budget). |
| `b50-followup.sh` | Follow-up after the first findings: MLA head groups split 0/1 on the combined branch, MLA prefill base vs combined x3, 9B xe2+cm1 together. |
| `b50-recheck.sh` | Repeats 9B q8_0 pp512 @16k base vs combined to separate noise from a regression. |
| `b50-bisect.sh` | Reverts commits of the combined branch one at a time and measures, to find the one that regresses MLA/FA on Xe2. |
| `b50-bisect2.sh` | Binary bisect over the commit list of `-vulkan` (builds the prefix up to a commit and measures). |
| `b50-gate.sh` | Checks the Intel gate of the xe FA path (9B q8_0/q4_0) on the combined branch. |
| `b50-fix1.sh` | Fix 1 (xe FA kernel also on the f16 scratch): 9B and GLM pp512 @d8192 per KV type, old vs new. |
| `b50-fix2.sh` | Fix 2 verification: FA tests, micro, 9B d8192 pp2/8 tg128, GLM d16384, on the tip of the fixed branch. |
| `b50-close1.sh` | Small-bar near-full-VRAM runs (27B IQ4_XS ub256, d32768) with `GGML_VK_ALLOW_SMALL_BAR_VIDMEM` on/off. |
| `b50-close2.sh` | Same with `ballast` filling VRAM to given sizes (small-bar behaviour under pressure). |
| `b50-oom.sh` | OOM sweep with ballast (1900-2500 MiB) on the B50: base vs oom-alloc-failed branch. |
| `b50-final.sh` | Final B50 numbers per topic (dequant-transpose, xe2-fa-decode, f16-scratch-large-heads) and the recomposed combined tip, base vs branch. |
| `b50-hang.sh` | Reproduction of the GPU hang seen once on the old tip (GLM q8_0 pp512 @d16384); old tip vs fixed tip. |

## Merged-branch checks on the RTX 3090 (2026-11-25)

| Script | What it is for / what it measures |
|---|---|
| `staging-depth-3090.sh` | sched-input-staging at depth with partial offload (Vulkan, 14B -ngl 24, 9B -ngl 20): staged inputs vs `GGML_SCHED_SYNC_INPUTS=1`. Neutral. |
| `chain-3090-big.sh`, `chain-3090-rest.sh`, `chain-3090-after-big.sh` | Job chains that keep the 3090 busy back to back (sweep rows, big-model rounds, regression check) while the CPU builds. |
| `b50-merged-ab.sh` | Intel Arc Pro B50: old speedup build (`build-vk`) vs merged build (`build-vk-merge`, or `NEW=`) for every model of the B50 section of best-commands.md with its own `-ub` / KV type, interleaved, pp2048 / tg128 at depth 0 and 16384 (`ONLY=` regex filter). Found the three Intel Xe2 paths the PR-stack merge had dropped (8x16x16 coopmat1 FA, split_k by token count, MLA head groups) and the hd128 Xe-on-scratch loss; see the commits 82dc3a733, 719a7296b, 6d3c0b078. |
| `b50-env-ab.sh` | Intel Arc Pro B50: ONE build, two environment settings (`ENVA`, `ENVB`, e.g. `ENVA="GGML_VK_INTEL_SHMEM_PAD=4 GGML_VK_INTEL_MM_KLOOP=0" ENVB=""`), every model of the B50 section of best-commands.md with its own `-ub` / KV type, interleaved A B / B A, pp2048 only (`ONLY=` regex, `BUILD=`). Used for the Xe2 matmul changes of finding 43 in b50-results.md. |
| `vk-regress-3090.sh` | Old pre-merge Vulkan build vs merged build, interleaved, for the sweep's suspected regressions (GLM tg, flint pp, Muse pp) plus the Vulkan perf logger of the GLM decode. Only Muse pp was real. |
| `vk-streamk-3090.sh` | Upstream's coopmat2 Stream-K matmul on/off (`GGML_VK_DISABLE_STREAM_K=1`) for every best-commands.md model at pp512 and pp2048. Led to the "K > 16384 and more than 2 waves: no Stream-K" rule (Muse pp2048 1427 -> 1489). |
