# Validation chains and robustness tests

Per-card validation chains (accuracy + speed + robustness after a change): they call the maintained tools in `docs-dev/llama-server-perf/bench/` (`eval/`, `loop-test/`, `suites/`, `../tests/attach-test.py`). Run sequentially, one GPU job at a time.

## Validation chains

| Script | What it is for / what it measures |
|---|---|
| `post-merge-tests.sh` | Post-merge checks on the B50: speed (`q-bench.sh`), KLD, wiki QA (hallucination), loop test. |
| `final-tests.sh` | Final B50 validation after the KV-type changes: full `test-backend-ops`, speed, KLD, wiki QA, loop test. |
| `dv-tests.sh` | Validation of the reduced draft LM head on the B50 (default on, off, static/dynamic vocab, seed text). |
| `attach-all.sh` | Attachment test (2011 Fundamental Law, 41k tokens) with default/qwen/qwen-dry sampling, 6 seeds, B50 Vulkan. |
| `attach-ui.sh` | Same through the web-UI request shape (extra fields) for default and qwen sampling. |
| `val-6900.sh` | RDNA2 Vulkan FA prefill tuning + HIP GQA vec decode on the 6900 XT: KLD vs the B50 f16 reference, wiki QA, speed, loop, attach. |
| `val2.sh` | Validation of two commits on the 6900 XT, Vulkan and ROCm (full `test-backend-ops`, KLD, wiki QA, speed). |
| `rxval.sh` | RX 6900 XT Vulkan validation after the 2026-11-12 changes (wiki QA Qwen3.5 MTP, Qwen3.8, KLD, speed), sequential. |
| `rxval2.sh` | Short variant of `rxval.sh` with an absolute server path. |
| `rxval3.sh` | Round 4 (prefill) validation, Vulkan then ROCm. |
| `val-merged-amd.sh` | Merged `speedup` branch on the 6900 XT, ROCm then Vulkan: full `test-backend-ops`, wiki QA, story loop test (prompt 2, 6 seeds, default and Qwen sampling), attachment test (user's command, 6 seeds). Result 2026-11-24: tests 21640/21640 (ROCm) and 23775/23775 (Vulkan), wiki QA 25/25 + 5/5 on both, attach 0/6 loops on both; story loops ROCm default 4/6, Qwen 1/6; Vulkan default 5/6, Qwen 1/6 (old Vulkan baseline 5/6 and 1/6). |
| `val-merged-3090.sh` | Same chain as `val-merged-amd.sh` on the RTX 3090: CUDA (`build-cuda-dev`, needs `-DCMAKE_CUDA_FLAGS=-I<dir with nvml.h>` since upstream's nvml include) then Vulkan. Result 2026-11-24: test-backend-ops CUDA 21727/21727, Vulkan 23775/23775; wiki QA 25/25 + 5/5 on both; attach 0/6 loops on both (CUDA pp ~2900, tg ~119 t/s); story loops CUDA default 6/6, Qwen 0/6; Vulkan default 4/6, Qwen 1/6. |
| `loop-extra-rocm.sh` | 12 more Qwen-sampling loop seeds (7-18) on ROCm, merged build vs the old speedup build `build-rocm`, alternating: 5/12 loops on both, so the 1/6 vs 0/6 of the first round was noise. |
| `val3090.sh` | RTX 3090 validation: CUDA then Vulkan, sequential (tests, KLD, wiki QA, loop, attach). |

## Server robustness

| Script | What it is for / what it measures |
|---|---|
| `cancelfuzz.py` | `cancelfuzz.py PORT ROUNDS`: cancel/continue cycles with random cancel points and prompt sizes; reports server errors (slot/KV cache consistency under client aborts). |
| `cancelrepro.py` | `cancelrepro.py PORT`: reproduces "inconsistent sequence positions" after a cancelled MTP generation: stream prompt A (~6k tokens), disconnect after N tokens, then send A + received text + a large extra text (prefix reused from the cache). |
| `cachecancel.py` | `cachecancel.py PORT`: P1 (long) -> P2 (different, cancelled mid-generation) -> P1 + tail; checks that the server restores P1 from the prompt cache correctly. |

| `val-merged-b50.sh` | The same chain on the Intel Arc Pro B50 (Vulkan only, `build-vk-merge`, `-dev Vulkan1`, do not set `GGML_VK_VISIBLE_DEVICES`). Result 2026-11-26 after the Xe2 FA fixes: test-backend-ops 23772/23772, wiki QA 25/25 + 5/5, attach 0/6 loops (pp ~505, tg 27.9-28.3, accept 0.68-0.71), story loops default 6/6, Qwen 2/6 (the 12000-token cap, as on the earlier B50 rounds). |
| `chain-b50.sh` | B50 round in one chain: command start check (`SECTION="## Intel Arc Pro B50"`) then `pr-branches/b50-merged-ab.sh`. |
| `cmds-start-check.sh` | Starts every command of the CUDA or Vulkan section of best-commands.md (or of a card section with `SECTION="## Intel Arc Pro B50"`) (port 8199, build dir replaced by the dev builds), runs one 64-token request, prints pp/tg/draft acceptance, stops the server. 2026-11-25 on the 3090 with the merged build: all 18 commands start and answer on CUDA and on Vulkan (the Vulkan pp of that one request is dominated by the first-use shader compile; do not set `GGML_VK_VISIBLE_DEVICES`, the commands use `-dev Vulkan1`). |
