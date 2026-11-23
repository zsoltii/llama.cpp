# Tools and result parsers

Helpers: VRAM ballast, the perf-only test-case patch, result parsers.

`test-backend-ops-perf-cases.patch` adds cases to `tests/test-backend-ops.cpp` that only run when `B50_PERF_ONLY=1` is set (FA hd128/256/512 decode, verify nb 1-8 and prefill shapes per KV type). It is **not committed anywhere**: apply it to the base worktree (`../llama.cpp-pr-vk-base`) and build `test-backend-ops` there. For op-level A/B with new cases on both sides, copy that binary next to the branch build and give it `RUNPATH=$ORIGIN` (`patchelf --set-rpath '$ORIGIN'`), or run it against the base libs (`test-backend-ops-hyb`).

## Helpers

| Script | What it is for / what it measures |
|---|---|
| `hip-q23-dev-patch.py` | DEV-ONLY: makes the RDNA2 q2_K/q3_K MMQ-vs-hipBLAS rule switchable at run time (`GGML_HIP_Q23_MODE`), for `pr-branches/hip-q23-sweep.sh`. |
| `vk-oom-inject.py` | DEV-ONLY fault injector for the Vulkan backend (`GGML_VK_FAIL_ALLOC_NTH=N`: the Nth device-buffer allocation inside graph_compute throws OutOfDeviceMemoryError once). Needs the `vulkan-oom-alloc-failed` topic. Never commit. |
| `oom-inject-test.cpp` | Small llama.cpp program for the OOM injection: three decodes on one context; passes when the first returns an error and the rest succeed. Build line in the file header. |
| `ballast.c` | VRAM ballast: `ballast <MiB> <secs> <devname>` allocates and touches that much VRAM on a device (Vulkan) and exits by itself after the timer (never kill it). Used for OOM and small-bar tests. Build: `gcc ballast.c -o ballast -lvulkan`. |

## Result parsers

| Script | What it is for / what it measures |
|---|---|
| `b50-parse.py` | Parses `b50-topics.log` into a per-topic table (micro + model-level, base vs topic). |
| `v3090-parse.py` | Parses `v3090-perf.log` (micro and model rows) into an ordered dict per section. |
| `v3090-tab.py` | Prints the 3090 table (base vs combined vs topics) from a `v3090-perf.log`-style log. |
| `cmp.py` | Compares branch vs base per topic from a `vk-topics.sh` log (median us per case, ratio). |
| `cmp2.py` | Pivot of an A/B log (labels as columns) for llama-bench rows. |

## Patch

| File | Purpose |
|---|---|
| `test-backend-ops-perf-cases.patch` | `B50_PERF_ONLY=1` perf cases for `tests/test-backend-ops.cpp` (see above). Taken from the uncommitted change in `../llama.cpp-pr-vk-base`, 2026-11-23. |
