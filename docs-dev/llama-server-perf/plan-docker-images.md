# Plan: Docker images for CUDA, ROCm and Vulkan (2026-11-18)

Goal: one image per backend, built by `docker compose build` (llama.cpp is compiled inside the image build, for that backend only),
tested before it is called done, tagged `zsoltiii23/llama.cpp:<backend>-<yyyyMMdd-HHmm>`.

## Starting point (checked on the laptop)

- The repo already has upstream Dockerfiles: `.devops/cuda.Dockerfile`, `rocm.Dockerfile`, `vulkan.Dockerfile`, each with `full`, `light` and `server` targets,
  a `web` stage (node:24, builds `ui/apps/chat`), `-DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON`, `COPY . .` as the build context.
  `.devops/bge-m3/` is a precedent for fork-owned Dockerfiles + a compose file in a subdirectory.
- Docker 29.9.3, Compose v5.7.1, BuildKit 0.34.2, `nvidia` runtime registered (nvidia-container-toolkit installed, no CDI spec).
- Machine: 16 threads, 31 GB RAM, **91 GB free on `/`** (docker root is on `/`; images 174 GB of which 144 GB reclaimable, build cache 190 GB, 64 GB reclaimable).
- GPUs: NVIDIA T1200 (sm75, 4 GB) works now; the RX 6900 XT is **off the bus** since 20:22 (needs replug/reboot); no other eGPU connected.

## Naming

- Image: `zsoltiii23/llama.cpp`. Tags: `cuda-20261118-2037`, `rocm-20261118-2037`, `vulkan-20261118-2037` (local time, 24 h `HHmm`).
  The request listed three slightly different spellings (`rocm 2026...`, `vulkan-...-20-37`); I use the one pattern `<backend>-yyyyMMdd-HHmm` for all.
- One stamp per build run, computed once by the wrapper script, so the three images of a run share it.
- Open check: a dot in the Docker Hub repository name. The Engine regex and the Hub API allow `.`, the Hub web guide lists only lowercase letters, digits, `-`, `_`
  ([Docker create-repo guide](https://docs.docker.com/docker-hub/repos/create), [API schema](https://docs.docker.com/reference/api/hub/latest/schemas/repo_creation_request.md)).
  Settle it by creating the repo or by the first push; local builds do not depend on it.

## Layout (fork-owned files, upstream Dockerfiles stay untouched to avoid merge conflicts)

```
.devops/fork/cuda.Dockerfile      # derived from .devops/cuda.Dockerfile
.devops/fork/rocm.Dockerfile      # derived from .devops/rocm.Dockerfile, slim runtime stage
.devops/fork/vulkan.Dockerfile    # derived from .devops/vulkan.Dockerfile
.devops/fork/compose.yaml         # 3 services, profiles cuda / rocm / vulkan
.devops/fork/build-images.sh      # stamp, sequential build, tests, optional push
.devops/fork/README.md
```

`compose.yaml` per service: `build: {context: ../.., dockerfile: .devops/fork/<b>.Dockerfile, target: server, args: {...}}`,
`image: zsoltiii23/llama.cpp:<b>-${IMAGE_STAMP:?run build-images.sh}`, `profiles: [<b>]`, plus the GPU access for running it
(CUDA: `deploy.resources.reservations.devices` nvidia; ROCm: `/dev/kfd`, `/dev/dri`, `group_add: [video, render]`; Vulkan: `/dev/dri`, `render` group, and for NVIDIA also the nvidia runtime with `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`).
`build-images.sh [cuda|rocm|vulkan ...]`: `IMAGE_STAMP=$(date +%Y%m%d-%H%M)`, builds **one backend at a time** (`COMPOSE_PARALLEL_LIMIT=1`, the laptop must stay usable),
`cmake --build` inside the Dockerfile as `nice -n 19 ... -j$(nproc)`, passes `APP_VERSION` (commit count) and `APP_REVISION` (`git rev-parse HEAD`, `-dirty` suffix if the tree is not clean, because `COPY . .` bakes the working tree in), runs the tests below, prints the tags.
No push unless `--push` is given; the push needs your go-ahead and a `docker login`.

Image content: the `server` target (entrypoint `llama-server`, env `LLAMA_ARG_HOST/PORT`, healthcheck) plus `llama-bench`, `llama-cli`, `llama-completion`, `llama-quantize` in the same image, so one image also serves benchmarks (`--entrypoint /app/llama-bench`).

## Base images (decision for you; my recommendation first)

### CUDA
| Option | Pro | Con |
|---|---|---|
| **nvidia/cuda 12.8.1 devel (build) + runtime (run), Ubuntu 24.04** (upstream default) | Pascal (1080 Ti, sm61) to Blackwell (sm120) all supported; runtime image has cuBLAS; well trodden | not the newest toolkit |
| nvidia/cuda 13.x | newest toolkit, best for Blackwell | **drops sm<75 (Pascal, Volta)**, so the 1080 Ti is lost; needs a newer host driver |
| nvidia/cuda 12.9.1 | marginally newer than 12.8 | no real gain for our cards; older 12.8.1-12.9.1 images lack the `LD_LIBRARY_PATH` for the driver (the upstream Dockerfile already sets it) |

Arch list: upstream default is "all supported" (long build, big image). Proposal: `CUDA_DOCKER_ARCH=61;75;86;89;120` (1080 Ti, 2080 Ti/T1200, 3090, Ada, Blackwell); short list `61;75;86` is the quick variant for our own cards.

### ROCm
| Option | Pro | Con |
|---|---|---|
| **build in `rocm/dev-ubuntu-24.04:7.2.1-complete`, run in Ubuntu 24.04 + only the ROCm runtime packages** (hip runtime, rocBLAS, hipBLAS, comgr, hsa) | image in the low single-digit GB; build tools not shipped | the runtime package list has to be found and tested (needs an AMD GPU for the real test); rocBLAS kernels for all archs are large unless trimmed to the needed gfx |
| `-complete` as build and runtime (upstream) | simplest, nothing to get wrong | image tens of GB; with 91 GB free disk this is the main practical problem |
| `rocm/dev-ubuntu-24.04:7.2.1` (non-complete) as build | smaller build layer | ROCm dev libs must be `apt install`ed by hand |

Arch list: upstream fat list `gfx908;gfx90a;gfx942;gfx1030;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201` (the build takes very long). Proposal: the same list for the published image, but only gfx1030 is tested here; a `ROCM_DOCKER_ARCH=gfx1030` variant for fast iteration.
Host ROCm and image ROCm only need the same kernel driver (amdgpu); I will check the host ROCm version against 7.2.1.

### Vulkan
| Option | Pro | Con |
|---|---|---|
| **Ubuntu 26.04** (upstream default) | newest Mesa in a mainstream base (RADV/ANV fixes matter for our speed), `glslc` and `spirv-headers` in the archive | young LTS |
| Ubuntu 24.04 | most stable | Mesa clearly older; RADV/ANV speed can lag the host numbers we measured |
| Fedora 45 (same Mesa as this laptop) | numbers in the docs come from this Mesa | non-standard base, larger, short support |
| 24.04 + third-party Mesa PPA | newer Mesa on an LTS | third-party packages in the image |

NVIDIA through Vulkan in a container needs the toolkit to inject the ICD (`graphics` capability); Mesa covers AMD (RADV) and Intel (ANV) from `/dev/dri`.

## Tests (every image is tested as far as hardware allows; what cannot be tested is stated explicitly)

Level 0, no GPU (always): the build succeeds; `--version`; `ldd` over every `libggml-*.so` in the image shows no `not found`; the backend library (`libggml-cuda.so`, `libggml-hip.so`, `libggml-vulkan.so`) is present and `llama-server --list-devices` loads without a dlopen error (with `GGML_BACKEND_DL` a missing runtime lib fails silently, so this check matters); image size recorded.

Level 1, with a GPU: `docker compose run`/`up` the image with the GPU wired in; `/health` OK; a temperature-0 `/v1/chat/completions` request gives the same first tokens as the host build; `llama-bench` pp512/tg128 on a small model is within 3 % of the host binary with the same flags; also with `-fa 1` and q8_0 KV. Optional on request: `attach-test.py` and the story loop (as for the speedups).

| Image | Testable now | Needs |
|---|---|---|
| CUDA | yes, on the **T1200** (sm75, 4 GB, small model); compose with the nvidia runtime | the other archs (61, 86, 89, 120) are built but untested: connect the **1080 Ti or RTX 3090** to test them |
| Vulkan | NVIDIA ICD path on the **T1200** now | the Mesa RADV/ANV path (the reason for the image's Mesa): connect the **RX 6900 XT** or the **Arc Pro B50** |
| ROCm | build + Level 0 only | **the RX 6900 XT must be connected** (replug or reboot now; it is off the bus) for any real test |

## Steps

1. Confirm the decisions below.
2. Write `.devops/fork/` (compose, script, three Dockerfiles). Free disk first if needed (see below).
3. CUDA: build, Level 0, Level 1 on the T1200.
4. Vulkan: build, Level 0, Level 1 on the T1200; Level 1 with RADV once the 6900 XT is connected.
5. ROCm: build with the slim runtime, Level 0; Level 1 when the 6900 XT is connected.
6. README, a Docker section in `best-commands.md`, memory note, commit (no push).
7. Push to Docker Hub only after your go-ahead.

## Resource notes

- Builds run one at a time, `nice -n 19` inside the RUN, `-j$(nproc)`; the laptop has 31 GB RAM and nvcc/hipcc fat builds are heavy.
- Disk: the ROCm `-complete` base alone is tens of GB; with 91 GB free I need to remove unused images or build cache first (`docker image prune`, `docker builder prune`). I will not delete anything without your OK.

## Decisions (user, 2026-11-18)

1. One image holds the server and the tools (bench, cli, completion, quantize, perplexity).
2. Full arch lists: CUDA = CMake default for the toolkit (all supported archs), ROCm = the upstream fat list.
3. ROCm: the `rocm/dev-ubuntu-24.04:7.2.1-complete` image for build and run (as upstream); the host has ROCm 7.2.x.
4. Vulkan on Ubuntu 26.04.
5. Disk is no longer a problem (262 GB free); nothing was deleted by me.
6. The Docker Hub repo `zsoltiii23/llama.cpp` does not exist yet and must be created; `docker login` is done. **Nothing is pushed before all tests pass.** (A first `docker push` creates the repo; the name with a dot is checked then. Check the visibility of the new repo, a push-created repo may be public.)

Fork builds use the fork CMake defaults (`GGML_CUDA_FA_QUANTS` default list includes iq4_nl-iq4_nl, so iq4_nl K/V flash attention is in all CUDA/HIP images).

## Status (2026-11-18, stamp 20261118-2101 and cuda 20261118-2235)

Files: `.devops/fork/` (Dockerfiles, `compose.yaml`, `build-images.sh`, `README.md` with example commands). `build-images.sh build` also tags `<backend>-latest`.

| Image | Size | Test | Result |
|---|---|---|---|
| `vulkan-20261118-2101` | 866 MB | T1200 (NVIDIA ICD) Qwen3.5-0.8B pp512 2303 / tg128 127; RX 6900 XT (RADV) Qwen3-14B Q4_K_M pp512 1201.5 / tg128 45.5 (host build-vk 1184 / 45.7) | PASS |
| `rocm-20261118-2101` | 23 GB | RX 6900 XT, Qwen3-14B Q4_K_M pp512 1028 / tg128 44.8 (host build-rocm 1025 / 44.8, machine busy with a build) | PASS |
| `cuda-20261118-2235` | 4.45 GB | T1200 Qwen3.5-0.8B pp512 1173 / tg128 134, first request 82 ms | PASS |

Findings: the CMake default CUDA arch list builds PTX only for sm50/61/70/75/80/90 and real code for 86/89/120a; on a T1200 (sm75) the first request of every container start took 64 s (JIT, first image `cuda-20261118-2101`, kept locally, do not push). The fork image builds `50-virtual;61;70-virtual;75;80-virtual;86-real;89-real;90-virtual;120a-real`; first request 82 ms, tg128 125.7 -> 134.3 on the T1200. Not tested: CUDA sm61 / sm86 / sm89 / sm120 hardware (needs a 1080 Ti or RTX 3090), Vulkan on Intel (Arc Pro B50), ROCm on archs other than gfx1030. Nothing is pushed; the Docker Hub repo `zsoltiii23/llama.cpp` has to be created (a first push creates it, check the visibility).

### Vulkan image on the Arc Pro B50 (2026-11-18): Mesa version matters

Qwen3-14B Q4_K_M, `llama-bench -p 512 -n 128 -fa 1 -r 3`, B50 (ANV):

| Run | Mesa | pp512 | tg128 |
|---|---|---|---|
| host build-vk (Fedora 45) | 26.2.6 | 657 | **20.5** |
| `vulkan-20261118-2101` image (Ubuntu 26.04) | 26.0.8 | 620 | **10.4** |
| host build-vk binary run inside the image | 26.0.8 | 610 | 10.2 |

The last row shows that the binary is not the cause: the old Mesa of Ubuntu 26.04 (26.0.8) halves B50 decode. The image PASSES the functional test, but is not fast on Intel. RADV (6900 XT) is not affected (1201 / 45.5 vs host 1184 / 45.7), nor is the NVIDIA ICD. Options for the Vulkan base: Fedora 45 (Mesa 26.2.6, same as the measured host numbers), Ubuntu 26.04 + a newer Mesa from a third-party PPA, Debian testing, or Mesa built in the image.

### Vulkan image rebuilt on Fedora 45 (2026-11-19): `vulkan-20261119-0001`

Decision (user): Fedora base for the Vulkan image (`docker.io/fedora:45`, `FEDORA_VERSION` build arg; Fedora 46 also exists on Docker Hub). Mesa 26.2.7 from the Fedora repo (host: 26.2.6). 1.11 GB. The Ubuntu variant `vulkan-20261118-2101` is kept locally only, do not push.

| Test | pp512 | tg128 | Result |
|---|---|---|---|
| B50 (ANV), Qwen3-14B Q4_K_M | 649 (host 657) | **20.47** (host 20.53, Ubuntu image 10.4) | PASS |
| T1200 (NVIDIA ICD), Qwen3.5-0.8B Q4_K_M | 2257 | 125.9 | PASS |

The 6900 XT (RADV) was not connected for this rebuild; on the Ubuntu image it matched the host, re-test it when it is in again.

## CUDA split (2026-11-19): `cuda` = CUDA 13, `cuda12` = CUDA 12

User request: two CUDA images. `cuda-<stamp>` is built on `nvidia/cuda:13.0.2` (arch `75;80-virtual;86-real;89-real;90-virtual;120a-real`; CUDA 13 dropped Pascal/Volta), `cuda12-<stamp>` on 12.8.1 (the image built the day before, retagged, arch list as before incl. real 61 and 75). 13.0.2 and not 13.1/13.2, because those images demand a host driver >= 590 and the host has 580.196.07 (CUDA 13.0 level); newer toolkits might run through minor-version compatibility with `NVIDIA_DISABLE_REQUIRE=true`, not tested.

Tests (Qwen3-14B Q4_K_M, pp512 / tg128, `llama-bench -fa 1 -r 3`, quiet machine):

| Image | GPU | Container | Host build |
|---|---|---|---|
| `cuda-20261119-0129` (CUDA 13.0.2, 3.51 GB) | RTX 3090 | 3049 / 83.2 | 3031 / 83.1 (build-cuda) |
| `cuda12-20261118-2235` (CUDA 12.8.1, 4.45 GB) | RTX 3090 | 3038 / 83.0 | 3031 / 83.1 |
| `vulkan-20261119-0001` (Fedora 45) | RTX 3090 | 2746 / 80.5 | 2752 / 80.6 (build-vk) |
| `cuda-20261119-0129` | T1200, Qwen3.5-0.8B | 1160 / 132.2 | |

Findings: (1) with the eGPU 3090 plugged in after the Docker daemon started, `--gpus all` only exposed the T1200 and `--gpus device=1` exposed no Vulkan device; `--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all` exposes both, so `build-images.sh test` uses that. (2) A first Vulkan test PASSED although the 3090 was invisible (the bench ran on the CPU, 28 / 1.3 t/s): the test now fails when the container lists no GPU or the bench prints no result. (3) Measurements taken while a CUDA build is running are not comparable (container Vulkan 2521 / 59 and host 2088 / 45.7 under load, 2746 / 80.5 and 2752 / 80.6 when quiet). (4) In the container the 3090 is CUDA0 and the T1200 CUDA1 (host and container agree).

Status: all four images pass on the hardware that was available (T1200, 3090, B50, 6900 XT earlier); not tested: Pascal on `cuda12` (1080 Ti), Vulkan RADV with the Fedora image, ROCm other than gfx1030. Nothing is pushed.
