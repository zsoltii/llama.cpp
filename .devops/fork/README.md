# llama.cpp Docker images (CUDA, ROCm, Vulkan)

Images: `zsoltiii23/llama.cpp:<backend>-<yyyyMMdd-HHmm>` and `zsoltiii23/llama.cpp:<backend>-latest`, backend = `cuda` (CUDA 13.0.2, Turing sm75 and newer, host driver >= 580), `cuda12` (CUDA 12.8.1, Pascal sm61 and newer, driver >= 570), `rocm`, `vulkan` (Fedora 45, Mesa 26.2).
Each image has `llama-server` (default entrypoint) plus `llama-bench`, `llama-cli`, `llama-completion`, `llama-quantize`, `llama-perplexity`.
Plan and decisions: `docs-dev/llama-server-perf/plan-docker-images.md`.

## Build and test

```bash
.devops/fork/build-images.sh build                 # all three, one at a time, one stamp; also tags <backend>-latest
.devops/fork/build-images.sh build cuda            # one backend
IMAGE_STAMP=latest .devops/fork/build-images.sh test cuda unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
IMAGE_STAMP=latest .devops/fork/build-images.sh test vulkan-nvidia unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M   # Vulkan image on an NVIDIA GPU
IMAGE_STAMP=latest .devops/fork/build-images.sh test rocm unsloth/Qwen3-14B-GGUF:Q4_K_M
.devops/fork/build-images.sh push                  # only after the tests; pushes the stamp and the -latest tags
```

The build context is the working tree (uncommitted changes end up in the image; the revision label gets `-dirty`).
`test` without a model runs the GPU-less checks; with a model (`user/repo[:quant]` from the host HF cache) it runs `llama-bench` and a server request on the GPU.
`NGL=<n>` and `DEVICE=<name>` select the offload and the device (e.g. `DEVICE=Vulkan0`); `GPUS=<index|uuid|all>` sets `NVIDIA_VISIBLE_DEVICES` (the NVIDIA tests run with `--runtime nvidia`); with several GPUs pick one with `DEVICE=CUDA1` / `DEVICE=Vulkan1`. The test fails when the container sees no GPU.
Note: a GPU hot-plugged after the Docker daemon started may be missing with `--gpus all` (seen with an eGPU RTX 3090: only the laptop GPU showed up); `--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all` shows all of them (`--gpus device=1` works for CUDA but exposes no Vulkan device for the eGPU).

## Example commands (host Hugging Face cache mounted read-only, nothing is downloaded)

Every command is self-contained (no shell variables to set first); the model is resolved with `-hf` from the cache, `--offline` forbids network access.

```bash
# CUDA 13 (NVIDIA container toolkit; use zsoltiii23/llama.cpp:cuda12-latest for Pascal such as a GTX 1080 Ti or an older driver)
docker run --rm --gpus all -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro -p 127.0.0.1:8080:8080 \
  zsoltiii23/llama.cpp:cuda-latest -hf unsloth/Qwen3-14B-GGUF:Q4_K_M --offline -ngl 99 -fa on

# ROCm (AMD GPU)
docker run --rm --device /dev/kfd --device /dev/dri --group-add video --group-add $(getent group render | cut -d: -f3) \
  --security-opt seccomp=unconfined -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro -p 127.0.0.1:8080:8080 \
  zsoltiii23/llama.cpp:rocm-latest -hf unsloth/Qwen3-14B-GGUF:Q4_K_M --offline -ngl 99 -fa on

# Vulkan on AMD / Intel (Mesa RADV / ANV)
docker run --rm --device /dev/dri --group-add video --group-add $(getent group render | cut -d: -f3) \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro -p 127.0.0.1:8080:8080 \
  zsoltiii23/llama.cpp:vulkan-latest -hf unsloth/Qwen3-14B-GGUF:Q4_K_M --offline -ngl 99 -fa on

# Vulkan on NVIDIA
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro -p 127.0.0.1:8080:8080 \
  zsoltiii23/llama.cpp:vulkan-latest -hf unsloth/Qwen3-14B-GGUF:Q4_K_M --offline -ngl 99 -fa on

# benchmark instead of the server (same image, other entrypoint; pick one GPU with -dev if the host has several)
docker run --rm --gpus all -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro --entrypoint /app/llama-bench \
  zsoltiii23/llama.cpp:cuda-latest -hf unsloth/Qwen3-14B-GGUF:Q4_K_M --offline -p 512 -n 128 -ngl 99 -fa 1 -r 3

# list the devices an image sees
docker run --rm --gpus all --entrypoint /app/llama-server zsoltiii23/llama.cpp:cuda-latest --list-devices

# docker compose (profiles cuda, rocm, vulkan, vulkan-nvidia; the same read-only cache mount)
cd .devops/fork
IMAGE_STAMP=latest LLAMA_HF=unsloth/Qwen3-14B-GGUF:Q4_K_M docker compose --profile cuda up -d --no-build
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say pong"}],"max_tokens":16}'
IMAGE_STAMP=latest docker compose --profile cuda down
```

Notes: with several GPUs in the host add `-dev <name>` (see `--list-devices`). A server on the eGPU should be stopped with `docker stop` (SIGTERM), not killed.
The CUDA arch list is explicit (`CUDA_DOCKER_ARCH`, see `compose.yaml`): the CMake default has PTX only for sm61/75, which JIT-compiles at every container start (64 s on a T1200).

CUDA 13.0.2 is pinned because the container needs a host driver at least as new as the toolkit: 13.1+ images require driver >= 590
(`NVIDIA_REQUIRE_CUDA`); the host has 580. Newer 13.x toolkits could run through CUDA minor-version compatibility with `NVIDIA_DISABLE_REQUIRE=true`, untested.
