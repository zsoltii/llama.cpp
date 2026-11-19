#!/usr/bin/env bash
# build-images.sh build [cuda|cuda12|rocm|vulkan ...]   build the images (default: all three), one at a time
# build-images.sh test <cuda|cuda12|rocm|vulkan|vulkan-nvidia> [user/repo[:quant]]   level 0 (no GPU), and level 1 with a model from the host HF cache (-hf --offline)
# build-images.sh push [cuda|cuda12|rocm|vulkan ...]    push the stamped tag behind each <backend>-latest and the -latest tag (only after the tests passed)
# GPUS=<index|uuid|all> is NVIDIA_VISIBLE_DEVICES (NVIDIA images run with --runtime nvidia; --gpus device=N does not expose an eGPU to Vulkan); DEVICE=<name> is the -dev of llama.cpp inside the container
# every build also tags <backend>-latest; IMAGE_STAMP=latest build-images.sh test <backend> ... tests that tag
set -euo pipefail
cd "$(dirname "$0")"
REPO=zsoltiii23/llama.cpp
STATE=${XDG_STATE_HOME:-$HOME/.local/state}/llama-fork-images
mkdir -p "$STATE"
cmd=${1:?usage: build-images.sh build|test|push ...}; shift

compose() { docker compose -f compose.yaml "$@"; }

case "$cmd" in
build)
    backends=("$@"); [ ${#backends[@]} -gt 0 ] || backends=(cuda cuda12 vulkan rocm)
    export IMAGE_STAMP=${IMAGE_STAMP:-$(date +%Y%m%d-%H%M)}
    root=$(git rev-parse --show-toplevel)
    export BUILD_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    export APP_VERSION=$(git -C "$root" rev-list --count HEAD)
    export APP_REVISION=$(git -C "$root" rev-parse HEAD)
    # the build context is the working tree: uncommitted changes end up in the image
    git -C "$root" diff --quiet HEAD -- ':!.devops/bge-m3' || APP_REVISION="$APP_REVISION-dirty"
    echo "$IMAGE_STAMP" > "$STATE/last-stamp"
    for b in "${backends[@]}"; do
        echo "== build $REPO:$b-$IMAGE_STAMP (revision $APP_REVISION)"
        COMPOSE_PARALLEL_LIMIT=1 compose --profile "$b" build 2>&1 | tee "$STATE/build-$b-$IMAGE_STAMP.log"
    done
    for b in "${backends[@]}"; do
        docker tag "$REPO:$b-$IMAGE_STAMP" "$REPO:$b-latest"
        echo "$REPO:$b-$IMAGE_STAMP  (also $REPO:$b-latest)"
    done
    ;;
test)
    b=${1:?backend}; model=${2:-}
    stamp=${IMAGE_STAMP:-$(cat "$STATE/last-stamp")}
    img_b=${b%-nvidia}; img=$REPO:$img_b-$stamp
    render_gid=$(getent group render | cut -d: -f3)
    case "$b" in
        cuda|cuda12)   gpu=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES="${GPUS:-all}") ;;
        vulkan-nvidia) gpu=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES="${GPUS:-all}" -e NVIDIA_DRIVER_CAPABILITIES=all) ;;
        rocm)          gpu=(--device /dev/kfd --device /dev/dri --group-add video --group-add "$render_gid" --security-opt seccomp=unconfined) ;;
        vulkan)        gpu=(--device /dev/dri --group-add video --group-add "$render_gid") ;;
        *) echo "unknown backend $b"; exit 2 ;;
    esac
    fail=0
    echo "== level 0: $img (no GPU)"
    docker run --rm --entrypoint /app/llama-server "$img" --version 2>&1 | tail -3
    for t in llama-bench llama-cli llama-quantize llama-completion llama-perplexity; do
        docker run --rm --entrypoint test "$img" -x /app/$t || { echo "FAIL: /app/$t missing"; fail=1; }
    done
    # libcuda.so.1 / libnvidia-* come from the host driver (container toolkit), everything else must resolve
    missing=$(docker run --rm --entrypoint bash "$img" -c 'for f in /app/*.so* /app/llama-server; do ldd "$f" 2>/dev/null | grep "not found" | sed "s|^|$f: |"; done' | grep -vE 'libcuda\.so|libnvidia|libnvcuvid' || true)
    [ -z "$missing" ] || { echo "FAIL: unresolved libraries:"; echo "$missing"; fail=1; }
    docker run --rm --entrypoint bash "$img" -c 'ls /app/libggml-*.so' | tr '\n' ' '; echo
    echo "-- devices without GPU access:"; docker run --rm --entrypoint /app/llama-server "$img" --list-devices 2>&1 | tail -5
    docker image inspect "$img" --format 'size {{.Size}} bytes'
    if [ -n "$model" ]; then
        # $model is a Hugging Face spec (user/repo[:quant]); the host hub cache is mounted read-only and the image runs --offline
        hf=${HF_HUB_CACHE_DIR:-$HOME/.cache/huggingface}
        dev=${DEVICE:+-dev $DEVICE}; ngl=${NGL:-99}
        run=(docker run "${gpu[@]}" -v "$hf:/root/.cache/huggingface:ro")
        echo "== level 1: $img on the GPU, -hf $model (ngl $ngl ${DEVICE:+device $DEVICE})"
        echo "-- devices with GPU access:"
        devs=$("${run[@]}" --rm --entrypoint /app/llama-server "$img" --list-devices 2>&1 | tail -6); echo "$devs"
        # without a GPU the bench would silently run on the CPU: that is a failure, not a pass
        if ! echo "$devs" | grep -qE '^ +(CUDA|ROCm|Vulkan)[0-9]+:'; then
            echo "FAIL: the container sees no GPU"; echo "== $b: FAIL"; exit 1
        fi
        if [ -n "${DEVICE:-}" ] && ! echo "$devs" | grep -qE "^ +$DEVICE:"; then
            echo "FAIL: device $DEVICE not in the list"; echo "== $b: FAIL"; exit 1
        fi
        bench=$("${run[@]}" --rm --entrypoint /app/llama-bench "$img" -hf "$model" --offline -p 512 -n 128 -ngl "$ngl" -fa 1 -r 3 $dev 2>&1 || true)
        echo "$bench" | tail -6
        echo "$bench" | grep -q 'tg128' || { echo "FAIL: llama-bench produced no result"; fail=1; }
        name=llama-test-$b-$$
        "${run[@]}" -d --name "$name" -p 127.0.0.1:18080:8080 "$img" -hf "$model" --offline -ngl "$ngl" -fa on -c 2048 $dev >/dev/null
        ok=0; for i in $(seq 1 150); do
            curl -sf http://127.0.0.1:18080/health >/dev/null && { ok=1; break; }; sleep 2
        done
        [ $ok = 1 ] || { echo "FAIL: server not healthy"; docker logs "$name" 2>&1 | tail -20; fail=1; }
        if [ $ok = 1 ]; then
            curl -s http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' \
                -d '{"messages":[{"role":"user","content":"Reply with the single word: pong"}],"max_tokens":24,"temperature":0,"seed":1}' \
                | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["choices"][0]["message"]); print(r.get("timings",""))' \
                || { echo "FAIL: completion"; fail=1; }
        fi
        docker stop -t 30 "$name" >/dev/null; docker rm "$name" >/dev/null
    fi
    [ $fail = 0 ] && echo "== $b: PASS" || { echo "== $b: FAIL"; exit 1; }
    ;;
push)
    backends=("$@"); [ ${#backends[@]} -gt 0 ] || backends=(cuda cuda12 vulkan rocm)
    for b in "${backends[@]}"; do
        # the stamped tag is the one that points to the same image as <backend>-latest (backends are built at different times)
        id=$(docker image inspect -f '{{.Id}}' "$REPO:$b-latest")
        stamp=
        for t in $(docker images "$REPO" --format '{{.Tag}}' | grep -E "^$b-[0-9]{8}-[0-9]{4}$"); do
            [ "$(docker image inspect -f '{{.Id}}' "$REPO:$t")" = "$id" ] && stamp=$t
        done
        [ -n "$stamp" ] || { echo "no stamped tag for $b-latest"; exit 1; }
        docker push "$REPO:$stamp"; docker push "$REPO:$b-latest"
    done
    ;;
*) echo "unknown command $cmd"; exit 2 ;;
esac
