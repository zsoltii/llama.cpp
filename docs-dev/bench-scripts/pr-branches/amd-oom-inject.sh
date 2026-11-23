#!/bin/bash
# RX 6900 XT (Vulkan): fault-injection test of vulkan-oom-alloc-failed. Checks out the topic in ../llama.cpp-pr-vkc, applies the
# DEV-ONLY injector (tools/vk-oom-inject.py), builds, compiles tools/oom-inject-test.cpp against that build and runs it with
# GGML_VK_FAIL_ALLOC_NTH = 1,2,3 (the Nth device-buffer allocation inside graph_compute throws OutOfDeviceMemory once).
# Expected on the topic: decode 0 returns non-zero, process alive, decode 1 and 2 return 0 (OOM-INJECT-PASS).
# Then the same on the base build + injector is NOT run (base aborts by construction: the exception has no handler).
# Restores the worktree (git checkout of the two injected files, back to the combined -vulkan tip) at the end.
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub; VKC=$B/llama.cpp-pr-vkc; REPO=$(cd $HERE/../../.. && pwd)
M=$(ls $H/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/*/Qwen3.5-0.8B-Q4_K_M.gguf | head -1)
echo "##### AMD oom inject $(date)"
git -C $VKC checkout -q --detach speedup-pr-20261119-vulkan-oom-alloc-failed && echo "topic $(git -C $VKC rev-parse --short HEAD)" || exit 1
python3 $HERE/../tools/vk-oom-inject.py $VKC || exit 1
nice -n 19 cmake --build $VKC/build-vk -j16 --target llama ggml-vulkan > $R/amd-oom-build.log 2>&1; echo "build rc=$?"
g++ -O1 -Wno-deprecated-declarations -I $VKC/include -I $VKC/ggml/include $HERE/../tools/oom-inject-test.cpp -o $R/oom-inject-test -L $VKC/build-vk/bin -lllama -lggml -lggml-base -Wl,-rpath,$VKC/build-vk/bin 2>&1 | grep -E "error|undefined|cannot" | head -5; ls -la $R/oom-inject-test | cut -c1-70
run() { # label env...
  echo "== $1"; shift; env "$@" $R/oom-inject-test $M > $R/oom-inject-run.out 2>&1; local rc=$?
  grep -E "^decode|OOM-INJECT|graph_compute|injected|terminate|Abort|what\(\)" $R/oom-inject-run.out | head -8; echo "exit=$rc"; }
run "no injection" X=1
for n in 1 2 3; do run "GGML_VK_FAIL_ALLOC_NTH=$n" GGML_VK_FAIL_ALLOC_NTH=$n; done
git -C $VKC checkout -- ggml/src/ggml-vulkan/ggml-vulkan.cpp ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp
git -C $VKC checkout -q --detach speedup-pr-20261119-vulkan; nice -n 19 cmake --build $VKC/build-vk -j16 > $R/amd-oom-restore.log 2>&1; echo "restore build rc=$? $(git -C $VKC rev-parse --short HEAD)"
echo AMD-OOM-DONE
