#!/bin/bash
# Vulkan regressions seen in the 2026-11-25 sweep on the 3090 (merged build vs the numbers of best-commands.md):
#  GLM REAP tg128 135 -> 120, flint Q3_K_XL pp2048 5450 -> 4878, Muse-Glimmer pp2048 1474 -> 1416.
# A = old speedup build (build-vk, pre-merge), B = merged build (build-vk-merge); interleaved A B / B A, -r 3; plus the Vulkan perf logger of
# the GLM decode on both for the per-op breakdown (files in ~/llama-bench-results/vkreg-*.txt).
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd); H=$HOME/.cache/huggingface/hub
export GGML_VK_VISIBLE_DEVICES=1
f() { for x in $H/models--$1/snapshots/*/$2; do [ -f "$x" ] && { echo $x; return; }; done; }
GLM=$(f unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf)
FL=$(f unsloth--flint-GGUF flint-UD-Q3_K_XL.gguf)
MU=$(f unsloth--Muse-Glimmer-30B-GGUF Muse-Glimmer-30B-UD-Q4_K_XL.gguf)
run() { # side model args pat
  local b=$REPO/build-vk/bin; [ $1 = B ] && b=$REPO/build-vk-merge/bin
  $b/llama-bench -m $2 -fa 1 -ngl 99 $3 -r 3 2>&1 | grep -E "$4" | grep -oE "[0-9.]+ ± " | head -1 | cut -d' ' -f1
}
ab() { local a=0 b=0 x; for r in 1 2; do if [ $r = 1 ]; then o="A B"; else o="B A"; fi
  for s in $o; do x=$(run $s "$2" "$3" "$4"); [ $s = A ] && a=$(echo "$a+${x:-0}"|bc -l) || b=$(echo "$b+${x:-0}"|bc -l); done; done
  echo "$1: old $(echo "$a/2"|bc -l|cut -c1-7)  merged $(echo "$b/2"|bc -l|cut -c1-7)"; }
ab "GLM tg128"            $GLM "-p 0 -n 128" tg128
ab "GLM tg128 d4096"      $GLM "-p 0 -n 128 -d 4096" tg128
ab "flint Q3_K_XL pp2048" $FL  "-p 2048 -n 0 -ub 2048 -b 2048" pp2048
ab "Muse pp2048"          $MU  "-p 2048 -n 0 -ub 2048 -b 2048" pp2048
for s in A B; do b=$REPO/build-vk/bin; [ $s = B ] && b=$REPO/build-vk-merge/bin
  GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=100000 $b/llama-bench -m $GLM -p 0 -n 64 -fa 1 -ngl 99 -r 1 2>&1 | grep -E " us = |Total time" > $HOME/llama-bench-results/vkreg-glm-$s.txt
done
echo VKREG-DONE
