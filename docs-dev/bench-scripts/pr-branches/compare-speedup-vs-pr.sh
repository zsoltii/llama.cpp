#!/bin/bash
# RX 6900 XT: the fork's own `speedup` branch (main worktree builds build-vk / build-rocm) against the combined upstream-PR branches
# (-vulkan in ../llama.cpp-pr-vkc, -full HIP in ../llama.cpp-pr) and against unmodified origin/master (base builds).
# Per backend (Vulkan, HIP): 9B / 14B / 27B at depth 0 and 16384 (pp512, pp8, tg64) with f16 and iq4_nl KV, and Gemma-26B / GLM
# (MoE) at depth 0 and 8192 (pp512, tg64). One rep (-r 3), the three builds interleaved per model so that drift hits all of them.
# HIP base has no iq4_nl FA kernel (CPU attention, hours at depth): it is skipped for iq4_nl.
# Step 0 rebuilds the speedup builds at the current HEAD (stale builds would compare the wrong code).
# Usage: compare-speedup-vs-pr.sh [vk] [hip]   (default both)
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd); REPO=$(cd $HERE/../../.. && pwd)
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
export GGML_VK_VISIBLE_DEVICES=${VKI:-1}
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
M9=$(ls $H/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/*/Qwen3.5-9B-UD-Q4_K_XL.gguf | head -1)
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
MG=$(ls $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf | head -1)
ML=$(ls $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/*/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf | head -1)
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
SEL=${@:-vk hip}
echo "##### speedup vs PR branches $(date)  speedup=$(git -C $REPO rev-parse --short HEAD)  pr-vulkan=$(git -C $B/llama.cpp-pr-vkc rev-parse --short HEAD)  pr-full=$(git -C $B/llama.cpp-pr rev-parse --short HEAD)"
for s in $SEL; do case $s in
 vk)  echo "== step 0: rebuild speedup Vulkan"; nice -n 19 cmake --build $REPO/build-vk -j16 --target llama-bench > $R/cmp-speedup-vk-build.log 2>&1; echo "build rc=$?"
      git -C $B/llama.cpp-pr-vkc checkout -q --detach speedup-pr-20261119-vulkan; nice -n 19 cmake --build $B/llama.cpp-pr-vkc/build-vk -j16 --target llama-bench > $R/cmp-pr-vk-build.log 2>&1; echo "pr build rc=$? $(git -C $B/llama.cpp-pr-vkc rev-parse --short HEAD)";;
 hip) echo "== step 0: rebuild speedup HIP"; nice -n 19 cmake --build $REPO/build-rocm -j16 --target llama-bench > $R/cmp-speedup-hip-build.log 2>&1; echo "build rc=$?"
      git -C $B/llama.cpp-pr checkout -q --detach speedup-pr-20261119-full; nice -n 19 cmake --build $B/llama.cpp-pr/build-hip -j16 --target llama-bench > $R/cmp-pr-hip-build.log 2>&1; echo "pr build rc=$? $(git -C $B/llama.cpp-pr rev-parse --short HEAD)";;
esac; done
run() { # label bin model kv bench-args...
  local l=$1 d=$2 m=$3 kv=$4; shift 4; local a=""; [ $kv != f16 ] && a="-ctk $kv -ctv $kv"
  echo "### $l"; $d/llama-bench -m $m -ngl 99 -fa 1 $a -r 3 "$@" 2>&1 | tbl; }
for s in $SEL; do
  if [ $s = vk ]; then BASE=$B/llama.cpp-pr-vk-base/build-vk/bin; SP=$REPO/build-vk/bin; PR=$B/llama.cpp-pr-vkc/build-vk/bin; N=Vulkan
  else BASE=$B/llama.cpp-pr-hip/build-hip/bin; SP=$REPO/build-rocm/bin; PR=$B/llama.cpp-pr/build-hip/bin; N=HIP; fi
  echo "##### $N"
  for kv in f16 iq4_nl; do for mm in "9B:$M9" "14B:$M14" "27B:$M27"; do n=${mm%%:*}; m=${mm#*:}
    for who in base speedup pr; do
      case $who in base) d=$BASE;; speedup) d=$SP;; pr) d=$PR;; esac
      [ $s = hip ] && [ $who = base ] && [ $kv = iq4_nl ] && { echo "### $N $who $n $kv SKIPPED (no iq4_nl FA on base HIP)"; continue; }
      run "$N $who $n $kv" $d $m $kv -p 512,8 -n 64 -d 0,16384
    done; done; done
  for mm in "gemma26:$MG" "GLM:$ML"; do n=${mm%%:*}; m=${mm#*:}
    for who in base speedup pr; do case $who in base) d=$BASE;; speedup) d=$SP;; pr) d=$PR;; esac
      run "$N $who $n f16" $d $m f16 -p 512 -n 64 -d 0,8192
    done; done
done
echo "##### compare done $(date)"
