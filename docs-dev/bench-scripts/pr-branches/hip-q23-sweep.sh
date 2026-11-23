#!/bin/bash
# RX 6900 XT (HIP, ROCm0): where is the crossover of the dp4a MMQ and dequantization + hipBLAS for q2_K / q3_K (hip-q23k-hipblas)?
# Applies tools/hip-q23-dev-patch.py to ../llama.cpp-pr (the HIP build of the combined branch), rebuilds only the HIP library,
# then llama-bench pp N (-ub 2048, so ne11 = N) of the requantized Qwen3-14B Q2_K and Q3_K_M (~/pr-test-models) with
# GGML_HIP_Q23_MODE=1 (MMQ) / 2 (hipBLAS) / unset (committed rule), -r 3, N = 64 ... 2048. Restores the file at the end.
# Output: per N and mode t/s; the crossover is where mode 2 overtakes mode 1. Check it against the thresholds 256 (q2_K) and 1024 (q3_K).
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
W=$HOME/IdeaProjects/llama.cpp-pr; R=$HOME/llama-bench-results
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
echo "##### HIP q2_K/q3_K sweep $(date) worktree $(git -C $W rev-parse --short HEAD)"
python3 $HERE/../tools/hip-q23-dev-patch.py $W || exit 1
nice -n 19 cmake --build $W/build-hip -j16 > $R/hip-q23-build.log 2>&1; echo "build rc=$?"
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
for m in q14-Q2_K q14-Q3_K_M; do
  for mode in 1 2 0; do
    echo "### $m mode=$mode"; GGML_HIP_Q23_MODE=$mode $W/build-hip/bin/llama-bench -m $HOME/pr-test-models/$m.gguf -ngl 99 -fa 1 -ub 2048 -b 2048 -p 64,128,192,256,384,512,768,1024,1536,2048 -n 0 -r 3 2>&1 | tbl
  done
done
git -C $W checkout -- ggml/src/ggml-cuda/mmq.cu
nice -n 19 cmake --build $W/build-hip -j16 > $R/hip-q23-restore.log 2>&1; echo "restore build rc=$?"
echo HIP-Q23-DONE
