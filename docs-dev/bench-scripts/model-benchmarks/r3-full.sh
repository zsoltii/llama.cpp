#!/bin/bash
BS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)   # docs-dev/bench-scripts
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
cd $HOME/IdeaProjects/llama.cpp; source ~/anaconda3/bin/activate llama-cuda
S=$SCRATCH
nice -n 19 cmake --build build-cuda -j$(nproc) --target llama-server llama-bench test-backend-ops > $S/cudabuild.log 2>&1 || { grep -m5 error $S/cudabuild.log; exit 1; }
echo "== eval 3090"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda/bin/test-backend-ops -o FLASH_ATTN_EXT -b CUDA0 2>&1 | grep -E "tests passed|FAIL" | head -3
echo "== eval T1200"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 build-cuda/bin/test-backend-ops -o FLASH_ATTN_EXT -b CUDA0 -p "nb=(1|2)," 2>&1 | grep -E "tests passed|FAIL" | head -3
CFGS=own-cuda bash $BS/model-benchmarks/base3090.sh
C="-c 131072 -fa on --parallel 1 -ctk iq4_nl -ctv iq4_nl --no-mmproj -ngl 99"
MTP="--spec-type draft-mtp --spec-draft-n-max 1 -ctkd iq4_nl -ctvd iq4_nl"
CU="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"; VK="GGML_VK_VISIBLE_DEVICES=1"
UP=$HOME/IdeaProjects/llama.cpp-upstream
export PROMPTS=long NTOK=200
for ub in 512 1024 2048; do ENVS="$VK" bash $BS/model-benchmarks/cmdbench.sh vk-ub$ub build-vk/bin/llama-server -- $C -dev Vulkan0 -ub $ub -b $ub; done
export NTOK=2000
ENVS="$CU" bash $BS/model-benchmarks/cmdbench.sh cu-nomtp-ub2048 build-cuda/bin/llama-server -- $C -dev CUDA0 -ub 2048 -b 2048
ENVS="$CU LLAMA_MTP_DEFER_CATCHUP=1" bash $BS/model-benchmarks/cmdbench.sh cu-mtp-ub2048 build-cuda/bin/llama-server -- $C -dev CUDA0 -ub 2048 -b 2048 $MTP
ENVS="$CU LLAMA_MTP_DEFER_CATCHUP=1" bash $BS/model-benchmarks/cmdbench.sh cu-mtp-ub512 build-cuda/bin/llama-server -- $C -dev CUDA0 -ub 512 -b 512 $MTP
ENVS="$VK LLAMA_MTP_DEFER_CATCHUP=1" bash $BS/model-benchmarks/cmdbench.sh vk-mtp-ub2048 build-vk/bin/llama-server -- $C -dev Vulkan0 -ub 2048 -b 2048 $MTP
ENVS="$VK" bash $BS/model-benchmarks/cmdbench.sh vk-nomtp-ub2048 build-vk/bin/llama-server -- $C -dev Vulkan0 -ub 2048 -b 2048
ENVS="$CU" bash $BS/model-benchmarks/cmdbench.sh up-cu-q40-ub2048 $UP/build-cuda/bin/llama-server -- ${C//iq4_nl/q4_0} -dev CUDA0 -ub 2048 -b 2048
ENVS="$CU" bash $BS/model-benchmarks/cmdbench.sh up-cu-q40-mtp $UP/build-cuda/bin/llama-server -- ${C//iq4_nl/q4_0} -dev CUDA0 -ub 2048 -b 2048 ${MTP//iq4_nl/q4_0}
ENVS="$VK" bash $BS/model-benchmarks/cmdbench.sh up-vk-ub2048 $UP/build-vk/bin/llama-server -- $C -dev Vulkan0 -ub 2048 -b 2048
echo ALL-DONE
