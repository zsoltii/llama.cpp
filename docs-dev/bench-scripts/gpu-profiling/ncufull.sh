#!/bin/bash
# ncufull.sh FILTER OUT -> key lines of a full ncu profile of the FA kernel
cd $HOME/IdeaProjects/llama.cpp; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
~/anaconda3/envs/ncu/bin/ncu --set full --launch-skip 30 --launch-count 1 -k regex:flash_attn build-cuda-dev/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b CUDA0 -p "$1" > $2 2>&1
grep -E "DRAM Throughput|Duration|Executed Ipc Active|Issue Slots Busy|Warp Cycles Per (Issued|Executed)|Block Size|Grid Size|Registers Per Thread|Dynamic Shared Memory|Block Limit|Achieved Occupancy|Executed Instructions|Stall|Mem Pipes Busy" $2 | sed -E 's/ +/ /g' | tr '\n' ';'; echo
