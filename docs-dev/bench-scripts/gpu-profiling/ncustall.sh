#!/bin/bash
# ncustall.sh FILTER -> stall reason shares of the FA kernel
cd $HOME/IdeaProjects/llama.cpp; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
~/anaconda3/envs/ncu/bin/ncu --metrics ${M}smsp__pcsamp_sample_buffer_full,gpu__time_duration.sum,dram__throughput.max.pct_of_peak_sustained_elapsed,launch__registers_per_thread,launch__grid_size,launch__block_size --launch-skip 30 --launch-count 1 -k regex:flash_attn ${BIN:-build-cuda-dev/bin/test-backend-ops} perf -o FLASH_ATTN_EXT -b CUDA0 -p "$1" 2>&1 | grep -E "smsp__pcsamp|duration|dram|launch__" | awk '{n=$1; v=$NF; print n, v}' | sed 's/smsp__pcsamp_warps_issuestalled_//' | sort -k2 -t' ' -g -r | tr '\n' ';'; echo
