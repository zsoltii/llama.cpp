#!/bin/bash
SCRATCH=${SCRATCH:-/tmp/bench-scratch}; mkdir -p "$SCRATCH"   # temp files, logs, ballast binary, model lists
# util.sh: per model and backend, GPU (SM %, memory controller %, W) and process CPU % during pp and tg, plus t/s.
# GPU and CPU are sampled every second over the whole run; only the samples while the GPU is busy (SM >= 20%) count,
# which drops the model load and the warmup. pp = pp2048 at depth 0 (ub 2048), tg = tg1024 at depth 0; q8_0 KV, FA on.
S=$SCRATCH
R=$HOME/IdeaProjects/llama.cpp
phase() { # LABEL BK MODEL ARGS -> one line
  local label=$1 bk=$2 m=$3; shift 3
  if [ $bk = cu ]; then E="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"; B=$R/build-cuda/bin; D="-dev CUDA0"; else E="X=1"; B=$R/build-vk/bin; D="-dev Vulkan1"; fi
  nvidia-smi dmon -i 1 -s pu -d 1 > $S/util-dmon.txt 2>/dev/null &
  local dmon=$!
  env $E $B/llama-bench -m $m $D -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 "$@" > $S/util-out.txt 2>&1 &
  local pid=$!
  : > $S/util-cpu.txt
  while kill -0 $pid 2>/dev/null; do
    # CPU % of the process over the last second (top's second iteration)
    top -b -n 2 -d 1 -p $pid 2>/dev/null | awk -v p=$pid '$1==p{v=$9} END{if (v != "") print v}' | tr ',' '.' >> $S/util-cpu.txt
  done
  wait $pid
  kill $dmon 2>/dev/null; wait $dmon 2>/dev/null
  local ts=$(grep -E "^\| " $S/util-out.txt | grep -vE "model|---" | tail -1 | awk -F'|' '{gsub(/^ +| +$/,"",$(NF-1)); print $(NF-1)}' | awk '{print $1}')
  # samples with SM >= 20 (busy); dmon columns: gpu pwr gtemp mtemp sm mem ...
  local g=$(awk '$1 !~ /^#/ && $5+0 >= 20 {sm+=$5; mem+=$6; w+=$2; n++} END{if(n) printf "SM %3.0f%% mem %3.0f%% %3.0f W (%2d s)", sm/n, mem/n, w/n, n; else printf "no busy samples"}' $S/util-dmon.txt)
  # CPU: median of the samples, skipping the first 3 (load)
  local cpu=$(tail -n +4 $S/util-cpu.txt | sort -n | awk '{a[NR]=$1} END{if(NR) print a[int((NR+1)/2)]; else print "?"}')
  printf "%-36s %-3s %-3s %9s t/s  %s  cpu %s%%\n" "$(basename $m .gguf | cut -c1-36)" $bk $label "$ts" "$g" "$cpu"
}
for m in $(cat ${MODELS:-$S/models.txt}); do
  for bk in ${BKS:-cu vk}; do
    phase pp $bk $m -p 2048 -n 0 -ub 2048 -b 2048 -r ${PPR:-30}
    phase tg $bk $m -p 0 -n ${TGN:-2048} -r 1
  done
done
echo done
