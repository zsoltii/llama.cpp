#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
while IFS='|' read -r name hf maxc; do
  for cfg in "f16 256 512" "q8_0 256 512" "iq4_nl 256 512" "iq4_nl 128 256" "iq4_nl 64 128"; do
    set -- $cfg
    o=$(build-rocm/bin/llama-fit-params -hf $hf -dev ROCm0 -fa on -ctk $1 -ctv $1 -ub $2 --parallel 1 -fitt $3 2>&1 | grep -E '^-c' | cut -c1-30)
    echo "$name|max=$maxc|kv=$1 ub=$2 fitt=$3|$o"
  done
done < $1
