#!/bin/bash
# usage: fit.sh  -> reads models.txt lines "name|hf|maxctx"
cd $HOME/IdeaProjects/llama.cpp
while IFS='|' read -r name hf maxc; do
  for kv in f16 q8_0 iq4_nl; do
    out=$(build-rocm/bin/llama-fit-params -hf $hf -dev ROCm0 -fa on -ctk $kv -ctv $kv -ub 2048 --parallel 1 -fitt 2048 2>&1 | grep -iE "^-c |ctx|context" | tail -2 | tr '\n' ' ')
    echo "$name|$kv|max=$maxc|$out"
  done
done < $1
