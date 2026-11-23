#!/bin/bash
# abrun.sh <label> <outfile> <cmd...>: run cmd (paths relative to $BUILDWT) with the branch lib, then with the upstream base lib
BUILDWT=${BUILDWT:-$HOME/IdeaProjects/llama.cpp-pr-hip}
label=$1; out=$2; shift 2
cd $BUILDWT
L=build-hip/bin/libggml-hip.so.1.0.0
cp $L /tmp/branch-lib-$label.so
trap "cp /tmp/branch-lib-$label.so $BUILDWT/$L" EXIT
echo "### branch" > $out; "$@" >> $out 2>&1
cp $HOME/IdeaProjects/llama.cpp-pr-hip-base-bin/libggml-hip.so.1.0.0 $L
echo "### base" >> $out; "$@" >> $out 2>&1
cp /tmp/branch-lib-$label.so $L
echo "AB-DONE" >> $out
