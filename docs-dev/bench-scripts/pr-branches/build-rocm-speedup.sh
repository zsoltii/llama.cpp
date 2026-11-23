#!/bin/bash
cd $HOME/IdeaProjects/llama.cpp
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
nice -n 19 cmake --build build-rocm -j$(nproc) --target test-backend-ops
echo BUILD-DONE rc=$?
